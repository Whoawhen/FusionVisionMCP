"""Where images may come from: files on this computer by default, anything further only when the installer allows it.

A tool's `src` is chosen by a calling model, which can be talked into it by a page or a document it read. A URL can
carry data out, a private address reaches services on the user's network, and on Windows opening `\\\\host\\share` signs in
to that host with the user's credentials. So both are off until the server is started with:

- `--allow-urls`: http(s) URLs on the public internet.
- `--allow-local-network`: other devices on the local network, and this computer's own web services: http(s) URLs whose
  address is not public, and Windows network shares.

Neither implies the other. `images.get_images` is the only caller. Torch-free: on the eager import path.
"""

import ipaddress
import os
import re
import socket
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from requests.utils import select_proxy
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

#: Environment variables that set the two options, for clients that configure a server through its environment.
ALLOW_URLS_ENV: Final[str] = "FUSION_VISION_ALLOW_URLS"
ALLOW_LOCAL_NETWORK_ENV: Final[str] = "FUSION_VISION_ALLOW_LOCAL_NETWORK"

#: (connect, read) seconds for each network step. Without a timeout a hung host blocks the serving thread
#: indefinitely and the MCP client sees a dead server.
_HTTP_TIMEOUT: Final[tuple[float, float]] = (5.0, 30.0)
#: Seconds one download may take in all: a host that sends a byte at a time never trips the read timeout.
DOWNLOAD_DEADLINE_S: Final[float] = 120.0
_MAX_REDIRECTS: Final[int] = 5
_REDIRECT_CODES: Final[frozenset[int]] = frozenset({301, 302, 303, 307, 308})

_NAT64: Final = ipaddress.ip_network("64:ff9b::/96")
_LOCAL_DRIVE: Final = re.compile(r"\\\\\?\\[A-Za-z]:\\")


class AccessDenied(ValueError):
    """An image source the server was not started to allow. The message tells the caller what to do about it.

    Not an `OSError`: urllib3 would take one raised while connecting for a network failure and bury the message."""


@dataclass(frozen=True)
class Access:
    """Process-wide policy for which non-local image/PDF sources the server is allowed to open."""

    urls: bool = False
    local_network: bool = False

    def describe(self) -> str:
        """One line for the client's instructions, so a model does not try a source that will be refused."""
        if self.urls and self.local_network:
            return "Images can be local files, http(s) URLs, or on the local network."
        if self.urls:
            return "Images can be local files or public http(s) URLs. Local-network addresses are off."
        if self.local_network:
            return "Images can be local files or on the local network. Public internet URLs are off."
        return "Images must be files on this computer: URLs and network shares are off. Pass a local path."


_current = Access()


def configure(access: Access) -> None:
    """Set what this process may open. `server()` calls it once, from the command-line options."""
    global _current
    _current = access


def current() -> Access:
    """Return the active source-access policy configured for this server process."""
    return _current


def is_url(src: object) -> bool:
    """Return True if `src` is an http:// or https:// URL string."""
    return isinstance(src, str) and src.lower().startswith(("http://", "https://"))


def check_path(src: os.PathLike[str] | str, windows: bool = os.name == "nt") -> None:
    """Refuse a Windows network share (unless allowed) or device path, before anything touches the filesystem: merely
    asking whether `\\\\host\\share\\x.png` exists makes Windows sign in to `host`. A mapped drive letter is a local path."""
    if not windows:
        return
    path = os.fspath(src).replace("/", "\\")
    if path.startswith("\\??\\"):
        raise AccessDenied(f"{src} is a Windows device path, which this server never opens.")
    if not path.startswith("\\\\") or _LOCAL_DRIVE.match(path):
        return
    if path.startswith(("\\\\?\\", "\\\\.\\")) and not path.upper().startswith("\\\\?\\UNC\\"):
        raise AccessDenied(f"{src} is a Windows device path, which this server never opens.")
    if not _current.local_network:
        raise AccessDenied(
            f"{src} is on a network share, and this server only opens files on this computer. Copy the file to a local "
            "folder and pass that path. The person who installed the server can allow shares with --allow-local-network."
        )


def is_public(address: str) -> bool:
    """Whether an IP address is on the public internet. An IPv6 address that wraps an IPv4 one is judged by that."""
    ip = ipaddress.ip_address(address.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inner is None and ip in _NAT64:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            ip = inner
    return ip.is_global and not ip.is_multicast


def _check_addresses(host: str, addresses: Iterable[str]) -> None:
    # The address itself is left out of the message: a caller has no need to learn how an internal name resolves.
    for address in addresses:
        if is_public(address):
            if not _current.urls:
                raise AccessDenied(
                    f"{host} is on the internet, and this server was not started to open internet URLs. Download the "
                    "image and pass its local path. The person who installed the server can allow URLs with --allow-urls."
                )
        elif not _current.local_network:
            raise AccessDenied(
                f"{host} is this computer or a device on the local network, which this server was not started to open. "
                "Save the image and pass its local path. The person who installed the server can allow it with "
                "--allow-local-network."
            )


def _check_url(url: str, proxies: Mapping[str, str]) -> None:
    """Refuse `url` by the addresses its host resolves to, before connecting."""
    if not is_url(url):
        raise AccessDenied("Only http and https URLs can be opened.")
    parts = urlsplit(url)
    host = parts.hostname
    if not host:
        raise ValueError(f"{url} has no host name.")
    try:
        found = socket.getaddrinfo(
            host, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM
        )
    except OSError as exc:
        if select_proxy(url, dict(proxies)):
            return  # the user's own proxy resolves names this computer cannot
        raise ValueError(f"Could not find {host}.") from exc
    _check_addresses(host, {str(info[4][0]) for info in found})


class _CheckedHTTPConnection(HTTPConnection):
    """Checks the address actually connected to, before a byte is sent: a name can resolve differently the second time
    (DNS rebinding), after `_check_url` has passed it."""

    def _new_conn(self) -> socket.socket:
        return _checked(super()._new_conn(), self.host)


class _CheckedHTTPSConnection(HTTPSConnection):
    def _new_conn(self) -> socket.socket:
        return _checked(super()._new_conn(), self.host)


def _checked(sock: socket.socket, host: str) -> socket.socket:
    try:
        _check_addresses(host, [str(sock.getpeername()[0])])
    except BaseException:
        sock.close()
        raise
    return sock


class _CheckedHTTPPool(HTTPConnectionPool):
    ConnectionCls = _CheckedHTTPConnection


class _CheckedHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _CheckedHTTPSConnection


class _CheckedAdapter(HTTPAdapter):
    """Direct connections use the checked classes. Through a proxy the peer is the proxy, which the user chose."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _CheckedHTTPPool, "https": _CheckedHTTPSPool}


def _too_slow(url: str) -> TimeoutError:
    return TimeoutError(f"{url} took longer than {DOWNLOAD_DEADLINE_S:g} s to download; stopped.")


def download(url: str, user_agent: str, max_bytes: int) -> tuple[bytes, str]:
    """GET `url`, checking every redirect hop; return (body, media type), stopping at `max_bytes` and the deadline."""
    if _current == Access():
        # Without a lookup: with everything off, not even a DNS query should leave the machine.
        raise AccessDenied(
            "This server only opens files on this computer. Download the image and pass its local path. The person who "
            "installed the server can allow internet URLs with --allow-urls, or local-network ones with "
            "--allow-local-network."
        )
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_S
    with requests.Session() as session:
        session.mount("http://", _CheckedAdapter())
        session.mount("https://", _CheckedAdapter())
        hop = url
        for _ in range(_MAX_REDIRECTS + 1):
            _check_url(hop, session.merge_environment_settings(hop, {}, True, None, None)["proxies"])
            with session.get(
                hop, headers={"User-Agent": user_agent}, timeout=_HTTP_TIMEOUT, stream=True, allow_redirects=False
            ) as res:
                location = res.headers.get("Location")
                if res.status_code in _REDIRECT_CODES and location:
                    hop = urljoin(hop, location)
                    if time.monotonic() > deadline:
                        raise _too_slow(url)
                    continue
                res.raise_for_status()
                media_type = (res.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                body = bytearray()
                # `read1` returns what has arrived; `iter_content` waits for a full chunk, so a slow host could hold it
                # far past the deadline.
                while chunk := res.raw.read1(1 << 16, decode_content=True):
                    body += chunk
                    if len(body) > max_bytes:
                        raise ValueError(f"{url} is larger than {max_bytes // (1024 * 1024)} MB; download stopped.")
                    if time.monotonic() > deadline:
                        raise _too_slow(url)
                return bytes(body), media_type
    raise ValueError(f"{url} redirects more than {_MAX_REDIRECTS} times.")


__all__ = [
    "ALLOW_LOCAL_NETWORK_ENV",
    "ALLOW_URLS_ENV",
    "Access",
    "AccessDenied",
    "check_path",
    "configure",
    "current",
    "download",
    "is_public",
    "is_url",
]
