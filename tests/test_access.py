"""Where images may come from: local files by default, URLs and the local network only when started to allow them.

The attacks here were reproduced against the server before `access` existed (security review, 2026-12-24). Nothing
leaves this machine and no model is loaded.
"""

import gzip
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from fusion_vision_mcp import access, cli, server
from fusion_vision_mcp.access import Access, AccessDenied
from fusion_vision_mcp.images import get_images

ALL = Access(urls=True, local_network=True)


@pytest.fixture(autouse=True)
def _restore_access() -> Iterator[None]:
    before = access.current()
    access.configure(Access())
    yield
    access.configure(before)


def _png() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (40, 30), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def web() -> Iterator[tuple[str, list[str]]]:
    """A web service on this computer: (base URL, the paths requested)."""
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_GET(self) -> None:
            hits.append(self.path)
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/image")
                self.end_headers()
            elif self.path == "/loop":
                self.send_response(302)
                self.send_header("Location", "/loop")
                self.end_headers()
            elif self.path == "/to-file":
                self.send_response(302)
                self.send_header("Location", "file:///etc/passwd")
                self.end_headers()
            elif self.path == "/drip":
                self.send_response(200)
                self.end_headers()
                try:
                    for _ in range(100):
                        self.wfile.write(b"x")
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:
                    pass
            elif self.path == "/gzip":
                self.send_response(200)
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Type", "Application/PDF; charset=binary")
                self.end_headers()
                self.wfile.write(gzip.compress(b"\0" * 3_000_000))
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(_png())

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}", hits
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _open(src: str) -> tuple[int, int]:
    with get_images(src) as images:
        return images[0].size


def test_local_files_open_by_default(tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    path.write_bytes(_png())
    assert _open(str(path)) == (40, 30)


@pytest.mark.parametrize("scheme", ["http", "HTTP"])
def test_urls_are_refused_by_default_without_any_lookup(scheme: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_lookup(*args: object, **kwargs: object) -> None:
        pytest.fail("a refused URL was looked up")

    monkeypatch.setattr(access.socket, "getaddrinfo", no_lookup)
    with pytest.raises(AccessDenied, match="--allow-urls"):
        _open(f"{scheme}://secret-data.example.org/a.png")


def test_allowing_urls_does_not_open_this_computer(web: tuple[str, list[str]]) -> None:
    base, hits = web
    access.configure(Access(urls=True))
    with pytest.raises(AccessDenied, match="--allow-local-network"):
        _open(f"{base}/image")
    with pytest.raises(AccessDenied, match="--allow-local-network"):
        _open(f"{base.replace('127.0.0.1', 'localhost')}/image")
    assert hits == []


def test_a_name_that_changes_address_after_the_check_is_refused(
    web: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """DNS rebinding: the lookup says public, the connection lands on this computer. Nothing may be sent."""
    base, hits = web
    monkeypatch.setattr(access, "_check_url", lambda url, proxies: None)
    access.configure(Access(urls=True))
    with pytest.raises(AccessDenied, match="--allow-local-network"):
        _open(f"{base}/image")
    assert hits == []


def test_a_public_page_cannot_redirect_to_this_computer(
    web: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    base, hits = web
    real: Callable[[str], bool] = access.is_public
    seen: list[str] = []

    def first_hop_public(address: str) -> bool:
        # Two looks at the first hop (the lookup, then the connection); the redirect's own check sees the truth.
        seen.append(address)
        return len(seen) <= 2 or real(address)

    monkeypatch.setattr(access, "is_public", first_hop_public)
    access.configure(Access(urls=True))
    with pytest.raises(AccessDenied, match="--allow-local-network"):
        _open(f"{base}/redirect")
    assert hits == ["/redirect"]


def test_local_network_alone_opens_local_services_and_not_the_internet(web: tuple[str, list[str]]) -> None:
    access.configure(Access(local_network=True))
    assert _open(f"{web[0]}/redirect") == (40, 30)
    with pytest.raises(AccessDenied, match="--allow-urls"):
        _open("http://8.8.8.8/a.png")


def test_redirects_are_limited_and_stay_on_http(web: tuple[str, list[str]]) -> None:
    access.configure(ALL)
    with pytest.raises(ValueError, match="redirects more than"):
        _open(f"{web[0]}/loop")
    with pytest.raises(AccessDenied, match="Only http"):
        _open(f"{web[0]}/to-file")


def test_a_slow_download_stops_at_the_deadline(web: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(access, "DOWNLOAD_DEADLINE_S", 0.5)
    access.configure(ALL)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="took longer"):
        _open(f"{web[0]}/drip")
    assert time.monotonic() - start < 3


def test_the_size_cap_counts_unpacked_bytes(web: tuple[str, list[str]]) -> None:
    access.configure(ALL)
    body, media_type = access.download(f"{web[0]}/gzip", "test", 4_000_000)
    assert len(body) == 3_000_000
    assert media_type == "application/pdf"
    with pytest.raises(ValueError, match="larger than"):
        access.download(f"{web[0]}/gzip", "test", 1_000_000)


@pytest.mark.parametrize(
    ("address", "public"),
    [
        ("8.8.8.8", True),
        ("2606:4700:4700::1111", True),
        ("127.0.0.1", False),
        ("10.0.0.5", False),
        ("192.168.1.20", False),
        ("172.16.0.1", False),
        ("100.64.0.1", False),
        ("169.254.169.254", False),
        ("0.0.0.0", False),
        ("224.0.0.1", False),
        ("::1", False),
        ("fe80::1%eth0", False),
        ("fd00::1", False),
        ("::ffff:127.0.0.1", False),
        ("::ffff:8.8.8.8", True),
        ("64:ff9b::7f00:1", False),
        ("2002:7f00:1::", False),
    ],
)
def test_is_public(address: str, public: bool) -> None:
    assert access.is_public(address) is public


SHARES = [
    r"\\host\share\a.png",
    "//host/share/a.png",
    r"\/host\share\a.png",
    r"\\?\UNC\host\share\a.png",
    "//?/unc/h/s/a",
]
DEVICES = [r"\\.\pipe\x", r"\\?\GLOBALROOT\Device\Mup\host\share\a.png", r"\??\UNC\host\share\a.png", "//./C:/a.png"]


@pytest.mark.parametrize("path", SHARES)
def test_network_shares_need_the_option(path: str) -> None:
    with pytest.raises(AccessDenied, match="--allow-local-network"):
        access.check_path(path, windows=True)
    access.configure(Access(urls=True))
    with pytest.raises(AccessDenied, match="--allow-local-network"):
        access.check_path(path, windows=True)
    access.configure(Access(local_network=True))
    access.check_path(path, windows=True)


@pytest.mark.parametrize("path", DEVICES)
def test_device_paths_are_never_opened(path: str) -> None:
    access.configure(ALL)
    with pytest.raises(AccessDenied, match="device path"):
        access.check_path(path, windows=True)


@pytest.mark.parametrize("path", [r"C:\a.png", "C:/a.png", "a.png", r"\\?\C:\long\a.png", r"\a.png", "/a.png"])
def test_local_windows_paths_are_untouched(path: str) -> None:
    access.check_path(path, windows=True)


def test_a_double_slash_is_an_ordinary_path_off_windows() -> None:
    access.check_path("//home/me/a.png", windows=False)


@pytest.mark.skipif(access.os.name != "nt", reason="network shares are a Windows path form")
def test_get_images_refuses_a_share_before_touching_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fusion_vision_mcp.images._is_pdf_file", lambda path: pytest.fail("the share was opened"))
    with pytest.raises(AccessDenied):
        _open(r"\\localhost\no_such_share\a.png")


@pytest.mark.parametrize(
    ("args", "env", "expected"),
    [
        ([], {}, Access()),
        (["--allow-urls"], {}, Access(urls=True)),
        (["--allow-local-network"], {}, Access(local_network=True)),
        ([], {access.ALLOW_URLS_ENV: "true", access.ALLOW_LOCAL_NETWORK_ENV: "false"}, Access(urls=True)),
        ([], {access.ALLOW_URLS_ENV: "false", access.ALLOW_LOCAL_NETWORK_ENV: "true"}, Access(local_network=True)),
    ],
)
def test_options_and_environment_reach_the_policy(
    args: list[str], env: dict[str, str], expected: Access, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mcp.server.mcpserver.MCPServer.run", lambda self, *a, **k: None)
    result = CliRunner().invoke(cli.main, args, env=env)
    assert result.exit_code == 0, result.output
    assert access.current() == expected


def test_an_unreadable_environment_value_stops_the_server() -> None:
    result = CliRunner().invoke(cli.main, [], env={access.ALLOW_URLS_ENV: "${user_config.allow_urls}"})
    assert result.exit_code != 0


@pytest.mark.parametrize("urls", [False, True])
def test_clients_are_told_what_can_be_opened(urls: bool) -> None:
    mcp = server("test", allow_urls=urls)
    assert mcp.instructions is not None
    assert Access(urls=urls).describe() in mcp.instructions
    assert len(mcp.instructions) <= 2_000
