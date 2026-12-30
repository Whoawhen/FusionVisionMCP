"""Keeps a model loaded while it is being used and releases it once it goes idle.

Loading Florence-2 or Moondream costs several seconds, so unloading after every
call makes each request noticeably slower. Holding them forever, on the other
hand, keeps gigabytes of resident memory tied up between bursts of work.

`IdleReleased` sits between the two: the object is built on first use, reused for
as long as calls keep arriving, and dropped once `timeout` seconds pass with no
activity. The next call transparently rebuilds it.

A `timeout` of 0 never schedules a release, holding the object for the process's
lifetime -- the fastest and most memory-hungry end of that trade-off, which the
CLI's "persistent" memory mode selects.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fusion_vision_mcp.memory import MemoryManager

logger = logging.getLogger(__name__)

#: Resolved once. Re-assigning `argtypes` on every trim was pure overhead.
_KERNEL32 = None
if sys.platform == "win32":  # pragma: no cover - platform specific
    try:
        _KERNEL32 = ctypes.windll.kernel32
        _KERNEL32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    except Exception:  # noqa: BLE001 - optional Win32 diagnostics; never fatal
        _KERNEL32 = None

#: glibc's `malloc_trim`, on Linux only. None elsewhere (macOS, musl, or no glibc found): not measured there.
_MALLOC_TRIM = None
if sys.platform.startswith("linux"):  # pragma: no cover - platform specific
    try:
        _MALLOC_TRIM = ctypes.CDLL("libc.so.6").malloc_trim
        _MALLOC_TRIM.argtypes = [ctypes.c_size_t]
        _MALLOC_TRIM.restype = ctypes.c_int
    except (OSError, AttributeError):
        _MALLOC_TRIM = None


#: Opt-in timing (Speed_And_Memory_Plan B0): when this environment variable names a file, every model load and every
#: call through `IdleProxy` appends one JSON line to it. Unset (the default), nothing is recorded. Read once at import.
TIMING_FILE_ENV = "FUSION_VISION_TIMING_FILE"
_TIMING_PATH = os.environ.get(TIMING_FILE_ENV) or None
_TIMING_LOCK = threading.Lock()


def record_timing(**fields: Any) -> None:
    """Append one timing record when `FUSION_VISION_TIMING_FILE` is set; never raises, never touches a result."""
    if _TIMING_PATH is None:
        return
    fields = {"t": round(time.time(), 3), "thread": threading.get_ident(), **fields}
    try:
        with _TIMING_LOCK, open(_TIMING_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(fields) + "\n")
    except Exception:
        logger.debug("Could not write a timing record", exc_info=True)


def trim_working_set() -> None:
    """Return pages freed by the allocator to the operating system.

    Dropping the last reference to a model and running a collection is not enough
    on Windows: CPython and torch hold on to the freed arenas, so the process
    keeps its resident size and the memory stays unavailable to everything else.
    Asking for a working set trim releases those pages.

    Linux needs it too (measured 2026-12-21, one model at a time in a container): glibc
    keeps freed heap memory in the process after an ONNX Runtime session is dropped, so
    a released LFM2.5-VL ONNX still held 4.65 GB of its 8.0 GB, LFM3-VL ONNX 2.51 GB
    and Grounding DINO 0.94 GB, until `malloc_trim(0)` returned it (each to within
    ~0.75 GB of the process's start). On a 16 GB machine that is what made the memory
    manager refuse loads after releasing everything idle. Other platforms: a no-op.
    """
    if _KERNEL32 is not None:
        try:
            _KERNEL32.SetProcessWorkingSetSize(_KERNEL32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
        except Exception:  # pragma: no cover - diagnostics only
            logger.debug("Could not trim the working set", exc_info=True)
    if _MALLOC_TRIM is not None:
        try:
            _MALLOC_TRIM(0)
        except Exception:  # pragma: no cover - diagnostics only
            logger.debug("Could not trim the heap", exc_info=True)


def access_refused(exc: BaseException, handling: BaseException | None = None) -> bool:
    """Whether Hugging Face refused a model because this account has no access to it (a gated repository).

    Transformers wraps that error in an `OSError`, so the errors behind `exc` are checked too. Matched by class name, so
    nothing is imported. Any other refusal, such as a rate limit or a lost connection, may pass, so it does not count.
    `handling` is an error that was already being handled when the load began: Python links it behind `exc`, but it is
    another model's.
    """
    seen: set[int] = {id(handling)}
    queue: list[BaseException | None] = [exc]
    while queue:
        error = queue.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        if any(cls.__name__ == "GatedRepoError" for cls in type(error).__mro__):
            return True
        queue += [error.__cause__, error.__context__]
    return False


class IdleReleased[T]:
    """Builds an object on demand and releases it after a period of inactivity.

    The idle countdown measures time since the last *completed* use, and a release
    never interrupts a call that is still running: `get()` only marks the object as
    in use, so callers that hold it for the duration of a call must bracket that
    work with `in_use()`. `IdleProxy` does this automatically for method calls.

    A build refused for lack of access (`access_refused`) is not tried again: each try would make the memory manager
    release other models first, for a load that cannot succeed. Later calls fail at once, until the server restarts.

    Args:
        factory: Called to build the object. May be called again after a release.
        timeout: Seconds of inactivity before the object is released.
        name: Human readable name, used in log messages and as the key into the memory
            manager's size table.
        manager: Optional `MemoryManager` consulted before each build; it may release
            other idle objects to make room, or refuse the build.
    """

    def __init__(
        self,
        factory: Callable[[], T],
        timeout: float,
        name: str,
        manager: MemoryManager | None = None,
    ) -> None:
        self._factory = factory
        self._timeout = timeout
        self._name = name
        self._manager = manager
        self._value: T | None = None
        self._refused: str | None = None
        #: A call on the loaded object has finished, so it is loaded; `IdleProxy` sets it.
        self.answered = False
        self._timer: threading.Timer | None = None
        self._lock = threading.RLock()
        self._last_used = 0.0
        self._in_flight = 0
        if manager is not None:
            manager.register(self)

    @property
    def name(self) -> str:
        return self._name

    @property
    def loaded(self) -> bool:
        return self._value is not None

    @property
    def refused(self) -> str | None:
        """Why the object cannot be built until the server restarts, or None."""
        return self._refused

    @property
    def idle(self) -> bool:
        """No call is running on the object right now."""
        return self._in_flight == 0

    @property
    def last_used(self) -> float:
        return self._last_used

    def get(self) -> T:
        """Return the object, building it if necessary, and restart the idle countdown."""
        with self._lock:
            if self._value is None:
                if self._refused is not None:
                    raise OSError(self._refused)
                start = time.perf_counter()
                handling = sys.exception()
                try:
                    if self._manager is None:
                        logger.info("Loading %s", self._name)
                        self._value = self._factory()
                    else:
                        with self._manager.loading(self):
                            self._value = self._factory()
                except Exception as exc:
                    if access_refused(exc, handling):
                        self._refused = (
                            f"No access to {self._name} on Hugging Face, where it is gated. Get access and log in, then "
                            "restart the server; it does not try again until then."
                        )
                    raise
                self.answered = False
                record_timing(event="load", model=self._name, s=round(time.perf_counter() - start, 3))
            self._last_used = time.monotonic()
            self._arm_timer()
            return self._value

    def in_use(self) -> _InUse:
        """Context manager marking a call in progress, so a release waits for it."""
        return _InUse(self)

    def calling(self) -> AbstractContextManager[None]:
        """Context manager around one call on the built object: the memory manager's check
        that the call's own peak fits, or nothing without a manager."""
        if self._manager is None:
            return nullcontext()
        return self._manager.calling(self)

    def record_failure(self, exc: BaseException) -> None:
        """Note for `server_status` that a call failed because the model could not load."""
        if self._manager is not None:
            self._manager.record_failure(self._name, exc)

    def _enter(self) -> None:
        with self._lock:
            self._in_flight += 1

    def _exit(self) -> None:
        with self._lock:
            self._in_flight -= 1
            self._last_used = time.monotonic()

    def release(self) -> None:
        """Drop the object now and hand its memory back to the operating system."""
        with self._lock:
            if not self._drop_locked():
                return
        if self._timeout > 0:
            logger.info("Released %s after %.0fs idle", self._name, self._timeout)
        else:
            logger.info("Released %s", self._name)
        if self._manager is not None:
            self._manager.record("released", self._name, "idle timer" if self._timeout > 0 else "on request")

    def try_release(self) -> bool:
        """Release now if the object is loaded and idle, without waiting for the lock.

        For the memory manager, which calls this on *other* objects while one is being
        built: blocking on their locks could deadlock against a thread holding one of them
        while it waits to load. Returns whether the object was released.
        """
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._in_flight > 0:
                return False
            return self._drop_locked()
        finally:
            self._lock.release()

    def _drop_locked(self) -> bool:
        self._cancel_timer()
        if self._value is None:
            return False
        self._value = None
        # Collect under the lock so a concurrent `get()` cannot rebuild the model
        # while the old one is still being collected -- that briefly doubled
        # resident memory on the very path that exists to reduce it.
        gc.collect()
        trim_working_set()
        return True

    def _arm_timer(self, delay: float | None = None) -> None:
        """Start the idle timer (for `delay` seconds, by default the timeout) if it is not already running.

        Deliberately *not* a cancel-and-recreate on every access: `IdleProxy` calls
        `get()` once per attribute lookup, so that spawned a fresh OS thread per
        lookup. One timer runs at a time and re-arms itself if the object turns out
        to still be in use when it fires.
        """
        if self._timeout <= 0 or self._timer is not None:
            return
        self._timer = threading.Timer(self._timeout if delay is None else delay, self._on_timer)
        self._timer.daemon = True
        self._timer.start()

    def _on_timer(self) -> None:
        with self._lock:
            self._timer = None
            if self._value is None:
                return
            idle_for = time.monotonic() - self._last_used
            # A call still running, or use since the timer was armed: wait out the
            # remainder rather than tearing down a model that is mid-inference.
            if self._in_flight > 0 or idle_for < self._timeout:
                self._arm_timer(self._timeout if self._in_flight > 0 else self._timeout - idle_for)
                return
            # Still under the lock: a call that started after the check above would lose its model.
            self.release()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None


class _InUse:
    """Marks a span during which the cached object must not be released."""

    def __init__(self, cache: IdleReleased[Any]) -> None:
        self._cache = cache

    def __enter__(self) -> None:
        self._cache._enter()

    def __exit__(self, *exc: object) -> None:
        self._cache._exit()


class IdleProxy:
    """Forwards attribute access to an `IdleReleased` object.

    Every lookup goes through `get()`, so any method call both loads the model if
    it was released and resets the idle countdown. This lets the proxy stand in
    for a `Florence2` or `Moondream` instance without restating their methods.

    Callables are wrapped so the idle timer sees the *call*, not just the lookup:
    an inference longer than the timeout would otherwise be released while still
    running. The wrapper looks the method up again once the call is marked in use, so
    a memory-manager release between the lookup and the call costs a reload rather
    than leaving a released model running (and a second copy loading beside it).
    """

    def __init__(self, cache: IdleReleased[Any]) -> None:
        # Bypass __getattr__ for our own attribute.
        object.__setattr__(self, "_cache", cache)

    def release(self) -> None:
        """Release the cached object without loading it first."""
        self._cache.release()

    def __getattr__(self, name: str) -> Any:
        cache = self._cache
        attr = getattr(cache.get(), name)
        if not callable(attr):
            return attr

        def _tracked(*args: Any, **kwargs: Any) -> Any:
            try:
                return _call(*args, **kwargs)
            except ImportError:
                # PP-OCR and EasyOCR import their packages inside the first call. Nothing was loaded, so don't say it was.
                cache.try_release()
                raise

        def _call(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            with cache.in_use():
                target = getattr(cache.get(), name)
                with cache.calling():
                    begun = time.perf_counter()
                    try:
                        result = target(*args, **kwargs)
                    except (ImportError, OSError) as exc:
                        # PP-OCR, EasyOCR and MUSIQ load inside their first call, so `loading` did not see this. Once a
                        # call has worked the model is loaded, and the error is about something else, such as the image.
                        if not cache.answered:
                            cache.record_failure(exc)
                        raise
                    else:
                        cache.answered = True
                        return result
                    finally:
                        # wait_s: a reload and the memory manager's reservation; run_s: the call itself.
                        done = time.perf_counter()
                        record_timing(
                            event="call",
                            model=cache.name,
                            method=name,
                            wait_s=round(begun - start, 3),
                            run_s=round(done - begun, 3),
                        )

        return _tracked
