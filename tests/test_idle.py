import threading
import time

import pytest

from fusion_vision_mcp.idle import IdleProxy, IdleReleased


class Counter:
    """Stands in for a model: records how often it was built and answers calls."""

    builds = 0

    def __init__(self) -> None:
        type(self).builds += 1

    def double(self, value: int) -> int:
        return value * 2


def test_builds_lazily() -> None:
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=60, name="counter")

    assert Counter.builds == 0

    cache.get()
    assert Counter.builds == 1


def test_reuses_while_active() -> None:
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=60, name="counter")

    first = cache.get()
    second = cache.get()

    assert first is second
    assert Counter.builds == 1


def test_releases_after_timeout() -> None:
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=0.1, name="counter")

    cache.get()
    time.sleep(0.4)

    # The next call has to build a second instance, proving the first was dropped.
    cache.get()
    assert Counter.builds == 2


def test_use_postpones_the_release() -> None:
    Counter.builds = 0
    # A wide margin between the sleep and the timeout (not just a large timeout alone)
    # matters here: on a loaded CI runner, a 0.2s gap was tight enough to flake when
    # scheduling jitter delayed this thread past the release timer firing.
    cache = IdleReleased(Counter, timeout=2.0, name="counter")

    first = cache.get()
    for _ in range(4):
        time.sleep(0.3)
        # Each call restarts the countdown, so the object should survive well past
        # the timeout as long as requests keep arriving.
        assert cache.get() is first

    assert Counter.builds == 1


def test_zero_timeout_never_releases() -> None:
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=0, name="counter")

    cache.get()
    time.sleep(0.3)
    cache.get()

    assert Counter.builds == 1


def test_release_is_safe_when_nothing_is_loaded() -> None:
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=60, name="counter")

    cache.release()
    cache.release()

    assert Counter.builds == 0


def test_proxy_forwards_calls_and_reloads() -> None:
    Counter.builds = 0
    proxy = IdleProxy(IdleReleased(Counter, timeout=0.1, name="counter"))

    assert proxy.double(21) == 42
    assert Counter.builds == 1

    time.sleep(0.4)

    # Released in the meantime, but the proxy rebuilds transparently.
    assert proxy.double(4) == 8
    assert Counter.builds == 2


def test_a_proxy_holds_the_object_across_calls_until_the_timer_fires() -> None:
    """Repeat calls inside the idle window must reuse one instance, not rebuild per call."""
    Counter.builds = 0
    proxy = IdleProxy(IdleReleased(Counter, timeout=60, name="counter"))

    proxy.double(1)
    proxy.double(2)

    assert Counter.builds == 1


def test_concurrent_use_builds_once() -> None:
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=60, name="counter")
    seen: list[object] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        seen.append(cache.get())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert Counter.builds == 1
    assert all(item is seen[0] for item in seen)


class SlowCounter:
    """Stands in for a model whose call outlasts the idle timeout."""

    builds = 0

    def __init__(self) -> None:
        type(self).builds += 1

    def slow(self, seconds: float) -> str:
        time.sleep(seconds)
        return "done"


def test_release_waits_for_a_call_that_outlasts_the_timeout() -> None:
    """A release must not fire mid-inference.

    The timer measures idle time, but a single call can run longer than the whole
    timeout. Releasing then dropped the model and ran gc.collect() plus a Windows
    working-set trim *while torch was executing*.
    """
    SlowCounter.builds = 0
    cache = IdleReleased(SlowCounter, timeout=0.1, name="slow")
    proxy = IdleProxy(cache)

    assert proxy.slow(0.4) == "done"
    # Still resident: the call was in flight the whole time the timer was due.
    assert cache._value is not None
    assert SlowCounter.builds == 1


def test_repeated_lookups_do_not_spawn_a_timer_each_time() -> None:
    """`__getattr__` runs per attribute lookup; each one used to build a new Timer."""
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=30, name="counter")
    proxy = IdleProxy(cache)

    # This cache's own timer, not the process's thread count: other tests' timers and the HTTP
    # test's leftovers start and stop threads at any moment, which made a global count flaky.
    # The objects themselves, not their ids: a freed timer's id can be reused by its replacement.
    timers = []
    for _ in range(25):
        proxy.double(2)
        timers.append(cache._timer)

    assert timers[0] is not None and timers[0].is_alive()
    assert all(timer is timers[0] for timer in timers)
    cache.release()


def test_proxy_release_does_not_load_the_object() -> None:
    """`proxy.release()` used to go through __getattr__, loading the model to release it."""
    Counter.builds = 0
    cache = IdleReleased(Counter, timeout=60, name="counter")
    proxy = IdleProxy(cache)

    proxy.release()

    assert Counter.builds == 0


# ---- Speed_And_Memory_Plan B0: opt-in timing records -----------------------------------------------------------------


def test_timing_records_a_load_and_each_call_when_the_file_is_set(tmp_path, monkeypatch) -> None:
    import json

    from fusion_vision_mcp import idle

    path = tmp_path / "timing.jsonl"
    monkeypatch.setattr(idle, "_TIMING_PATH", str(path))
    proxy = IdleProxy(IdleReleased(Counter, timeout=0, name="Counter"))
    assert proxy.double(4) == 8
    assert proxy.double(5) == 10
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in rows] == ["load", "call", "call"]
    assert rows[1]["model"] == "Counter" and rows[1]["method"] == "double"
    assert rows[1]["run_s"] >= 0 and rows[1]["wait_s"] >= 0


def test_timing_writes_nothing_when_unset(tmp_path, monkeypatch) -> None:
    from fusion_vision_mcp import idle

    monkeypatch.setattr(idle, "_TIMING_PATH", None)
    monkeypatch.chdir(tmp_path)
    proxy = IdleProxy(IdleReleased(Counter, timeout=0, name="Counter"))
    assert proxy.double(3) == 6
    assert list(tmp_path.iterdir()) == []


def test_timing_records_a_call_that_raises(tmp_path, monkeypatch) -> None:
    import json

    import pytest

    from fusion_vision_mcp import idle

    class Boom:
        def go(self) -> None:
            raise ValueError("boom")

    path = tmp_path / "timing.jsonl"
    monkeypatch.setattr(idle, "_TIMING_PATH", str(path))
    proxy = IdleProxy(IdleReleased(Boom, timeout=0, name="Boom"))
    with pytest.raises(ValueError, match="boom"):
        proxy.go()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["event"] == "call" and rows[-1]["method"] == "go"


def test_release_trims_the_heap_where_malloc_trim_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Linux glibc kept up to 4.65 GB of a released ONNX model until malloc_trim(0) (2026-12-21): every release
    has to call it, and a trim that fails must never break the release."""
    from fusion_vision_mcp import idle

    calls: list[int] = []
    here = threading.get_ident()  # an earlier test's idle timer may release its own object, on its thread, meanwhile
    monkeypatch.setattr(idle, "_MALLOC_TRIM", lambda pad: calls.append(pad) if threading.get_ident() == here else None)
    cache = IdleReleased(Counter, timeout=0, name="Counter")
    cache.get()
    cache.release()
    assert calls == [0]

    def broken(_pad: int) -> int:
        raise OSError("no trim here")

    monkeypatch.setattr(idle, "_MALLOC_TRIM", broken)
    cache.get()
    cache.release()  # must not raise
    assert cache.get().double(2) == 4


def test_the_timer_releases_without_letting_a_call_in_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """The idle check and the release are one step: a call that got in between lost its model while running."""
    cache = IdleReleased(SlowCounter, timeout=0.05, name="race")
    held: list[bool] = []

    def try_to_call() -> None:
        got = cache._lock.acquire(timeout=0.2)
        held.append(not got)
        if got:
            cache._lock.release()

    release = cache.release

    def release_with_a_caller_waiting() -> None:
        caller = threading.Thread(target=try_to_call)
        caller.start()
        caller.join()
        release()

    monkeypatch.setattr(cache, "release", release_with_a_caller_waiting)
    cache.get()
    deadline = time.monotonic() + 5
    while cache.loaded and time.monotonic() < deadline:
        time.sleep(0.01)
    assert held == [True] and not cache.loaded


def test_the_timer_waits_only_the_remainder(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = IdleReleased(SlowCounter, timeout=100, name="remainder")
    cache.get()
    cache._cancel_timer()
    cache._last_used = time.monotonic() - 90
    cache._on_timer()
    assert cache._timer is not None and 9 < cache._timer.interval <= 10
    cache.release()
