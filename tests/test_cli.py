import pytest
import rich_click as click
from click.testing import CliRunner

from fusion_vision_mcp.cli import DEFAULT_MEMORY_MODE, main, resolve_memory_mode


def test_persistent_never_releases() -> None:
    """A timeout of 0 is what `IdleReleased` reads as "never schedule a release"."""
    assert resolve_memory_mode("persistent") == 0.0


@pytest.mark.parametrize(("mode", "expected"), [("aggressive", 5.0), ("standard", 10.0)])
def test_named_presets_map_to_their_documented_durations(mode: str, expected: float) -> None:
    assert resolve_memory_mode(mode) == expected


def test_the_default_mode_is_a_finite_timeout() -> None:
    """The out-of-the-box setting has to actually give memory back, not hold it forever."""
    assert resolve_memory_mode(DEFAULT_MEMORY_MODE) > 0


@pytest.mark.parametrize("value", ["30", "2.5", "0"])
def test_a_bare_number_is_taken_as_user_defined_minutes(value: str) -> None:
    assert resolve_memory_mode(value) == float(value)


@pytest.mark.parametrize("value", ["  Standard  ", "PERSISTENT"])
def test_modes_are_case_and_whitespace_insensitive(value: str) -> None:
    assert resolve_memory_mode(value) == resolve_memory_mode(value.strip().lower())


@pytest.mark.parametrize("value", ["turbo", "", "-5"])
def test_unusable_values_are_rejected_with_a_message_naming_the_option(value: str) -> None:
    with pytest.raises(click.BadParameter) as excinfo:
        resolve_memory_mode(value)

    # `format_message` is what click prints to the user; `str()` drops the param hint.
    assert "--memory-mode" in excinfo.value.format_message()


@pytest.mark.parametrize("option", ["--memory-mode", "--idle-timeout"])
@pytest.mark.parametrize("minutes", ["inf", "nan", "1e12"])
def test_an_idle_time_the_timer_cannot_wait_for_is_refused(option: str, minutes: str) -> None:
    """The release timer died on these, so models were never released."""
    result = CliRunner().invoke(main, [option, minutes])
    assert result.exit_code == 2 and option in result.output


@pytest.mark.parametrize(
    ("options", "stop", "warned"),
    [
        (["--caption-model", "florence2"], "the client stops the server", False),
        (["--transport", "streamable-http", "--idle-timeout", "30"], "press Ctrl+C to stop", True),
    ],
)
def test_the_startup_lines_match_the_options(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, options: list[str], stop: str, warned: bool
) -> None:
    from types import SimpleNamespace

    from fusion_vision_mcp import cli

    monkeypatch.setattr(cli, "server", lambda *a, **k: SimpleNamespace(run=lambda *a, **k: None))
    with caplog.at_level("INFO", logger="fusion_vision_mcp.cli"):
        assert CliRunner().invoke(main, options).exit_code == 0
    start = next(m for m in caplog.messages if m.startswith("Starting server"))
    assert stop in start and ("florence2" in start) is not warned
    assert any("use --memory-mode 30 instead" in m for m in caplog.messages) is warned
