"""`--version` must name this package's version: bug reports ask for it."""

from importlib.metadata import version

from click.testing import CliRunner

from fusion_vision_mcp.cli import main


def test_version_option_reports_this_package() -> None:
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip().endswith(f"version {version('fusion-vision-mcp')}")
