from typer.testing import CliRunner

from tunelint.cli import app


def test_help_calisir():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "check" in result.output
