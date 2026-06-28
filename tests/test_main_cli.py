from typer.testing import CliRunner

from main import app


def test_verify_cli():
    runner = CliRunner()
    result = runner.invoke(app, ['verify', '--n', '3', '--points', '[[0,0],[1,1],[2,2]]'])
    assert result.exit_code == 1
