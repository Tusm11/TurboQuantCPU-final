from turboquant.cli import main


def test_self_test_cli_runs_successfully(capsys):
    exit_code = main(["self-test", "--seed", "42"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "self-test: PASS" in captured.out


def test_info_cli_runs_successfully(capsys):
    exit_code = main(["info", "--bits", "2", "--dim", "32", "--block-size", "16"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "turboquant" in captured.out
