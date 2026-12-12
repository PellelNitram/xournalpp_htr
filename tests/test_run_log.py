"""The log of a run: what the plugin shows when Xournal++ has no console."""

import sys

import pytest

from xournalpp_htr import cli, doctor
from xournalpp_htr import installation as inst
from xournalpp_htr.run_log import FAILED, FINISHED, last_failure, run_logged
from xournalpp_htr.utils import ISSUES_URL


def test_the_output_goes_to_the_log_and_the_console(tmp_path, capsys):
    log = tmp_path / "run.log"

    def work():
        print("progress")
        print("a warning", file=sys.stderr)

    assert run_logged(work, log, "the run") == 0

    text = log.read_text()
    assert text.splitlines()[0].endswith("the run")
    assert "progress\n" in text and "a warning\n" in text
    assert text.rstrip().endswith(FINISHED)
    captured = capsys.readouterr()
    assert "progress" in captured.out and "a warning" in captured.err
    assert last_failure(log) is None


def test_an_error_is_logged_and_gives_exit_code_1(tmp_path, capsys):
    log = tmp_path / "run.log"

    def work():
        raise ValueError("the PDF is broken")

    assert run_logged(work, log, "the run") == 1

    text = log.read_text()
    assert "ValueError: the PDF is broken" in text
    assert text.rstrip().endswith(FAILED)
    err = capsys.readouterr().err
    assert "ValueError: the PDF is broken" in err and ISSUES_URL in err
    assert ISSUES_URL in text
    assert "the PDF is broken" in last_failure(log)


def test_a_failing_exit_is_a_failure(tmp_path):
    def work():
        sys.exit(2)

    assert run_logged(work, tmp_path / "run.log", "the run") == 2


def test_the_log_holds_the_last_run_only(tmp_path):
    log = tmp_path / "run.log"
    run_logged(lambda: print("first"), log, "one")
    run_logged(lambda: print("second"), log, "two")

    assert "second" in log.read_text() and "first" not in log.read_text()


def test_without_a_writable_log_the_run_goes_on(tmp_path, capsys):
    done = []

    code = run_logged(lambda: done.append(1), tmp_path / "missing" / "run.log", "x")

    assert (code, done) == (0, [1])
    assert "Cannot write the log" in capsys.readouterr().err


def test_without_a_log_errors_are_not_caught():
    with pytest.raises(ValueError):
        run_logged(lambda: (_ for _ in ()).throw(ValueError("x")), None, "x")


def test_run_writes_the_log_the_plugin_asks_for(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "xournalpp_htr.shortcuts.export_xournalpp_to_pdf_with_htr",
        lambda args: (_ for _ in ()).throw(RuntimeError("no models")),
    )
    log = tmp_path / "run.log"

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["run", "-if", "a.xopp", "-of", "a.pdf", "--log-file", str(log)])

    assert exit_info.value.code == 1
    assert "RuntimeError: no models" in log.read_text()


def test_doctor_shows_a_failed_last_run(tmp_path):
    installation = inst.Installation(inst.NATIVE, tmp_path)
    installation.plugin_folder.mkdir(parents=True)
    log = installation.plugin_folder / "run.log"

    assert doctor.check_last_run(installation) == []  # no log yet

    run_logged(lambda: 1 / 0, log, "the run")
    [(status, message)] = doctor.check_last_run(installation)

    assert status == doctor.WARN
    assert str(log) in message and "ZeroDivisionError" in message

    run_logged(lambda: None, log, "the run")
    assert doctor.check_last_run(installation) == []


@pytest.mark.parametrize(
    "argv",
    [["download"], ["run", "-if", "a.xopp", "-of", "a.pdf"]],
)
def test_any_crash_of_the_command_points_to_the_issues(argv, monkeypatch, capsys):
    def crash(args):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, f"command_{argv[0]}", crash)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)

    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "RuntimeError: boom" in err and ISSUES_URL in err


@pytest.mark.parametrize("status, shown", [(doctor.OK, False), (doctor.FAIL, True)])
def test_doctor_points_to_the_issues_if_something_is_wrong(
    status, shown, monkeypatch, capsys
):
    monkeypatch.setattr(doctor, "diagnose", lambda plugins_dir: [(status, "x")])

    with pytest.raises(SystemExit):
        cli.main(["doctor"])

    assert (ISSUES_URL in capsys.readouterr().out) == shown
