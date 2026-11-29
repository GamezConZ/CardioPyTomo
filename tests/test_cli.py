"""Command line: option rules, the self-test report file and a Windows build without console streams."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from cardiopytomo import config
from cardiopytomo.main import SELF_TEST_REPORT_NAME, ensure_standard_streams, main

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("argv", [["--gui"], ["--report", "x.txt"]])
def test_gui_and_report_require_self_test(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


def test_self_test_writes_the_report_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "nested" / "report.txt"
    assert main(["--self-test", "--report", str(target)]) == 0
    text = target.read_text(encoding="utf-8")
    assert "self-test: PASSED" in text and "[OK] data tables" in text and config.DISCLAIMER in text
    assert f"Report written to {target}" in capsys.readouterr().out


def test_ensure_standard_streams_replaces_missing_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert ensure_standard_streams() is False
    assert sys.stdout is not None and sys.stderr is not None
    print("goes to the null device")  # must not raise
    sys.stdout.close()
    sys.stderr.close()


def test_without_console_the_report_goes_to_the_log_folder(tmp_path: Path) -> None:
    """A windowed Windows build has sys.stdout = sys.stderr = None: the self-test must still run and report."""
    script = textwrap.dedent(
        """
        import sys
        sys.stdout = sys.stderr = None
        from cardiopytomo.main import main
        raise SystemExit(main(["--self-test"]))
        """
    )
    env = dict(os.environ)
    env.update(
        XDG_DATA_HOME=str(tmp_path),
        LOCALAPPDATA=str(tmp_path),
        PYTHONPATH=os.pathsep.join([str(REPO_SRC), env.get("PYTHONPATH", "")]),
    )
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-3000:]
    reports = list(tmp_path.rglob(SELF_TEST_REPORT_NAME))
    assert len(reports) == 1
    assert "self-test: PASSED" in reports[0].read_text(encoding="utf-8")
