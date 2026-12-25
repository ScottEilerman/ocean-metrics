"""A suite run that is killed: its finished pages' records and log lines are kept."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest
import yaml

from ocean_metrics.suites.run import _REPORT_ARTIFACTS

_HOOK = """
    import os
    import signal

    from ocean_metrics.checks import CheckRecord

    def passes(name):
        return [
            CheckRecord(id=name, source="s", quantity="q", level="pass", message="m")
        ]

    def fails(name):
        raise RuntimeError(name)

    def kill():
        os.kill(os.getpid(), signal.SIGKILL)
"""


def _check(title, function, **args):
    return {"title": title, "check": {"call": f"om_stopped:{function}", "args": args}}


def _killed_run(tmp_path, pages):
    """Run a suite of ``pages``, then one that kills the process; return what is left.

    The run is a subprocess with its standard output to a file, as in a batch job.
    """
    (tmp_path / "om_stopped.py").write_text(textwrap.dedent(_HOOK))
    suite = {
        "name": "stopped",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "pages": [*pages, _check("last", "kill")],
    }
    (tmp_path / "suite.yaml").write_text(yaml.dump(suite))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), *([env["PYTHONPATH"]] if "PYTHONPATH" in env else [])]
    )
    code = "import sys; from ocean_metrics.suites.run import run_suite as r; r(sys.argv[1])"
    with (tmp_path / "stdout").open("w") as out:
        done = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / "suite.yaml")],
            env=env,
            stdout=out,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    assert done.returncode == -9, done.stderr
    written = json.loads((tmp_path / "out" / "stopped" / "checks.json").read_text())
    assert written["complete"] is False
    assert written["verdict"] is None
    return [r["id"] for r in written["checks"]], (tmp_path / "stdout").read_text()


def test_a_killed_run_keeps_the_records_of_its_finished_pages(tmp_path):
    pages = [_check(f"p{i}", "passes", name=f"page.{i}") for i in (1, 2, 3)]
    ids, _ = _killed_run(tmp_path, pages)
    assert sorted(ids) == ["page.1", "page.2", "page.3"]


@pytest.mark.parametrize(
    "page",
    [
        _check("bad", "fails", name="broke"),
        {"title": "bad", "health": {"source": "no_such:source"}},
    ],
    ids=["failed", "skipped"],
)
def test_a_killed_run_keeps_the_record_of_a_page_that_did_not_draw(tmp_path, page):
    ids, stdout = _killed_run(tmp_path, [_check("p1", "passes", name="page.1"), page])
    assert len(ids) == 2
    assert "page.1" in ids
    assert "SKIPPED" in stdout


def test_the_page_lines_reach_a_file_as_they_are_printed(tmp_path):
    _, stdout = _killed_run(tmp_path, [_check("p1", "passes", name="page.1")])
    assert "== page 1/2: p1 ==" in stdout
    assert "   done in " in stdout
    assert "== page 2/2: last ==" in stdout


def test_a_partial_checks_file_is_cleared_with_the_reports_own_files():
    assert "checks.json.partial" in _REPORT_ARTIFACTS
