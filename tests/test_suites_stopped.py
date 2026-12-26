"""A suite run that is killed: its finished pages' records and log lines are kept."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest
import yaml

from ocean_metrics import checks
from ocean_metrics.suites import run as suites_run
from ocean_metrics.suites.run import run_suite
from tests.test_refresh_segments import _entry, _restart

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


@pytest.fixture(autouse=True)
def _forget_the_hook():
    yield
    sys.modules.pop("om_stopped", None)


def _check(title, function, **args):
    return {"title": title, "check": {"call": f"om_stopped:{function}", "args": args}}


def _write_suite(tmp_path, pages, **top):
    (tmp_path / "om_stopped.py").write_text(textwrap.dedent(_HOOK))
    suite = {
        "name": "stopped",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "pages": pages,
        **top,
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.dump(suite))
    return path


def _run_in_subprocess(tmp_path, stdout):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), *([env["PYTHONPATH"]] if "PYTHONPATH" in env else [])]
    )
    code = "import sys; from ocean_metrics.suites.run import run_suite as r; r(sys.argv[1])"
    return subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "suite.yaml")],
        env=env,
        stdout=stdout,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def _killed_run(tmp_path, pages, **top):
    """Run a suite of ``pages``, then one that kills the process; return what is left.

    The run is a subprocess with its standard output to a file, as in a batch job.
    """
    _write_suite(tmp_path, [*pages, _check("last", "kill")], **top)
    with (tmp_path / "stdout").open("w") as out:
        done = _run_in_subprocess(tmp_path, out)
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


def test_what_the_refresh_left_out_is_kept_from_a_run_killed_in_its_first_page(
    tmp_path,
):
    for stamp in ("20100102", "20100103"):
        _restart(tmp_path / "tasks", stamp, shift=0.0)
    (tmp_path / "tasks" / "output" / "output_rst.20100104234500.nc").write_bytes(b"")
    entry = _entry(tmp_path, str(tmp_path / "tasks/output/output_rst.*.nc"))
    refresh = {"catalog": str(tmp_path / "cat.yaml"), "sources": [entry]}
    ids, _ = _killed_run(tmp_path, [], refresh=refresh)
    assert ids == ["refresh.files"]


def test_a_closed_output_pipe_does_not_end_the_run(tmp_path):
    pages = [_check(f"p{i}", "passes", name=f"page.{i}") for i in (1, 2)]
    _write_suite(tmp_path, pages)
    read_end, write_end = os.pipe()
    os.close(read_end)  # as ``| head`` leaves it, from the first line on
    try:
        done = _run_in_subprocess(tmp_path, write_end)
    finally:
        os.close(write_end)
    written = json.loads((tmp_path / "out" / "stopped" / "checks.json").read_text())
    assert written["complete"] is True, done.stderr
    assert len(written["checks"]) == 2


def _failing_write(monkeypatch, fails):
    """Make ``checks.write`` raise for the calls ``fails(number, complete)`` picks."""
    real = checks.write
    calls = []

    def write(path, records, **kwargs):
        calls.append(None)
        if fails(len(calls), kwargs.get("complete", True)):
            raise OSError("no space left")
        real(path, records, **kwargs)

    monkeypatch.setattr(checks, "write", write)


def test_a_write_that_fails_between_pages_is_warned_of_and_the_run_goes_on(
    tmp_path, monkeypatch
):
    pages = [_check(f"p{i}", "passes", name=f"page.{i}") for i in (1, 2)]
    path = _write_suite(tmp_path, pages)
    monkeypatch.syspath_prepend(str(tmp_path))
    # the first call is the one before the pages, the second that after page 1
    _failing_write(monkeypatch, lambda number, complete: number == 2)
    with pytest.warns(UserWarning, match="not written after page 'p1'"):
        result = run_suite(path)
    written = json.loads(result.checks_file.read_text())
    assert result.verdict == written["verdict"] == "pass"
    assert written["complete"] is True
    assert len(written["checks"]) == 2


def test_the_last_write_that_fails_raises(tmp_path, monkeypatch):
    path = _write_suite(tmp_path, [_check("p1", "passes", name="page.1")])
    monkeypatch.syspath_prepend(str(tmp_path))
    _failing_write(monkeypatch, lambda number, complete: complete)
    with pytest.raises(OSError, match="no space left"):
        run_suite(path)


def test_a_partial_checks_file_left_by_a_killed_run_is_cleared(tmp_path, monkeypatch):
    path = _write_suite(tmp_path, [_check("p1", "passes", name="page.1")])
    monkeypatch.syspath_prepend(str(tmp_path))
    stale = tmp_path / "out" / "stopped" / "checks.json.partial"
    stale.parent.mkdir(parents=True)
    stale.write_text("half")

    def stop(*args, **kwargs):  # before this run writes a checks.json of its own
        raise RuntimeError("stopped")

    monkeypatch.setattr(suites_run, "_write_manifest", stop)
    with pytest.raises(RuntimeError, match="stopped"):
        run_suite(path)
    assert not stale.exists()
