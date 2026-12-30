"""``check:`` pages: a project's own check, imported by name and judged with the rest.

Each test writes its own hook module into a temporary folder put on ``sys.path``, under a
name no other test uses (pytest-xdist workers share nothing, but a module imported once
stays in ``sys.modules``), and removes it again afterwards.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
import yaml

from ocean_metrics import checks
from ocean_metrics.config import SuiteConfig
from ocean_metrics.suites import pages as P
from ocean_metrics.suites.new import main as suite_main
from ocean_metrics.suites.run import run_suite

_names = itertools.count()


@pytest.fixture
def hook(tmp_path, monkeypatch):
    """Write a hook module from source; return its unique importable name."""
    folder = tmp_path / "project_checks"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    made = []

    def write(source: str) -> str:
        name = f"om_hook_{tmp_path.name}_{next(_names)}".replace("-", "_")
        (folder / f"{name}.py").write_text(textwrap.dedent(source))
        made.append(name)
        return name

    yield write
    for name in made:
        sys.modules.pop(name, None)
        P._CHECK_PACKAGES.discard(name)
    plt.close("all")


#: A hook that counts the lines of a log holding a word, the way a project check of a
#: model log would; it records every call so a test can see what it was given.
LOG_HOOK = """
    from ocean_metrics.checks import CheckRecord

    CALLS = []

    def count(log, word="BLOWUP", segments=()):
        CALLS.append({"log": log, "word": word, "segments": segments})
        with open(log) as f:
            n = sum(word in line for line in f)
        return [
            CheckRecord(
                id="project.blowup",
                source=log,
                quantity="blowup_lines",
                value=n,
                level="stop" if n else "pass",
                message=f"{n} {word} line(s) in the log",
            )
        ]
"""


def _run(tmp_path, pages, **top):
    suite = {
        "name": "hooks",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "pages": pages,
        **top,
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.dump(suite))
    return run_suite(path)


# -- the schema ------------------------------------------------------------------------


def _suite(page, **top):
    return SuiteConfig.model_validate(
        {"name": "t", "pages": [{"title": "c", **page}], **top}
    )


@pytest.mark.parametrize(
    ("check", "match"),
    [
        ({"args": {}}, "needs call"),
        ({"call": "no_colon"}, "package.module:function"),
        ({"call": "a.b:c:d"}, "package.module:function"),
        ({"call": ":fn"}, "package.module:function"),
        ({"call": "a:b", "kwargs": {}}, "no key"),
        ({"call": "a:b", "args": [1, 2]}, "mapping"),
    ],
)
def test_a_badly_written_check_page_is_a_schema_error(check, match):
    with pytest.raises(ValueError, match=match):
        _suite({"check": check})


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"then": ["extremum"]}, "then: is only supported on field"),
        ({"contours": True}, "contours: is only supported on field"),
        ({"draw": "plot"}, "draw: is only supported on compare"),
        ({"plot": {"robust": True}}, "takes no plot"),
    ],
)
def test_a_check_page_takes_no_then_contours_draw_or_plot(extra, match):
    _suite({"check": {"call": "a:b"}})  # the page itself is fine
    with pytest.raises(ValueError, match=match):
        _suite({"check": {"call": "a:b"}, **extra})


def test_placeholders_in_call_and_args_are_filled_from_defaults():
    suite = _suite(
        {
            "check": {
                "call": "{project}.cfl:hotspots",
                "args": {
                    "logs": "{logs}",  # alone: the default's own value and type
                    "log": "{logs}/roms.out",  # inside a string: formatted in
                    "segments": "{segments}",
                    "literal": "{{not a placeholder}}",
                },
            }
        },
        defaults={
            "project": "halifax_checks",
            "logs": "/runs/h1/tasks/child-03/logs",
            "segments": [1, 2, 3],
        },
    )
    (page,) = P.expand(suite)
    assert page.kind == "check" and page.cache is False
    assert page.kwargs == {
        "call": "halifax_checks.cfl:hotspots",
        "args": {
            "logs": "/runs/h1/tasks/child-03/logs",
            "log": "/runs/h1/tasks/child-03/logs/roms.out",
            "segments": [1, 2, 3],
            "literal": "{not a placeholder}",
        },
    }
    assert page.as_dict()["kwargs"] == page.kwargs  # what the manifest records
    # a filled-in call is checked too
    bad = _suite({"check": {"call": "{fn}"}}, defaults={"fn": "nocolon"})
    with pytest.raises(ValueError, match="package.module:function"):
        P.expand(bad)


def test_for_each_makes_one_check_page_per_item():
    suite = _suite(
        {
            "title": "Log of {seg}",
            "check": {"call": "p:f", "args": {"log": "/runs/{seg}/roms.out"}},
            "for_each": {"seg": ["seg-01", "seg-02"]},
        }
    )
    pages = P.expand(suite)
    assert [p.kwargs["args"]["log"] for p in pages] == [
        "/runs/seg-01/roms.out",
        "/runs/seg-02/roms.out",
    ]


def test_a_check_pages_args_pin_no_smoke_steps():
    suite = _suite(
        {"check": {"call": "p:f", "args": {"time": "2012-01-03", "times": ["2012"]}}}
    )
    pins = P.time_pins(P.expand(suite))
    assert not pins.instants and not pins.windows


# -- running ---------------------------------------------------------------------------


def test_a_hook_reads_a_default_path_and_its_records_reach_the_verdict(tmp_path, hook):
    module = hook(LOG_HOOK)
    log = tmp_path / "roms.out"
    log.write_text("step 1\nBLOWUP at step 2\nstep 3\n")
    result = _run(
        tmp_path,
        [
            {
                "title": "Blow-ups in the log",
                "check": {
                    "call": f"{module}:count",
                    "args": {"log": "{logs}/roms.out", "segments": "{segments}"},
                },
            }
        ],
        defaults={"logs": str(tmp_path), "segments": ["s1", "s2"]},
    )
    calls = sys.modules[module].CALLS
    assert calls == [
        {"log": str(log), "word": "BLOWUP", "segments": ["s1", "s2"]}
    ]  # the list arrived as a list
    assert result.exit_code == 0 and result.pages[0].status == "ok"
    assert result.verdict == "stop"
    (record,) = result.checks
    assert record.id == "project.blowup" and record.value == 1
    written = json.loads(result.checks_file.read_text())
    assert written["checks"][0]["id"] == "project.blowup"
    assert len(result.figures) == 1  # the records, drawn as a table
    manifest = json.loads(result.manifest.read_text())
    assert manifest["pages"][0]["results"][0]["quantity"] == "blowup_lines"


def test_a_hook_may_return_plain_mappings(tmp_path, hook):
    module = hook(
        """
        def f():
            return [
                {"id": "p.a", "source": "s", "quantity": "q", "value": 0.0,
                 "level": "pass", "message": "fine"},
                {"id": "p.b", "source": "s", "quantity": "q", "value": float("nan"),
                 "level": "pass", "message": "north end"},
            ]
        """
    )
    result = _run(tmp_path, [{"title": "M", "check": {"call": f"{module}:f"}}])
    by = {r.id: r for r in result.checks}
    assert by["p.a"].level == "pass"
    # a NaN is never a pass, whatever the hook said (Halifax's north-end check)
    assert by["p.b"].level == checks.UNEVALUATED
    assert result.verdict == checks.UNEVALUATED


def test_a_record_without_a_level_or_a_limit_is_unevaluated(tmp_path, hook):
    module = hook(
        """
        from ocean_metrics.checks import CheckRecord

        def f():
            return [CheckRecord(id="p.cfl", source="log", quantity="cfl", value=3.0,
                                message="CFL max")]
        """
    )
    result = _run(tmp_path, [{"title": "CFL", "check": {"call": f"{module}:f"}}])
    (record,) = result.checks
    assert record.level == checks.UNEVALUATED
    assert "'p.cfl'" in record.message


@pytest.mark.parametrize(
    ("source", "call", "reason"),
    [
        ("def f():\n    raise RuntimeError('no log yet')\n", "f", "no log yet"),
        # a raise loses what the check had found, so it is never "not yet due"
        (
            "from ocean_metrics.checks import NotDueError\n\n"
            "def f():\n    raise NotDueError('no segment yet')\n",
            "f",
            "no segment yet",
        ),
        ("def f():\n    return {'id': 'x'}\n", "f", "not a list of check records"),
        ("def f():\n    return [{'id': 'x'}]\n", "f", "not one"),
        ("def f():\n    return [3]\n", "f", "int among its records"),
        ("def f():\n    return []\n", "f", "returned no check records"),
        ("X = 3\n", "X", "is not a function"),
        ("def f():\n    return []\n", "g", "has no 'g'"),
    ],
)
def test_a_hook_that_judges_nothing_is_unevaluated(
    tmp_path, hook, source, call, reason
):
    module = hook(source)
    result = _run(tmp_path, [{"title": "H", "check": {"call": f"{module}:{call}"}}])
    assert result.verdict == checks.UNEVALUATED
    (record,) = result.checks
    assert record.level == checks.UNEVALUATED
    assert record.id == "check.page" and record.source == f"{module}:{call}"
    assert record.cause == checks.FAULT
    assert reason in record.message


def test_a_hook_that_exits_cannot_end_the_program(tmp_path, hook):
    module = hook("import sys\n\ndef f():\n    sys.exit(3)\n")
    result = _run(tmp_path, [{"title": "H", "check": {"call": f"{module}:f"}}])
    (record,) = result.checks
    assert record.level == checks.UNEVALUATED and "sys.exit(3)" in record.message


def test_a_hook_may_return_one_record(tmp_path, hook):
    module = hook(
        """
        from ocean_metrics.checks import CheckRecord

        def f():
            return CheckRecord(id="p.one", source="s", quantity="q", value=9.0,
                               level="stop", message="one")
        """
    )
    result = _run(tmp_path, [{"title": "One", "check": {"call": f"{module}:f"}}])
    assert [r.level for r in result.checks] == ["stop"]


def test_each_run_uses_the_hook_as_it_is_on_disk_now(tmp_path, hook):
    # a workflow runs a suite per check step in one process: an edited check, or the
    # same module name in another project folder, must be what the next run calls
    import hashlib

    module = hook(
        "def f():\n    return [{'id': 'p', 'source': 's', 'quantity': 'q',"
        " 'level': 'pass', 'message': 'first'}]\n"
    )
    page = {"title": "H", "check": {"call": f"{module}:f"}}
    assert _run(tmp_path, [page]).verdict == "pass"
    path = tmp_path / "project_checks" / f"{module}.py"
    # (a different size too: a .pyc is matched to its source by mtime and size)
    path.write_text(
        path.read_text().replace("'pass', 'message': 'first'", "'stop', 'message': 'x'")
    )
    second = _run(tmp_path, [page])
    assert second.verdict == "stop"
    (code,) = json.loads(second.checks_file.read_text())["hooks"]
    assert code == {
        "call": f"{module}:f",
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_a_module_of_the_same_name_in_another_folder_is_not_reused(
    tmp_path, monkeypatch
):
    name = f"om_hook_shadow_{tmp_path.name}".replace("-", "_")
    for folder, level in (("a", "pass"), ("b", "stop")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{name}.py").write_text(
            f"def f():\n    return [{{'id': 'p', 'source': '{folder}', "
            f"'quantity': 'q', 'level': '{level}', 'message': '{folder}'}}]\n"
        )
    page = {"title": "H", "check": {"call": f"{name}:f"}}
    try:
        with monkeypatch.context() as m:
            m.syspath_prepend(str(tmp_path / "a"))
            assert _run(tmp_path, [page]).checks[0].source == "a"
        with monkeypatch.context() as m:
            m.syspath_prepend(str(tmp_path / "b"))
            result = _run(tmp_path, [page])
        assert result.checks[0].source == "b" and result.verdict == "stop"
    finally:
        sys.modules.pop(name, None)


def _package(root, name, level, *, helper_level=None):
    """Write package ``name`` under ``root``: ``cfl.f`` returns one record at ``level``.

    With ``helper_level``, ``cfl.f`` takes its level from a helper module of the
    package instead.
    """
    pkg = root / name
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    if helper_level is not None:
        (pkg / "helper.py").write_text(f"LEVEL = {helper_level!r}\n")
        body = f"from {name} import helper\n\ndef f():\n    level = helper.LEVEL\n"
    else:
        body = f"def f():\n    level = {level!r}\n"
    body += (
        "    return [{'id': 'p', 'source': " + repr(str(root)) + ", 'quantity': 'q',"
        " 'level': level, 'message': 'm'}]\n"
    )
    (pkg / "cfl.py").write_text(body)


@pytest.fixture
def package_name(tmp_path):
    name = f"om_pkg_{tmp_path.name}".replace("-", "_")
    yield name
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]
    P._CHECK_PACKAGES.discard(name)


def test_a_package_of_the_same_name_in_another_folder_is_not_reused(
    tmp_path, monkeypatch, package_name
):
    _package(tmp_path / "a", package_name, "pass")
    _package(tmp_path / "b", package_name, "stop")
    page = {"title": "H", "check": {"call": f"{package_name}.cfl:f"}}
    with monkeypatch.context() as m:
        m.syspath_prepend(str(tmp_path / "a"))
        assert _run(tmp_path, [page]).verdict == "pass"
    with monkeypatch.context() as m:
        m.syspath_prepend(str(tmp_path / "b"))
        result = _run(tmp_path, [page])
    assert result.verdict == "stop"
    assert result.checks[0].source == str(tmp_path / "b")


def _edit_within_the_second(path, old, new):
    """Replace ``old`` with ``new`` in ``path``, keeping its modification time."""
    stat = path.stat()
    path.write_text(path.read_text().replace(old, new))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_an_edited_helper_and_a_renamed_function_are_seen_next_run(
    tmp_path, monkeypatch, package_name
):
    # Bytecode on, whatever PYTHONDONTWRITEBYTECODE says, and each edit keeps the file's
    # size and modification time: the edits a compiled copy would hide.
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    root = tmp_path / "proj"
    _package(root, package_name, None, helper_level="pass")
    monkeypatch.syspath_prepend(str(root))
    page = {"title": "H", "check": {"call": f"{package_name}.cfl:f"}}
    assert _run(tmp_path, [page]).verdict == "pass"
    _edit_within_the_second(root / package_name / "helper.py", "'pass'", "'stop'")
    assert _run(tmp_path, [page]).verdict == "stop"
    _edit_within_the_second(root / package_name / "cfl.py", "def f():", "def g():")
    result = _run(tmp_path, [page])
    assert result.verdict == checks.UNEVALUATED
    assert "has no 'f'" in result.checks[0].message
    assert not list(root.rglob("*.pyc"))


def test_a_package_whose_first_import_failed_is_still_refreshed(
    tmp_path, monkeypatch, package_name
):
    root = tmp_path / "proj"
    _package(root, package_name, "pass")
    cfl = root / package_name / "cfl.py"
    good = cfl.read_text()
    cfl.write_text("raise RuntimeError('the log is not there yet')\n")
    monkeypatch.syspath_prepend(str(root))
    page = {"title": "H", "check": {"call": f"{package_name}.cfl:f"}}
    assert _run(tmp_path, [page]).verdict == checks.UNEVALUATED
    cfl.write_text(good)
    assert _run(tmp_path, [page]).verdict == "pass"
    cfl.write_text(good.replace("'pass'", "'stop'  # edited"))
    assert _run(tmp_path, [page]).verdict == "stop"


def test_a_hook_that_exits_on_import_cannot_end_the_program(tmp_path, hook):
    module = hook("import sys\n\nsys.exit(4)\n")
    result = _run(tmp_path, [{"title": "H", "check": {"call": f"{module}:f"}}])
    (record,) = result.checks
    assert record.level == checks.UNEVALUATED and "sys.exit(4)" in record.message


def test_a_record_that_is_not_json_costs_only_itself(tmp_path, hook):
    module = hook(
        """
        from ocean_metrics.checks import CheckRecord

        def both():
            return [
                CheckRecord(id="p.stop", source="s", quantity="q", level="stop",
                            message="found"),
                CheckRecord(id="p.odd", source="s", quantity="q", level="pass",
                            where={"thing": object()}, message="m"),
            ]
        """
    )
    result = _run(tmp_path, [{"title": "Both", "check": {"call": f"{module}:both"}}])
    assert result.pages[0].status == "ok"
    assert result.verdict == "stop"  # the check's stop stands
    by = {r.id: r for r in result.checks}
    assert by["p.stop"].level == "stop"
    assert by["p.odd"].level == checks.UNEVALUATED
    assert "not plain JSON" in by["p.odd"].message


def test_a_package_the_program_imported_first_is_left_alone(
    tmp_path, monkeypatch, package_name
):
    import importlib

    root = tmp_path / "proj"
    _package(root, package_name, "pass")
    monkeypatch.syspath_prepend(str(root))
    mine = importlib.import_module(f"{package_name}.cfl")  # the caller's own import
    mine.REGISTERED = "the caller's state"
    page = {"title": "H", "check": {"call": f"{package_name}.cfl:f"}}
    assert _run(tmp_path, [page]).verdict == "pass"
    assert _run(tmp_path, [page]).verdict == "pass"
    assert sys.modules[f"{package_name}.cfl"] is mine  # never torn out from under it
    assert package_name not in P._CHECK_PACKAGES


def test_a_module_that_cannot_be_imported_says_where_to_put_it(tmp_path):
    result = _run(
        tmp_path, [{"title": "H", "check": {"call": "no_such_project.checks:f"}}]
    )
    assert result.exit_code == 1  # nothing drew
    assert result.problems[0].kind == "failed"
    (record,) = result.checks
    assert record.level == checks.UNEVALUATED
    assert "sys.path" in record.message


def test_a_check_page_is_never_drawn_as_a_summary(tmp_path, hook):
    # with no compare page, a page taken for a summary would fail "no compare page"
    module = hook(LOG_HOOK)
    log = tmp_path / "roms.out"
    log.write_text("clean\n")
    page = P.expand(
        _suite({"check": {"call": f"{module}:count", "args": {"log": str(log)}}})
    )[0]
    ctx: dict = {}
    figures = P.build(page, run_context=ctx)
    assert len(figures) == 1
    (records,) = ctx["checks"].values()
    assert records[0].level == "pass"


def test_list_only_names_the_function_a_check_page_calls(tmp_path, capsys):
    path = tmp_path / "suite.yaml"
    path.write_text(
        yaml.dump(
            {
                "name": "hooks",
                "output_dir": str(tmp_path / "out"),
                "pages": [{"title": "CFL", "check": {"call": "p.cfl:hotspots"}}],
            }
        )
    )
    result = run_suite(path, list_only=True)
    assert result.verdict is None
    assert "[check  ] CFL  (calls p.cfl:hotspots)" in capsys.readouterr().out


def test_a_long_list_of_records_continues_on_more_pages():
    records = [
        checks.CheckRecord(
            id="p.many",
            source="s",
            quantity=f"q{i}",
            value=float(i),
            level="report" if i % 7 == 0 else "pass",
            message="a finding with a fairly long description " * 3,
        )
        for i in range(120)
    ]
    figs = P._records_figures(records, title="Many")
    assert len(figs) > 1
    assert [s for s, _ in figs][:2] == ["", "-2"]
    for _, fig in figs:
        assert fig.get_size_inches()[1] <= 11.0
    plt.close("all")


# -- limits ----------------------------------------------------------------------------

#: A hook that measures a number and leaves its level to the limits file.
MEASURE_HOOK = """
    from ocean_metrics.checks import CheckRecord

    def cfl(value=3, level=None):
        return [
            CheckRecord(
                id="project.cfl_hotspots",
                source="log",
                quantity="cells",
                value=value,
                level=level,
                message=f"{value} hotspot cell(s)",
            )
        ]
"""


def _limits_file(tmp_path, text, name="site-limits.yaml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text))
    return path


def test_a_site_limits_entry_judges_a_hooks_record(tmp_path, hook):
    module = hook(MEASURE_HOOK)
    _limits_file(
        tmp_path,
        """
        checks:
          project.cfl_hotspots:
            report: {above: 0}
            stop: {above: 5}
            basis: "D35: a hotspot near an open boundary"
        """,
    )
    page = {"title": "CFL", "check": {"call": f"{module}:cfl", "args": {"value": 3}}}
    # the path is relative to the suite file, not the working directory
    result = _run(tmp_path, [page], limits="site-limits.yaml")
    (record,) = result.checks
    assert record.level == "report"
    assert record.limit["basis"].startswith("D35")
    assert record.limit["from"] == str((tmp_path / "site-limits.yaml").resolve())
    page["check"]["args"] = {"value": 7}
    assert _run(tmp_path, [page], limits="site-limits.yaml").verdict == "stop"


def test_the_limits_file_wins_over_the_level_a_hook_gave(tmp_path, hook):
    # the way back after a stop: change the limits file, run again, the verdict moves
    module = hook(MEASURE_HOOK)
    page = {
        "title": "CFL",
        "check": {"call": f"{module}:cfl", "args": {"value": 3, "level": "stop"}},
    }
    assert _run(tmp_path, [page]).verdict == "stop"  # no limit: the hook's own level
    _limits_file(
        tmp_path,
        """
        checks:
          project.cfl_hotspots: {report: {above: 10}, basis: ruled acceptable}
        """,
    )
    assert _run(tmp_path, [page], limits="site-limits.yaml").verdict == "pass"


#: One number per level, and what a hook can say itself; none is judged by the hook but
#: the last three.
EVERY_LEVEL_HOOK = """
    from ocean_metrics.checks import CheckRecord

    def f():
        def record(id, value, level=None):
            return CheckRecord(id=id, source="s", quantity="q", value=value,
                               level=level, message=f"found {id}")
        return [
            record("p.within", 1),
            record("p.noted", 1),
            record("p.reported", 3),
            record("p.stopped", 9),
            record("p.nan", float("nan")),
            record("p.no_limit", 1),
            record("p.own_level", 1, "report"),
            record("p.own_unevaluated", 1, "unevaluated"),
            record("p.overruled", 1, "stop"),
        ]
"""

EVERY_LEVEL_LIMITS = """
    checks:
      p.within: {report: {above: 2}, basis: b}
      p.noted: {info: {above: 0}, basis: b}
      p.reported: {report: {above: 2}, stop: {above: 5}, basis: b}
      p.stopped: {report: {above: 2}, stop: {above: 5}, basis: b}
      p.nan: {report: {above: 2}, basis: b}
      p.own_unevaluated: {report: {above: 2}, basis: b}
      p.overruled: {report: {above: 2}, basis: b}
"""

EVERY_LEVEL = {
    "p.within": "pass",
    "p.noted": "info",
    "p.reported": "report",
    "p.stopped": "stop",
    "p.nan": "unevaluated",
    "p.no_limit": "unevaluated",
    "p.own_level": "report",
    "p.own_unevaluated": "unevaluated",
    "p.overruled": "pass",
}


@pytest.fixture
def drawn(monkeypatch):
    """Return the rows of the tables a run draws, as they are drawn: a dict each."""
    from ocean_metrics import run_health

    rows = []
    draw = run_health._draw_grid

    def spy(fig, left, top, widths, heights, cells, *args, **kwargs):
        header, *body = cells
        rows.extend(dict(zip(header, row, strict=True)) for row in body)
        return draw(fig, left, top, widths, heights, cells, *args, **kwargs)

    monkeypatch.setattr(run_health, "_draw_grid", spy)
    return rows


def test_the_page_shows_the_levels_the_run_is_judged_by(tmp_path, hook, drawn):
    module = hook(EVERY_LEVEL_HOOK)
    _limits_file(tmp_path, EVERY_LEVEL_LIMITS)
    page = {"title": "Levels", "check": {"call": f"{module}:f"}}
    result = _run(tmp_path, [page], limits="site-limits.yaml")
    assert {row["Check"]: row["Level"] for row in drawn} == EVERY_LEVEL
    assert [row["Level"] for row in drawn] == sorted(
        EVERY_LEVEL.values(), key=checks.VERDICT_ORDER.index, reverse=True
    )
    # the same record of each check everywhere it is kept, its limit with it
    in_memory = [r.model_dump(mode="json") for r in result.checks]
    assert {r["id"]: r["level"] for r in in_memory} == EVERY_LEVEL
    manifest = json.loads(result.manifest.read_text())["pages"][0]["results"]
    assert manifest == in_memory
    written = json.loads(result.checks_file.read_text())
    by_id = {r["id"]: r for r in in_memory}
    assert {r["id"]: r for r in written["checks"]} == by_id
    assert by_id["p.reported"]["limit"]["name"] == "p.reported"
    assert by_id["p.no_limit"]["limit"] is None


RESULT_HOOK = """
    import pandas as pd
    from matplotlib.figure import Figure

    from ocean_metrics.checks import CheckRecord, CheckResult

    def draw():
        fig = Figure(figsize=(3, 2))
        fig.subplots().plot([0, 1])
        return fig

    def broken():
        raise RuntimeError("no such color")

    def f(fails=False):
        record = CheckRecord(
            id="p.one", source="s", quantity="q", value=1.0, level="stop", message="m"
        )
        table = pd.DataFrame({"a": [1, 2]}, index=pd.Index(["x", "y"], name="key"))
        return CheckResult([record], table, {"scatter": broken if fails else draw})
"""


def test_a_hook_may_return_a_table_and_figures_with_its_records(tmp_path, hook):
    page = {"title": "Result", "check": {"call": f"{hook(RESULT_HOOK)}:f"}}
    result = _run(tmp_path, [page])
    assert result.exit_code == 0
    assert [(r.id, r.level) for r in result.checks] == [("p.one", "stop")]
    report = result.checks_file.parent
    (table,) = (report / "metrics").glob("*.csv")
    assert table.read_text().split() == ["key,a", "x,1", "y,2"]
    assert len([p for p in report.rglob("*.png") if p.stem.endswith("-scatter")]) == 1


def test_a_figure_that_fails_to_draw_loses_no_record(tmp_path, hook):
    check = {"call": f"{hook(RESULT_HOOK)}:f", "args": {"fails": True}}
    result = _run(tmp_path, [{"title": "Result", "check": check}])
    assert result.exit_code == 1
    assert ("p.one", "stop") in [(r.id, r.level) for r in result.checks]
    assert result.verdict == "stop"


def test_two_pages_making_the_same_call_keep_the_records_of_both(tmp_path, hook, drawn):
    # the check reads something that changed between the two calls
    module = hook(
        """
        from ocean_metrics.checks import CheckRecord

        CALLS = []

        def f():
            CALLS.append(1)
            if len(CALLS) == 3:
                raise RuntimeError("gone")
            return [CheckRecord(id="p.x", source="s", quantity="q", value=len(CALLS),
                                level="stop" if len(CALLS) == 1 else "pass",
                                message="m")]
        """
    )
    page = {"title": "Same", "check": {"call": f"{module}:f"}}
    result = _run(tmp_path, [page] * 3)
    assert [row["Level"] for row in drawn] == ["stop", "pass"]
    assert [r.level for r in result.checks] == ["stop", "pass", "unevaluated"]
    assert result.verdict == "stop"


def test_the_report_keeps_the_limits_that_judged_it(tmp_path, hook):
    import hashlib

    from ocean_metrics import limits as L

    module = hook(MEASURE_HOOK)
    site = _limits_file(
        tmp_path,
        """
        checks:
          project.cfl_hotspots: {report: {above: 0}, basis: D35}
        """,
    )
    page = {"title": "CFL", "check": {"call": f"{module}:cfl"}}
    result = _run(tmp_path, [page], limits=str(site))
    expected = {
        "file": str(site.resolve()),
        "sha256": hashlib.sha256(site.read_bytes()).hexdigest(),
        "default_sha256": hashlib.sha256(L.DEFAULT_FILE.read_bytes()).hexdigest(),
    }
    assert json.loads(result.manifest.read_text())["limits"] == expected
    assert json.loads(result.checks_file.read_text())["limits"] == expected
    kept = result.report_dir / "limits.yaml"
    again = L.Limits.model_validate(yaml.safe_load(kept.read_text()))
    assert again.checks["project.cfl_hotspots"].report[0].above == 0
    assert again.ranges == L.load().ranges  # the defaults it did not replace
    # a run with the defaults alone says so
    plain = _run(tmp_path, [page])
    assert json.loads(plain.manifest.read_text())["limits"]["file"] is None


def test_a_bad_limits_file_stops_the_run_before_it_draws(tmp_path, hook):
    module = hook(MEASURE_HOOK)
    _limits_file(tmp_path, "checks: {x: {report: {}, basis: b}}\n")
    page = {"title": "CFL", "check": {"call": f"{module}:cfl"}}
    with pytest.raises(ValueError, match="site-limits.yaml"):
        _run(tmp_path, [page], limits="site-limits.yaml")
    assert not (tmp_path / "out").exists()
    assert module not in sys.modules  # the hook was never even imported


def test_a_blank_limits_key_is_a_schema_error():
    with pytest.raises(ValueError, match="limits"):
        _suite({"check": {"call": "a:b"}}, limits=" ")


def test_a_site_entry_that_judged_nothing_is_named_in_the_log(tmp_path, hook):
    module = hook(MEASURE_HOOK)
    _limits_file(
        tmp_path,
        """
        checks:
          project.cfl_hotspots: {report: {above: 0}, basis: used}
          project.cfl_hotspot: {report: {above: 0}, basis: misspelled}
        ranges:
          tmep: {stop: {below: -2.0}, basis: misspelled}
        """,
    )
    page = {"title": "CFL", "check": {"call": f"{module}:cfl"}}
    result = _run(tmp_path, [page], limits="site-limits.yaml")
    (message,) = [
        line for line in result.log.read_text().splitlines() if "judged nothing" in line
    ]
    assert "checks: project.cfl_hotspot" in message and "ranges: tmep" in message
    assert "project.cfl_hotspots," not in message


# -- looking at the calls before a run -----------------------------------------------

#: Functions that must never be called: each raises when it is.
NEVER_RUN = """
    def judge(log, wrong_signs=False, *, band=10):
        raise RuntimeError("called")

    def loose(log, **kwargs):
        raise RuntimeError("called")

    class Gate:
        @staticmethod
        def look(log):
            raise RuntimeError("called")

    NUMBER = 3
"""


def _calls(*pages, **top):
    return P.check_calls(
        SuiteConfig.model_validate(
            {
                "name": "s",
                **top,
                "pages": [{"title": f"P{i}", **p} for i, p in enumerate(pages)],
            }
        )
    )


def _page(call, **args):
    return {"check": {"call": call, "args": args}}


def test_right_calls_are_no_problem_and_nothing_is_called(hook):
    m = hook(NEVER_RUN)
    assert not _calls(
        _page(f"{m}:judge", log="a", band=2),
        _page(f"{m}:Gate.look", log="a"),
        _page(f"{m}:loose", log="a", anything=1),
        _page(f"{m}:judge", log="{not_given}", band="{nor.this}"),
        {"field": {"variable": "temp"}},
    )


def test_an_unknown_argument_is_named_with_the_close_one(hook):
    m = hook(NEVER_RUN)
    (problem,) = _calls(_page(f"{m}:judge", log="a", wrong_sign=True))
    assert problem == (
        f"page 'P0': check: '{m}:judge' takes no argument 'wrong_sign'. "
        "Did you mean: wrong_signs?"
    )
    (problem,) = _calls({"check": {"call": f"{m}:judge", "args": {"log": 1, 7: 2}}})
    assert "takes no argument 7." in problem


def test_an_argument_the_function_needs_is_named(hook):
    m = hook(NEVER_RUN)
    for call in ("judge", "loose"):  # **kwargs does not give a required one
        (problem,) = _calls(_page(f"{m}:{call}"))
        assert "needs 'log', which args: does not give" in problem


def test_a_positional_only_argument_cannot_be_given(hook):
    m = hook("def f(log, /):\n    pass\n")
    problems = _calls(_page(f"{m}:f", log="a"))
    assert any("positional-only" in p for p in problems)


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        ("om_no_such_module:f", "cannot import 'om_no_such_module'"),
        ("{m}:gone", "has no 'gone'"),
        ("{m}:NUMBER", "is not a function"),
    ],
)
def test_what_cannot_be_loaded_is_a_problem(hook, call, reason):
    m = hook(NEVER_RUN)
    (problem,) = _calls(_page(call.format(m=m)))
    assert problem.startswith("page 'P0': check:") and reason in problem


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("import sys\nsys.exit(3)\n", "called sys.exit(3)"),
        ("raise ValueError('two\\nlines')\n", "ValueError: two lines"),
    ],
)
def test_an_import_that_fails_any_way_does_not_end_the_look(hook, source, reason):
    bad, good = hook(source), hook(NEVER_RUN)
    first, second = _calls(_page(f"{bad}:f"), _page(f"{good}:judge"))
    assert reason in first and first.startswith("page 'P0': check:")
    assert "\n" not in first
    assert second.startswith("page 'P1':")  # both pages named


def test_args_written_as_one_placeholder_are_filled_as_the_run_fills_them(hook):
    m = hook(NEVER_RUN)
    page = {"check": {"call": f"{m}:judge", "args": "{one.args}"}}
    page["for_each"] = {"one": "{cases}"}
    wrong = {"args": {"log": 1, "bnd": 2}}
    cases = [{"args": {"log": 1}}, wrong, wrong]  # said once, not once for each
    (problem,) = _calls(page, defaults={"cases": cases})
    assert "takes no argument 'bnd'" in problem


def _cli(tmp_path, capsys, *pages, text=None, **top):
    path = tmp_path / "suite.yaml"
    suite = {
        "name": "s",
        **top,
        "pages": [{"title": f"P{i}", **p} for i, p in enumerate(pages)],
    }
    path.write_text(yaml.safe_dump(suite) if text is None else text)
    code = suite_main(["check-calls", str(path)])
    return code, capsys.readouterr()


def test_the_command_counts_what_it_looked_at_and_left_out(tmp_path, capsys, hook):
    m = hook(NEVER_RUN)
    code, said = _cli(
        tmp_path,
        capsys,
        _page(f"{m}:judge", log="{logs}/a"),
        {**_page(f"{m}:judge", log="{seg}"), "for_each": {"seg": ["a", "b"]}},
        _page("{project}.cfl:hotspots"),
        defaults={"project": "p"},
    )
    assert code == 0
    assert said.out == "2 call(s) looked at, 1 left out for a placeholder\n"


@pytest.mark.parametrize(
    "extra",
    [
        {},  # no such name
        {"for_each": {"month": "run"}},  # only the run's time axis says
        {"for_each": {"a": "{later}"}},
        {"for_each": {"later": ["{given_at_submit}"]}},  # filled, but not yet a mapping
    ],
)
def test_args_only_the_run_can_give_are_counted_not_passed(
    tmp_path, capsys, hook, extra
):
    m = hook(NEVER_RUN)
    page = {"check": {"call": f"{m}:judge", "args": "{later}"}, **extra}
    code, said = _cli(tmp_path, capsys, page)
    assert code == 0
    assert "0 call(s) looked at" in said.out
    assert "1 left out: args: cannot be known before the run" in said.out


def test_the_command_prints_each_problem_and_exits_1(tmp_path, capsys, hook):
    m = hook(NEVER_RUN)
    page = {**_page(f"{m}:judge", lag="{seg}"), "for_each": {"seg": ["a", "b"]}}
    code, said = _cli(tmp_path, capsys, page)
    assert code == 1
    lines = said.out.splitlines()
    assert len(lines) == 2  # once for the page, not once for each it makes
    assert "takes no argument 'lag'" in lines[0] and "needs 'log'" in lines[1]


def test_a_refresh_a_workflow_will_fill_is_read(tmp_path, capsys, hook):
    m = hook(NEVER_RUN)
    refresh = {"sources": [{"name": "run", "grid_rim": True}]}  # needs a grid:
    page = _page(f"{m}:judge", log="a")
    code, said = _cli(tmp_path, capsys, page, refresh=refresh)
    assert code == 0, said.err


@pytest.mark.parametrize(
    "text",
    [
        None,  # no file
        "",
        "pages: [",
        "name: s\npages: []\n",
        # files named, so nothing is left to fill: the missing paths are a fault
        "name: s\nrefresh: {sources: [{name: r, files: f, ref: g}]}\n"
        "pages: [{title: a, section: b}]\n",
        "name: s\nrefresh: {sources: [{}]}\npages: [{title: a, section: b}]\n",
    ],
)
def test_a_suite_that_cannot_be_read_exits_2(tmp_path, capsys, text):
    path = tmp_path / "suite.yaml"
    if text is not None:
        path.write_text(text)
    assert suite_main(["check-calls", str(path)]) == 2
    assert "could not evaluate" in capsys.readouterr().err
