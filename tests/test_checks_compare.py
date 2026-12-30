"""``ocean-metrics-checks compare``: two ``checks.json`` files, record by record."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ocean_metrics import checks, checks_compare
from ocean_metrics.checks import FAULT, CheckRecord
from ocean_metrics.checks_compare import compare_files


def record(when="2014-06", value=1.5, **fields):
    kwargs = {
        "id": "made.up.north",
        "source": "run",
        "quantity": "X",
        "level": "pass",
        "message": f"in {when} the value is {value}",
    } | fields
    return CheckRecord(when=when, value=value, **kwargs)


@pytest.fixture
def write(tmp_path):
    """Return ``write(name, records, **kwargs) -> path``, by :func:`checks.write`."""

    def make(name, records, **kwargs):
        path = tmp_path / f"{name}.json"
        kwargs = {"verdict": checks.verdict(records), "limits": None} | kwargs
        checks.write(path, records, **kwargs)
        return path

    return make


def run(capsys, *args):
    """Return the exit code of the command, what it printed, and its errors."""
    code = checks_compare.main(["compare", *[str(a) for a in args]])
    out, err = capsys.readouterr()
    return code, out, err


def last(out):
    return out.strip().splitlines()[-1]


def test_a_file_is_the_same_as_itself(write, capsys):
    path = write("a", [record(), record("2014-07", None)])
    code, out, _ = run(capsys, path, path)
    assert code == 0
    assert out.startswith(f"A: {path}: complete true, verdict pass, 2 record(s)\n")
    assert last(out) == (
        "2 the same, 0 differ, 0 on one side only (0 in A, 0 in B); "
        "worst relative difference 0"
    )


@pytest.mark.parametrize(
    "tolerance, code",
    [((), 1), (("--rtol", "1e-9"), 0), (("--atol", "1e-9"), 0)],
)
def test_a_value_changed_by_little(write, capsys, tolerance, code):
    a = write("a", [record(value=1.5, message="m")])
    b = write("b", [record(value=1.5 + 1e-12, message="m")])
    got, out, _ = run(capsys, a, b, *tolerance)
    assert got == code
    assert ("differs (value): made.up.north 2014-06" in out) == bool(code)
    assert "worst relative difference 6.67e-13 at made.up.north 2014-06" in last(out)


def test_a_level_and_a_cause_changed(write, capsys):
    fields = {"value": None, "level": "unevaluated", "message": "m"}
    a = write("a", [record(**fields)])
    b = write("b", [record(**fields, cause=FAULT)])
    code, out, _ = run(capsys, a, b)
    assert code == 1 and "cause: None | fault" in out
    b = write("b", [record(value=None, level="info", message="m")])
    code, out, _ = run(capsys, a, b)
    assert code == 1 and "differs (level)" in out
    assert "level unevaluated | info" in out


def test_a_null_against_a_number(write, capsys):
    a = write("a", [record(value=float("nan"), message="m")])
    assert json.loads(a.read_text())["checks"][0]["value"] is None
    assert run(capsys, a, a)[0] == 0
    b = write("b", [record(value=1.0, level="unevaluated", message="m")])
    result = compare_files(a, b)
    (pair,) = result.pairs
    assert "value" in pair.differences and pair.relative is None
    assert result.worst is None


def test_a_record_missing_on_each_side(write, capsys):
    a = write("a", [record("2014-01"), record("2014-02")])
    b = write("b", [record("2014-02"), record("2014-03")])
    code, out, _ = run(capsys, a, b)
    assert code == 1
    assert "only in A: made.up.north 2014-01 X: level pass, value 1.5" in out
    assert "only in B: made.up.north 2014-03 X:" in out
    assert last(out).startswith(
        "1 the same, 0 differ, 2 on one side only (1 in A, 1 in B)"
    )


@pytest.mark.parametrize(
    "one, two, same",
    [
        # decimals: within 1 part in 1000, or the tolerance
        ("a mean of 73.50 units", "a mean of 73.55 units", True),
        ("a mean of 73.5 units", "a mean of 73.6 units", False),
        ("-4.2000e-05.", "-4.2001e-05.", True),
        ("-4.2e-05", "-4.3e-05", False),
        ("1e-05 of it", "1.0001e-05 of it", True),
        ("+1.5 per cent", "-1.5 per cent", False),
        # all else is exact: words, whole numbers, dates, times, names
        ("the mean rose by 1.5", "the mean fell by 1.5", False),
        ("v line eta_v=570", "v line eta_v=12", False),
        ("at 12:00", "at 18:00", False),
        ("lacks 1 of its 12", "lacks 9 of its 12", False),
        ("1000 cells", "1001 cells", False),
        ("to 2012-01-05T00:00:00", "to 2012-01-06T00:00:00", False),
        ("x.20120101000000.nc", "x.20120201000000.nc", False),
        ("a layer of 1000.0m", "a layer of 1000.1m", False),
        ("the run_1000.0", "the run_1000.1", False),
        ("site-1000.0 is here", "site-1000.1 is here", False),
        ("1.5 and 2.5", "1.5 and", False),
    ],
)
def test_messages_within_a_tolerance(write, one, two, same):
    a, b = write("a", [record(message=one)]), write("b", [record(message=two)])
    result = compare_files(a, b, rtol=1e-9)
    assert result.same is same
    if not same:
        assert result.pairs[0].differences == ("message",)
        assert f"    A: {one}\n    B: {two}" in result.report()
    assert not compare_files(a, b).same  # without a tolerance: to the letter


@pytest.mark.parametrize("tolerance", [{"rtol": 0.1}, {"atol": 0.2}])
def test_a_tolerance_wider_than_the_rounding_holds_in_messages(write, tolerance):
    a = write("a", [record(message="a mean of 1.5")])
    b = write("b", [record(message="a mean of 1.6")])
    assert compare_files(a, b, **tolerance).same
    assert not compare_files(a, b, rtol=1e-9).same


@pytest.mark.parametrize("values", [(1.0, 1.999), (1.999, 1.0)])
def test_rtol_is_relative_to_the_larger_value(write, values):
    a, b = (
        write(n, [record(value=v, message="m")])
        for n, v in zip("ab", values, strict=True)
    )
    assert compare_files(a, b, rtol=0.5).same
    assert not compare_files(a, b, rtol=0.49).same


def test_another_quantity_is_another_record(write, capsys):
    a = write("a", [record(quantity="X", message="m")])
    b = write("b", [record(quantity="Y", message="m")])
    code, out, _ = run(capsys, a, b)
    assert code == 1
    assert "only in A: made.up.north 2014-06 X:" in out
    assert "only in B: made.up.north 2014-06 Y:" in out


def test_the_unevaluated_that_are_the_same_are_counted(write, capsys):
    silent = record("2014-07", None, level="unevaluated", message="m")
    path = write("a", [record(), silent])
    _, out, _ = run(capsys, path, path)
    assert last(out).startswith("2 the same (1 of them unevaluated on both sides), 0 ")


@pytest.mark.parametrize("error", [RuntimeError, KeyError, RecursionError])
def test_a_crash_is_not_a_difference(write, capsys, monkeypatch, error):
    def crash(*args, **kwargs):
        raise error("boom")

    monkeypatch.setattr(checks_compare, "compare_files", crash)
    path = write("a", [record()])
    code, _, err = run(capsys, path, path)
    assert code == 2 and "could not compare" in err and "boom" in err


def test_a_side_split_over_two_files(write, capsys):
    every = record(when=None, id="made.up.cells", message="m")
    months = [record(f"2014-{m:02d}") for m in (1, 2)]
    whole = write("whole", [every, *months])
    one, two = write("one", [every, months[0]]), write("two", [every, months[1]])
    code, out, _ = run(capsys, "--a", whole, "--b", one, two)
    assert code == 0, out
    assert "B: 1 record(s) equal in every field to one of another file" in out
    assert out.count("B: ") == 3  # a head line for each file, and the note
    assert run(capsys, "--a", one, "--a", two, "--b", whole)[0] == 0


def test_a_repeat_that_is_not_equal_stays(write):
    one = write("one", [record(value=1.0, message="m")])
    two = write("two", [record(value=2.0, message="m")])
    result = compare_files(one, [one, two])
    assert [r.value for r in result.only_b] == [2.0]
    twice = write("twice", [record(), record()])
    assert len(compare_files(twice, one).only_a) == 1


def test_records_that_share_their_key_are_matched_without_a_difference_first(write):
    x = record(message="one", value=1.0)
    y = record(message="two", value=2.0)
    # write() lists the worst first, so a level that changes reorders the file
    a = write("a", [x, y])
    b = write("b", [x, y.model_copy(update={"level": "report"})])
    result = compare_files(a, b)
    assert [(p.a.value, p.differences) for p in result.pairs] == [
        (1.0, ()),
        (2.0, ("level",)),
    ]
    (note,) = result.notes
    assert note.startswith("1 time(s) records of one side share")
    # none of the pairs was made by the order of the file: nothing to say
    assert compare_files(a, a).notes == []


def test_the_output_is_in_the_order_of_id_and_calendar(write, capsys):
    levels = ["pass"] * 12
    levels[8] = "report"  # September, which write() lists first
    records = [
        record(f"2014-{m:02d}", level=level)
        for m, level in zip(range(12, 0, -1), levels[::-1], strict=True)
    ]
    records.append(record("2014-01", id="made.first"))
    path = write("a", records)
    assert json.loads(path.read_text())["checks"][0]["when"] == "2014-09"
    code, out, _ = run(capsys, path, path, "--all")
    assert code == 0
    listed = [
        line.split()[1:4] for line in out.splitlines() if line.startswith("same:")
    ]
    assert listed == [["made.first", "2014-01", "X:"]] + [
        ["made.up.north", f"2014-{m:02d}", "X:"] for m in range(1, 13)
    ]


def test_a_limit_that_differs_is_said_once_and_is_no_difference(write, capsys):
    def limited(folder):
        limit = {"name": "made.*", "report": 2, "from": folder}
        return [record(f"2014-0{m}", limit=limit) for m in (1, 2)]

    code, out, _ = run(capsys, write("a", limited("x")), write("b", limited("y")))
    assert code == 0
    assert out.count("the limit 'made.*' differs in: from") == 1


def test_the_logs_of_two_runs_are_matched_by_name_when_asked(write, capsys):
    a, b = (
        write(
            name,
            [
                record(source=f"/runs/{name}/logs/m.out"),
                record("2014-07", source=f"/runs/{name}/logs/m.out"),
                record(source="daily"),
            ],
        )
        for name in ("a", "b")
    )
    code, out, _ = run(capsys, a, b)
    assert code == 1 and "by its file name" not in out
    assert last(out).startswith("1 the same, 0 differ, 4 on one side only")
    code, out, _ = run(capsys, a, b, "--file-names")
    assert code == 0
    assert "\na source that is a full path is matched by its file name alone\n" in out
    assert last(out).startswith("3 the same, 0 differ, 0 on one side only")


@pytest.mark.parametrize(
    "one, two, same",
    [
        # the logs of several segments, in one source
        ("/runs/one/m.out, /runs/one/n.out", "/r/x/m.out, /r/y/n.out", True),
        ("/runs/one/m.out, /runs/one/n.out", "/r/x/k.out, /r/y/n.out", False),
        ("/runs/one/m.out, daily", "/r/x/m.out, daily", False),
        ("/runs/one/m.out", "/runs/two/n.out", False),  # another file
        ("/runs/one/m.out", "m.out", True),
        ("one/m.out", "two/m.out", False),  # catalog names, not full paths
        ("/", "/", True),
        ("/", "", False),  # a path without a last part stays as it is
    ],
)
def test_only_the_folder_of_a_full_path_is_left_out(write, one, two, same):
    a, b = write("a", [record(source=one)]), write("b", [record(source=two)])
    assert compare_files(a, b, file_names=True).same is same


def test_two_logs_of_one_name_are_two(write):
    logs = [
        record(value=v, source=f"/{run}/m.out") for v, run in ((1.0, "x"), (2.0, "y"))
    ]
    others = [
        record(value=v, source=f"/{run}/m.out") for v, run in ((2.0, "p"), (3.0, "q"))
    ]
    result = compare_files(write("a", logs), write("b", others), file_names=True)
    assert "\n    source: /x/m.out | /q/m.out\n" in result.report()
    assert "/p/m.out" not in result.report(show_all=True)  # the same: one is enough
    assert [(p.a.value, p.b.value) for p in result.pairs] == [(2.0, 2.0), (1.0, 3.0)]
    assert not (result.only_a or result.only_b)
    named, matched = result.notes
    assert named.endswith(
        "; a side has more than one source named m.out, and its folder does not tell "
        "them apart"
    )
    assert matched.startswith("1 time(s) records of one side share id")
    # one of the two on one side only: it is not lost in the other
    result = compare_files(write("a", logs), write("b", others[:1]), file_names=True)
    assert [r.value for r in result.only_a] == [1.0]


def _spoil(path, how):
    data = json.loads(path.read_text())
    if how == "missing":
        path.unlink()
        return
    if how == "not JSON":
        path.write_text("{")
        return
    if how == "not a checks file":
        data = {"records": []}
    if how == "a record that is none":
        data["checks"] = [{"id": "x"}]
    if how == "no record":
        data["checks"] = []
    if how == "not complete":
        data["complete"] = False
    if how == "NaN":
        data["checks"][0]["value"] = math.nan
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    "how, words_",
    [
        ("missing", "No such file"),
        ("not JSON", "is not JSON"),
        ("not a checks file", "is not a checks file"),
        ("a record that is none", "is not a checks file"),
        ("no record", "holds no record"),
        ("not complete", "is not complete"),
        ("NaN", "is not JSON"),
    ],
)
@pytest.mark.parametrize("side", [0, 1])
def test_what_cannot_be_compared_exits_2(write, capsys, how, words_, side):
    paths = [write("a", [record()]), write("b", [record()])]
    _spoil(paths[side], how)
    code, out, err = run(capsys, *paths)
    assert (code, out) == (2, "")
    assert err.startswith("could not compare: ") and words_ in err


def test_a_partial_file_is_compared_when_allowed_and_said(write, capsys):
    a = write("a", [record()], complete=False, verdict=None)
    code, out, _ = run(capsys, a, a, "--partial")
    assert code == 0
    assert "complete false (a partial file, allowed), verdict None" in out


@pytest.mark.parametrize("tolerance", ["-1", "nan", "inf", "1", "2"])
def test_a_tolerance_that_is_none_exits_2(write, capsys, tolerance):
    path = write("a", [record()])
    code, _, err = run(capsys, path, path, f"--rtol={tolerance}")
    assert code == 2 and "rtol" in err


@pytest.mark.parametrize(
    "args", [["a"], ["a", "b", "c"], ["--a", "a"], ["a", "b", "--a", "c"]]
)
def test_files_that_name_no_two_sides_are_a_usage_error(capsys, args):
    with pytest.raises(SystemExit) as exit_:
        checks_compare.main(["compare", *args])
    assert exit_.value.code == 2
    assert "give two files" in capsys.readouterr().err


def test_the_module_runs_as_a_command(write):
    path = write("a", [record()])
    command = [sys.executable, "-m", "ocean_metrics.checks_compare", "compare"]
    done = subprocess.run([*command, path, path], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "1 the same" in done.stdout


def test_the_console_script_is_declared():
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text())["project"]["scripts"]
    assert scripts["ocean-metrics-checks"] == "ocean_metrics.checks_compare:main"
    assert callable(checks_compare.main)
