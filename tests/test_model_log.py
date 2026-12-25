"""What a run's log says: did it fail, and what did the limiter do (model_log).

The logs are cut down from real ones, with job ids, node names and paths made up: a
month of roms-marbl-gpu that finished, one whose carbonate solver aborted, and a UCLA-ROMS
run that finished, all started by C-Star.

The limiter's reports further down are wholly made up.
"""

import datetime
import gc
import re
import subprocess
import sys

import netCDF4
import numpy as np
import pandas as pd
import pytest
import yaml
from xarray.backends.file_manager import FILE_CACHE

from ocean_metrics import build, limits, sources
from ocean_metrics.checks import FAULT, UNEVALUATED, judge
from ocean_metrics.model_log import (
    _BARE_FAILURES,
    _FAILURES,
    failure_lines,
    limiter_report,
    main,
)
from ocean_metrics.suites.run import run_suite

STAMP = "2026-01-02 03:04:05,678 [INFO] - handler.py:141 - "

GPU_START = f"""\
{STAMP}wall: rank 0  start  t =       0.00 s
{STAMP}Running env ROMS_GPU_NWRITERS=1 srun --kill-on-bad-exit=1 -n 5 ./roms_gpu run roms.nml
{STAMP}MARBL settings: 312 lines read from marbl_in
{STAMP}wall: rank 0  init done  t =       9.41 s
{STAMP}MARBL call 1 at iic 53016  carbonate solver: no failures
{STAMP}step: max |u| =   1.151215E+00
"""
GPU_END = f"""\
{STAMP}MARBL call 744 at iic 70848  carbonate solver: no failures
{STAMP}wall: rank 1  restart write begin  t =     601.94 s
{STAMP}io_server: writer 0 record complete: kind 2 rec 1 file 1
{STAMP}wall: rank 2  loop done  t =     605.82 s
{STAMP}gpumem: rank 2  loop done  used    2.24 GB of   39.49 GB
2026-01-02 03:04:06,001 [WARNING] - handler.py:158 - This job has ended (completed). Live updates will no longer be provided. See /runs/x.out
2026-01-02 03:04:06,029 [INFO] - runner.py:501 - BlueprintRunner reached a terminal state 'completed'
2026-01-02 03:04:06,142 [INFO] - runner.py:325 - Simulation completed successfully.
"""
GPU_GOOD = GPU_START + GPU_END

GPU_ABORT = f"""\
{STAMP}MARBL ERROR: carbonate solver failed on rank 2 at iic 105936 (0 surface columns, 2 interior points; no pH bracket or no convergence)
{STAMP}   global i     j  surf  intr      temp      salt   min salt       DIC       ALK       PO4      SiO3
{STAMP}       41   233     0     1  2.22E+01  5.88E+00  5.88E+00  2.86E+03  3.52E+03  3.07E+00  1.09E+02
{STAMP}MPICH ERROR [Rank 2] [job id 123.0] [Fri Jan  2 03:04:05 2026] [node1] - Abort(1) (rank 2 in comm 0): application called MPI_Abort(MPI_COMM_WORLD, 1) - process 2
{STAMP}aborting job:
{STAMP}application called MPI_Abort(MPI_COMM_WORLD, 1) - process 2
{STAMP}srun: error: node1: task 2: Exited with exit code 255
{STAMP}[2026-01-02T03:04:05.279] error: *** STEP 123.0 ON node1 CANCELLED AT 2026-01-02T03:04:05 DUE TO TASK FAILURE ***
{STAMP}srun: Force Terminated StepId=123.0
2026-01-02 03:04:05,931 [WARNING] - handler.py:158 - This job has ended (failed). Live updates will no longer be provided. See /runs/x.out
2026-01-02 03:04:05,931 [INFO] - runner.py:501 - BlueprintRunner reached a terminal state 'failed'
2026-01-02 03:04:05,955 [ERROR] - runner.py:331 - Simulation failed. Errors: ROMS execution reported a failed status
"""

CPU_GOOD = f"""\
{STAMP}Running srun -n 128 ./roms roms.nml
{STAMP} NUMBER OF NODES: 128(16 x  8) THREADS:   1 TILING: 1 x  1 GRID: 432 x 192 x 40
{STAMP} MPI_run_time =   7.2612345678
{STAMP}   MARBL (in step3d_t)         0.43        0.29     5.9%
{STAMP}Note: The following floating-point exceptions are signalling: IEEE_UNDERFLOW_FLAG IEEE_DENORMAL
2026-01-02 03:04:06,029 [INFO] - runner.py:501 - BlueprintRunner reached a terminal state 'completed'
"""


@pytest.fixture
def judged(tmp_path):
    """Write a log and return its record, judged by the shipped limits."""

    def _judged(text):
        path = tmp_path / "roms.out"
        path.write_text(text)
        (rec,) = failure_lines(path)
        assert rec.id == "health.failure_lines"
        assert rec.source == str(path)
        return judge(rec, limits.load())

    return _judged


@pytest.mark.parametrize("log", [GPU_GOOD, CPU_GOOD], ids=["gpu", "cpu"])
def test_a_finished_run_passes(judged, log):
    rec = judged(log)
    assert (rec.level, rec.value) == ("pass", 0)


def test_an_aborted_run_is_a_stop_that_quotes_its_first_lines(judged):
    rec = judged(GPU_START + GPU_ABORT)
    assert rec.level == "stop"
    assert rec.value > 5
    assert " log lines report a failure, the first 5: line 7: " in rec.message
    assert "carbonate solver failed on rank 2 at iic 105936" in rec.message
    assert rec.message.count("; line ") == 4


@pytest.mark.parametrize(
    "line",
    [
        "ERROR [global] [init_grid ]: could not read h",
        "Abnormal termination: BLOWUP",
        "step: max |u| =            NaN",
        "step: max Akv =       Infinity",
        "coupling: u_mis, v_mis, vol =   1.234560E-12           NaN  3.456789E+13",
        "IMPLICIT_FS: the free-surface solve met a non-finite residual (step 12, iteration 3): the run is unstable",
        "MARBL call 24 at iic 105408  carbonate solver: 3 failures",
        "init_rivers: river grid position error at global i,j = 40,233  index 1",
        "init_rivers: river index 9 exceeds the nriver dimension 8",
        "io_server: WARNING record 2 of file 1 incomplete at quit (3 of 4 ranks)",
        "forrtl: severe (174): SIGSEGV",
        "Accelerator Fatal Error: call to cuMemAlloc returned error 2",
        "Fortran runtime error: End of file",
        "Program received signal SIGFPE: Floating-point exception",
        "node1:1234: Segmentation fault (address not mapped)",
        "application called MPI_Abort(MPI_COMM_WORLD, 1) - process 2",
        "MPI_ABORT was invoked on rank 2 in communicator MPI_COMM_WORLD",
        "=   BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES",
        "mpirun detected that one or more processes exited with non-zero status, thus",
        "srun: error: node1: task 2: Exited with exit code 255",
        "slurmstepd: error: *** JOB 123 ON node1 CANCELLED AT 2026-01-02 DUE TO TIME LIMIT ***",
        "slurmstepd: error: Detected 1 oom-kill event(s) in StepId=123.0",
        "/var/spool/slurmd/job123/slurm_script: line 9: 1234 Killed  ./roms roms.nml",
        "Out of memory allocating 8 bytes",
        "BlueprintRunner reached a terminal state 'failed'",
        "BlueprintRunner reached a terminal state 'cancelled'",
    ],
)
def test_one_failure_line_stops_a_run_that_looks_finished(judged, line):
    rec = judged(GPU_START + STAMP + line + "\n" + GPU_END)
    assert (rec.level, rec.value) == ("stop", 1)
    assert "1 log line reports a failure: line 7: " in rec.message
    assert line in rec.message


@pytest.mark.parametrize(
    "line",
    [
        "largest relative error of a column total:   1.2E-13",
        "FS_STAT solves 1440  mean iterations 11.2  unconverged 0",
        "wrt_cdr_gas :: wrote bracketing gas exchange",
        " --- WARNING: DOC not in initial file.  Initialized to 0.0",
        "WARNING: Exact restart is requested, but the file holds one record",
        "pio_direct_read: open failed; reading it through PIO",
        "Warning: ieee_invalid is signaling",
        "MAX_ADV_CFL =   0.31",
        "step: max |u| =   1.234560E+00",
        "Running step: oae, output_dir = /p/Inflow/NaN_fill",
        "init_rivers: river_tracer has no CDR_LITE tracers; 2 CDR_LITE tracers get river concentration 0",
    ],
)
def test_a_healthy_line_that_sounds_bad_is_not_a_failure(judged, line):
    rec = judged(GPU_START + STAMP + line + "\n" + GPU_END)
    assert (rec.level, rec.value) == ("pass", 0)


def test_a_log_without_the_end_of_the_time_loop_cannot_tell(judged):
    rec = judged(GPU_START)
    assert (rec.level, rec.value) == (UNEVALUATED, None)
    assert "none says that the model's time loop ended" in rec.message


@pytest.mark.parametrize(
    "log",
    [GPU_GOOD + GPU_START, CPU_GOOD + CPU_GOOD[: CPU_GOOD.index("MPI_run_time")]],
    ids=["gpu", "cpu"],
)
def test_a_finished_run_does_not_vouch_for_the_next_one_in_its_log(judged, log):
    assert judged(log).level == UNEVALUATED


def test_cstar_calling_a_run_completed_is_not_the_model_finishing(judged):
    # any C-Star step ends so, one that never ran a model included
    log = f"{STAMP}BlueprintRunner reached a terminal state 'completed'\n"
    assert judged(log).level == UNEVALUATED


@pytest.mark.parametrize(
    ("log", "status", "level"),
    [
        (GPU_GOOD, 0, "PASS"),
        (GPU_START, 3, "UNEVALUATED"),
        ("", 3, "UNEVALUATED"),
        (None, 3, "UNEVALUATED"),
        (GPU_START + GPU_ABORT, 4, "STOP"),
    ],
    ids=["finished", "cut short", "empty", "missing", "aborted"],
)
def test_the_exit_status_says_which_of_the_three_it_is(
    tmp_path, capsys, log, status, level
):
    path = tmp_path / "roms.out"
    if log is not None:
        path.write_text(log)
    assert main([str(path)]) == status
    out = capsys.readouterr().out
    assert out.startswith(f"{level} health.failure_lines log ({path}): ")


def test_the_module_runs_on_a_log_from_a_shell(tmp_path):
    path = tmp_path / "roms.out"
    path.write_text(GPU_START + GPU_ABORT)
    run = subprocess.run(
        [sys.executable, "-m", "ocean_metrics.model_log", str(path)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 4, run.stderr
    assert run.stdout.startswith("STOP health.failure_lines")


# -- lines that are not counted --------------------------------------------------------

NO_TAG = "[ERROR] - tags.py:1 - Could not resolve 0123abc to a release tag"
NOT_A_FAILURE = f"{STAMP}{NO_TAG}\n"
ONE_FAILURE = f"{STAMP}srun: error: node1: task 2: Exited with exit code 255\n"
KEY = "Could not resolve 0123abc to a release tag"
REASON = "said of every commit that is no release"
KNOWN = {KEY: REASON}


def left_out(n, key=KEY, reason=REASON):
    return f"{n} {'line' if n == 1 else 'lines'} matching '{key}' ({reason})"


@pytest.fixture
def without(tmp_path):
    """Write a log and return its judged record with ``not_counted``."""

    def _without(text, not_counted=KNOWN):
        path = tmp_path / "roms.out"
        path.write_text(text)
        (rec,) = failure_lines(path, not_counted=not_counted)
        return judge(rec, limits.load())

    return _without


def test_a_named_line_is_left_out_and_its_number_given(without):
    log = GPU_START + NOT_A_FAILURE * 3 + GPU_END
    before = without(log, None)
    assert (before.level, before.value) == ("stop", 3)
    rec = without(log)
    assert (rec.level, rec.value) == ("pass", 0)
    assert rec.message.endswith(f". Not counted: {left_out(3)}")


def test_a_true_failure_beside_left_out_lines_still_stops_and_is_quoted(without):
    rec = without(GPU_START + NOT_A_FAILURE * 7 + ONE_FAILURE + GPU_END)
    assert (rec.level, rec.value) == ("stop", 1)
    assert rec.message == (
        f"1 log line reports a failure: line 14: {ONE_FAILURE.rstrip()!r}. "
        f"Not counted: {left_out(7)}"
    )


def test_the_same_message_about_another_commit_counts(without):
    other = NOT_A_FAILURE.replace("0123abc", "4567def")
    rec = without(GPU_START + NOT_A_FAILURE + other + GPU_END)
    assert (rec.level, rec.value) == ("stop", 1)
    assert "4567def" in rec.message
    assert rec.message.endswith(left_out(1))


def test_each_key_has_its_number_and_a_line_goes_to_the_first(without):
    keys = {"no such line": "a", "release tag": "b", KEY: "c"}
    rec = without(GPU_START + NOT_A_FAILURE * 2 + GPU_END, keys)
    assert rec.message.endswith(
        f". Not counted: {left_out(0, 'no such line', 'a')}; "
        f"{left_out(2, 'release tag', 'b')}; {left_out(0, KEY, 'c')}"
    )


def test_a_key_is_an_expression_matched_with_its_case(without):
    log = GPU_START + NOT_A_FAILURE + GPU_END
    expression = r"resolve [0-9a-f]{7} to a\s+release"
    rec = without(log, {expression: REASON})
    assert (rec.value, rec.message.split(". Not counted: ")[1]) == (
        0,
        left_out(1, expression),
    )
    rec = without(log, {KEY.upper(): REASON})
    assert rec.value == 1
    assert rec.message.endswith(left_out(0, KEY.upper()))


def test_a_line_that_is_no_failure_is_in_no_number(without):
    rec = without(GPU_GOOD, {"loop done": REASON})
    assert (rec.level, rec.value) == ("pass", 0)
    assert rec.message.endswith(left_out(0, "loop done"))


def test_a_reason_is_given_on_one_line(without):
    rec = without(GPU_GOOD, {KEY: "two\nlines of it\n"})
    assert rec.message.endswith(left_out(0, reason="two lines of it"))


@pytest.mark.parametrize(
    ("log", "key", "n"),
    [
        (GPU_START + NOT_A_FAILURE, KEY, 1),
        (GPU_GOOD + GPU_START, "rank 0  start", 0),
    ],
    ids=["never ended", "a second run that never ended"],
)
def test_leaving_lines_out_does_not_end_a_run(without, log, key, n):
    rec = without(log, {key: REASON})
    assert (rec.level, rec.value) == (UNEVALUATED, None)
    assert "none says that the model's time loop ended" in rec.message
    assert rec.message.endswith(left_out(n, key))


@pytest.mark.parametrize(
    "broad",
    [
        *(
            ".",
            r"\b",
            r"\s",
            r"\n",
            " ",
            r"\d",
            "ERROR",
            r"ERROR\]\s",
            "INFO|",
            "STDOUT",
        ),
        *(
            "srun",
            "srun: error:",
            "forrtl: ",
            "Killed",
            "(?i)abort",
            "MPICH ERROR",
            "NaN",
        ),
        # with no stamp before the line, and with what the commonest lines go on to say
        *("^srun: error:", "^forrtl: ", "^BLOW", r"\[ERROR\] - \S+ - .", "exit code"),
    ],
)
def test_an_expression_that_fits_a_whole_kind_of_failure_is_refused(tmp_path, broad):
    with pytest.raises(ValueError, match="hide failures|matches an empty string"):
        failure_lines(tmp_path / "none.log", not_counted={broad: REASON})


@pytest.mark.parametrize("pattern", _FAILURES)
def test_each_failure_pattern_has_its_bare_line(pattern):
    assert any(re.search(pattern, bare) for bare in _BARE_FAILURES)


@pytest.mark.parametrize("bare", _BARE_FAILURES)
def test_a_bare_line_is_a_failure(bare):
    assert any(re.search(pattern, bare) for pattern in _FAILURES)


@pytest.mark.parametrize("not_counted", [None, {}], ids=["left out", "empty"])
@pytest.mark.parametrize(
    ("log", "message"),
    [
        (GPU_GOOD, "no log line reports a failure, and the model's time loop ended"),
        (
            GPU_START + ONE_FAILURE + GPU_END,
            f"1 log line reports a failure: line 7: {ONE_FAILURE.rstrip()!r}",
        ),
        (
            GPU_START,
            "no log line reports a failure, but none says that the model's time loop "
            "ended: the log is cut short, or the run is still going or died silently",
        ),
    ],
    ids=["pass", "stop", "unevaluated"],
)
def test_with_nothing_named_the_record_is_as_without_the_argument(
    tmp_path, not_counted, log, message
):
    path = tmp_path / "roms.out"
    path.write_text(log)
    (rec,) = failure_lines(path, not_counted=not_counted)
    assert rec == failure_lines(path)[0]
    assert rec.message == message


@pytest.mark.parametrize(
    ("not_counted", "error", "says"),
    [
        ([KEY], TypeError, "must map"),
        ([], TypeError, "must map"),
        (KEY, TypeError, "must map"),
        ("", TypeError, "must map"),
        ({1: REASON}, TypeError, "must map"),
        ({KEY: None}, TypeError, "must map"),
        ({KEY: ""}, ValueError, "has no reason"),
        ({KEY: " \n"}, ValueError, "has no reason"),
        ({"a(b": REASON}, ValueError, r"'a\(b' is not a regular expression"),
        ({"": REASON}, ValueError, "matches an empty string"),
        ({"x*": REASON}, ValueError, "matches an empty string"),
        ({"ERROR|": REASON}, ValueError, "matches an empty string"),
        ({KEY: REASON, r"\[ERROR\] ": REASON}, ValueError, "would hide failures"),
    ],
)
def test_a_bad_not_counted_is_refused_before_the_log_is_read(
    tmp_path, not_counted, error, says
):
    with pytest.raises(error, match=says):
        failure_lines(tmp_path / "no.out", not_counted=not_counted)


@pytest.mark.parametrize(
    ("args", "level", "value"),
    [
        ({}, "stop", 2),
        ({"not_counted": {"resolve [0-9a-f]{7} to": "a {{made up}} one"}}, "pass", 0),
    ],
    ids=["without", "with"],
)
def test_a_suite_page_leaves_out_named_lines(tmp_path, args, level, value):
    (tmp_path / "roms.out").write_text(GPU_START + NOT_A_FAILURE * 2 + GPU_END)
    check = {
        "call": "ocean_metrics.model_log:failure_lines",
        "args": {"log": str(tmp_path / "roms.out"), **args},
    }
    suite = {
        "name": "log",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Did the run fail", "check": check}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    (rec,) = run_suite(tmp_path / "suite.yaml").checks
    assert (rec.level, rec.value) == (level, value), rec.message
    assert rec.limit is not None
    if args:
        assert "2 lines matching 'resolve [0-9a-f]{7} to' (a {made up} one)" in (
            rec.message
        )


# -- the positivity limiter's daily report ---------------------------------------------

REPORT_ON = f"{STAMP}   positivity limiter: daily report (posdef_report)\n"
NAMES = f"{STAMP}marbl_host: names = PO4 DIC DIC_ALT_CO2 ALK\n"
NOISE = f"{STAMP}step: max |u| =   1.151215E+00\n"


def start(rank=0):
    return f"{STAMP}wall: rank {rank}  start  t =       0.00 s\n"


def header(path, total, factor="1.000E+00"):
    return (
        f"{STAMP} positivity limiter ({path}), last 96 steps: "
        f"limited tracer-cells {total}, min R  {factor}\n"
    )


def tracer(name, thirds, withheld="1.000E+03", factor="5.000E-01", empty=0):
    return (
        f"{STAMP}   {name} {thirds} cells (top/mid/bottom third of k), {empty} empty, "
        f"withheld  {withheld} (units*m3), min R  {factor}\n"
    )


def total_of(lines):
    thirds = [line.removeprefix(STAMP).split()[1] for line in lines]
    return sum(int(n) for counts in thirds for n in counts.split("/"))


def report(adv=(), lat=()):
    """One day's report, its totals the sums of its lines; ``lat=None`` leaves it out."""
    out = header("advection", total_of(adv)) + "".join(adv)
    if lat is not None:
        out += NOISE + header("lateral diffusion", total_of(lat)) + "".join(lat)
    return out + NOISE


# Three days. DIC: 6 + 9 = 15 cells on day 1, 100 + 0 on day 2, none on day 3.
DAY1 = report(
    adv=[
        tracer("DIC", "1/2/3", "1.500E+03", "8.000E-01", empty=1),
        tracer("DIC_ALT_CO2", "7/7/7"),
    ],
    lat=[tracer("DIC", "4/5/0", "2.500E+02", "2.500E-01", empty=2)],
)
DAY2 = report(adv=[tracer("DIC", "50/30/20", "4.000E+03", "6.000E-01", empty=3)])
DAY3 = report()
LOG = start() + REPORT_ON + NAMES + NOISE + DAY1 + DAY2 + DAY3


@pytest.fixture
def limiter(tmp_path):
    """Write one log per text and run the check on them, a segment each."""

    def run(*texts, days=(3,), tracers=("DIC",)):
        segments, first = [], datetime.date(2001, 2, 27)
        for i, (text, count) in enumerate(zip(texts, days, strict=True)):
            path = tmp_path / f"part{i}.out"
            path.write_text(text)
            segments.append({"log": str(path), "first_day": first, "days": count})
            first += datetime.timedelta(days=count)
        return limiter_report(segments, list(tracers))

    return run


def by_id(result, quantity="DIC"):
    """Return ``{id: record}`` of one tracer, and ``limiter.days`` of the first segment."""
    out = {r.id: r for r in result.records if r.quantity == quantity}
    out["limiter.days"] = result.records[0]
    return out


def numbers(records):
    return tuple(
        records[f"limiter.{k}"].value for k in ("cells", "min_factor", "withheld")
    )


def test_both_paths_are_added_and_the_largest_day_need_not_be_the_first(limiter):
    result = limiter(LOG)
    got = by_id(result)
    assert (got["limiter.days"].level, got["limiter.days"].value) == ("info", 3)
    assert got["limiter.days"].when == "2001-02-27/2001-03-01"
    assert numbers(got) == (100, 0.25, 1500 + 250 + 4000)
    assert [got[f"limiter.{k}"].level for k in ("cells", "min_factor")] == [None, None]
    assert got["limiter.withheld"].level == "info"
    assert got["limiter.cells"].message == (
        "at most 100 limited cell-steps in a day over 3 of 3 days: on 2001-02-28, "
        "100 by advection and 0 by lateral diffusion"
    )
    assert "2001-02-27, lateral diffusion" in got["limiter.min_factor"].message
    assert "2001-02-28 with 4000" in got["limiter.withheld"].message

    table = result.table
    assert list(table.index) == ["2001-02-27", "2001-02-28", "2001-03-01"]
    assert table.iloc[0].to_dict() == {
        "tracer": "DIC",
        "cells_advection": 6,
        "cells_lateral": 9,
        "cells": 15,
        "emptied": 3,
        "withheld_advection": 1500,
        "withheld_lateral": 250,
        "withheld": 1750,
        "min_factor": 0.25,
    }


def test_the_largest_day_is_of_both_paths_together(limiter):
    one_path = report(adv=[tracer("DIC", "4/4/0")])  # 8
    both = report(adv=[tracer("DIC", "1/1/1")], lat=[tracer("DIC", "2/2/2")])  # 9
    got = by_id(limiter(start() + one_path + both, days=(2,)))
    assert got["limiter.cells"].value == 9
    assert got["limiter.cells"].message.endswith(
        "on 2001-02-28, 3 by advection and 6 by lateral diffusion"
    )


def test_a_tracer_without_a_line_is_zero_and_one(limiter):
    result = limiter(LOG, tracers=["PO4"])
    got = by_id(result, "PO4")
    assert numbers(got) == (0, 1.0, 0.0)
    assert got["limiter.cells"].message == "nothing was limited over 3 of 3 days"
    assert (result.table.cells == 0).all() and (result.table.min_factor == 1).all()


def test_a_run_without_lateral_diffusion_is_complete(limiter):
    day = report(adv=[tracer("DIC", "1/1/1")], lat=None)
    got = by_id(limiter(start() + NAMES + day + day, days=(2,)))
    assert got["limiter.days"].level == "info"
    assert got["limiter.cells"].value == 3


def test_a_total_that_does_not_match_makes_the_day_incomplete_not_zero(limiter):
    last = tracer("DIC", "4/5/0", "2.500E+02", "2.500E-01", empty=2)
    cut = DAY1.replace(last, "")
    got = by_id(limiter(start() + NAMES + cut + DAY2 + DAY3))
    assert (got["limiter.days"].level, got["limiter.days"].value) == (UNEVALUATED, 2)
    assert got["limiter.days"].cause is None
    assert (
        "no complete report for 1 of 3 days: 2001-02-27" in got["limiter.days"].message
    )
    assert numbers(got) == (100, 0.6, 4000)
    assert "over 2 of 3 days" in got["limiter.cells"].message


@pytest.mark.parametrize("end", ["min R  2.5\n", "min R  2.500E-0\n", "(units*m3)\n"])
def test_a_line_cut_short_is_not_read(limiter, end):
    whole = tracer("DIC", "4/5/0", "2.500E+02", "2.500E-01")
    cut = whole[: whole.index("(units*m3)" if "units" in end else "min R")] + end
    got = by_id(limiter(start() + report(lat=[whole]).replace(whole, cut), days=(1,)))
    assert got["limiter.days"].level == UNEVALUATED
    assert got["limiter.cells"].message == "no day has a complete report"
    assert got["limiter.cells"].value is None


def test_a_three_digit_exponent_is_read(limiter):
    day = report(adv=[tracer("DIC", "1/0/0", factor="2.345-100")])
    got = by_id(limiter(start() + day, days=(1,)))
    assert got["limiter.min_factor"].value == 2.345e-100


def test_a_missing_last_day_is_named(limiter):
    got = by_id(limiter(start() + NAMES + DAY1 + DAY2))
    assert got["limiter.days"].level == UNEVALUATED
    assert got["limiter.days"].message.endswith("1 of 3 days: 2001-03-01")
    assert got["limiter.cells"].value == 100


def test_only_the_first_few_missing_days_are_named(limiter):
    got = by_id(limiter(start() + NAMES + DAY1, days=(9,)))
    assert "8 of 9 days: 2001-02-28, " in got["limiter.days"].message
    assert got["limiter.days"].message.endswith("2001-03-04, ...")


def test_the_lateral_part_missing_on_one_day(limiter):
    short = report(adv=[tracer("DIC", "50/30/20")], lat=None)
    got = by_id(limiter(start() + NAMES + DAY1 + short + DAY3))
    assert got["limiter.days"].message.endswith("1 of 3 days: 2001-02-28")
    assert got["limiter.cells"].value == 15


def test_a_second_lateral_header_in_a_day_makes_it_incomplete(limiter):
    lost = header("lateral diffusion", 0)  # the next day's advection header is gone
    got = by_id(limiter(start() + NAMES + DAY1 + lost + DAY2 + DAY3))
    assert got["limiter.days"].message.endswith("1 of 3 days: 2001-02-27")


def test_a_tracer_twice_in_a_path_makes_the_day_incomplete(limiter):
    line = tracer("DIC", "1/1/1")
    twice = report(adv=[line, line])  # the header's total counts both
    got = by_id(limiter(start() + twice, days=(1,)))
    assert got["limiter.days"].level == UNEVALUATED


@pytest.mark.parametrize("extra", [DAY3, header("advection", "****")])
def test_too_many_reports(limiter, extra):
    result = limiter(LOG + extra)
    got = by_id(result)
    assert got["limiter.days"].level == UNEVALUATED
    assert "more reports than days: 4 reports for 3 days" in got["limiter.days"].message
    assert got["limiter.days"].value == (4 if extra == DAY3 else 3)
    for k in ("cells", "min_factor", "withheld"):
        record = got[f"limiter.{k}"]
        assert (record.level, record.value) == (UNEVALUATED, None)
        assert "which day is which" in record.message
    assert result.table is None


def test_only_the_reports_after_the_last_start_count(limiter):
    before = report(adv=[tracer("DIC", "900/0/0")])
    text = start() + REPORT_ON + before + NOISE + LOG
    got = by_id(limiter(text))
    assert got["limiter.days"].level == "info"
    assert got["limiter.cells"].value == 100


@pytest.mark.parametrize("at", ["D", "DI", "DIC", "DIC "])
def test_a_line_broken_at_the_name_is_not_a_zero(limiter, at):
    # the rest of the line has a count that would still make up the header's total
    whole = tracer("DIC", "10/20/30")
    broken = whole.replace(f"   {at}", f"   {at}\n{STAMP}", 1)
    assert broken != whole
    day = report(adv=[whole]).replace(whole, broken)
    got = by_id(limiter(start() + NAMES + day + DAY3, days=(2,)))
    assert got["limiter.days"].level == UNEVALUATED
    assert "1 of 2 days: 2001-02-27" in got["limiter.days"].message


def test_a_header_with_more_behind_it_is_not_read(limiter):
    day = report(adv=[tracer("DIC", "1/1/1")])
    more = day.replace("1.000E+00\n", "1.000E+00step: max\n", 1)
    assert more != day
    got = by_id(limiter(start() + NAMES + more + DAY3, days=(2,)))
    assert got["limiter.days"].level == UNEVALUATED


def test_the_reports_start_up_line_alone_tells_of_a_new_start(limiter):
    # rank 0's start line of the second start is lost: 1 + 2 reports are not 3 days
    second = REPORT_ON + NAMES + DAY2 + DAY3
    got = by_id(limiter(start() + REPORT_ON + NAMES + DAY1 + second))
    assert got["limiter.days"].level == UNEVALUATED
    assert got["limiter.days"].value == 2


def test_another_ranks_late_start_line_discards_no_report(limiter):
    got = by_id(limiter(LOG + start(rank=1)))
    assert got["limiter.days"].level == "info"
    assert got["limiter.cells"].value == 100


@pytest.mark.parametrize(("on", "says"), [(REPORT_ON, "says"), ("", "does not say")])
def test_a_log_without_a_report(limiter, on, says):
    got = by_id(limiter(start() + on + start(rank=1) + NAMES + NOISE))
    days = got["limiter.days"]
    assert (days.level, days.cause, days.value) == (UNEVALUATED, FAULT, 0)
    assert f"it {says} at its start" in days.message
    assert got["limiter.cells"].level == UNEVALUATED
    assert got["limiter.cells"].value is None


def test_what_an_earlier_start_said_is_not_said_of_the_last(limiter):
    got = by_id(limiter(start() + REPORT_ON + start() + NAMES))
    assert "it does not say" in got["limiter.days"].message


def test_a_misspelt_tracer_never_reads_as_zero(limiter):
    # DIC_ALT stands only inside DIC_ALT_CO2
    result = limiter(LOG, tracers=["DIC", "DIC_ALT"])
    got = by_id(result, "DIC_ALT")
    for k in ("cells", "min_factor", "withheld"):
        record = got[f"limiter.{k}"]
        assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)
        assert record.message == "no line names it; check the spelling"
    assert set(result.table.tracer) == {"DIC"}


@pytest.mark.parametrize("bad", ["NaN", "*********", "Infinity"])
@pytest.mark.parametrize("field", ["withheld", "factor"])
def test_an_unreadable_number_of_a_judged_tracer(limiter, bad, field):
    day = report(adv=[tracer("DIC", "1/1/1", **{field: bad}), tracer("ALK", "2/0/0")])
    result = limiter(start() + day + DAY2, days=(2,), tracers=["DIC", "ALK"])
    got = by_id(result)
    assert got["limiter.days"].level == "info"  # the counts still add up
    for k in ("cells", "min_factor", "withheld"):
        record = got[f"limiter.{k}"]
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
        assert "cannot be read: 2001-02-27" in record.message
    assert by_id(result, "ALK")["limiter.cells"].value == 2
    dic = result.table[result.table.tracer == "DIC"]
    assert dic.cells.isna().tolist() == [True, False]


def test_an_unreadable_count_of_a_judged_tracer(limiter):
    line = tracer("DIC", "1/1/1")
    day = report(adv=[line]).replace(" 1/1/1 ", " 1/****/1 ")
    got = by_id(limiter(start() + day, days=(1,)))
    assert got["limiter.days"].level == UNEVALUATED
    assert "cannot be read" in got["limiter.cells"].message


def test_an_unreadable_number_of_another_tracer_spoils_only_what_it_must(limiter):
    fine = report(adv=[tracer("PO4", "1/1/1", withheld="NaN")])
    assert by_id(limiter(start() + NAMES + fine, days=(1,)))["limiter.days"].level == (
        "info"
    )
    spoiled = fine.replace(" 1/1/1 ", " 1/****/1 ")
    # also where the header's total is what the lines that can be read add up to
    lines = tracer("PO4", "1/1/1").replace(" 1/1/1 ", " 1/****/1 ")
    agreeing = header("advection", 0) + lines + header("lateral diffusion", 0)
    for day in (spoiled, agreeing):
        got = by_id(limiter(start() + NAMES + day, days=(1,)))
        assert got["limiter.days"].level == UNEVALUATED


@pytest.mark.parametrize(
    ("total", "factor"), [("****", "1.000E+00"), ("0", "NaN"), ("0", "******")]
)
def test_an_unreadable_header_makes_its_day_incomplete(limiter, total, factor):
    bad = header("advection", total, factor) + header("lateral diffusion", 0)
    got = by_id(limiter(start() + NAMES + bad + DAY2 + DAY3))
    assert got["limiter.days"].message.endswith("1 of 3 days: 2001-02-27")
    assert got["limiter.cells"].value == 100


def test_two_segments_are_added(limiter):
    result = limiter(LOG, LOG, days=(3, 3))
    first, second = result.records[:2]
    assert (first.when, second.when) == (
        "2001-02-27/2001-03-01",
        "2001-03-02/2001-03-04",
    )
    got = by_id(result)
    assert numbers(got) == (100, 0.25, 2 * 5750)
    assert "over 6 of 6 days" in got["limiter.cells"].message
    assert got["limiter.cells"].when == "2001-02-27/2001-03-04"
    assert len(result.table) == 6


GOOD = {"log": "a.out", "first_day": "2001-02-03", "days": 2}


@pytest.mark.parametrize(
    ("segments", "tracers", "says"),
    [
        ([], ["DIC"], "at least one"),
        (GOOD, ["DIC"], "must be a list"),
        (["a.out"], ["DIC"], "segment 1 is not a mapping"),
        ([{**GOOD, "dayz": 1}], ["DIC"], "unknown keys: dayz"),
        ([{"log": "a.out"}], ["DIC"], "lacks the keys: days, first_day"),
        ([{**GOOD, "log": 3}], ["DIC"], "log must be a path"),
        ([{**GOOD, "first_day": "3 Feb"}], ["DIC"], "is not a date"),
        ([{**GOOD, "first_day": 2001}], ["DIC"], "must be a date"),
        ([{**GOOD, "days": 0}], ["DIC"], "whole number"),
        ([{**GOOD, "days": 1.5}], ["DIC"], "whole number"),
        ([{**GOOD, "days": True}], ["DIC"], "whole number"),
        ([GOOD, {**GOOD, "first_day": "2001-02-06"}], ["DIC"], "must be 2001-02-05"),
        ([GOOD, {**GOOD, "first_day": "2001-02-04"}], ["DIC"], "must be 2001-02-05"),
        ([GOOD], [], "at least one tracer"),
        ([GOOD], "DIC", "at least one tracer"),
        ([GOOD], [""], "not a tracer name"),
        ([GOOD], ["DIC", "DIC"], "named twice: DIC"),
    ],
)
def test_a_mistake_in_the_arguments_says_which(segments, tracers, says):
    with pytest.raises(ValueError, match=says):
        limiter_report(segments, tracers)


@pytest.mark.parametrize(
    ("text", "error"), [("", ValueError), (None, FileNotFoundError)]
)
def test_an_empty_or_missing_log_raises(tmp_path, text, error):
    path = tmp_path / "a.out"
    if text is not None:
        path.write_text(text)
    with pytest.raises(error):
        limiter_report([{**GOOD, "log": path}], ["DIC"])


def _page(tmp_path, text, stop_above, restarts=None, rules=()):
    """Run a suite with one limiter page over a log of three days."""
    if text is not None:
        (tmp_path / "roms.out").write_text(text)
    rules = {
        "limiter.cells": {"report": {"above": 10}, "stop": {"above": stop_above}},
        "limiter.min_factor": {"stop": {"below": 0.01}},
        **dict(rules),
    }
    checks = {k: {**v, "basis": "made up"} for k, v in rules.items()}
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": checks}))
    segment = {
        "log": str(tmp_path / "roms.out"),
        "first_day": datetime.date(2001, 2, 27),
        "days": 3,
    }
    args = {"segments": [segment], "tracers": ["DIC"]}
    if restarts is not None:
        args["restarts"] = restarts
    call = "ocean_metrics.model_log:limiter_report"
    suite = {
        "name": "limiter",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "limits": "limits.yaml",
        "pages": [{"title": "Limiter", "check": {"call": call, "args": args}}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    return run_suite(tmp_path / "suite.yaml")


@pytest.mark.parametrize(
    ("text", "stop_above", "verdict"),
    [
        (start() + NAMES + DAY3 * 3, 1000, "info"),  # its two judged records pass
        (LOG, 1000, "report"),
        (LOG, 50, "stop"),
        (start() + NAMES + DAY1 + DAY2, 1000, UNEVALUATED),
        (start() + NAMES + DAY1 + DAY2, 50, "stop"),  # day 3 is missing
        (None, 50, UNEVALUATED),
    ],
    ids=["pass", "report", "stop", "unevaluated", "stop, a day missing", "no log"],
)
def test_the_limits_file_decides_on_a_suite_page(tmp_path, text, stop_above, verdict):
    result = _page(tmp_path, text, stop_above)
    assert result.verdict == verdict, [r.message for r in result.checks]
    if verdict == "info":
        levels = {r.id: r.level for r in result.checks}
        assert levels["limiter.cells"] == levels["limiter.min_factor"] == "pass"
    if text is not None:
        assert list((tmp_path / "out").rglob("metrics/*.csv"))


# -- the shares, with the run's restarts -----------------------------------------------

# A grid of 2 x 3 cells, the last one land, and 2 layers, inside a ring of wet cells that
# hold boundary values (write_restart adds it) and count nowhere. With hc = 0 and Cs_w of
# (-1, -0.25, 0) the bottom layer holds 3/4 of a column of h + zeta and the top 1/4.
H = [[10.0, 20.0, 30.0], [40.0, 50.0, 99.0]]
ZETA = [[2.0, 0.0, -2.0], [0.0, 0.0, 0.0]]
AREA = [[1.0, 2.0, 1.0], [1.0, 2.0, 1.0]]
# so the wet columns hold 12, 40, 28, 40 and 100 m3: 220 in all
VOLUME = 220.0
# DIC is 2000 at the bottom and 6000 at the top, but 10000 at the bottom of cell (0, 0),
# whose bottom layer holds 9 m3
DIC = 220 * 3000.0 + 9 * 8000.0
RESTART_AT = "2001-03-02T00:00:00"


def tracers_of_the_restart():
    dic = np.empty((2, 2, 3))
    dic[0], dic[1] = 2000.0, 6000.0
    dic[0, 0, 0] = 10000.0
    out = {"DIC": dic}
    for name, value in (("DIC_ALT_CO2", 500.0), ("ALK", 1000.0), ("PO4", 1.0)):
        out[name] = np.full((2, 2, 3), value)
    for values in out.values():
        values[:, 1, 2] = 1e37  # land is not looked at
    return out


def write_restart(path, tracers, zeta, ring):
    """Two records; the first is three times as much in a surface 5 m higher."""
    rho = ("eta_rho", "xi_rho")

    def ringed(values, ring):
        values = np.asarray(values, dtype=float)
        width = [(0, 0)] * (values.ndim - 2) + [(1, 1), (1, 1)]
        return np.pad(values, width, constant_values=ring)

    with netCDF4.Dataset(path, "w") as nc:
        for name, size in (
            ("time", None),
            ("s_rho", 2),
            ("s_w", 3),
            ("eta_rho", 4),
            ("xi_rho", 5),
        ):
            nc.createDimension(name, size)
        nc.hc, nc.theta_s, nc.theta_b, nc.Vtransform = 0.0, 6.0, 3.0, 2
        lon, lat = np.meshgrid(70.0 + np.arange(5), 10.0 + np.arange(4))
        mask = np.ones((2, 3))
        mask[1, 2] = 0.0
        for name, value in (
            ("lon_rho", lon),
            ("lat_rho", lat),
            ("h", ringed(H, 70.0)),
            ("mask_rho", ringed(mask, 1.0)),
            ("angle", np.zeros((4, 5))),
            ("pm", ringed(1 / np.array(AREA), 0.1)),
            ("pn", np.ones((4, 5))),
        ):
            nc.createVariable(name, "f8", rho)[:] = value
        for name, dim, value in (
            ("sigma_r", "s_rho", [-0.75, -0.25]),
            ("Cs_r", "s_rho", [-0.625, -0.125]),
            ("sigma_w", "s_w", [-1.0, -0.5, 0.0]),
            ("Cs_w", "s_w", [-1.0, -0.25, 0.0]),
        ):
            nc.createVariable(name, "f8", (dim,))[:] = value
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        days = [datetime.date(2001, 2, 1), datetime.date(2001, 3, 2)]
        t[:] = [(d - datetime.date(2000, 1, 1)).days * 86400.0 for d in days]
        z = nc.createVariable("zeta", "f8", ("time", *rho))
        z[0], z[1] = ringed(np.array(zeta) + 5.0, 0.0), ringed(zeta, ring)
        for name, values in tracers.items():
            var = nc.createVariable(name, "f8", ("time", "s_rho", *rho))
            var[0], var[1] = ringed(3 * values, 0.0), ringed(values, ring)
    return path


@pytest.fixture
def restarts(isolated_catalogs, tmp_path):
    """Return ``register(change=None, zeta=ZETA, ring=1.5) -> (source name, file)``."""
    counter = iter(range(1000))

    def register(change=None, zeta=ZETA, ring=1.5):
        n = next(counter)
        tracers = tracers_of_the_restart()
        if change is not None:
            change(tracers)
        path = write_restart(tmp_path / f"rst{n}.nc", tracers, zeta, ring)
        cat = build.new_catalog(title="restarts")
        build.add_source(cat, f"src{n}", str(path))
        build.save(cat, isolated_catalogs / f"rst{n}.yaml")
        sources.read.cache_clear()
        return f"rst{n}:src{n}", path

    yield register
    sources.read.cache_clear()
    gc.collect()
    FILE_CACHE.clear()


@pytest.fixture
def shares(tmp_path):
    """Run the check with ``restarts`` on one log per text, a segment each."""

    def run(source, *texts, days=(3,), tracers=("DIC",)):
        segments, first = [], datetime.date(2001, 2, 27)
        for i, (text, count) in enumerate(zip(texts, days, strict=True)):
            path = tmp_path / f"part{i}.out"
            path.write_text(text)
            segments.append({"log": str(path), "first_day": first, "days": count})
            first += datetime.timedelta(days=count)
        return limiter_report(segments, list(tracers), restarts=source)

    return run


def withheld_shares(result):
    return {r.quantity: r for r in result.records if r.id == "limiter.withheld_share"}


def cells_share(result):
    (record,) = [r for r in result.records if r.id == "limiter.cells_share"]
    return record


def test_the_shares_worked_out_by_hand(restarts, shares):
    result = shares(restarts()[0], LOG, tracers=["DIC", "ALK"])
    got = withheld_shares(result)
    # ALK is judged and has no line; DIC_ALT_CO2 has one and is not judged
    assert list(got) == ["DIC", "ALK", "DIC_ALT_CO2"]
    assert got["DIC"].value == pytest.approx(100 * 4000 / DIC)
    assert got["DIC"].level is None
    assert got["DIC"].when == "2001-02-27/2001-03-01"
    assert got["DIC"].message == (
        "the largest amount withheld in a day over 3 of 3 days is 4000, on "
        f"2001-02-28: {100 * 4000 / DIC:.4g} % of the 7.32e+05 in the domain at the "
        f"restart of {RESTART_AT}"
    )
    assert got["DIC_ALT_CO2"].value == pytest.approx(100 * 1000 / (500 * VOLUME))
    assert got["ALK"].value == 0
    assert got["ALK"].message == (
        "nothing was withheld over 3 of 3 days; there is 2.2e+05 in the domain at the "
        f"restart of {RESTART_AT}"
    )
    cells = cells_share(result)
    # 100 cells on day 2, over 4 tracers x 5 wet cells x 2 layers x 96 steps
    assert cells.value == pytest.approx(100 * 100 / 3840)
    assert (cells.quantity, cells.level) == ("(all)", None)
    assert cells.message == (
        "at most 2.604 % of all cell-steps limited in a day over 3 of 3 days: on "
        "2001-02-28, 100 of 4 tracers x 5 wet cells x 2 layers x 96 steps"
    )
    table = result.table.set_index("tracer", append=True).withheld_share
    assert table.xs("DIC", level="tracer").tolist() == pytest.approx(
        [100 * 1750 / DIC, 100 * 4000 / DIC, 0.0]
    )
    assert table.xs("ALK", level="tracer").tolist() == [0.0, 0.0, 0.0]


def test_the_boundary_cells_are_not_looked_at(restarts, shares):
    result = shares(restarts(ring=np.nan)[0], LOG)
    assert withheld_shares(result)["DIC"].value == pytest.approx(100 * 4000 / DIC)
    assert cells_share(result).value == pytest.approx(100 * 100 / 3840)


#: The records and table of :data:`LOG` for DIC, written out from the code before
#: ``restarts`` was there.
BEFORE_COLUMNS = [
    "day",
    "tracer",
    "cells_advection",
    "cells_lateral",
    "cells",
    "emptied",
    "withheld_advection",
    "withheld_lateral",
    "withheld",
    "min_factor",
]
BEFORE_ROWS = [
    ["2001-02-27", "DIC", 6, 9, 15, 3, 1500.0, 250.0, 1750.0, 0.25],
    ["2001-02-28", "DIC", 100, 0, 100, 3, 4000.0, 0.0, 4000.0, 0.6],
    ["2001-03-01", "DIC", 0, 0, 0, 0, 0.0, 0.0, 0.0, 1.0],
]


def as_before(log):
    shared = {"source": log, "where": {}, "when": "2001-02-27/2001-03-01"}
    dic = {**shared, "quantity": "DIC"}
    return [
        {
            **shared,
            "id": "limiter.days",
            "quantity": "(all)",
            "value": 3.0,
            "level": "info",
            "message": "a complete report for each of 3 days",
        },
        {
            **dic,
            "id": "limiter.cells",
            "value": 100.0,
            "message": "at most 100 limited cell-steps in a day over 3 of 3 days: on "
            "2001-02-28, 100 by advection and 0 by lateral diffusion",
        },
        {
            **dic,
            "id": "limiter.min_factor",
            "value": 0.25,
            "message": "smallest factor 0.25 over 3 of 3 days: 2001-02-27, lateral "
            "diffusion",
        },
        {
            **dic,
            "id": "limiter.withheld",
            "value": 5750.0,
            "level": "info",
            "message": "withheld over 3 of 3 days; the largest day is 2001-02-28 with "
            "4000",
        },
    ]


def test_without_restarts_the_result_is_as_before(limiter):
    result = limiter(LOG)
    assert [r.model_dump(exclude_none=True) for r in result.records] == as_before(
        result.records[0].source
    )
    assert result.table.reset_index().to_dict("split")["columns"] == BEFORE_COLUMNS
    assert result.table.reset_index().to_dict("split")["data"] == BEFORE_ROWS


def test_the_records_of_the_logs_do_not_change_with_restarts(restarts, shares, limiter):
    with_them = shares(restarts()[0], LOG)
    without = limiter(LOG)
    assert with_them.records[: len(without.records)] == without.records
    pd.testing.assert_frame_equal(
        with_them.table.drop(columns="withheld_share"), without.table
    )


@pytest.mark.parametrize(
    ("value", "says"),
    [
        (None, "the restarts do not hold it"),
        (0.0, "its amount in the restart is 0, not above 0"),
        (-1.0, "its amount in the restart is -220, not above 0"),
        (np.nan, "not finite or is a fill"),
        (np.inf, "not finite or is a fill"),
        (1e37, "not finite or is a fill"),
    ],
    ids=["absent", "zero", "negative", "nan", "inf", "fill"],
)
def test_a_tracer_whose_amount_is_not_known(restarts, shares, value, says):
    def change(tracers):
        if value is None:
            del tracers["DIC"]
        elif value in (0.0, -1.0):
            tracers["DIC"][:] = value
        else:
            tracers["DIC"][1, 0, 1] = value  # one wet cell

    result = shares(restarts(change)[0], LOG)
    got = withheld_shares(result)
    assert (got["DIC"].level, got["DIC"].cause, got["DIC"].value) == (
        UNEVALUATED,
        FAULT,
        None,
    )
    assert says in got["DIC"].message
    assert got["DIC_ALT_CO2"].value > 0
    assert cells_share(result).value > 0
    assert result.table.withheld_share.isna().all()


def test_a_bad_zeta_spoils_every_amount_and_not_the_cells(restarts, shares):
    zeta = np.array(ZETA)
    zeta[0, 1] = np.nan
    result = shares(restarts(zeta=zeta)[0], LOG)
    for record in withheld_shares(result).values():
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
        assert "zeta of the restart" in record.message
    assert cells_share(result).value == pytest.approx(100 * 100 / 3840)


@pytest.mark.parametrize(
    ("names", "says"),
    [
        ("", "has no line 'marbl_host: names = ...'"),
        (NAMES + NAMES.replace(" ALK", ""), "has lines that differ"),
        (NAMES.replace(" DIC_ALT_CO2", ""), "a report names DIC_ALT_CO2"),
    ],
    ids=["none", "differ", "not listed"],
)
def test_without_the_list_of_tracers_the_cells_share_is_not_known(
    restarts, shares, names, says
):
    result = shares(restarts()[0], LOG.replace(NAMES, names))
    record = cells_share(result)
    assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)
    assert says in record.message
    assert withheld_shares(result)["DIC"].value > 0


@pytest.mark.parametrize(
    "text",
    [
        LOG.replace(NAMES, NAMES * 4),  # every rank prints it
        NAMES.replace(" ALK", "") + LOG,  # a start that another follows
        start() + NAMES.replace(" ALK", "") + LOG,
        REPORT_ON + NAMES + DAY1 + LOG,
    ],
    ids=["copies", "before the start", "an earlier start", "an earlier report"],
)
def test_the_list_of_tracers_is_that_of_the_last_start(restarts, shares, text):
    record = cells_share(shares(restarts()[0], text))
    assert record.value == pytest.approx(100 * 100 / 3840)


def test_each_segment_has_its_own_tracers_and_steps(restarts, shares):
    # 36 cells of 5 tracers in 48 steps are a larger share than 100 of 4 in 96
    second = start() + NAMES.replace("ALK", "ALK NO3") + DAY1.replace("96", "48")
    result = shares(restarts()[0], LOG, second, days=(3, 1))
    record = cells_share(result)
    assert record.value == pytest.approx(100 * 100 / 3840)
    assert "over 4 of 4 days: on 2001-02-28" in record.message
    third = second.replace("48 steps", "12 steps")
    record = cells_share(shares(restarts()[0], LOG, third, days=(3, 1)))
    assert record.value == pytest.approx(100 * 36 / (5 * 5 * 2 * 12))
    assert "on 2001-03-02, 36 of 5 tracers x 5 wet cells x 2 layers x 12 steps" in (
        record.message
    )


def test_a_day_without_a_complete_report_is_not_in_the_shares(restarts, shares):
    big = report(adv=[tracer("DIC", "900/0/0", "9.000E+05")])
    cut = big.replace("limited tracer-cells 900", "limited tracer-cells 901")
    result = shares(restarts()[0], start() + NAMES + DAY1 + cut)
    got = withheld_shares(result)["DIC"]
    assert got.value == pytest.approx(100 * 1750 / DIC)
    assert "over 1 of 3 days" in got.message
    assert cells_share(result).value == pytest.approx(100 * 36 / 3840)


@pytest.mark.parametrize("name", ["DIC", "DIC_ALT_CO2"])
def test_an_amount_that_cannot_be_read(restarts, shares, name):
    day = report(adv=[tracer(name, "1/1/1", withheld="NaN")])
    other = "DIC_ALT_CO2" if name == "DIC" else "DIC"
    text = start() + NAMES + day + DAY2 + report(adv=[tracer(other, "1/0/0")])
    got = withheld_shares(shares(restarts()[0], text))
    assert (got[name].level, got[name].cause) == (UNEVALUATED, FAULT)
    assert "cannot be read: 2001-02-27" in got[name].message
    assert got[other].value > 0


def test_a_misspelt_tracer_has_no_share(restarts, shares):
    got = withheld_shares(shares(restarts()[0], LOG, tracers=["DIC_ALT"]))
    assert (got["DIC_ALT"].level, got["DIC_ALT"].cause) == (UNEVALUATED, FAULT)
    assert got["DIC_ALT"].message == "no line names it; check the spelling"


@pytest.mark.parametrize(
    ("text", "says"),
    [
        (start() + NAMES + NOISE, "no day has a complete report"),
        (LOG + DAY3, "more reports than days"),
    ],
    ids=["no complete day", "too many"],
)
def test_the_shares_are_not_known_when_the_days_are_not(restarts, shares, text, says):
    result = shares(restarts()[0], text)
    for record in (*withheld_shares(result).values(), cells_share(result)):
        assert (record.level, record.value) == (UNEVALUATED, None)
        assert says in record.message


def without_variable(path, name):
    gc.collect()
    FILE_CACHE.clear()  # an open handle of the file would refuse the change
    with netCDF4.Dataset(path, "a") as nc:
        nc.renameVariable(name, "something_else")


@pytest.mark.parametrize("how", ["missing", "empty", "truncated", "no h", "no source"])
def test_restarts_that_cannot_be_read(restarts, shares, how):
    source, path = restarts()
    gc.collect()
    FILE_CACHE.clear()  # or the handle of the whole file is read again
    if how == "missing":
        path.unlink()
    elif how == "no h":
        without_variable(path, "h")
    elif how == "no source":
        source += "x"
    else:
        path.write_bytes(b"" if how == "empty" else path.read_bytes()[:-200])
    result = shares(source, LOG)
    for record in (*withheld_shares(result).values(), cells_share(result)):
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
        assert "the restarts cannot be read" in record.message
    assert by_id(result)["limiter.cells"].value == 100


def test_a_tracer_of_other_dimensions_spoils_only_its_own_share(restarts, shares):
    source, path = restarts()
    without_variable(path, "ALK")
    with netCDF4.Dataset(path, "a") as nc:
        flat = nc.createVariable("ALK", "f8", ("time", "eta_rho", "xi_rho"))
        flat[:] = 1.0
    result = shares(source, LOG, tracers=["DIC", "ALK"])
    got = withheld_shares(result)
    assert (got["ALK"].level, got["ALK"].cause) == (UNEVALUATED, FAULT)
    assert "dimensions" in got["ALK"].message
    assert got["DIC"].value == pytest.approx(100 * 4000 / DIC)
    assert cells_share(result).value > 0


def test_the_table_has_the_share_of_an_amount_beside_a_bad_factor(restarts, shares):
    bad = report(adv=[tracer("DIC", "1/1/1", withheld="1.000E+03", factor="*********")])
    result = shares(restarts()[0], start() + NAMES + bad + DAY3 * 2)
    assert withheld_shares(result)["DIC"].value == pytest.approx(100 * 1000 / DIC)
    assert result.table.withheld_share.iloc[0] == pytest.approx(100 * 1000 / DIC)
    assert np.isnan(result.table.withheld.iloc[0])


@pytest.mark.parametrize(("line", "level"), [(0.5, "report"), (0.6, "pass")])
def test_a_limit_on_the_amount_held_back(restarts, tmp_path, line, level):
    rules = {"limiter.withheld_share": {"report": {"above": line}}}
    result = _page(tmp_path, LOG, 1000, restarts=restarts()[0], rules=rules)
    records = {(r.id, r.quantity): r for r in result.checks}
    record = records["limiter.withheld_share", "DIC"]  # 4000 of 732000
    assert (record.value, record.level) == (pytest.approx(0.5464, abs=1e-4), level)


def test_a_limit_on_a_share_reports_on_a_suite_page(restarts, tmp_path):
    result = _page(
        tmp_path,
        LOG,
        1000,
        restarts=restarts()[0],
        rules={"limiter.cells_share": {"report": {"above": 1}}},
    )
    records = {(r.id, r.quantity): r.level for r in result.checks}
    assert records["limiter.cells_share", "(all)"] == "report"
