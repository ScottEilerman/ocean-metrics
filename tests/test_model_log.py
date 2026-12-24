"""What a run's log says: did it fail, and what did the limiter do (model_log).

The logs are cut down from real ones, with job ids, node names and paths made up: a
month of roms-marbl-gpu that finished, one whose carbonate solver aborted, and a UCLA-ROMS
run that finished, all started by C-Star.

The limiter's reports further down are wholly made up.
"""

import datetime
import subprocess
import sys

import pytest
import yaml

from ocean_metrics import limits
from ocean_metrics.checks import FAULT, UNEVALUATED, judge
from ocean_metrics.model_log import failure_lines, limiter_report, main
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


def _page(tmp_path, text, stop_above):
    """Run a suite with one limiter page over a log of three days."""
    if text is not None:
        (tmp_path / "roms.out").write_text(text)
    rules = {
        "limiter.cells": {"report": {"above": 10}, "stop": {"above": stop_above}},
        "limiter.min_factor": {"stop": {"below": 0.01}},
    }
    checks = {k: {**v, "basis": "made up"} for k, v in rules.items()}
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": checks}))
    segment = {
        "log": str(tmp_path / "roms.out"),
        "first_day": datetime.date(2001, 2, 27),
        "days": 3,
    }
    args = {"segments": [segment], "tracers": ["DIC"]}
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
