"""Whether a run's log says that the run failed (ocean_metrics.model_log).

The logs are cut down from real ones, with job ids, node names and paths made up: a
month of roms-marbl-gpu that finished, one whose carbonate solver aborted, and a UCLA-ROMS
run that finished, all started by C-Star.
"""

import subprocess
import sys

import pytest

from ocean_metrics import limits
from ocean_metrics.checks import UNEVALUATED, judge
from ocean_metrics.model_log import failure_lines, main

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
