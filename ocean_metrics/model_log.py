"""Say from a model run's log whether the run failed.

:func:`failure_lines` looks for the lines that UCLA-ROMS, roms-marbl-gpu, MPI, Slurm and
C-Star print when a run fails, and for the line the model prints when its time loop
ends. A log with neither is ``unevaluated``: a log cut short looks the same as a
healthy one up to where it stops.

``python -m ocean_metrics.model_log LOG`` does the same from a shell: it prints the
record and exits 0 (pass), 3 (cannot tell) or 4 (failed).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence

from ocean_metrics import limits
from ocean_metrics.checks import UNEVALUATED, CheckRecord, describe, judge
from ocean_metrics.run_health import _LOG_QUOTED, _log_lines

#: What a line says only when a run has failed. Matched anywhere in the line, since
#: C-Star puts a time stamp first, and case-sensitively: healthy logs say "error" (the
#: "largest relative error" of a budget) and "unconverged". Add a pattern together with
#: its line in tests/test_model_log.py, and check it against a healthy log there.
_FAILURES = (
    # The models' own reports, MPICH's "MPICH ERROR" and C-Star's "[ERROR]".
    r"\bERROR\b",
    r"BLOW.?UP|[Bb]low.?up",
    # The GPU model reports the solver every few calls; a healthy report ends so.
    r"carbonate solver(?!: no failures)",
    # What the GPU model says of a river file it refuses; it accepts one like this.
    r"init_rivers(?!: river_tracer has no CDR_LITE)",
    r"incomplete at quit",  # an output record the GPU model's writer never finished
    # The compiler's run-time library.
    r"forrtl: ",
    r"[Ff]atal [Ee]rror",
    r"Fortran runtime error",
    r"Program received signal",
    r"[Ss]egmentation fault",
    # MPI and Slurm.
    r"MPI_A(?:bort|BORT)",
    r"BAD TERMINATION",
    r"exited with non-zero status",
    r"srun: error:",
    r"CANCELLED AT",
    r"[Oo]ut [Oo]f [Mm]emory|oom.kill|\bKilled\b",
    # C-Star's runner.
    r"terminal state '(?!completed')",
)

#: The line a model prints once its time loop is over: roms-marbl-gpu's from every rank,
#: UCLA-ROMS's from the first.
_FINISHED = (r"wall: rank +\d+ +loop done", r"MPI_run_time")


def failure_lines(log: str | os.PathLike) -> list[CheckRecord]:
    """Say whether a model run failed, from its log, for a ``check:`` page.

    One record, ``health.failure_lines``: its value is the number of lines that a
    failed UCLA-ROMS or roms-marbl-gpu run prints (by the model, MPI, Slurm or C-Star),
    and its message quotes the first 5 with their line numbers. The shipped limit makes
    any such line a ``stop``.

    With no such line, the value is 0 only if the model also printed that its time loop
    ended. Otherwise the record is ``unevaluated``, with no value: the log is cut short,
    or the run is still going, or it died without a word.

    Parameters
    ----------
    log
        Path of the log, a text file, with the run's standard error in it (C-Star's logs
        have it); read line by line. A file that is missing or empty raises, so the page
        is ``unevaluated``.

    Returns
    -------
    list of CheckRecord
        The ``health.failure_lines`` record.
    """
    path = os.fspath(log)
    failed = re.compile("|".join(_FAILURES)).search
    ended = re.compile("|".join(_FINISHED)).search
    count = 0
    finished = False
    quoted: list[str] = []
    for number, line in enumerate(_log_lines(path), start=1):
        finished = finished or bool(ended(line))
        if failed(line):
            count += 1
            if len(quoted) < _LOG_QUOTED:
                quoted.append(f"line {number}: {line.rstrip()!r}")
    if count:
        found = "1 log line reports" if count == 1 else f"{count} log lines report"
        first = f", the first {len(quoted)}" if count > len(quoted) else ""
        message = f"{found} a failure{first}: {'; '.join(quoted)}"
    elif finished:
        message = "no log line reports a failure, and the model's time loop ended"
    else:
        message = (
            "no log line reports a failure, but none says that the model's time loop "
            "ended: the log is cut short, or the run is still going or died silently"
        )
    cannot_tell = not count and not finished
    return [
        CheckRecord(
            id="health.failure_lines",
            source=path,
            quantity="log",
            value=None if cannot_tell else float(count),
            level=UNEVALUATED if cannot_tell else None,
            message=message,
        )
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Judge one log by the shipped limit, print the record, and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m ocean_metrics.model_log",
        description="Say from its log whether a UCLA-ROMS or roms-marbl-gpu run failed.",
        epilog="Exit status: 0 the run finished with no failure line; 3 the log cannot "
        "tell (missing, empty, cut short or still being written); 4 the run failed.",
    )
    parser.add_argument("log", help="the run's log, with its standard error in it")
    path = parser.parse_args(argv).log
    try:
        (record,) = failure_lines(path)
    except (OSError, ValueError) as exc:
        print(f"{UNEVALUATED.upper()} health.failure_lines log ({path}): {exc}")
        return 3
    record = judge(record, limits.load())
    print(describe(record))
    return {"pass": 0, UNEVALUATED: 3}.get(record.level, 4)


if __name__ == "__main__":
    sys.exit(main())
