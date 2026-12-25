"""Judge a model run from its log: did it fail, and what did the limiter do.

:func:`failure_lines` looks for the lines that UCLA-ROMS, roms-marbl-gpu, MPI, Slurm and
C-Star print when a run fails, and for the line the model prints when its time loop
ends. A log with neither is ``unevaluated``: a log cut short looks the same as a
healthy one up to where it stops. A pass says no more than that, so check the job's own
state too: roms-marbl-gpu writes its last output after that line.

``python -m ocean_metrics.model_log LOG`` does the same from a shell: it prints the
record and exits 0 (pass), 3 (cannot tell) or 4 (failed).

:func:`limiter_report` reads the daily report of the positivity limiter of
roms-marbl-gpu (``posdef_report``) from the logs of a run's segments, and judges it by
tracer and by day; with the run's restarts, also as shares of what there is.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from ocean_metrics import limits, roms
from ocean_metrics.checks import (
    FAULT,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
    describe,
    judge,
)
from ocean_metrics.run_health import _LOG_QUOTED, _log_lines
from ocean_metrics.run_reading import (
    layer_thickness,
    open_run,
    require_dims,
    unusable,
    valid_times,
    vtransform2_hc,
)

#: What a line says only when a run has failed. Matched anywhere in the line, since
#: C-Star puts a time stamp first, and case-sensitively: healthy logs say "error" (the
#: "largest relative error" of a budget) and "unconverged". Add a pattern together with
#: its line in tests/test_model_log.py, and check it against a healthy log there.
_FAILURES = (
    # The models' own reports, MPICH's "MPICH ERROR" and C-Star's "[ERROR]", which counts
    # even where C-Star carried on (failure_lines's not_counted names such a line).
    r"\bERROR\b",
    r"BLOW.?UP",
    # The GPU model carries on when the largest values it prints are not finite. A NaN
    # that its maximum skips does not show, so this does not replace a check of the output.
    r"(?:step|coupling): .*=.*\s[-+]?(?:NaN|Inf(?:inity)?)\b",
    r"met a non-finite",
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

#: The plainest lines of each kind above. An expression that fits one of these is no name
#: of one known line, so ``not_counted`` refuses it. Each pattern of :data:`_FAILURES`
#: needs a line here.
_BARE_FAILURES = (
    "[ERROR] - module.py:1 - ",
    "[ERROR] - module.py:1 - Simulation failed. Errors: ",
    "MARBL ERROR: ",
    "MPICH ERROR [Rank 0] ",
    "BLOWUP",
    "BLOW UP",
    "step: max |u| = NaN",
    "coupling: max = Infinity",
    "met a non-finite",
    "carbonate solver",
    "init_rivers",
    "incomplete at quit",
    "forrtl: ",
    "forrtl: severe (1): ",
    "fatal error",
    "Fatal Error: ",
    "Fortran runtime error: ",
    "Program received signal ",
    "segmentation fault",
    "Segmentation fault",
    "MPI_Abort",
    "MPI_ABORT",
    "BAD TERMINATION",
    "exited with non-zero status",
    "srun: error: ",
    "srun: error: node1: task 0: ",
    "srun: error: node1: task 0: Exited with exit code 1",
    "CANCELLED AT ",
    "out of memory",
    "Out Of Memory",
    "oom-kill",
    "Killed",
    "terminal state 'failed'",
)

#: What can stand before them: nothing, or what C-Star puts before a line it passes on.
_STAMPS = ("", "2001-01-01 00:00:00,000 [INFO] - module.py:1 - STDOUT: ")

#: The line a model prints once its time loop is over, roms-marbl-gpu's then UCLA-ROMS's.
#: One rank's is enough: a healthy log can lack another rank's last lines.
_FINISHED = (r"wall: rank +\d+ +loop done", r"MPI_run_time")

#: A line each of them prints as it starts, so that a finished run does not vouch for one
#: started after it in the same log.
_STARTED = (r"wall: rank +\d+ +start\b", r"NUMBER OF NODES:")


def _lines_not_counted(
    not_counted: Mapping[str, str] | None,
) -> list[tuple[str, str, re.Pattern]]:
    """Return ``(expression, reason, compiled)`` for each entry, refusing a bad one."""
    if not_counted is None:
        return []
    what = "not_counted must map regular expressions to reasons, both text"
    if not isinstance(not_counted, Mapping):
        raise TypeError(f"{what}, not {not_counted!r}")
    entries = []
    for expression, reason in not_counted.items():
        if not isinstance(expression, str) or not isinstance(reason, str):
            raise TypeError(f"{what}, not {expression!r}: {reason!r}")
        if not reason.strip():
            raise ValueError(f"not_counted: {expression!r} has no reason")
        try:
            compiled = re.compile(expression)
        except re.error as exc:
            raise ValueError(
                f"not_counted: {expression!r} is not a regular expression: {exc}"
            ) from exc
        if compiled.search(""):
            raise ValueError(
                f"not_counted: {expression!r} matches an empty string, so it would "
                "leave out every line"
            )
        for bare in _BARE_FAILURES:
            if any(compiled.search(f"{stamp}{bare}\n") for stamp in _STAMPS):
                raise ValueError(
                    f"not_counted: {expression!r} matches a line that says no more than "
                    f"{bare.strip()!r}, so it would hide failures: write what only the "
                    "known line says"
                )
        # one line, as the record's description is
        entries.append((expression, " ".join(reason.split()), compiled))
    return entries


def failure_lines(
    log: str | os.PathLike, *, not_counted: Mapping[str, str] | None = None
) -> list[CheckRecord]:
    """Say whether a model run failed, from its log, for a ``check:`` page.

    One record, ``health.failure_lines``: its value is the number of lines that a
    failed UCLA-ROMS or roms-marbl-gpu run prints (by the model, MPI, Slurm or C-Star),
    and its message quotes the first 5 with their line numbers. The shipped limit makes
    any such line a ``stop``.

    With no such line, the value is 0 only if the model also printed that its time loop
    ended. Otherwise the record is ``unevaluated``, with no value: the log is cut short,
    or the run is still going, or it died without a word. A log cut after that line
    passes. Where a log holds several runs, a failure line in any of them counts, and the
    last to start must have ended.

    Parameters
    ----------
    log
        Path of the log, a text file, with the run's standard error in it (C-Star's logs
        have it); read line by line. A file that is missing or empty raises, so the page
        is ``unevaluated``.
    not_counted
        Lines that report a failure and are known not to be one: each key is a regular
        expression, matched anywhere in a line and case-sensitively, and its value the
        reason. A failure line that a key matches is left out of the count and of the
        quotes, whatever else stands on it, so write the expression so that only the
        known line fits it. The message says for each key how many lines it left out
        (0 included), with the expression and the reason; a line that several keys
        match goes to the first. Whether the time loop ended is judged on all lines.

    Returns
    -------
    list of CheckRecord
        The ``health.failure_lines`` record.

    Raises
    ------
    TypeError
        If ``not_counted`` is not a mapping of text to text.
    ValueError
        If a reason is blank, or an expression is not valid, matches an empty string, or
        fits the plainest line of a kind of failure (``ERROR``, ``srun``, a blank do).
        Both are raised before the log is read.
    """
    path = os.fspath(log)
    known = _lines_not_counted(not_counted)
    left_out = [0] * len(known)
    failed = re.compile("|".join(_FAILURES)).search
    ended = re.compile("|".join(_FINISHED)).search
    started = re.compile("|".join(_STARTED)).search
    count = 0
    finished = False
    quoted: list[str] = []
    for number, line in enumerate(_log_lines(path), start=1):
        if ended(line):
            finished = True
        elif started(line):
            finished = False
        if failed(line):
            for i, (_, _, compiled) in enumerate(known):
                if compiled.search(line):
                    left_out[i] += 1
                    break
            else:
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
    if known:
        # the expression as written: repr would double its backslashes
        message += ". Not counted: " + "; ".join(
            f"{n} {'line' if n == 1 else 'lines'} matching '{expression}' ({reason})"
            for n, (expression, reason, _) in zip(left_out, known, strict=True)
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


# --------------------------------------------------------------------------------------
# The positivity limiter's daily report

#: What the model prints at its start when the daily report is on.
_REPORT_ON = "positivity limiter: daily report (posdef_report)"

#: The start of the rank that prints the report. Another rank's start line can reach the
#: log late, after a report.
_REPORTER_STARTED = re.compile(r"wall: rank +0 +start\b")

#: A number as Fortran's ES10.3 writes it. An exponent of three digits has no "E"
#: (``2.345-100``). Stars, NaN and Inf are numbers that cannot be read. Any other shape
#: is a line cut short, so it must not match.
_REAL = r"(?:-?\d\.\d{3}(?:E[+-]\d\d|[+-]\d{3})|\*+|NaN|[+-]?Inf(?:inity)?)"

#: A count; stars are one that did not fit its field.
_COUNT = r"(?:\d+|\*+)"

#: The start of a report's header for one path, which opens it even if the rest of the
#: line cannot be read.
_HEADER = re.compile(r"positivity limiter \((advection|lateral diffusion)\), last")

_HEADER_REST = re.compile(
    rf" (\d+) steps: limited tracer-cells (\d+), min R +({_REAL})\s*$"
)

_TRACER_MARK = "cells (top/mid/bottom third of k)"

#: The model's list of its tracers, one line, which every rank prints at its start.
_NAMES = re.compile(r"marbl_host: names = +(\S.*?)\s*$")

#: The name stands after the format's three blanks: the rest of a line that other output
#: broke inside the name (``DI``, then ``C 1/2/3 cells``) is not a line of tracer ``C``.
_TRACER = re.compile(
    rf"(?<!\S)   (\S+) ({_COUNT})/({_COUNT})/({_COUNT}) "
    rf"cells \(top/mid/bottom third of k\), ({_COUNT}) empty, "
    rf"withheld +({_REAL}) \(units\*m3\), min R +({_REAL})\s*$"
)

#: The two ways the limiter acts, as the model names them.
_PATHS = ("advection", "lateral diffusion")


@dataclass(frozen=True)
class _Held:
    """What the limiter did to one tracer on one day, by one path."""

    cells: int = 0
    empty: int = 0
    withheld: float = 0.0
    factor: float = 1.0


@dataclass
class _Day:
    """One day's report as the log gives it."""

    totals: dict[str, int | None] = field(default_factory=dict)  # by path's header
    sums: dict[str, int] = field(default_factory=dict)  # of its tracer lines
    seen: set[tuple[str, str]] = field(default_factory=set)  # (path, tracer)
    held: dict[tuple[str, str], _Held] = field(default_factory=dict)
    unreadable: set[str] = field(default_factory=set)  # judged tracers
    broken: bool = False
    steps: int = 0  # as the advection header names them
    #: The amount withheld from each tracer that has a line, both paths added; ``None``
    #: where a line's amount cannot be read.
    amounts: dict[str, float | None] = field(default_factory=dict)

    def complete(self, lateral: bool) -> bool:
        """Say whether every part is there and adds up to its header's total."""
        return (
            not self.broken
            and (not lateral or _PATHS[1] in self.totals)
            and all(total == self.sums[path] for path, total in self.totals.items())
        )


@dataclass
class _Segment:
    """One segment's log and what was read from it."""

    log: str
    first: date
    days: int
    reports: list[_Day] = field(default_factory=list)
    announced: bool = False  # the log says at its start that the report is on
    names: set[tuple[str, ...]] = field(default_factory=set)  # each list of tracers

    def date(self, index: int) -> date:
        return self.first + timedelta(days=index)

    @property
    def span(self) -> str:
        return f"{self.first}/{self.date(self.days - 1)}"

    @property
    def too_many(self) -> bool:
        return len(self.reports) > self.days

    def whole(self) -> list[bool]:
        """Say of each report, in the log's order, whether it is complete."""
        lateral = any(_PATHS[1] in r.totals for r in self.reports)
        return [r.complete(lateral) for r in self.reports]

    def complete(self) -> dict[date, _Day]:
        """Return the complete reports by date; none if a date cannot be given."""
        if self.too_many:
            return {}
        found = enumerate(zip(self.reports, self.whole(), strict=True))
        return {self.date(i): r for i, (r, whole) in found if whole}


def _real(text: str) -> float | None:
    """Return a number the model printed, or ``None`` if it cannot be read."""
    if text[-1] in "*Nfy":  # stars, NaN, Inf, Infinity
        return None
    if "E" not in text:  # a three-digit exponent
        text = f"{text[:-4]}E{text[-4:]}"
    return float(text)


def _whole(text: str) -> int | None:
    return None if text.startswith("*") else int(text)


def _read_segments(segments: Sequence[Mapping[str, Any]]) -> list[_Segment]:
    """Return the segments as given, or raise :class:`ValueError` saying what is wrong."""
    if isinstance(segments, (str, Mapping)) or not segments:
        raise ValueError(
            "segments must be a list of at least one {log, first_day, days}"
        )
    keys = {"log", "first_day", "days"}
    out: list[_Segment] = []
    for number, given in enumerate(segments, start=1):
        what = f"segment {number}"
        if not isinstance(given, Mapping):
            raise ValueError(f"{what} is not a mapping of log, first_day and days")
        if unknown := sorted(str(k) for k in set(given) - keys):
            raise ValueError(f"{what} has unknown keys: {', '.join(unknown)}")
        if missing := sorted(keys - set(given)):
            raise ValueError(f"{what} lacks the keys: {', '.join(missing)}")
        log, first, days = given["log"], given["first_day"], given["days"]
        if not isinstance(log, (str, os.PathLike)):
            raise ValueError(f"{what}: log must be a path, not {log!r}")
        if isinstance(first, str):
            try:
                first = date.fromisoformat(first)
            except ValueError:
                raise ValueError(
                    f"{what}: first_day {first!r} is not a date like 2001-02-03"
                ) from None
        if not isinstance(first, date) or isinstance(first, datetime):
            raise ValueError(f"{what}: first_day must be a date, not {first!r}")
        if not isinstance(days, Integral) or isinstance(days, bool) or days < 1:
            raise ValueError(
                f"{what}: days must be a whole number of 1 or more, not {days!r}"
            )
        if out and first != (due := out[-1].date(out[-1].days)):
            raise ValueError(
                f"{what}: first_day is {first}, but the segment before ends so that it "
                f"must be {due}"
            )
        out.append(_Segment(os.fspath(log), first, int(days)))
    return out


def _read_tracers(tracers: Sequence[str]) -> list[str]:
    if isinstance(tracers, (str, Mapping)) or not tracers:
        raise ValueError("tracers must be a list of at least one tracer name")
    tracers = list(tracers)
    for name in tracers:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tracers: {name!r} is not a tracer name")
    if twice := sorted({n for n in tracers if tracers.count(n) > 1}):
        raise ValueError(f"tracers: named twice: {', '.join(twice)}")
    return tracers


def _read_log(segment: _Segment, tracers: Sequence[str], unnamed: dict) -> None:
    """Fill ``segment`` with its log's reports; drop from ``unnamed`` what it names."""
    day: _Day | None = None
    path: str | None = None  # the path whose tracer lines follow
    for line in _log_lines(segment.log):
        if unnamed:
            for name in [n for n, named in unnamed.items() if named(line)]:
                del unnamed[name]
        on = _REPORT_ON in line
        if on or _REPORTER_STARTED.search(line):
            # only the last start of the model counts; either line tells of one
            segment.reports.clear()
            segment.names.clear()
            segment.announced = on
            day = path = None
        elif listed := _NAMES.search(line):
            segment.names.add(tuple(listed[1].split()))
        elif header := _HEADER.search(line):
            path = header[1]
            if path == _PATHS[0]:
                day = _Day()
                segment.reports.append(day)
            elif day is None:
                path = None  # no day to belong to
                continue
            elif path in day.totals:  # the next day's advection header is lost
                day.broken = True
                path = None
                continue
            rest = _HEADER_REST.match(line, header.end())
            readable = rest is not None and _real(rest[3]) is not None
            day.totals[path] = int(rest[2]) if readable else None
            day.sums[path] = 0
            if readable and path == _PATHS[0]:
                day.steps = int(rest[1])
        elif path is not None and _TRACER_MARK in line:
            _read_tracer_line(day, path, line, tracers)


def _read_tracer_line(day: _Day, path: str, line: str, tracers: Sequence[str]) -> None:
    """Add one tracer's line to its day; a line cut short is left out."""
    found = _TRACER.search(line)
    if found is None:
        return  # the header's total then does not match
    name = found[1]
    if (path, name) in day.seen:
        day.broken = True
        return
    day.seen.add((path, name))
    thirds = [_whole(found[i]) for i in (2, 3, 4)]
    cells = None if None in thirds else sum(thirds)
    if cells is None:
        day.broken = True  # the total cannot be checked
    else:
        day.sums[path] += cells
    amount, before = _real(found[6]), day.amounts.get(name, 0.0)
    day.amounts[name] = None if None in (amount, before) else before + amount
    if name not in tracers:
        return
    empty, withheld, factor = _whole(found[5]), _real(found[6]), _real(found[7])
    if cells is None or empty is None or withheld is None or factor is None:
        day.unreadable.add(name)
    else:
        day.held[path, name] = _Held(cells, empty, withheld, factor)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _days_record(segment: _Segment) -> CheckRecord:
    """Say whether a segment's log holds a complete report for each of its days."""
    complete = segment.complete()
    count = sum(segment.whole())  # known even where the reports' days are not
    level, cause = "info", None
    if not segment.reports:
        level, cause = UNEVALUATED, FAULT
        says = "says" if segment.announced else "does not say"
        message = (
            f"the log has no report of the limiter; it {says} at its start that the "
            "daily report is on"
        )
    elif segment.too_many:
        level = UNEVALUATED
        message = (
            f"there are more reports than days: {len(segment.reports)} reports for "
            f"{_plural(segment.days, 'day')}, so which day is which is not known"
        )
    elif count < segment.days:
        level = UNEVALUATED
        missing = [
            str(segment.date(i))
            for i in range(segment.days)
            if segment.date(i) not in complete
        ]
        shown = ", ".join(missing[:_LOG_QUOTED])
        if len(missing) > _LOG_QUOTED:
            shown += ", ..."
        message = (
            f"no complete report for {len(missing)} of {_plural(segment.days, 'day')}: "
            f"{shown}"
        )
    else:
        message = f"a complete report for each of {_plural(segment.days, 'day')}"
    return CheckRecord(
        id="limiter.days",
        source=segment.log,
        quantity="(all)",
        value=float(count),
        when=segment.span,
        level=level,
        cause=cause,
        message=message,
    )


def _shared(quantity: str, segments: Sequence[_Segment]) -> dict[str, Any]:
    """Return what a record of all segments has."""
    return {
        "source": ", ".join(s.log for s in segments),
        "quantity": quantity,
        "when": f"{segments[0].first}/{segments[-1].date(segments[-1].days - 1)}",
    }


def _over(segments: Sequence[_Segment], complete: Mapping[date, _Day]) -> str:
    total = sum(s.days for s in segments)
    return f"over {len(complete)} of {_plural(total, 'day')}"


#: Why the days of a log cannot be judged.
_TOO_MANY = "there are more reports than days, so which day is which is not known"
_NO_DAY = "no day has a complete report"


def _tracer_records(
    name: str,
    segments: Sequence[_Segment],
    complete: Mapping[date, _Day],
    named: bool,
) -> list[CheckRecord]:
    """Return one tracer's records from the complete days of all segments."""
    ids = ("limiter.cells", "limiter.min_factor", "limiter.withheld")
    shared = _shared(name, segments)
    unreadable = [
        str(s.date(i))
        for s in segments
        for i, r in enumerate(s.reports)
        if name in r.unreadable
    ]
    why, cause = None, None
    if not named:
        why, cause = "no line names it; check the spelling", FAULT
    elif any(s.too_many for s in segments):
        why = _TOO_MANY
    elif unreadable:
        why = (
            "a line of this tracer holds a number that cannot be read: "
            f"{', '.join(unreadable[:_LOG_QUOTED])}"
        )
        cause = FAULT
    elif not complete:
        why = _NO_DAY
    if why is not None:
        return [
            CheckRecord(id=i, level=UNEVALUATED, cause=cause, message=why, **shared)
            for i in ids
        ]

    over = _over(segments, complete)
    none = _Held()
    held = {
        day: [report.held.get((path, name), none) for path in _PATHS]
        for day, report in complete.items()
    }
    cells = {day: sum(h.cells for h in both) for day, both in held.items()}
    withheld = {day: sum(h.withheld for h in both) for day, both in held.items()}
    factor, factor_day, factor_path = min(
        (
            (h.factor, day, path)
            for day, both in held.items()
            for path, h in zip(_PATHS, both, strict=True)
        ),
        key=lambda found: found[0],
    )
    most = max(cells, key=cells.__getitem__)
    largest = max(withheld, key=withheld.__getitem__)
    if cells[most]:
        split = " and ".join(
            f"{h.cells} by {path}" for path, h in zip(_PATHS, held[most], strict=True)
        )
        cells_say = (
            f"at most {cells[most]} limited cell-steps in a day {over}: on {most}, "
            f"{split}"
        )
        factor_say = f"smallest factor {factor:.4g} {over}: {factor_day}, {factor_path}"
        withheld_say = (
            f"withheld {over}; the largest day is {largest} with "
            f"{withheld[largest]:.4g}"
        )
    else:
        cells_say = factor_say = withheld_say = f"nothing was limited {over}"
    return [
        CheckRecord(id=ids[0], value=cells[most], message=cells_say, **shared),
        CheckRecord(id=ids[1], value=factor, message=factor_say, **shared),
        CheckRecord(
            id=ids[2],
            value=sum(withheld.values()),
            level="info",
            message=withheld_say,
            **shared,
        ),
    ]


# --------------------------------------------------------------------------------------
# The shares, which need the run's restarts


@dataclass(frozen=True)
class _Stock:
    """What the last record of the restarts holds, or why that is not known."""

    cells: int = 0  # wet cells that the model steps
    layers: int = 0
    when: str = ""
    amounts: dict[str, float] = field(default_factory=dict)  # by tracer
    missing: dict[str, str] = field(default_factory=dict)  # why, by tracer
    failed: str | None = None  # nothing could be read


def _read_stock(source: str, tracers: Sequence[str]) -> _Stock:
    """Return each tracer's amount in the domain at the last record of ``source``.

    The sum over wet cells of value times layer thickness, from the record's own
    ``zeta``, times cell area. The outermost row and column on each side of the grid
    hold the boundary values, which the model does not step: they are left out, as the
    limiter leaves them out. One tracer is read at a time.
    """
    run = open_run(source)
    valid_times(run)
    last = len(run.steps) - 1
    hc = vtransform2_hc(run, "the layer thicknesses are only computed for Vtransform 2")
    if roms.AREA_COORD not in run.ds.coords:
        raise ValueError(
            f"source {source!r} has no cell area ({roms.AREA_COORD!r}, from the grid's "
            "pm and pn)"
        )
    stepped = np.zeros(run.wet.shape, dtype=bool)
    stepped[1:-1, 1:-1] = True
    stepped = stepped[run.wet]
    if not stepped.any():
        raise ValueError(f"source {source!r} has no wet cell inside its boundary")
    zeta = run.read("zeta", last)
    weight = None
    if not unusable(zeta[stepped]).any():
        h = np.asarray(run.ds["h"].values, dtype="float64")[run.wet]
        area = np.asarray(run.ds[roms.AREA_COORD].values, dtype="float64")[run.wet]
        weight = (layer_thickness(run, h, zeta, hc) * area)[:, stepped]
    amounts, missing = {}, {}
    for name in tracers:
        try:
            da = run.variable(name)
        except ValueError:
            missing[name] = "the restarts do not hold it"
            continue
        try:
            require_dims(source, name, da, (run.tdim, "s_rho", "eta_rho", "xi_rho"))
        except ValueError as exc:
            missing[name] = str(exc)
            continue
        if weight is None:
            missing[name] = (
                "zeta of the restart is not finite, or is a fill, in a wet cell"
            )
            continue
        values = run.read(name, last)[:, stepped]
        if unusable(values).any():
            missing[name] = (
                "a value of the restart in a wet cell is not finite or is a fill"
            )
            continue
        amount = float((values * weight).sum())
        if amount > 0:
            amounts[name] = amount
        else:
            missing[name] = f"its amount in the restart is {amount:.4g}, not above 0"
    return _Stock(
        cells=int(stepped.sum()),
        layers=run.ds.sizes["s_rho"],
        when=run.when(last),
        amounts=amounts,
        missing=missing,
    )


def _stock(source: str, tracers: Sequence[str]) -> _Stock:
    """As :func:`_read_stock`, but a source that cannot be read is said, not raised.

    So what the logs alone say is still judged.
    """
    try:
        return _read_stock(source, tracers)
    except (OSError, RuntimeError, ValueError, LookupError) as exc:
        said = f"not found: {exc}" if isinstance(exc, KeyError) else exc
        return _Stock(failed=f"the restarts cannot be read: {said}")


def _withheld_share(
    name: str,
    segments: Sequence[_Segment],
    complete: Mapping[date, _Day],
    named: bool,
    stock: _Stock,
) -> CheckRecord:
    """Return the largest amount withheld in one day as a share of the tracer's."""
    check_id = "limiter.withheld_share"
    shared = _shared(name, segments)
    unreadable = [
        str(s.date(i))
        for s in segments
        for i, r in enumerate(s.reports)
        if name in r.amounts and r.amounts[name] is None
    ]
    why, cause = None, FAULT
    if not named:
        why = "no line names it; check the spelling"
    elif any(s.too_many for s in segments):
        why, cause = _TOO_MANY, None
    elif unreadable:
        why = (
            "an amount withheld from this tracer cannot be read: "
            f"{', '.join(unreadable[:_LOG_QUOTED])}"
        )
    elif not complete:
        why, cause = _NO_DAY, None
    else:
        why = stock.failed or stock.missing.get(name)
    if why is not None:
        return CheckRecord(
            id=check_id, level=UNEVALUATED, cause=cause, message=why, **shared
        )
    amounts = {day: r.amounts.get(name, 0.0) for day, r in complete.items()}
    day = max(amounts, key=amounts.__getitem__)
    share = 100.0 * amounts[day] / stock.amounts[name]
    over = _over(segments, complete)
    held = f"{stock.amounts[name]:.4g} in the domain at the restart of {stock.when}"
    if amounts[day]:
        message = (
            f"the largest amount withheld in a day {over} is {amounts[day]:.4g}, on "
            f"{day}: {share:.4g} % of the {held}"
        )
    else:
        message = f"nothing was withheld {over}; there is {held}"
    return CheckRecord(id=check_id, value=share, message=message, **shared)


def _day_shares(
    totals: Mapping[date, tuple[int, int, int]], cells: int, layers: int
) -> dict[date, float]:
    """Return per day the share, in per cent, of all cell-steps that were limited.

    ``totals`` holds for each day the limited cell-steps of both paths, the number of
    tracers and the number of steps.
    """
    return {
        day: 100.0 * limited / (tracers * cells * layers * steps)
        for day, (limited, tracers, steps) in totals.items()
    }


def _cells_share(
    segments: Sequence[_Segment], complete: Mapping[date, _Day], stock: _Stock
) -> CheckRecord:
    """Return the largest share of all cell-steps limited in one day."""
    check_id = "limiter.cells_share"
    shared = _shared("(all)", segments)
    why, cause = None, FAULT
    if any(s.too_many for s in segments):
        why, cause = _TOO_MANY, None
    elif not complete:
        why, cause = _NO_DAY, None
    elif stock.failed:
        why = stock.failed
    else:
        for segment in segments:
            if not segment.reports:
                continue
            if len(segment.names) != 1:
                what = "no line" if not segment.names else "lines that differ"
                why = (
                    f"the number of tracers is not known: {segment.log} has {what} "
                    "'marbl_host: names = ...'"
                )
                break
            (names,) = segment.names
            if other := sorted(
                {n for r in segment.reports for n in r.amounts} - {*names}
            ):
                why = (
                    f"a report names {', '.join(other)}, which the list of tracers of "
                    f"{segment.log} does not hold"
                )
                break
    if why is not None:
        return CheckRecord(
            id=check_id, level=UNEVALUATED, cause=cause, message=why, **shared
        )
    totals = {}
    for segment in segments:
        for day, report in segment.complete().items():
            (names,) = segment.names
            totals[day] = (sum(report.totals.values()), len(names), report.steps)
    shares = _day_shares(totals, stock.cells, stock.layers)
    day = max(shares, key=shares.__getitem__)
    limited, tracers, steps = totals[day]
    message = (
        f"at most {shares[day]:.4g} % of all cell-steps limited in a day "
        f"{_over(segments, complete)}: on {day}, {limited} of {_plural(tracers, 'tracer')} "
        f"x {_plural(stock.cells, 'wet cell')} x {_plural(stock.layers, 'layer')} x "
        f"{_plural(steps, 'step')}"
    )
    return CheckRecord(id=check_id, value=shares[day], message=message, **shared)


def _table(
    tracers: Sequence[str],
    complete: Mapping[date, _Day],
    stock: _Stock | None = None,
) -> pd.DataFrame | None:
    """Return one row for each complete day and tracer; blank where unreadable."""
    rows, index = [], []
    for day, report in complete.items():
        for name in tracers:
            row: dict[str, Any] = {"tracer": name}
            if name not in report.unreadable:
                adv, lat = (report.held.get((p, name), _Held()) for p in _PATHS)
                row.update(
                    cells_advection=adv.cells,
                    cells_lateral=lat.cells,
                    cells=adv.cells + lat.cells,
                    emptied=adv.empty + lat.empty,
                    withheld_advection=adv.withheld,
                    withheld_lateral=lat.withheld,
                    withheld=adv.withheld + lat.withheld,
                    min_factor=min(adv.factor, lat.factor),
                )
            if stock is not None:
                whole, amount = stock.amounts.get(name), report.amounts.get(name, 0.0)
                known = whole is not None and amount is not None
                row["withheld_share"] = 100.0 * amount / whole if known else np.nan
            rows.append(row)
            index.append(str(day))
    if not rows:
        return None
    table = pd.DataFrame(rows, index=pd.Index(index, name="day"))
    counts = [c for c in table if c.startswith("cells") or c == "emptied"]
    return table.astype(dict.fromkeys(counts, "Int64"))  # whole beside blanks


def limiter_report(
    segments: Sequence[Mapping[str, Any]],
    tracers: Sequence[str],
    *,
    restarts: str | None = None,
) -> CheckResult:
    """Judge the positivity limiter's daily report in a run's logs, for a ``check:`` page.

    roms-marbl-gpu with ``posdef_report`` prints once a model day how many cells the
    limiter held back for each tracer, how much it withheld and the smallest factor it
    multiplied a flux by. The report has no date: the k-th report of a log is the k-th
    day from the segment's ``first_day``, and in a log with several starts of the model
    only the reports after the last start count. A day is complete when for each path
    (advection, lateral diffusion) the header's total is the sum of its tracers' lines,
    and it has the lateral part if any day of its log has it. So a log cut between the
    two parts reads as complete where no other day in it has a lateral part.

    Records:

    * ``limiter.days``, one for each segment: the number of complete reports. ``info``
      when it is ``days``, otherwise ``unevaluated``, with the cause ``fault`` when the
      log has no report at all.
    * ``limiter.cells``, one for each tracer: the most limited cell-steps in one day,
      both paths added.
    * ``limiter.min_factor``, one for each tracer: the smallest factor, 1 if nothing
      was limited.
    * ``limiter.withheld``, one for each tracer, ``info``: the amount (tracer unit times
      m3) added over the days and both paths.

    The tracer records cover the complete days of all segments and say how many of how
    many days that is. They are ``unevaluated`` when a segment has more reports than
    days or no day is complete, and, with the cause ``fault``, when a line of the tracer
    holds a number that cannot be read or no line of any log names the tracer.

    With ``restarts``, two more kinds of records, over the same days:

    * ``limiter.withheld_share``, one for each tracer that has a line in a complete day
      and each in ``tracers``: the largest amount withheld in one day, both paths added,
      in per cent of the tracer's amount in the domain at the last record of
      ``restarts``, the sum over wet cells of value times layer thickness (from that
      record's ``zeta``) times cell area. Here and in the next, the outermost row and
      column on each side of the grid, which hold the boundary values and are not
      limited, do not count. ``unevaluated`` also, with the cause
      ``fault``, when the restarts do not hold the tracer, the amount is not above 0, a
      value in a wet cell is not finite or is a fill, or an amount withheld cannot be
      read.
    * ``limiter.cells_share``, one record: the largest share, in per cent, of all
      cell-steps limited in one day, that is the headers' totals of both paths over
      tracers x wet cells x layers x the steps the header names. The tracers are those
      the log lists at its start (``marbl_host: names = ...``); ``unevaluated``, with
      the cause ``fault``, without that line, when copies of it differ, or when a report
      names a tracer that is not in it.

    Restarts that cannot be read make these records ``unevaluated``, with the cause
    ``fault``, and leave the others as they are.

    No limit ships: ``limiter.cells``, ``limiter.min_factor`` and the two shares are
    ``unevaluated`` until the limits file gives them one.

    Parameters
    ----------
    segments
        A list of ``{log, first_day, days}``: a log, the date of its first model day
        (``"2001-02-03"``, or a date) and the number of days it should hold. In order:
        each must begin the day after the one before ends. A log that is missing or
        empty raises, so the page is ``unevaluated``.
    tracers
        The names of the tracers to judge.
    restarts
        Catalog source of the run's restarts: the tracers of the report, ``zeta``, the
        grid (``h``, ``pm``, ``pn``, ``mask_rho``) and its ``sigma_w``/``Cs_w``
        (Vtransform 2 only). Its last record in the source's order is read.

    Returns
    -------
    CheckResult
        The records, and a table with a row for each complete day and tracer; with
        ``restarts`` it has a ``withheld_share`` column too.

    Raises
    ------
    ValueError
        A mistake in ``segments`` or ``tracers``, or an empty log.
    """
    parts = _read_segments(segments)
    names = _read_tracers(tracers)
    unnamed = {n: re.compile(rf"(?<!\w){re.escape(n)}(?!\w)").search for n in names}
    for segment in parts:
        _read_log(segment, names, unnamed)
    complete = {day: r for segment in parts for day, r in segment.complete().items()}
    records = [_days_record(segment) for segment in parts]
    for name in names:
        records += _tracer_records(name, parts, complete, name not in unnamed)
    stock = None
    if restarts is not None:
        reported = (n for report in complete.values() for n in report.amounts)
        every = list(dict.fromkeys([*names, *reported]))
        stock = _stock(restarts, every)
        records += [
            _withheld_share(n, parts, complete, n not in unnamed, stock) for n in every
        ]
        records.append(_cells_share(parts, complete, stock))
    table = _table([n for n in names if n not in unnamed], complete, stock)
    return CheckResult(records, table)


def main(argv: Sequence[str] | None = None) -> int:
    """Judge one log by the shipped limit, print the record, and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m ocean_metrics.model_log",
        description="Say from its log whether a UCLA-ROMS or roms-marbl-gpu run failed.",
        epilog="Exit status: 0 the time loop ended and no line reports a failure; 3 the "
        "log cannot tell (missing, empty, or it stops before the time loop ended); 4 the "
        "run failed.",
    )
    parser.add_argument("log", help="the run's log, with its standard error in it")
    path = parser.parse_args(argv).log
    try:
        (record,) = failure_lines(path)
    except (OSError, ValueError) as exc:
        record = CheckRecord(
            id="health.failure_lines",
            source=path,
            quantity="log",
            value=None,
            level=UNEVALUATED,
            message=str(exc),
        )
    record = judge(record, limits.load())
    print(describe(record))
    return {"pass": 0, UNEVALUATED: 3}.get(record.level, 4)


if __name__ == "__main__":
    sys.exit(main())
