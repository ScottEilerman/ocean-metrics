"""Compare the records of ``checks.json`` files, to tell whether two runs of checks agree.

:func:`compare_files` takes the paths of two sides, A and B, and returns a
:class:`ChecksComparison`; the command ``ocean-metrics-checks compare`` prints it.

Records are matched by ``id``, ``when``, ``where``, ``source`` and ``quantity``. Two
matched records are the same if their ``level`` and ``cause`` are equal, both or neither
has a value, the values are equal within the tolerances, and so are their messages: to
the letter with both tolerances 0. With a tolerance, the decimal numbers of the messages
(those with a point or an exponent, not inside a word) may differ by it, or by 1 part in
1000 of the larger, since a message rounds to about four digits; everything else, whole
numbers, dates, times and names included, is still exact. A number that only a message
tells can so differ by 1 in 1000 unseen. With ``file_names`` a ``source`` that is the full
path of a file, such as a model log, is matched by the file's name, since the folder is
another in every run. See ``docs/guide/checks.md``.

Importing this module imports ``ocean_metrics``, which loads xarray: that costs about a
second.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ocean_metrics import checks
from ocean_metrics.checks import UNEVALUATED, CheckRecord, ChecksFile

__all__ = ["ChecksComparison", "Pair", "compare_files", "main"]

# A decimal number of a message: one with a point or an exponent, not part of a word.
# The group keeps it in what ``split`` returns.
_DECIMAL = re.compile(
    r"(?<![\w.])(?<!\w-)"
    r"([+-]?(?:\d*\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+))"
    r"(?!\w|\.\d)"
)
# How far apart two numbers of messages may be with a tolerance, relative to the larger:
# a message rounds to about four digits.
_MESSAGE_RTOL = 1e-3


def _messages_agree(a: str, b: str, rtol: float, atol: float) -> bool:
    """Return whether two messages say the same, within the tolerances if any."""
    if a == b:
        return True
    if not (rtol or atol):
        return False
    # the text between the numbers at the even places, the numbers at the odd ones
    x, y = _DECIMAL.split(a), _DECIMAL.split(b)
    rel = max(rtol, _MESSAGE_RTOL)
    return x[::2] == y[::2] and all(
        math.isclose(float(m), float(n), rel_tol=rel, abs_tol=atol)
        for m, n in zip(x[1::2], y[1::2], strict=True)
    )


def _file_name(source: str) -> str:
    """Return the file name of a ``source`` that is a full path, else the ``source``.

    A list of full paths, as a check of several segments' logs gives, is their names.
    """
    paths = [PurePosixPath(part) for part in source.split(", ")]
    if not all(path.is_absolute() and path.name for path in paths):
        return source
    return ", ".join(path.name for path in paths)


def _key(record: CheckRecord, file_names: bool) -> tuple[str, str, str, str, str]:
    """Return what matches a record, in the order records are listed."""
    where = json.dumps(record.where, sort_keys=True)
    source = _file_name(record.source) if file_names else record.source
    return record.id, record.when or "", source, where, record.quantity


def _names_note(sides: Sequence[list[CheckRecord]]) -> str:
    """Say that ``file_names`` was used, and which names stand for several files."""
    note = "a source that is a full path is matched by its file name alone"
    several: set[str] = set()
    for records in sides:
        names = Counter(_file_name(s) for s in {r.source for r in records})
        several |= {name for name, n in names.items() if n > 1}
    if several:
        note += (
            f"; a side has more than one source named {'; '.join(sorted(several))}, and "
            "its folder does not tell them apart"
        )
    return note


@dataclass(frozen=True)
class Pair:
    """Two matched records, what differs, and their values' relative difference."""

    a: CheckRecord
    b: CheckRecord
    differences: tuple[str, ...]  # of "level", "cause", "value", "message"
    relative: float | None  # None if either has no value


@dataclass(frozen=True)
class ChecksComparison:
    """What :func:`compare_files` found. Every list is in the order of id and calendar.

    Attributes
    ----------
    a, b
        The files of each side.
    pairs
        The matched records, the same ones included.
    only_a, only_b
        The records on one side only.
    limits
        For each limit name under which a matched pair's ``limit`` differs, the keys
        of it that differ. Limits do not make records differ.
    notes
        What a reader should know of how the records were matched.
    """

    a: list[ChecksFile]
    b: list[ChecksFile]
    pairs: list[Pair]
    only_a: list[CheckRecord]
    only_b: list[CheckRecord]
    limits: dict[str, list[str]]
    notes: list[str]

    @property
    def differ(self) -> list[Pair]:
        return [p for p in self.pairs if p.differences]

    @property
    def same(self) -> bool:
        """Whether every record of each side has its equal on the other."""
        return not (self.differ or self.only_a or self.only_b)

    @property
    def worst(self) -> Pair | None:
        """The matched pair whose values are furthest apart, relative to their size."""
        with_values = [p for p in self.pairs if p.relative is not None]
        return max(with_values, key=lambda p: p.relative, default=None)

    def report(self, *, show_all: bool = False) -> str:
        """Return the text the command prints."""
        records = [p.a for p in self.pairs] + self.only_a + self.only_b
        sources = len({r.source for r in records}) > 1

        def named(r: CheckRecord) -> str:
            out = f"{r.id} {r.when or '-'} {r.quantity}"
            if r.where:
                out += f" {json.dumps(r.where, sort_keys=True)}"
            return f"{out} ({r.source})" if sources else out

        lines = [
            f"{side}: {f.path}: complete {str(f.complete).lower()}"
            f"{'' if f.complete else ' (a partial file, allowed)'}, "
            f"verdict {f.verdict}, {len(f.records)} record(s)"
            for side, files in (("A", self.a), ("B", self.b))
            for f in files
        ]
        lines += self.notes
        lines += [
            f"the limit {name!r} differs in: {', '.join(keys)}"
            for name, keys in sorted(self.limits.items())
        ]
        for side, only in (("A", self.only_a), ("B", self.only_b)):
            lines += [
                f"only in {side}: {named(r)}: level {r.level}, value {r.value!r}"
                for r in only
            ]
        for p in self.pairs if show_all else self.differ:
            a, b = p.a, p.b
            head = f"differs ({', '.join(p.differences)})" if p.differences else "same"
            line = f"{head}: {named(a)}: value {a.value!r} | {b.value!r}"
            if p.relative is not None:
                line += f", relative difference {p.relative:.3g}"
            line += f", level {a.level}"
            if "level" in p.differences:
                line += f" | {b.level}"
            lines.append(line)
            if p.differences and a.source != b.source:
                lines.append(f"    source: {a.source} | {b.source}")
            if "cause" in p.differences:
                lines.append(f"    cause: {a.cause} | {b.cause}")
            if "message" in p.differences:
                lines += [f"    A: {a.message}", f"    B: {b.message}"]
        worst = self.worst
        furthest = (
            "no values to compare"
            if worst is None
            else "worst relative difference 0"
            if not worst.relative
            else f"worst relative difference {worst.relative:.3g} at {named(worst.a)}"
        )
        same = [p for p in self.pairs if not p.differences]
        silent = sum(p.a.level == UNEVALUATED for p in same)
        both = f" ({silent} of them unevaluated on both sides)" if silent else ""
        lines.append(
            f"{len(same)} the same{both}, {len(self.differ)} "
            f"differ, {len(self.only_a) + len(self.only_b)} on one side only "
            f"({len(self.only_a)} in A, {len(self.only_b)} in B); {furthest}"
        )
        return "\n".join(lines)


def _side(
    name: str, paths: str | Path | Sequence[str | Path], partial: bool
) -> tuple[list[ChecksFile], list[CheckRecord], list[str]]:
    """Return a side's files, its records and what is to be said of them."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not paths:
        raise ValueError(f"side {name}: no file")
    files = []
    for path in paths:
        found = checks.read(path)
        if not found.complete and not partial:
            raise ValueError(
                f"{found.path} is not complete: its run did not finish "
                "(--partial compares what it holds)"
            )
        if not found.records:
            raise ValueError(f"{found.path} holds no record")
        files.append(found)
    # A record that a split run writes into several of its files counts once: only if
    # every field is equal, and never within one file.
    records: list[CheckRecord] = []
    held: Counter[str] = Counter()
    repeated = 0
    for file in files:
        here: Counter[str] = Counter()
        for record in file.records:
            text = json.dumps(record.model_dump(mode="json"), sort_keys=True)
            here[text] += 1
            if here[text] > held[text]:
                records.append(record)
            else:
                repeated += 1
        held |= here
    notes = []
    if repeated:
        notes.append(
            f"{name}: {repeated} record(s) equal in every field to one of another file "
            "of this side are counted once"
        )
    return files, records, notes


def _relative(a: float, b: float) -> float:
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def _pair(a: CheckRecord, b: CheckRecord, rtol: float, atol: float) -> Pair:
    differences = [
        name for name in ("level", "cause") if getattr(a, name) != getattr(b, name)
    ]
    relative = None
    if a.value is None or b.value is None:
        if (a.value is None) != (b.value is None):
            differences.append("value")
    else:
        relative = _relative(a.value, b.value)
        if not math.isclose(a.value, b.value, rel_tol=rtol, abs_tol=atol):
            differences.append("value")
    if not _messages_agree(a.message, b.message, rtol, atol):
        differences.append("message")
    return Pair(a, b, tuple(differences), relative)


def compare_files(
    a: str | Path | Sequence[str | Path],
    b: str | Path | Sequence[str | Path],
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    partial: bool = False,
    file_names: bool = False,
) -> ChecksComparison:
    """Compare the records of the ``checks.json`` files of two sides.

    Parameters
    ----------
    a, b
        A file, or several files for a side split over several runs.
    rtol, atol
        Two values are equal if they differ by at most ``rtol`` times the larger in
        size, or by at most ``atol``. Both 0: exactly equal. ``rtol`` is below 1. See the
        module for what they allow in messages.
    partial
        Also compare a file marked ``"complete": false``.
    file_names
        Match a record whose ``source`` is a full path (``/runs/one/model.out``) by the
        last part of it (``model.out``), and a list of full paths by theirs, on both
        sides, so that the records of a model's log can be compared across two runs. The
        notes say so, and which names more than one source of a side has: their records
        are matched like others that share all that matches them.

    Raises
    ------
    OSError, ValueError
        If the two cannot be compared: a file that cannot be read, is not a checks
        file, holds no record or (without ``partial``) is not complete; or a tolerance
        that is not a finite number of 0 or more (``rtol``: and below 1).
    """
    for name, value in (("rtol", rtol), ("atol", atol)):
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(
                f"{name}: give a finite number of 0 or more, not {value!r}"
            )
    if rtol >= 1:
        raise ValueError(f"rtol: give a number below 1, not {rtol!r}")
    files_a, records_a, notes_a = _side("A", a, partial)
    files_b, records_b, notes_b = _side("B", b, partial)

    groups: dict[tuple, tuple[list[CheckRecord], list[CheckRecord]]] = {}
    for i, records in enumerate((records_a, records_b)):
        for record in records:
            groups.setdefault(_key(record, file_names), ([], []))[i].append(record)

    pairs: list[Pair] = []
    only_a: list[CheckRecord] = []
    only_b: list[CheckRecord] = []
    shared = 0  # keys that more than one record of a side has
    for key in sorted(groups):
        ours, theirs = groups[key]
        left, rest = list(theirs), []
        # first those without a difference, then the others in the order they come
        for record in ours:
            for j, other in enumerate(left):
                pair = _pair(record, other, rtol, atol)
                if not pair.differences:
                    pairs.append(pair)
                    del left[j]
                    break
            else:
                rest.append(record)
        made = min(len(rest), len(left))
        pairs += [_pair(a, b, rtol, atol) for a, b in zip(rest[:made], left[:made])]
        only_a += rest[made:]
        only_b += left[made:]
        shared += bool(made) and (len(ours) > 1 or len(theirs) > 1)

    notes = notes_a + notes_b
    if file_names:
        notes.append(_names_note((records_a, records_b)))
    if shared:
        notes.append(
            f"{shared} time(s) records of one side share id, when, where, source and "
            "quantity: those without a difference are matched first, then the others "
            "in the order of the file"
        )
    limits: dict[str, set[str]] = {}
    for p in pairs:
        x, y = p.a.limit or {}, p.b.limit or {}
        if keys := {k for k in x.keys() | y.keys() if x.get(k) != y.get(k)}:
            name = str(x.get("name") or y.get("name") or p.a.id)
            limits.setdefault(name, set()).update(keys)
    return ChecksComparison(
        files_a,
        files_b,
        pairs,
        only_a,
        only_b,
        {name: sorted(keys) for name, keys in limits.items()},
        notes,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocean-metrics-checks", description="Work with checks.json files."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser(
        "compare",
        help="do two checks.json files hold the same records?",
        usage="%(prog)s (A B | --a FILE... --b FILE...) [options]",
        description="Compare the records of checks.json files. Exit code 0: the same; "
        "1: something differs or is on one side only; 2: they could not be compared.",
    )
    compare.add_argument("files", nargs="*", metavar="A B", help="one file a side")
    for side in ("a", "b"):
        compare.add_argument(
            f"--{side}",
            nargs="+",
            action="extend",
            default=[],
            metavar="FILE",
            help=f"the files of side {side.upper()}, if split over several runs",
        )
    compare.add_argument("--rtol", type=float, default=0.0, help="default 0: exact")
    compare.add_argument("--atol", type=float, default=0.0, help="default 0: exact")
    compare.add_argument(
        "--partial", action="store_true", help="allow a file that is not complete"
    )
    compare.add_argument(
        "--file-names",
        action="store_true",
        help="match a source that is a full path, such as a model's log, by its file name",
    )
    compare.add_argument(
        "--all",
        action="store_true",
        help="list every matched record, not only those that differ",
    )
    compare.set_defaults(parser=compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return its exit code."""
    args = _parser().parse_args(argv)
    if args.files and not (args.a or args.b) and len(args.files) == 2:
        a, b = args.files[:1], args.files[1:]
    elif not args.files and args.a and args.b:
        a, b = args.a, args.b
    else:
        args.parser.error("give two files, A B, or the files of both --a and --b")
    try:
        found = compare_files(
            a,
            b,
            rtol=args.rtol,
            atol=args.atol,
            partial=args.partial,
            file_names=args.file_names,
        )
        print(found.report(show_all=args.all))
    except Exception as exc:  # an uncaught one would exit 1, which means "differs"
        print(f"could not compare: {exc}", file=sys.stderr)
        return 2
    return 0 if found.same else 1


if __name__ == "__main__":
    raise SystemExit(main())
