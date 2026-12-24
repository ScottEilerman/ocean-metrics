"""Two runs compared, for ``check:`` pages: their files and their namelists.

:func:`equal_files` counts the variables that are not equal to the last bit;
:func:`namelists` counts the namelist keys that differ and may not. See "Two runs
compared" in ``docs/guide/checks.md``.
"""

from __future__ import annotations

import contextlib
import glob
import io
import itertools
import math
import numbers
import re
import string
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ocean_metrics.build import _require_whole
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.river_checks import _DAMAGED, _Files, _label, _same_file

__all__ = ["equal_files", "namelists"]

_BLOCK_BYTES = 16 * 2**20  # what one read of one variable of one file holds, at most
_PIECE = 2**20  # cells of a block whose differences are sized at once
_NAMED = 5  # variables a message names
_LONG = 60  # characters beyond which a message does not write out a list
_TIME = "ocean_time"


def _count_record(
    check: str, source: str, count: int, message: str, problems: list[str], **where: Any
) -> CheckRecord:
    """Return a count for a limits file, never a count of 0 where a part went unread."""
    fields: dict[str, Any] = {"value": count, **where}
    if problems and not count:
        message = f"could not evaluate: {'; '.join(problems)}"
        fields = {"level": UNEVALUATED, "cause": FAULT}
    return CheckRecord(
        id=check, source=source, quantity="(all)", message=message, **fields
    )


def _info_record(
    check: str, source: str, value: int, message: str, problems: list[str]
) -> CheckRecord:
    """Return what was compared: ``info``, or ``unevaluated`` with what was not."""
    fields: dict[str, Any] = {"level": "info"}
    if problems:
        message += f"; could not evaluate: {'; '.join(problems)}"
        fields = {"level": UNEVALUATED, "cause": FAULT}
    return CheckRecord(
        id=check,
        source=source,
        quantity="(all)",
        value=value,
        message=message,
        **fields,
    )


def _names(argument: str, value: Sequence[str]) -> list[str]:
    if isinstance(value, str):
        raise ValueError(f"{argument}: give a list of names, not one name")
    return [str(name) for name in value]


# -- files equal to the last bit ----------------------------------------------------------


@dataclass
class _Compared:
    """What the pairs compared so far hold."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)  # every variable name of every file


def _paired_files(spec: _Files, problems: list[str]) -> list[Path] | None:
    """Return the files of one side, or ``None`` if an entry has none to pair."""
    paths: list[Path] = []
    complete = True
    for item in [spec] if isinstance(spec, str | Path) else list(spec):
        path = Path(item).expanduser()
        if path.is_dir():
            found = list(path.glob("*.nc"))
        elif path.exists() or not glob.has_magic(str(path)):
            found = [path]  # a missing file keeps its place, and fails to be read
        else:
            found = [Path(p) for p in glob.glob(str(path), recursive=True)]
        if not found:
            problems.append(f"no file is in, or matches, {str(item)!r}")
            complete = False
        paths += sorted(found, key=lambda p: (p.name, str(p)))
    return paths if complete else None


@contextlib.contextmanager
def _dataset(path: Path) -> Iterator[Any]:
    """Open a netCDF file to read its values as stored, raising if it is not whole."""
    import netCDF4

    if not path.is_file():
        raise ValueError(f"there is no file {str(path)!r}")
    _require_whole(path, "file")
    cache = netCDF4.get_chunk_cache()
    netCDF4.set_chunk_cache(0, 1)  # else every variable keeps its own until the close
    try:
        ds = netCDF4.Dataset(path)
    except OSError as exc:
        raise ValueError(f"file {str(path)!r} cannot be read: {exc}") from exc
    finally:
        netCDF4.set_chunk_cache(*cache)
    with ds:
        if ds.groups:
            raise ValueError(f"file {str(path)!r} holds groups, which are not read")
        ds.set_auto_maskandscale(False)
        ds.set_auto_chartostring(False)
        yield ds


def _record_dimension(ds: Any, path: Path) -> str:
    """Return the dimension that counts a file's records."""
    unlimited = [n for n, d in ds.dimensions.items() if d.isunlimited()]
    of_time = ds.variables[_TIME].dimensions if _TIME in ds.variables else ()
    if len(unlimited) == 1:
        found = unlimited[0]
    elif len(of_time) == 1 and (not unlimited or of_time[0] in unlimited):
        found = of_time[0]
    else:
        raise ValueError(f"{str(path)!r} has no one record dimension")
    if not len(ds.dimensions[found]):
        raise ValueError(f"{str(path)!r} has no record")
    return found


def _selection(variable: Any, record: str | None) -> tuple[list[int], list[int]]:
    """Return ``(start, shape)`` of what is compared: all, or the last record."""
    start, shape = [0] * variable.ndim, list(variable.shape)
    for axis, name in enumerate(variable.dimensions):
        if name == record:
            start[axis], shape[axis] = shape[axis] - 1, 1
    return start, shape


def _times(ds: Any, record: str | None) -> np.ndarray:
    variable = ds.variables[_TIME]
    start, shape = _selection(variable, record)
    index = tuple(slice(a, a + n) for a, n in zip(start, shape))
    return np.ravel(variable[index or ...])


def _say_times(times: np.ndarray) -> str:
    shown = [repr(t) for t in times.tolist()]
    if len(shown) > 4:
        return f"{len(shown)} values from {shown[0]} to {shown[-1]}"
    return ", ".join(shown) or "none"


def _type(variable: Any) -> str:
    """Return the type of a variable's values, or raise if they cannot be compared."""
    import netCDF4

    if variable.dtype is str:
        return "string"
    if isinstance(variable.datatype, netCDF4.VLType | netCDF4.CompoundType):
        raise ValueError(f"{variable.name} has a type that cannot be compared")
    return str(np.dtype(variable.dtype).newbyteorder("="))


def _chunks(variable: Any) -> list[int]:
    chunking = variable.chunking()
    return chunking if isinstance(chunking, list) else [1] * variable.ndim


def _block(shape: list[int], chunk: list[int], itemsize: int) -> list[int]:
    """Return the shape of one read: whole chunks, grown from the last dimension."""
    budget = max(1, _BLOCK_BYTES // itemsize)
    if math.prod(chunk) > budget:  # a chunk too large for one read is read in parts
        chunk = [1] * len(chunk)
    block = [max(1, min(c, n)) for c, n in zip(chunk, shape)]
    for i in reversed(range(len(shape))):
        room = budget // (math.prod(block) // block[i])
        block[i] = min(shape[i], max(block[i], room - room % max(1, chunk[i])))
        if block[i] < shape[i]:
            break
    return block


def _parts(
    shape: list[int], chunk: list[int], itemsize: int
) -> Iterator[tuple[tuple[int, ...], list[int]]]:
    """Yield ``(origin, size)`` of each read of a variable.

    A chunk that is too large for one read is finished before the next is begun, so
    that the one chunk a variable's cache holds is decompressed once.
    """
    tile = list(shape)
    if math.prod(chunk) * itemsize > _BLOCK_BYTES:
        tile = [max(1, min(c, n)) for c, n in zip(chunk, shape)]
    for corner in itertools.product(*map(range, [0] * len(shape), shape, tile)):
        inside = [min(t, n - c) for t, n, c in zip(tile, shape, corner)]
        block = _block(inside, chunk, itemsize)
        for offset in itertools.product(*map(range, [0] * len(shape), inside, block)):
            origin = tuple(c + o for c, o in zip(corner, offset))
            yield origin, [min(b, n - o) for o, n, b in zip(offset, inside, block)]


@contextlib.contextmanager
def _one_chunk_cached(variable: Any, itemsize: int) -> Iterator[None]:
    """Let a variable whose chunk is larger than a read keep one chunk meanwhile."""
    chunk = variable.chunking()
    size = math.prod(chunk) * itemsize if isinstance(chunk, list) else 0
    if size <= _BLOCK_BYTES:
        yield
        return
    variable.set_var_chunk_cache(size, 1)
    try:
        yield
    finally:
        variable.set_var_chunk_cache(0, 1)


def _magnitudes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``|a - b|`` of cells that differ, ``inf`` where only one is a NaN."""
    if a.dtype.kind == "f":
        x, y = a.astype("f8"), b.astype("f8")
        with np.errstate(invalid="ignore", over="ignore"):
            found = np.abs(x - y)
        found[np.isnan(x) ^ np.isnan(y)] = np.inf
        return found
    if a.dtype.kind in "iu":  # in uint64, larger less smaller cannot wrap
        return np.maximum(a, b).astype("u8") - np.minimum(a, b).astype("u8")
    return np.full(a.shape, np.nan)  # characters have none


def _compare_variable(
    one: Any, other: Any, record: tuple[str | None, str | None]
) -> dict[str, Any]:
    """Return a variable's row of the table."""
    start, shape = _selection(one, record[0])
    other_start, other_shape = _selection(other, record[1])
    if (kind := _type(one)) != (theirs := _type(other)):
        raise ValueError(f"{one.name} is {kind} in one and {theirs} in the other")
    if shape != other_shape:
        raise ValueError(f"{one.name} has shape {shape} and {other_shape}")
    if one.dimensions != other.dimensions:
        raise ValueError(
            f"{one.name} has the dimensions {one.dimensions} and {other.dimensions}"
        )
    if not math.prod(shape):
        raise ValueError(f"{one.name} holds no value")
    text = kind == "string"
    itemsize = 8 if text else one.dtype.itemsize
    differ = cells = 0
    largest = math.nan
    first: tuple[int, ...] | None = None
    at: tuple[int, ...] | None = None
    chunk = [max(a, b) for a, b in zip(_chunks(one), _chunks(other))]
    for origin, size in _parts(shape, chunk, itemsize):
        a, b = (
            v[tuple(slice(s + o, s + o + n) for s, o, n in zip(at0, origin, size))
              or ...]
            for v, at0 in ((one, start), (other, other_start))
        )  # fmt: skip
        if text:
            a, b = np.asarray(a, object), np.asarray(b, object)
            unequal = np.asarray(a != b)
        else:
            native = one.dtype.newbyteorder("=")
            a = np.asarray(a).astype(native, order="C", copy=False)
            b = np.asarray(b).astype(native, order="C", copy=False)
            bits = f"u{itemsize}"
            unequal = np.asarray(a.view(bits) != b.view(bits))
        cells += unequal.size
        # a piece at a time: a block can differ in every cell
        for piece in range(0, unequal.size, _PIECE):
            flat = piece + np.flatnonzero(unequal.flat[piece : piece + _PIECE])
            if not flat.size:
                continue
            differ += flat.size

            def index(k: int) -> tuple[int, ...]:
                inside = np.unravel_index(flat[k], tuple(size))
                return tuple(int(s + o + i) for s, o, i in zip(start, origin, inside))

            if first is None:
                first = index(0)
            if text:
                continue  # text has no size of difference
            found = _magnitudes(a.reshape(-1)[flat], b.reshape(-1)[flat])
            if not np.all(np.isnan(found)):
                k = int(np.nanargmax(found))
                if math.isnan(largest) or found[k] > largest:
                    largest, at = float(found[k]), index(k)
    place = at or first
    where = {} if place is None else dict(zip(one.dimensions, place))
    row = {
        "variable": one.name,
        "cells": cells,
        "differ": differ,
        "largest": largest if differ else 0.0,
        "where": where,
    }
    return row


def _compare_pair(
    number: int,
    path: Path,
    reference: Path,
    skip: list[str],
    record: str,
    found: _Compared,
) -> None:
    pair = f"{path} against {reference}"
    if _same_file(path, reference):
        raise ValueError(f"{str(path)!r} is the same file on both sides")
    with _dataset(path) as one, _dataset(reference) as other:
        found.seen |= {*one.variables, *other.variables}
        last: tuple[str | None, str | None] = (None, None)
        if record == "last":
            last = (
                _record_dimension(one, path),
                _record_dimension(other, reference),
            )
        if _TIME in one.variables and _TIME in other.variables:
            here, there = _times(one, last[0]), _times(other, last[1])
            if not np.array_equal(here, there, equal_nan=here.dtype.kind == "f"):
                raise ValueError(
                    f"{pair}: another model time, {_TIME} {_say_times(here)} against "
                    f"{_say_times(there)}"
                )
        for name in dict.fromkeys([*one.variables, *other.variables]):
            if name in skip:
                continue
            missing = [
                p
                for p, ds in ((path, one), (reference, other))
                if name not in ds.variables
            ]
            if missing:
                found.problems.append(f"{pair}: {missing[0]} has no {name}")
                continue
            try:
                a, b = one.variables[name], other.variables[name]
                size = 8 if a.dtype is str else a.dtype.itemsize
                with _one_chunk_cached(a, size), _one_chunk_cached(b, size):
                    row = _compare_variable(a, b, last)
            except _DAMAGED as exc:  # what was found before it is kept
                found.problems.append(f"{pair}: {name}: {exc}")
                continue
            found.rows.append(
                {"pair": number, "file": str(path), "reference": str(reference), **row}
            )


def equal_files(
    files: _Files,
    reference: _Files,
    *,
    skip: Sequence[str] = (),
    record: str = "all",
) -> CheckResult:
    """Count the variables of netCDF files that are not equal to the last bit.

    Every variable, time variables included, is compared as it is stored, without
    masking or scaling: a NaN equals the same NaN, and -0.0 is not 0.0. Attributes are
    not compared. One block of one variable is read at a time.

    Parameters
    ----------
    files, reference
        Each a file, a folder (its ``*.nc``), a glob pattern, or a list of them. The
        files of each entry are sorted by name, and the two sides are paired in order.
    skip
        Names of variables that are left out, such as a counter of how a run was cut.
    record
        ``"all"``, or ``"last"`` to compare only the last record of each file along its
        record dimension, and all of a variable without that dimension.

    Returns
    -------
    CheckResult
        ``equal_files.differ``, the number of variables that differ, over all pairs,
        with no level, so a limits file decides it. ``equal_files.compared``, ``info``:
        the number of variables compared. Both are ``unevaluated``, cause ``fault``,
        when nothing was compared. When only a part could not be compared (a file
        missing or unreadable, a variable that only one side has or that holds no
        value, another shape, type or model time), ``.compared`` says so as
        ``unevaluated``, and ``.differ`` is too unless it found a difference. The table
        has a row for each pair and variable.
    """
    if record not in ("all", "last"):
        raise ValueError(f"record: 'all' or 'last', not {record!r}")
    skip = _names("skip", skip)
    source = f"{_label(files)} against {_label(reference)}"
    found = _Compared()
    one = _paired_files(files, found.problems)
    other = _paired_files(reference, found.problems)
    pairs = 0
    if one is not None and other is not None:
        if len(one) != len(other):
            found.problems.append(
                f"{len(one)} file(s) and {len(other)} reference file(s) cannot be paired"
            )
        else:
            for number, (path, against) in enumerate(zip(one, other), start=1):
                try:
                    _compare_pair(number, path, against, skip, record, found)
                    pairs += 1
                except _DAMAGED as exc:
                    found.problems.append(str(exc))
    if found.seen:
        if unknown := [name for name in skip if name not in found.seen]:
            found.problems.append(f"skip: no file has {', '.join(unknown)}")
    values = sum(row["cells"] for row in found.rows)
    if not values:
        found.problems.append("nothing was compared")

    differing = [row for row in found.rows if row["differ"]]
    named = "; ".join(
        f"{row['variable']} ({row['file']} against {row['reference']}): "
        f"{row['differ']} of {row['cells']} cell(s), largest difference "
        f"{row['largest']:g}"
        for row in differing[:_NAMED]
    )
    if len(differing) > _NAMED:
        named += f"; and {len(differing) - _NAMED} more"
    message = f"{len(differing)} variable(s) differ" + (f": {named}" if named else "")
    compared = (
        f"{pairs} pair(s), {len(found.rows)} variable(s) and {values} value(s) "
        f"compared{', the last record of each file' if record == 'last' else ''}; "
        f"skipped: {', '.join(skip) or 'nothing'}"
    )
    differ = _count_record(
        "equal_files.differ",
        source,
        len(differing),
        message,
        found.problems,
        **({"where": differing[0]["where"]} if differing else {}),
    )
    records = [
        differ,
        _info_record(
            "equal_files.compared",
            source,
            len(found.rows),
            compared,
            found.problems,
        ),
    ]
    table = None
    if found.rows:
        for row in found.rows:
            row["where"] = ", ".join(f"{d}={i}" for d, i in row["where"].items())
        table = pd.DataFrame(found.rows).set_index(["pair", "variable"])
    return CheckResult(records, table)


# -- namelists equal but for what may differ ----------------------------------------------


class _Absent:
    def __repr__(self) -> str:
        return "absent"


_ABSENT = _Absent()


@dataclass(frozen=True)
class _From:
    """An array given from another element than the first."""

    start: tuple[int | None, ...]
    values: Any


def _parser() -> Any:
    try:
        import f90nml
        import f90nml.scanner
    except ImportError as exc:
        raise ImportError(
            "comparing namelists needs the 'f90nml' package -- install it with "
            '`conda install -c conda-forge f90nml` or `pip install "ocean-metrics'
            '[namelists]"`.'
        ) from exc
    return f90nml


_NAME = re.compile(r"[A-Za-z_]\w*\Z")
_ELEMENT = re.compile(r"\d+(,\d+)*\Z")
# a number with a kind suffix, of which the parser reads 1_8 as 18
_KIND = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eEdD][+-]?\d+)?_\w+\Z")


def _check_assignments(group: str, body: list[str]) -> None:
    """Raise if a group's tokens assign a value twice, or hold what is not assigned.

    The parser keeps the last of two values, and drops some text without a word.
    """
    if kinds := [token for token in body if _KIND.match(token)]:
        raise ValueError(
            f"group {group} has a number with a kind suffix, {kinds[0]}, which the "
            "parser misreads"
        )
    targets = []  # (first token, name, subscripts)
    for eq in (i for i, token in enumerate(body) if token == "="):
        j, names, subscripts = eq - 1, [], []
        while True:
            subscript = None
            if j >= 0 and body[j] == ")":
                opening = next((k for k in range(j, -1, -1) if body[k] == "("), 0)
                subscript = "".join(body[opening + 1 : j])
                j = opening - 1
            if j < 0 or not _NAME.match(body[j]):
                raise ValueError(f"group {group} has an '=' without a name before it")
            names.insert(0, body[j].lower())
            subscripts.insert(0, subscript)
            if j and body[j - 1] == "%":
                j -= 2
                continue
            break
        targets.append((j, "%".join(names), tuple(subscripts)))
    leading = body[: targets[0][0] if targets else len(body)]
    if any(token != "," for token in leading):
        raise ValueError(f"group {group} holds {' '.join(leading)!r} with no '='")
    given: dict[str, list[tuple[str | None, ...]]] = {}
    for _, name, subscripts in targets:
        given.setdefault(name, []).append(subscripts)
    for name, assigned in given.items():
        if len(assigned) == 1:
            continue
        # twice is sound only to single elements that are not the same one (the
        # parser warns of a second value given to one element)
        places = set()
        for subscripts in assigned:
            parts = [s for s in subscripts if s is not None]
            if not (parts and all(map(_ELEMENT.match, parts))):
                raise ValueError(f"{group}.{name} is given more than once")
            places.add(tuple(s and tuple(map(int, s.split(","))) for s in subscripts))
        if len(places) != len(assigned):
            raise ValueError(f"{group}.{name} is given more than once")


def _check_groups(tokens: list[str]) -> list[str]:
    """Return the groups of a namelist file, raising what the parser would pass over."""
    groups: list[str] = []
    group: str | None = None
    body: list[str] = []
    stream = iter(tokens)
    for token in stream:
        if token in ("&", "$"):
            name = next(stream, "").lower()
            if name == "end" and group is not None:
                _check_assignments(group, body)
                group = None
            elif group is not None:
                raise ValueError(f"group {group} is not ended before the next one")
            elif name != "end":
                if name in groups:
                    raise ValueError(f"group {name} is given more than once")
                groups.append(name)
                group, body = name, []
        elif group is not None:
            if token == "/":
                _check_assignments(group, body)
                group = None
            else:
                body.append(token)
    if group is not None:
        raise ValueError(f"group {group} is not ended")
    return groups


def _flatten(prefix: str, group: Mapping[str, Any], out: dict[str, Any]) -> None:
    starts = getattr(group, "start_index", {})
    for key, value in group.items():
        name = f"{prefix}{key.lower()}"
        start = starts.get(key)
        if isinstance(value, Mapping):
            _flatten(f"{name}%", value, out)
        elif isinstance(value, list) and any(isinstance(v, Mapping) for v in value):
            first = start[0] if start and start[0] is not None else 1
            for i, item in enumerate(value, start=first):
                if isinstance(item, Mapping):
                    _flatten(f"{name}({i})%", item, out)
        elif start and any(i not in (None, 1) for i in start):
            out[name] = _From(tuple(start), value)
        else:
            out[name] = value


def _read_namelist(path: Path, f90nml: Any) -> tuple[list[str], dict[str, Any]]:
    """Return ``(groups, {group.key: value})`` of a file."""
    text = path.read_text(encoding="utf-8")
    try:
        with (
            contextlib.redirect_stdout(io.StringIO()),  # the scanner prints on error
            warnings.catch_warnings(),
        ):
            # the parser only warns that it drops a value, as of x(1) = 1, 2
            warnings.simplefilter("error", UserWarning)
            tokens = [
                t
                for t in f90nml.scanner.scan(text.splitlines(True))
                if t and t[0] not in string.whitespace + "!#"
            ]
            parsed = f90nml.reads(text)
    except Exception as exc:  # the parser raises AssertionError, KeyError and others
        raise ValueError(f"cannot be parsed: {type(exc).__name__}: {exc}") from exc
    groups = _check_groups(tokens)
    if not groups:
        raise ValueError("holds no namelist group")
    if set(groups) != {name.lower() for name in parsed}:
        raise ValueError("cannot be parsed: a group of the file was not read")
    values: dict[str, Any] = {}
    for name in parsed:
        _flatten(f"{name.lower()}.", parsed[name], values)
    return groups, values


def _equal(a: Any, b: Any) -> bool:
    if a is _ABSENT or b is _ABSENT:
        return a is b
    if isinstance(a, _From) or isinstance(b, _From):
        return (
            isinstance(a, _From)
            and isinstance(b, _From)
            and a.start == b.start
            and _equal(a.values, b.values)
        )
    if isinstance(a, list) or isinstance(b, list):
        a = a if isinstance(a, list) else [a]
        b = b if isinstance(b, list) else [b]
        return len(a) == len(b) and all(map(_equal, a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, numbers.Number) and isinstance(b, numbers.Number):
        return a == b or (a != a and b != b)
    return type(a) is type(b) and a == b


def _show(value: Any) -> str:
    """Return a value as a namelist writes it, text in quotes."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, _From):
        start = ",".join(map(str, value.start))
        return f"from element {start}: {_show(value.values)}"
    if isinstance(value, list):
        return f"[{', '.join(map(_show, value))}]"
    return repr(value)


def _say_values(values: Mapping[str, Any]) -> str:
    """Return ``label=value, ...`` for a message, a long list by where it first differs."""
    longest = max(
        (len(v) for v in values.values() if isinstance(v, list)),
        default=0,
    )
    base = next(iter(values.values()))
    at = None
    if any(isinstance(v, list) and len(_show(v)) > _LONG for v in values.values()):
        at = next(
            (
                i
                for i in range(longest)
                if len(
                    {
                        _show(v[i]) if isinstance(v, list) and i < len(v) else "none"
                        for v in (base, *values.values())
                    }
                )
                > 1
            ),
            0,
        )

    def one(value: Any) -> str:
        if at is None or not isinstance(value, list):
            return _show(value)
        element = _show(value[at]) if at < len(value) else "none"
        return f"{len(value)} values, element {at + 1} is {element}"

    return ", ".join(f"{label}={one(value)}" for label, value in values.items())


def _expected_values(
    expected: Mapping[str, Mapping[str, Any]], labels: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Return ``{label: {group.key: value}}``; a label's own entry overrides ``"*"``."""
    if not isinstance(expected, Mapping) or not all(
        isinstance(v, Mapping) and v for v in expected.values()
    ):
        raise ValueError("expected: give {label: {group.key: value}}, or '*' for all")
    if not expected:
        raise ValueError("expected: holds nothing")
    if unknown := [k for k in expected if k != "*" and k not in labels]:
        raise ValueError(f"expected: no file has the label {', '.join(unknown)}")
    return {
        label: {
            str(key).lower(): value
            for part in ("*", label)
            for key, value in expected.get(part, {}).items()
        }
        for label in labels
    }


def namelists(
    files: Mapping[str, str | Path],
    *,
    may_differ: Sequence[str] = (),
    must_agree: Sequence[str] = (),
    expected: Mapping[str, Mapping[str, Any]] | None = None,
) -> CheckResult:
    """Count the keys of Fortran namelist files that differ and may not.

    Keys are named ``group.key``, without regard to case. A key or group that one file
    lacks is a difference. Numbers are equal by value (``86400`` and ``86400.0``), text
    exactly, logicals as logicals, and lists by length and element.

    Parameters
    ----------
    files
        ``{label: path}``, two or more; the first is the one the others are compared
        with.
    may_differ
        Names or patterns (``forcing_files.*``) whose difference is allowed.
    must_agree
        Names that every file must have and that must be equal, also where a pattern of
        ``may_differ`` covers them.
    expected
        ``{label: {group.key: value}}``, with ``"*"`` for every file: the file must have
        that value. A label's own entry overrides that of ``"*"``.

    Returns
    -------
    CheckResult
        ``namelists.differ``, the number of keys that differ and are not allowed to,
        and, with ``expected``, ``namelists.not_expected``, the number of expected
        values not met. Neither has a level, so a limits file decides it.
        ``namelists.compared``, ``info``: the number of keys compared, with the allowed
        differences. A file that is missing or cannot be read, fewer than two files,
        and a name of ``must_agree`` or ``expected`` that no file has make
        ``.compared`` ``unevaluated``, cause ``fault``, and so every count of 0. The
        table has a row for each key that differs.
    """
    if not isinstance(files, Mapping):
        raise ValueError("files: give {label: path}")
    labels = [str(label) for label in files]
    if taken := [label for label in labels if label in ("key", "allowed")]:
        raise ValueError(f"files: {taken[0]!r} is a column of the table, not a label")
    patterns = [p.lower() for p in _names("may_differ", may_differ)]
    required = [n.lower() for n in _names("must_agree", must_agree)]
    if wild := [n for n in required if glob.has_magic(n)]:
        raise ValueError(f"must_agree: takes names, not patterns such as {wild[0]!r}")
    wanted = None if expected is None else _expected_values(expected, labels)
    f90nml = _parser()

    paths = {str(label): Path(path).expanduser() for label, path in files.items()}
    source = ", ".join(f"{label}: {path}" for label, path in paths.items())
    problems: list[str] = []
    read: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[str]] = {}
    for label, path in paths.items():
        if any(_same_file(path, paths[other]) for other in read):
            problems.append(f"{label}: {path} is the file of another label too")
            continue
        try:
            groups[label], read[label] = _read_namelist(path, f90nml)
        except (OSError, ValueError) as exc:
            problems.append(f"{label}: {str(path)!r}: {exc}")
    if len(paths) < 2:
        problems.append("fewer than two files were given")

    base = labels[0] if labels else None
    compared = base in read and len(read) > 1
    if not compared:
        problems.append("nothing was compared")
    names = list(dict.fromkeys(k for values in read.values() for k in values))
    # an empty group has no key to show that a file lacks it
    keyed = {name.partition(".")[0] for name in names}
    empty = [g for found in groups.values() for g in found if g not in keyed]
    values = {
        label: found | {g: "(empty group)" for g in empty if g in groups[label]}
        for label, found in read.items()
    }
    names += dict.fromkeys(empty)
    if read and (unknown := [n for n in required if n not in names]):
        problems.append(f"must_agree: no file has {', '.join(unknown)}")

    def matches(name: str, pattern: str) -> bool:
        return fnmatchcase(name if "." in name else f"{name}.", pattern)

    rows, refused, allowed = [], [], []
    for name in names if compared else []:
        by_label = {label: found.get(name, _ABSENT) for label, found in values.items()}
        if all(_equal(by_label[base], v) for v in by_label.values()):
            continue
        may = name not in required and any(matches(name, p) for p in patterns)
        (allowed if may else refused).append(f"{name}: {_say_values(by_label)}")
        shown = {label: "not read" for label in labels}
        shown |= {
            label: "absent" if v is _ABSENT else _show(v)
            for label, v in by_label.items()
        }
        rows.append({"key": name, **shown, "allowed": may})

    unmet: list[str] = []
    checked = 0
    if wanted is not None:
        for name in dict.fromkeys(k for keys in wanted.values() for k in keys):
            if read and name not in names:
                problems.append(f"expected: no file has {name}")
        for label, found in read.items():
            for name, value in wanted[label].items():
                if name not in names:
                    continue
                checked += 1
                have = found.get(name, _ABSENT)
                if not _equal(have, value):
                    said = "absent" if have is _ABSENT else _show(have)
                    unmet.append(f"{label}: {name} is {said}, not {_show(value)}")

    total = len(names) if compared else 0
    message = f"{total} key(s) of {len(read)} file(s) compared"
    message += f"; allowed differences: {'; '.join(allowed) or 'none'}"
    if compared:
        if idle := [p for p in patterns if not any(matches(n, p) for n in names)]:
            message += f"; may_differ patterns that match nothing: {', '.join(idle)}"

    records = [
        _count_record(
            "namelists.differ",
            source,
            len(refused),
            f"{len(refused)} key(s) differ that may not"
            + (f": {'; '.join(refused)}" if refused else ""),
            problems,
        )
    ]
    if wanted is not None:
        records.append(
            _count_record(
                "namelists.not_expected",
                source,
                len(unmet),
                f"{len(unmet)} of {checked} expected value(s) not met"
                + (f": {'; '.join(unmet)}" if unmet else ""),
                problems,
            )
        )
    records.append(_info_record("namelists.compared", source, total, message, problems))
    table = pd.DataFrame(rows).set_index("key") if rows else None
    return CheckResult(records, table)
