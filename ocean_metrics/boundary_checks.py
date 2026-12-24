"""Empty points in open-boundary files, for ``check:`` pages.

The regridding that makes a ROMS boundary file can leave a point of an edge without
weights: its whole column is then zero or NaN in every record. A model takes such a
column in the water as water without salt. :func:`empty_points` finds these points.
See "Empty points in boundary files" in ``docs/guide/checks.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ocean_metrics.build import _BOUNDARY_SIDES, _open_whole, _resolve_files
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.river_checks import _DAMAGED, _Files, _label

__all__ = ["empty_points"]

_VELOCITIES = ("u", "v", "w")
_NAMED = 5  # points a message names


@dataclass(frozen=True)
class _Edge:
    wet: np.ndarray
    lon: np.ndarray
    lat: np.ndarray


@dataclass
class _Found:
    """What the files read so far hold of one tracer on one side."""

    empty: np.ndarray  # points empty in at least one file
    files: int = 0  # files that hold the field
    # by kind, "wet" or "land": how many files have an empty point, and the first
    with_empty: dict[str, int] = field(default_factory=dict)
    first: dict[str, Path] = field(default_factory=dict)

    def add(self, path: Path, empty: np.ndarray, wet: np.ndarray) -> None:
        self.files += 1
        self.empty |= empty
        for kind, cells in (("wet", wet), ("land", ~wet)):
            if (empty & cells).any():
                self.with_empty[kind] = self.with_empty.get(kind, 0) + 1
                self.first.setdefault(kind, path)


def _read_edges(grid: str | Path) -> dict[str, _Edge]:
    """Return the four edges of a grid, raising one of ``_DAMAGED`` if it has none."""
    names = ("mask_rho", "lon_rho", "lat_rho")
    with _open_whole(grid, "grid file", decode_times=False) as ds:
        if missing := [n for n in names if n not in ds.variables]:
            raise ValueError(f"it has no {missing}")
        mask, lon, lat = (np.asarray(ds[n].values) for n in names)
    if mask.ndim != 2 or not mask.shape == lon.shape == lat.shape:
        raise ValueError(f"{list(names)} are not of one 2-D shape")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("mask_rho must hold only 0 and 1")
    edges = {}
    for side, (along, _, index) in _BOUNDARY_SIDES.items():
        cells = (index, slice(None)) if along == "xi_rho" else (slice(None), index)
        edges[side] = _Edge(mask[cells] == 1, lon[cells], lat[cells])
    return edges


class _FileError(Exception):
    """Why a boundary file cannot be judged."""


def _read_file(
    path: Path, edges: dict[str, _Edge], zero_is_a_value: frozenset[str]
) -> tuple[dict[tuple[str, str], np.ndarray], set[str]]:
    """Return ``{(side, tracer): empty points}`` of a file, and the sides it has.

    A file has a side if any of its variables ends in it, whatever the variable.
    """
    try:
        ds = _open_whole(path, "boundary file", decode_times=False, cache=False)
    except _DAMAGED as exc:
        raise _FileError(f"cannot be read: {exc}") from exc
    with ds:
        sides, fields = set(), {}
        for name, variable in ds.data_vars.items():
            tracer, _, side = str(name).rpartition("_")
            if not tracer or side not in _BOUNDARY_SIDES:
                continue
            sides.add(side)
            along = _BOUNDARY_SIDES[side][0]
            if tracer in _VELOCITIES:
                continue
            if not {"s_rho", along} <= set(variable.dims):
                if variable.ndim < 3:
                    continue
                # a tracer that would otherwise go unseen
                raise _FileError(f"{name} has {variable.dims}, not s_rho and {along}")
            if variable.dtype.kind not in "fiu":
                raise _FileError(f"{name} holds no numbers")
            here, there = variable.sizes[along], edges[side].wet.size
            if here != there:
                raise _FileError(
                    f"{name} has {here} points along {along} and the grid's {side} "
                    f"edge {there}"
                )
            if not variable.size:
                raise _FileError(f"{name} holds no value")
            fields[side, tracer] = variable
        if not fields:
            raise _FileError("holds no tracer field on any side")
        empty = {}
        for (side, tracer), variable in fields.items():
            try:
                values = variable.transpose(..., _BOUNDARY_SIDES[side][0]).values
            except _DAMAGED as exc:
                raise _FileError(f"cannot be read: {exc}") from exc
            nothing = np.isnan(values)  # a declared fill is read as NaN
            if tracer not in zero_is_a_value:
                nothing |= values == 0
            empty[side, tracer] = nothing.all(axis=tuple(range(values.ndim - 1)))
    return empty, sides


def _count_record(
    kind: str, side: str, tracer: str, found: _Found, edge: _Edge, source: str
) -> CheckRecord:
    cells = edge.wet if kind == "wet" else ~edge.wet
    points = np.flatnonzero(found.empty & cells)
    where: dict[str, Any] = {}
    if kind == "wet" and not cells.any():
        message = f"the {side} edge is all land: it has no wet point"
    elif not points.size:
        message = (
            f"no {kind} point of the {side} edge is empty in any of the "
            f"{found.files} file(s) that hold {tracer}_{side}"
        )
    else:
        named = ", ".join(
            f"{i} (lon {edge.lon[i]:g}, lat {edge.lat[i]:g})" for i in points[:_NAMED]
        )
        more = points.size - _NAMED
        message = (
            f"{points.size} {kind} point(s) of the {side} edge are empty, in "
            f"{found.with_empty[kind]} of {found.files} file(s), first in "
            f"{found.first[kind]}; index along the edge, from 0: {named}"
            + (f", and {more} more" if more > 0 else "")
        )
        where = {"lon": edge.lon[points[0]], "lat": edge.lat[points[0]]}
    return CheckRecord(
        id=f"boundary.empty_{kind}.{side}",
        source=source,
        quantity=tracer,
        value=points.size,
        where=where,
        message=message,
    )


def empty_points(
    grid: str | Path,
    files: _Files,
    *,
    zero_is_a_value: Sequence[str] = (),
) -> CheckResult:
    """Find the points of open-boundary tracer fields that hold nothing.

    The fields are the variables ``<tracer>_<side>`` (side ``south``, ``north``,
    ``west`` or ``east``) with the dimensions ``s_rho`` and the edge's ``xi_rho`` or
    ``eta_rho``; velocities (``u``, ``v``, ``w``) and 2-D fields are not looked at. A
    point is empty in a file when every value of its column, at every depth and in every
    record, is zero, NaN or the variable's declared fill. One variable of one file is
    read at a time.

    Parameters
    ----------
    grid
        Path of the ROMS grid file (``mask_rho``, ``lon_rho``, ``lat_rho``).
    files
        The boundary files: a path, a glob pattern, or a list of them. A file named
        twice is read once.
    zero_is_a_value
        Tracers for which zero is a value like any other: only NaN and the fill count.

    Returns
    -------
    CheckResult
        For each side and tracer, with the tracer as the quantity:

        * ``boundary.empty_wet.<side>``: the number of wet points of the edge that are
          empty in at least one file;
        * ``boundary.empty_land.<side>``: the same for land points.

        They have no level, so the limits file decides it. A file that holds a side
        but not a tracer it holds on another side adds both, ``unevaluated`` with the
        cause ``fault``, beside the counts of the other files.

        ``boundary.files`` (quantity ``(all)``) is the number of files read, ``info``.
        It is ``unevaluated``, cause ``fault``, naming each, when a pattern matches no
        file, a file is missing, empty, cut short or has no tracer field, an edge's
        length is not the grid's, or a field of three or more dimensions is not on
        those two or holds no numbers; nothing of such a file is counted. A grid that
        cannot be read gives this record alone. The table has a row for each side and
        tracer.
    """
    if isinstance(zero_is_a_value, str):
        raise ValueError("zero_is_a_value: give a list of tracer names, not one name")
    zero_is_a_value = frozenset(zero_is_a_value)
    source = _label(files)

    def files_record(message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id="boundary.files",
            source=source,
            quantity="(all)",
            message=message,
            **fields,
        )

    fault = {"level": UNEVALUATED, "cause": FAULT}
    try:
        edges = _read_edges(grid)
    except _DAMAGED as exc:
        reason = f"grid file {str(grid)!r} cannot be used: {exc}"
        return CheckResult([files_record(reason, **fault)])

    specs = [files] if isinstance(files, str | Path) else list(files)
    paths: dict[Path, Path] = {}
    problems = [] if specs else ["no file was given"]
    for spec in specs:
        matched = _resolve_files(spec, None)
        if not matched:
            problems.append(f"there is no file {str(spec)!r}")
        for path in matched:
            paths.setdefault(path.resolve(), path)

    found: dict[tuple[str, str], _Found] = {}
    lacking: dict[tuple[str, str], list[Path]] = {}
    read = 0
    for path in paths.values():
        try:
            empty, sides = _read_file(path, edges, zero_is_a_value)
        except _FileError as exc:
            problems.append(f"{str(path)!r} {exc}")
            continue
        read += 1
        for (side, tracer), points in empty.items():
            wet = edges[side].wet
            new = _Found(np.zeros(wet.shape, dtype=bool))
            found.setdefault((side, tracer), new).add(path, points, wet)
        for tracer in {tracer for _, tracer in empty}:
            for side in sides:
                if (side, tracer) not in empty:
                    lacking.setdefault((side, tracer), []).append(path)

    message = f"{read} file(s) read"
    if problems:
        message += f"; not checked: {'; '.join(problems)}"
    records = [
        files_record(message, value=read, **(fault if problems else {"level": "info"}))
    ]
    rows = []
    order = {side: n for n, side in enumerate(_BOUNDARY_SIDES)}
    for side, tracer in sorted({*found, *lacking}, key=lambda k: (order[k[0]], k[1])):
        edge = edges[side]
        if one := found.get((side, tracer)):
            for kind in ("wet", "land"):
                records.append(_count_record(kind, side, tracer, one, edge, source))
            rows.append(
                {
                    "side": side,
                    "tracer": tracer,
                    "files": one.files,
                    "wet_points": int(edge.wet.sum()),
                    "land_points": int((~edge.wet).sum()),
                    "empty_wet": int((one.empty & edge.wet).sum()),
                    "empty_land": int((one.empty & ~edge.wet).sum()),
                }
            )
        if without := lacking.get((side, tracer)):
            said = (
                f"{len(without)} file(s) hold the {side} side and {tracer} on another "
                f"side, but no {tracer}_{side} field; the first is {without[0]}"
            )
            for kind in ("wet", "land"):
                records.append(
                    CheckRecord(
                        id=f"boundary.empty_{kind}.{side}",
                        source=source,
                        quantity=tracer,
                        message=said,
                        **fault,
                    )
                )
    table = pd.DataFrame(rows).set_index(["side", "tracer"]) if rows else None
    return CheckResult(records, table)
