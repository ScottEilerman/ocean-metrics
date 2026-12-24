"""A CDR release forcing file against the table it was made from, for ``check:`` pages.

A run with many releases takes their positions, dates and amounts from a forcing file
made from a table. One wrong row gives a run that looks right and answers another
question. :func:`compare` reads the file that the run opens, as the model reads it, and
compares it with the table before the run starts, and each release's footprint with the
coast. See "A release forcing file against its table" in ``docs/guide/checks.md``.

The file and the table are read here on their own: nothing of what made the file is
used, so that an error there cannot agree with itself.
"""

from __future__ import annotations

import csv
import functools
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ocean_metrics import roms
from ocean_metrics.build import _open_whole
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult

__all__ = ["compare"]

_NUMBERS = ("lat", "lon", "depth", "hsc", "vsc")
_REQUIRED = ("name", "kind", *_NUMBERS, "start", "end")
_SIZES = ("rate", "amount")
_SIGNS = {"oae": 1.0, "dor": -1.0}  # a DOR release removes DIC: negative in the file

_OF_TRACERS = ("amount", "rate", "other_tracers", "start", "end")
_OF_GRID = ("nearest_cell", "land_share", "radius", "center_wet")
_WHATS = ("distance", "hsc", "vsc", "depth", *_OF_TRACERS, *_OF_GRID)

#: What reading a damaged file or table raises.
_DAMAGED = (OSError, RuntimeError, ValueError, TypeError, IndexError, csv.Error)

# -- the model's clock -------------------------------------------------------------------
# roms-marbl-gpu, src/host/cdr_io.F90:
#   lines 191 and 192: cdr_time is read as numbers, without its attributes;
#   line 388:          it is compared with the model's time at the middle of the step,
#                      in days since the run's reference date (``frc_modtime``);
#   lines 392 to 397:  a record exactly at that time does not take over from the one
#                      before it.
_DAY_SECONDS = 86400

# -- the model's rule for a release's cells and weights ---------------------------------
# roms-marbl-gpu, src/host/cdr_io.F90:
#   lines 90 and 93:  the earth's radius, and the threshold on a weight (a
#                     single-precision 1e-3);
#   lines 751 to 768: the distance (``haversine``), on the interior cells;
#   lines 236 to 246: the nearest cell is the first minimum in array order;
#   lines 247 to 260: hsc = 0 takes the nearest cell with weight 1; else
#                     frac = exp(-(dist/hsc)^2), and if no wet cell has frac above
#                     the threshold, the nearest cell with weight 1.
# cdr_relocate_to_wet_pts (lines 229 to 235) is taken to be off, its default.
_EARTH_RADIUS = 6.371e6
_FRAC_MIN = float(np.float32(1.0e-3))


def _distance(lon: Any, lat: Any, lon0: float, lat0: float) -> np.ndarray:
    """Return the model's distance in meters from ``(lon0, lat0)``."""
    dlon2 = 0.5 * np.radians(lon - lon0)
    dlat2 = 0.5 * np.radians(lat - lat0)
    a = (
        np.sin(dlat2) ** 2
        + np.cos(np.radians(lat)) * np.cos(np.radians(lat0)) * np.sin(dlon2) ** 2
    )
    return _EARTH_RADIUS * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


@dataclass(frozen=True)
class _Footprint:
    land_share: float  # percent of the weight before the mask on land cells
    rms: float | None  # root-mean-square distance of the wet weights, m
    center_wet: bool
    nearest: float  # m, from the center to the nearest cell's


def _footprint(grid: _Grid, lon0: float, lat0: float, hsc: float) -> _Footprint:
    dist = _distance(grid.lon, grid.lat, lon0, lat0)
    nearest = np.unravel_index(np.argmin(dist), dist.shape)
    center_wet = bool(grid.wet[nearest])
    away = float(dist[nearest])
    if hsc != 0:
        frac = np.exp(-((dist / hsc) ** 2))
        taken = frac > _FRAC_MIN
        wet = taken & grid.wet
        if wet.any():
            w = frac[wet]
            return _Footprint(
                float(100 * frac[taken & ~grid.wet].sum() / frac[taken].sum()),
                float(np.sqrt((w * dist[wet] ** 2).sum() / w.sum())),
                center_wet,
                away,
            )
    # the nearest cell alone; with a weight only on land, it is on land too
    return _Footprint(
        0.0 if center_wet else 100.0,
        away if center_wet else None,
        center_wet,
        away,
    )


# -- reading ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Grid:
    """The interior cells of a grid: the only ones a release may take."""

    lon: np.ndarray
    lat: np.ndarray
    wet: np.ndarray


def _read_grid(path: str | Path) -> _Grid:
    names = ("lon_rho", "lat_rho", "mask_rho")
    with _open_whole(path, "grid file", decode_times=False) as ds:
        if missing := [n for n in names if n not in ds.variables]:
            raise ValueError(f"it has no {missing}")
        lon, lat, mask = (np.asarray(ds[n].values, dtype=float) for n in names)
    if (
        mask.ndim != 2
        or not mask.shape == lon.shape == lat.shape
        or min(mask.shape) < 3
    ):
        raise ValueError(f"{list(names)} are not of one 2-D shape of 3 or more cells")
    lon, lat, mask = (a[1:-1, 1:-1] for a in (lon, lat, mask))
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("lon_rho or lat_rho has a value that is not finite")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("mask_rho must hold only 0 and 1")
    return _Grid(lon, lat, mask == 1)


@dataclass(frozen=True)
class _Forcing:
    times: np.ndarray  # datetime64[ms], increasing
    flux: np.ndarray  # (time, ntracers, ncdr), mmol/s or meq/s
    tracers: list[str]
    at: dict[str, np.ndarray]  # lon, lat, dep, hsc, vsc of each release
    names: list[str] | None  # release_name, if the file has it


def _text(values: np.ndarray) -> list[str]:
    return [
        (x.decode(errors="replace") if isinstance(x, bytes) else str(x)).strip("\x00 ")
        for x in values.ravel()
    ]


def _check_tracer_order(names: list[str]) -> None:
    """Raise unless the CDR tracers stand where the model reads them.

    The model takes the columns of ``cdr_trcflx`` by position (temperature, salinity,
    passive tracers, the OAE pairs, the DOR tracers, then others) and reads no names.
    """
    count = {
        stem: sum(re.fullmatch(stem + r"\d+", n) is not None for n in names)
        for stem in ("passive_tracer", "CDR_OAE_ALK", "CDR_DOR_DIC")
    }
    if not count["CDR_OAE_ALK"] + count["CDR_DOR_DIC"]:
        raise ValueError("tracer_name has no CDR_OAE_ALK<n> or CDR_DOR_DIC<n> tracer")
    order = ["temp", "salt"]
    order += [f"passive_tracer{i + 1}" for i in range(count["passive_tracer"])]
    for k in range(1, count["CDR_OAE_ALK"] + 1):
        order += [f"CDR_OAE_ALK{k}", f"CDR_OAE_DIC{k}"]
    order += [f"CDR_DOR_DIC{k + 1}" for k in range(count["CDR_DOR_DIC"])]
    rest = names[len(order) :]
    if names[: len(order)] != order or any(
        n.startswith(("CDR_", "passive_tracer")) for n in rest
    ):
        raise ValueError(f"tracer_name is not in the model's order, {order}")


def _read_forcing(path: str | Path, reference: date | None) -> _Forcing:
    at_names = tuple(f"cdr_{n}" for n in ("lon", "lat", "dep", "hsc", "vsc"))
    needed = ("cdr_time", "cdr_trcflx", "tracer_name", *at_names)
    with _open_whole(
        path, "forcing file", decode_times=False, decode_timedelta=False
    ) as ds:
        if missing := [n for n in needed if n not in ds.variables]:
            raise ValueError(f"it has no {missing}")
        time, flux = ds["cdr_time"], ds["cdr_trcflx"]
        tracer_dim = ds["tracer_name"].dims[:1]
        release_dim = ds["cdr_lon"].dims
        if time.ndim != 1 or len(release_dim) != 1:
            raise ValueError("cdr_time and cdr_lon must each have one dimension")
        if flux.dims != (*time.dims, *tracer_dim, *release_dim):
            raise ValueError(
                f"cdr_trcflx has the dimensions {flux.dims}, not (time, tracers, "
                "releases)"
            )
        if any(ds[n].dims != release_dim for n in at_names):
            raise ValueError(f"{list(at_names)} are not all of the releases' dimension")
        units = str(time.attrs.get("units", "")).split()
        per = roms.time_unit_seconds(units[0]) if units else None
        epoch = roms.time_epoch(time.attrs, {})
        if per is None or epoch is None:
            raise ValueError(
                "cdr_time's units and long_name do not give a unit and a date to "
                "count from"
            )
        if per != _DAY_SECONDS:
            raise ValueError(
                f"cdr_time is in {units[0]!r}, and the model reads it as days"
            )
        if reference is not None and epoch != reference.isoformat():
            raise ValueError(
                f"cdr_time counts from {epoch}, and reference_date is "
                f"{reference.isoformat()}"
            )
        values = np.asarray(time.values, dtype=float)
        if len(values) < 1 or not np.isfinite(values).all():
            raise ValueError("cdr_time is empty, or has a value that is not finite")
        ms = np.round(values * _DAY_SECONDS * 1000).astype("int64")
        if (np.diff(ms) <= 0).any():
            raise ValueError("cdr_time does not increase")
        tracers = _text(ds["tracer_name"].values)
        _check_tracer_order(tracers)
        names = None
        if "release_name" in ds.variables:
            names = _text(ds["release_name"].values)
            if len(names) != ds.sizes[release_dim[0]]:
                raise ValueError("release_name has not one name for each release")
        return _Forcing(
            times=np.datetime64(epoch, "ms") + ms.astype("timedelta64[ms]"),
            flux=np.asarray(flux.values, dtype=float),
            tracers=tracers,
            at={n[4:]: np.asarray(ds[n].values, dtype=float) for n in at_names},
            names=names,
        )


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip() or None
    if value is None:
        return None
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _read_table(
    path: str | Path, where: Mapping[str, Any], group: str | None
) -> list[dict[str, Any]]:
    """Return the cells of the picked rows, raising if the table cannot be used."""
    # not pandas: it renames a repeated column and reads "NA" as blank
    with open(path, newline="", encoding="utf-8-sig") as file:
        header, *body = list(csv.reader(file, strict=True)) or [[]]
    header = [column.strip() for column in header]
    columns = [column for column in header if column]
    if repeated := [c for c, n in Counter(columns).items() if n > 1]:
        raise ValueError(f"it repeats the column(s) {repeated}")
    missing = [c for c in _REQUIRED if c not in columns]
    if not any(c in columns for c in _SIZES):
        missing.append(" or ".join(_SIZES))
    missing += [c for c in [*where, group] if c is not None and c not in columns]
    if missing:
        raise ValueError(f"it has no column {missing}")

    rows = []
    for number, values in enumerate(body, start=2):
        cells = [_clean(value) for value in values]
        if all(cell is None for cell in cells):
            continue
        if len(cells) != len(header):
            raise ValueError(
                f"row {number} has {len(cells)} cells, and the header {len(header)}"
            )
        if any(c is not None for name, c in zip(header, cells) if not name):
            raise ValueError(f"row {number} has a value in a column without a name")
        rows.append({name: c for name, c in zip(header, cells) if name})
    for column, value in where.items():
        if any(row[column] is None for row in rows):
            raise ValueError(f"the column {column!r}, which where: names, has a blank")
        rows = [row for row in rows if str(row[column]) == str(_clean(value))]
    if not rows:
        raise ValueError(
            f"no row is picked (where: {dict(where)})" if where else "it has no rows"
        )
    return rows


@dataclass
class _Release:
    """One picked row: what it asks for, and why it cannot be judged if it cannot."""

    name: str
    ending: str = ""  # of its records' ids
    kind: str | None = None
    numbers: dict[str, float] = field(default_factory=dict)
    start: datetime | None = None
    end: datetime | None = None
    total: float = math.nan
    problems: list[str] = field(default_factory=list)


def _number(cells: dict[str, Any], column: str) -> float:
    try:
        number = float(cells[column])
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{column!r} is not a finite number: {cells[column]!r}")
    return number


def _time(value: Any, what: str) -> datetime:
    """Return an ISO date or date-time without a time zone, raising ``ValueError``."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError:
            raise ValueError(f"{what} is not an ISO date: {value!r}") from None
    if not isinstance(value, date):
        raise ValueError(f"{what} is not a date: {value!r}")
    if not isinstance(value, datetime):
        value = datetime(value.year, value.month, value.day)
    if value.tzinfo is not None:
        raise ValueError(f"{what} has a time zone ({value}); give model time")
    return value


def _release(number: int, cells: dict[str, Any], group: str | None) -> _Release:
    name = cells["name"]
    out = _Release(str(name) if name is not None else f"(row {number} of those picked)")
    if group is not None:
        value = str(cells[group])
        if cells[group] is not None and re.fullmatch(r"[A-Za-z0-9_]+", value):
            out.ending = f".{value}"
        else:
            out.problems.append(
                f"{group!r} is not letters, digits and _: {cells[group]!r}"
            )
    kind = str(cells["kind"]).lower()
    if kind in _SIGNS:
        out.kind = kind
    else:
        out.problems.append(f"'kind' is neither oae nor dor: {cells['kind']!r}")
    if blank := [c for c in _REQUIRED if cells[c] is None and c != "kind"]:
        out.problems.append(f"blank: {blank}")
    for column in _NUMBERS:
        try:
            out.numbers[column] = _number(cells, column)
        except ValueError as exc:
            out.problems.append(str(exc))
    if negative := [c for c in ("depth", "hsc", "vsc") if out.numbers.get(c, 0) < 0]:
        out.problems.append(f"negative: {negative}")
    try:
        out.start = _time(cells["start"], "'start'")
        out.end = _time(cells["end"], "'end'")
        if out.end <= out.start:
            raise ValueError("'end' is not after 'start'")
        given = [c for c in _SIZES if cells.get(c) is not None]
        if len(given) != 1:
            raise ValueError("it must fill 'rate' or 'amount', one of the two")
        size = _number(cells, given[0])
        if size <= 0:
            raise ValueError(f"{given[0]!r} is not above 0: {size:g}")
        seconds = (out.end - out.start).total_seconds()
        out.total = size * seconds if given[0] == "rate" else size
    except ValueError as exc:
        out.problems.append(str(exc))
    return out


# -- comparing -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Steps:
    """The model's steps from the run's start to its end."""

    start: datetime
    end: datetime
    dt: float  # seconds

    def first_after(self, times: np.ndarray) -> np.ndarray:
        """Return the first step whose middle is after each time, from 0 to the last."""
        start, end = (np.datetime64(t, "ms") for t in (self.start, self.end))
        dt = round(self.dt * 1000)
        after = (times - start).astype("int64")
        # the first i with (i + 0.5) dt > after
        n = int((end - start).astype("int64")) // dt
        return np.clip((2 * after + dt) // (2 * dt), 0, n)

    def counts(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return each record's first step and how many steps take it.

        A step takes the last record before its middle, held. Raises when the records
        do not cover the run.
        """
        start, end = (np.datetime64(t, "ms") for t in (self.start, self.end))
        if times[0] > start or times[-1] < end:
            raise ValueError(
                f"its records, {times[0]} to {times[-1]}, do not cover the run, "
                f"{start} to {end}"
            )
        first = self.first_after(times)
        n = self.first_after(end)
        return first, np.diff(np.append(first, n))


@dataclass
class _Judged:
    values: dict[str, float | None] = field(default_factory=dict)
    messages: dict[str, str] = field(default_factory=dict)
    faults: dict[str, str] = field(default_factory=dict)
    tracer: str | None = None
    radius_km: float | None = None

    def put(self, what: str, value: float | None, message: str) -> None:
        self.values[what], self.messages[what] = value, message

    def fault(self, whats: tuple[str, ...], why: str) -> None:
        for what in whats:
            self.faults.setdefault(what, why)


def _judge_place(out: _Judged, r: _Release, forcing: _Forcing, k: int) -> None:
    lon, lat = float(forcing.at["lon"][k]), float(forcing.at["lat"][k])
    if math.isfinite(lon) and math.isfinite(lat):
        d = float(_distance(r.numbers["lon"], r.numbers["lat"], lon, lat))
        message = f"the file's center is {d:.6g} m from the table's"
        if forcing.names is not None and forcing.names[k] != r.name:
            message += f"; the file calls this release {forcing.names[k]!r}"
        out.put("distance", d, message)
    else:
        out.fault(("distance",), "the file's position is not finite")
    for what, column in (("hsc", "hsc"), ("vsc", "vsc"), ("depth", "dep")):
        there = float(forcing.at[column][k])
        if math.isfinite(there):
            here = r.numbers[what]
            out.put(
                what,
                there - here,
                f"{what} is {there:.10g} m in the file, {here:.10g} m in the table",
            )
        else:
            out.fault((what,), f"the file's cdr_{column} is not finite")


def _judge_amount(
    out: _Judged,
    r: _Release,
    forcing: _Forcing,
    k: int,
    own: str,
    steps: _Steps,
    first: np.ndarray,
    counts: np.ndarray,
) -> None:
    column = forcing.flux[:, :, k]
    if not np.isfinite(column).all():
        out.fault(_OF_TRACERS, "cdr_trcflx has a value that is not finite")
        return
    units = "meq" if r.kind == "oae" else "mmol"
    index = forcing.tracers.index(own) if own in forcing.tracers else None
    notes = [] if index is not None else [f"the file has no tracer {own}"]
    if r.start < steps.start:
        notes.append("the release starts before the run does")
    if r.end > steps.end:
        notes.append("the release ends after the run does")
    note = "".join(f"; {n}" for n in notes)

    rate = column[:, index] if index is not None else np.zeros(len(counts))
    released = _SIGNS[r.kind] * float(counts @ rate) * steps.dt
    out.put(
        "amount",
        (released - r.total) / r.total,
        f"the model releases {released:.10g} {units} into {own}, the table "
        f"{r.total:.10g} {units}{note}",
    )
    others = (counts @ np.abs(column)) * steps.dt
    if index is not None:
        others[index] = 0
    worst = int(np.argmax(others))
    out.put(
        "other_tracers",
        float(others[worst]) / r.total,
        f"the largest amount in a tracer that is not {own} is {others[worst]:.10g}"
        + (f", in {forcing.tracers[worst]}" if others[worst] else ""),
    )
    dates = np.array([r.start, r.end], dtype="datetime64[ms]")
    a, b = steps.first_after(dates)  # the steps with start < middle <= end
    inside = np.minimum(first + counts, b) > np.maximum(first, a)
    if inside.any():
        asked = r.total / (r.end - r.start).total_seconds()
        off = np.abs(_SIGNS[r.kind] * rate[inside] - asked) / asked
        worst = int(np.argmax(off))
        out.put(
            "rate",
            float(off[worst]),
            f"inside the table's dates the model's rate into {own} is at most "
            f"{off[worst]:.6g} (relative) off the table's {asked:.10g} {units}/s, "
            f"in the record of {forcing.times[inside][worst]}{note}",
        )
    else:
        out.fault(
            ("rate",), f"no step of the run has its middle inside the dates{note}"
        )

    on = np.flatnonzero((rate != 0) & (counts > 0))
    if not on.size:
        out.fault(("start", "end"), f"no step of the run has a rate of {own} above 0")
        return
    ends = {"start": first[on[0]], "end": first[on[-1]] + counts[on[-1]]}
    for what, step in ends.items():
        table = getattr(r, what)
        seconds = (steps.start - table).total_seconds() + int(step) * steps.dt
        out.put(
            what,
            seconds,
            f"the release {what}s {seconds:.10g} s after the table's {what} "
            f"({table.isoformat()}){note}",
        )


def _judge_footprint(out: _Judged, forcing: _Forcing, k: int, grid: _Grid) -> None:
    lon, lat, hsc = (float(forcing.at[n][k]) for n in ("lon", "lat", "hsc"))
    if not (all(map(math.isfinite, (lon, lat, hsc))) and hsc >= 0):
        out.fault(
            _OF_GRID, "the file's position or hsc is not finite, or hsc is negative"
        )
        return
    found = _footprint(grid, lon, lat, hsc)
    out.put(
        "land_share",
        found.land_share,
        f"{found.land_share:.4g} % of the weight before the mask falls on land",
    )
    out.put(
        "center_wet",
        float(found.center_wet),
        f"the nearest cell is {'wet' if found.center_wet else 'land'}",
    )
    out.put(
        "nearest_cell",
        found.nearest,
        f"the nearest interior cell's center is {found.nearest:.6g} m from the "
        "file's center",
    )
    if found.rms is not None:
        out.radius_km = found.rms / 1000
    if hsc == 0:
        out.put("radius", None, "hsc is 0: a point release has no radius over hsc")
    elif found.rms is None:
        out.fault(("radius",), "no wet cell takes any of the release")
    else:
        out.put(
            "radius",
            found.rms / hsc,
            f"the root-mean-square distance of the wet weights is "
            f"{found.rms / 1000:.4g} km, {found.rms / hsc:.4g} times hsc",
        )


def _family(forcing: _Forcing, k: int) -> str | None:
    """Return the one kind of CDR tracer that release ``k`` of the file feeds."""
    fed = {
        "oae" if name.startswith("CDR_OAE_") else "dor"
        for i, name in enumerate(forcing.tracers)
        if name.startswith("CDR_") and np.any(forcing.flux[:, i, k] != 0)
    }
    return fed.pop() if len(fed) == 1 else None


def _judge(
    releases: list[_Release],
    forcing: _Forcing | None,
    forcing_problem: str,
    grid: _Grid | None,
    grid_problem: str,
    steps: _Steps,
) -> list[_Judged]:
    first = counts = None
    coverage = ""
    if forcing is not None:
        try:
            first, counts = steps.counts(forcing.times)
        except ValueError as exc:
            coverage = str(exc)
    repeated = {n for n, c in Counter(r.name for r in releases).items() if c > 1}
    number = {"oae": 0, "dor": 0}  # the rows of each kind so far decide the tracer
    numbered = True
    judged = []
    for k, r in enumerate(releases):
        out = _Judged()
        judged.append(out)
        if r.name in repeated:
            r.problems.append(f"two rows have the name {r.name!r}")
        there = forcing is not None and k < forcing.flux.shape[2]
        # a row of no known kind still takes a number: the file's says which
        kind = r.kind or (_family(forcing, k) if there else None)
        if kind is None:
            numbered = False
        else:
            number[kind] += 1
            if numbered:
                stem = "CDR_OAE_ALK" if kind == "oae" else "CDR_DOR_DIC"
                out.tracer = f"{stem}{number[kind]}"
        if r.problems:
            out.fault(_WHATS, "; ".join(r.problems))
        elif forcing is None:
            out.fault(_WHATS, forcing_problem)
        elif forcing.names is not None and r.name not in forcing.names:
            why = f"the file has no release of the name {r.name!r}"
            if there:
                why += f"; at this row's position it calls one {forcing.names[k]!r}"
            out.fault(_WHATS, why)
        elif not there:
            out.fault(
                _WHATS,
                f"the file has no release at this row's position: it is row {k + 1} "
                f"of those picked, and the file has {forcing.flux.shape[2]}",
            )
        elif coverage:
            out.fault(_WHATS, coverage)
        else:
            _judge_place(out, r, forcing, k)
            if out.tracer is None:
                out.fault(
                    _OF_TRACERS,
                    "an earlier row is of no known kind, so the number of this row's "
                    "tracer is not known",
                )
            else:
                _judge_amount(out, r, forcing, k, out.tracer, steps, first, counts)
            if grid is None:
                out.fault(_OF_GRID, grid_problem)
            else:
                _judge_footprint(out, forcing, k, grid)
    return judged


def compare(
    table: str | Path,
    forcing: str | Path,
    grid: str | Path,
    start: str | datetime | date,
    end: str | datetime | date,
    time_step: float,
    *,
    where: Mapping[str, Any] | None = None,
    group: str | None = None,
    reference_date: str | date | None = None,
) -> CheckResult:
    """Compare a CDR release forcing file with the table it was made from.

    The n-th picked row is the file's n-th release. The n-th ``oae`` row feeds
    ``CDR_OAE_ALK<n>``, and the n-th ``dor`` row ``CDR_DOR_DIC<n>``. At each model
    step from ``start`` to ``end`` the model releases the last record before the
    middle of the step, held: there is no interpolation in time
    (``cdr_time_interpolation = .false.``).

    Parameters
    ----------
    table
        A CSV file with the columns ``name``, ``kind`` (``oae`` or ``dor``), ``lat``,
        ``lon``, ``depth``, ``hsc``, ``vsc``, ``start``, ``end``, and ``rate`` (meq/s
        or mmol/s) or ``amount`` (meq or mmol), of which each row fills one. Other
        columns are allowed.
    forcing
        The release forcing file that the run opens.
    grid
        The ROMS grid file (``lon_rho``, ``lat_rho``, ``mask_rho``).
    start, end
        The run's period: ISO dates or date-times without a time zone.
    time_step
        The model's time step in seconds. The period must be a whole number of steps.
    where
        Picks one run's rows: ``{column: value}``, compared as text.
    group
        A column whose value ends the ids of a release's records, so that limits can
        differ by group.
    reference_date
        The run's reference date, an ISO date. The model reads ``cdr_time`` as days
        since it and ignores the file's attributes, so a file whose attributes count
        from another date is a fault. Without it, the file's date is taken to be the
        run's.

    Returns
    -------
    CheckResult
        ``release_table.rows``, quantity ``(all)``: releases in the file minus rows
        picked. Then for each row, with the release's name as the quantity and the
        table's position as ``where``, the records ``release_table.<what>`` (with
        ``.<group>`` if ``group`` is given), ``what`` being ``distance``, ``hsc``,
        ``vsc``, ``depth``, ``amount``, ``rate``, ``other_tracers``, ``start``, ``end``,
        ``nearest_cell``, ``land_share``, ``radius`` and ``center_wet``: see the checks guide. They
        have no level, so the limits file decides it. What cannot be judged is
        ``unevaluated`` with the cause ``fault``. The table has a row for each
        picked row of ``table``.

    Raises
    ------
    ValueError
        If an argument is wrong. A file or a table that cannot be used does not raise.
    """
    if where is not None and not isinstance(where, Mapping):
        raise ValueError("where: give a mapping of column to value")
    if group is not None and not isinstance(group, str):
        raise ValueError("group: give the name of one column")
    steps = _Steps(_time(start, "start"), _time(end, "end"), float(time_step))
    if not (math.isfinite(steps.dt) and steps.dt > 0):
        raise ValueError(f"time_step: give seconds above 0, not {time_step!r}")
    millis = steps.dt * 1000
    span = (steps.end - steps.start).total_seconds() * 1000
    if (
        span <= 0
        or round(millis) < 1
        or abs(millis - round(millis)) > 1e-6
        or span % round(millis)
    ):
        raise ValueError(
            f"the run from start to end ({steps.start} to {steps.end}) must be a "
            f"whole number of steps of time_step ({steps.dt:g} s, in whole ms)"
        )
    reference = None
    if reference_date is not None:
        moment = _time(reference_date, "reference_date")
        if moment != datetime(moment.year, moment.month, moment.day):
            raise ValueError(f"reference_date: give a date, not {reference_date!r}")
        reference = moment.date()
    source = str(forcing)

    def record(what: str, quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"release_table.{what}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    fault = {"level": UNEVALUATED, "cause": FAULT}
    opened: dict[str, Any] = {}
    problems: dict[str, str] = {}
    for what, path, read in (
        ("forcing", forcing, functools.partial(_read_forcing, reference=reference)),
        ("grid", grid, _read_grid),
    ):
        try:
            opened[what] = read(path)
        except _DAMAGED as exc:
            problems[what] = f"{what} file {str(path)!r} cannot be used: {exc}"
    try:
        rows = _read_table(table, where or {}, group)
    except _DAMAGED as exc:
        why = f"table {str(table)!r} cannot be used: {exc}"
        return CheckResult([record("rows", "(all)", why, **fault)])

    releases = [_release(n, cells, group) for n, cells in enumerate(rows, start=1)]
    data: _Forcing | None = opened.get("forcing")
    judged = _judge(
        releases,
        data,
        problems.get("forcing", ""),
        opened.get("grid"),
        problems.get("grid", ""),
        steps,
    )

    if data is None:
        records = [record("rows", "(all)", problems["forcing"], **fault)]
    else:
        count = data.flux.shape[2]
        message = f"the file has {count} release(s), the table picks {len(releases)}"
        fields: dict[str, Any] = {"value": count - len(releases)}
        picked = {r.name for r in releases}
        if unpicked := [n for n in data.names or [] if n not in picked]:
            message += f"; releases of the file without a row: {unpicked}"
        # a row without a name has its own fault
        if data.names is not None and (
            wrong := [
                r.name
                for r, row, there in zip(releases, rows, data.names)
                if row["name"] is not None and r.name != there
            ]
        ):
            message += f"; the file's release_name is not the row's name for {wrong}"
            fields |= fault
        if "grid" in problems:
            message += f"; {problems['grid']}"
        records = [record("rows", "(all)", message, **fields)]

    out_rows = []
    for r, one in zip(releases, judged):
        position = {k: r.numbers[k] for k in ("lon", "lat") if k in r.numbers}
        for what in _WHATS:
            if what in one.faults:
                fields = {"message": one.faults[what], **fault}
            else:
                fields = {"message": one.messages[what], "value": one.values[what]}
                if what == "radius" and one.values[what] is None:
                    fields["level"] = "info"
            records.append(
                record(f"{what}{r.ending}", r.name, where=position, **fields)
            )
        row = {"release": r.name, "tracer": one.tracer}
        row |= {what: one.values.get(what) for what in _WHATS}
        row["radius_km"] = one.radius_km
        out_rows.append(row)
    return CheckResult(records, pd.DataFrame(out_rows).set_index("release"))
