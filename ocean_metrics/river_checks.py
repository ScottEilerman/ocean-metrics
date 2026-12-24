r"""Whether a river-forcing file holds the rivers that were meant, for ``check:`` pages.

A tool that makes river forcing moves each river of a global dataset to the coast of the
model. A river can be lost on the way, enter somewhere else, or carry the wrong water, and
the file does not say so. A suite's ``check:`` page calls
``ocean_metrics.river_checks:rivers_expected`` to compare the file with a list of rivers,
and ``ocean_metrics.river_checks:stations_adjusted`` to show which stations of the dataset
were adjusted on purpose. ``ocean_metrics.river_checks:total_flow`` says whether two river
files carry the same water, year by year. See "The rivers that were meant" and "The same
water in two files" in ``docs/guide/checks.md``.

The file is read by grid cell (``river_index``, ``river_fraction``) and never by
``river_name``: roms-tools merges the stations that share a cell into one river named after
one of them, so a name does not say which river it is. Below, an *entry* is one ID of
``river_index`` with all its cells. The rivers, distances and flows are all given by the
suite; only the method is here. The flows may also come from the dataset the river file was
made from, whose *stations* each have a position and a flow.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ocean_metrics import river_inputs, units
from ocean_metrics.align import _haversine_km, _nearest_indices_many
from ocean_metrics.build import _open_whole, _resolve_files
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.river_inputs import RiverInputs, _decode_times, _text
from ocean_metrics.run_reading import unusable
from ocean_metrics.tide_checks import (
    _NAME,
    _CouldNotEvaluate,
    _inside,
    _load_yaml,
    _time,
)

__all__ = ["rivers_expected", "stations_adjusted", "total_flow"]

#: The longest time between two records, in units of the file's usual step, that is not a
#: gap. Months differ by less, and a lost record makes it 2.
_LONGEST_STEP = 1.25

_CARBON = ("ALK", "DIC")
_FLOW = "river_volume"
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

#: The dimensions and variables of a river dataset's file, as roms-tools reads them.
_TIME, _STATIONS = "time", "station"
_STATION_LAT, _STATION_LON = "lat_mou", "lon_mou"
_STATION_FLOW = "FLOW"  # m3/s, times the ratio if the file has one
_STATION_RATIO = "ratio_m2s"

#: What netCDF raises for a damaged file, and xarray for a variable of another shape.
_DAMAGED = (OSError, RuntimeError, ValueError, IndexError)

_Positive = Annotated[float, Field(gt=0)]
_Lon = Annotated[float, Field(ge=-360, le=360)]
_Lat = Annotated[float, Field(ge=-90, le=90)]
_Files = str | Path | Sequence[str | Path]


# -- the list of rivers -------------------------------------------------------------------


class _Listed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _River(_Listed):
    """One river of the list; see "The rivers that were meant" in the checks guide."""

    name: str = Field(pattern=_NAME)
    lat: _Lat
    lon: _Lon
    discharge: _Positive | None = None  # optional only with the dataset's stations
    within_km: _Positive | None = None
    cells: int | None = Field(default=None, ge=1)
    tracers: dict[
        str, _Positive | Annotated[list[_Positive], Field(min_length=12, max_length=12)]
    ] = Field(default_factory=dict)
    tracers_within_km: _Positive | None = None

    @model_validator(mode="after")
    def _distance_needs_tracers(self):
        if self.tracers_within_km is not None and not self.tracers:
            raise ValueError("tracers_within_km is given, and no tracers")
        return self


class _Area(_Listed):
    """A place where hardly any water may enter: a circle or a polygon."""

    name: str = Field(pattern=_NAME)
    lat: _Lat | None = None
    lon: _Lon | None = None
    within_km: _Positive | None = None
    polygon: list[tuple[_Lon, _Lat]] | None = Field(default=None, min_length=3)

    @model_validator(mode="after")
    def _one_shape(self):
        absent = [v is None for v in (self.lat, self.lon, self.within_km)]
        if any(absent) if self.polygon is None else not all(absent):
            raise ValueError("give lat, lon and within_km, or a polygon")
        return self

    def holds(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Return which of the points are in the area."""
        if self.polygon is None:
            return _haversine_km(lon, lat, self.lon, self.lat) <= self.within_km
        x, y = np.array([*self.polygon, self.polygon[0]], dtype=float).T
        out = (lat >= y.min()) & (lat <= y.max())
        for k in np.flatnonzero(out):
            out[k] = _inside(float(lon[k]), float(lat[k]), x, y)
        return out


class _Factor(_Listed):
    """What the flow of every station near a position was multiplied by."""

    name: str = Field(min_length=1)
    lat: _Lat
    lon: _Lon
    within_km: _Positive
    factor: _Positive


class _RiverList(_Listed):
    source: str = Field(min_length=1)
    within_km: _Positive | None = None
    total: _Positive | None = None
    coast_km: _Positive | None = None
    rivers: list[_River] = Field(min_length=1)
    areas: list[_Area] = Field(default_factory=list)
    factors: list[_Factor] = Field(default_factory=list)

    @model_validator(mode="after")
    def _names_once_and_distances(self):
        for what, group in (
            ("river", self.rivers),
            ("area", self.areas),
            ("factor", self.factors),
        ):
            names = [item.name for item in group]
            if twice := sorted({n for n in names if names.count(n) > 1}):
                raise ValueError(f"{what} name(s) given more than once: {twice}")
        bare = [r.name for r in self.rivers if r.within_km is None]
        if self.within_km is None and bare:
            raise ValueError(f"no within_km for {bare}, and none for the whole list")
        return self

    def reach(self, river: _River) -> float:
        """Return how far, in km, an entry of ``river`` may be from its position."""
        return self.within_km if river.within_km is None else river.within_km

    def require_no_stations(self) -> None:
        """Raise if the list is of use only with the dataset's stations."""
        if bare := [r.name for r in self.rivers if r.discharge is None]:
            raise ValueError(
                f"no discharge for {bare}, which it needs without the argument stations"
            )
        for name in ("factors", "coast_km"):
            if getattr(self, name):
                raise ValueError(f"{name} does nothing without the argument stations")


def _read_list(path: str | Path, *, with_stations: bool) -> _RiverList:
    what = f"list of rivers {str(path)!r}"
    text = Path(path).expanduser().read_text(encoding="utf-8")
    try:
        raw = _load_yaml(text)
        if raw is None:
            raise ValueError("it is empty")
        listed = _RiverList.model_validate(raw)
        if not with_stations:
            listed.require_no_stations()
        return listed
    except (ValidationError, ValueError) as exc:
        raise ValueError(f"{what}: {exc}") from exc


# -- the file -----------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class _Places:
    """Positions with water, one element each: cells of entries, or stations."""

    entry: np.ndarray  # the position of its entry along nriver; a station is its own
    lon: np.ndarray
    lat: np.ndarray
    fraction: np.ndarray  # the share of the entry's water that enters here

    def km(self, place: _River | _Area | _Factor) -> np.ndarray:
        return _haversine_km(self.lon, self.lat, place.lon, place.lat)


@dataclass(frozen=True, kw_only=True)
class _Cells(_Places):
    """The grid cells where a river enters, one element each."""

    row: np.ndarray
    col: np.ndarray


def _require_dates(times: np.ndarray | None, what: str) -> None:
    """Raise unless ``times`` are real dates that increase."""
    if times is None or times.dtype.kind != "M" or np.isnat(times).any():
        raise _CouldNotEvaluate(FAULT, f"{what}: its times cannot be read as dates")
    if (np.diff(times) <= np.timedelta64(0, "ns")).any():
        raise _CouldNotEvaluate(FAULT, f"{what}: its times do not increase")


def _covering(
    times: np.ndarray, start: np.datetime64, end: np.datetime64
) -> np.ndarray:
    """Return the positions of the ``times`` from ``start`` to ``end`` (not included).

    Raises unless they cover all of it: no two farther apart than the file's usual step
    (:data:`_LONGEST_STEP`), the first less than a step after ``start``, and the last no
    more than a step before ``end``.
    """
    have = f"the file has records from {times[0]} to {times[-1]}"
    needs = f"the check needs {start} to {end}"
    if times.size < 2:
        raise _CouldNotEvaluate(
            FAULT, f"{have}: one record does not say how long it stands for"
        )
    step = float(np.median(np.diff(times).astype("int64")))
    at = np.flatnonzero((times >= start) & (times < end))
    if not at.size:
        raise _CouldNotEvaluate(FAULT, f"{have}, and {needs}")
    inside = times[at]
    apart = np.diff(inside).astype("int64")
    if apart.size and apart.max() > _LONGEST_STEP * step:
        k = int(apart.argmax())
        raise _CouldNotEvaluate(
            FAULT,
            f"no record between {inside[k]} and {inside[k + 1]}, and the records are "
            f"usually {step / 86400:.3g} days apart",
        )
    late = (inside[0] - start).astype("int64") >= step
    early = (end - inside[-1]).astype("int64") > _LONGEST_STEP * step
    if late or early:
        raise _CouldNotEvaluate(
            FAULT,
            f"{have}, {step / 86400:.3g} days apart, and {needs}: its "
            f"{'beginning' if late else 'end'} is not covered",
        )
    return at


@dataclass(frozen=True)
class _Forcing:
    """The river file, or several joined along ``river_time``, each time once."""

    files: list[RiverInputs]  # in time order
    times: np.ndarray  # datetime64[s], increasing
    file: np.ndarray  # which of the files has the record of a time
    record: np.ndarray  # and which of its records that is
    cells: _Cells
    twice: int  # how many times two files both had

    @property
    def names(self) -> list[str]:
        return self.files[0].names

    @property
    def tracers(self) -> list[str]:
        return self.files[0].tracers

    def covering(self, start: np.datetime64, end: np.datetime64) -> np.ndarray:
        """Return the positions of the records of a window; see :func:`_covering`."""
        return _covering(self.times, start, end)

    def slabs(
        self, at: np.ndarray, per_step: int
    ) -> Iterator[tuple[RiverInputs, slice, np.ndarray]]:
        """Yield the records ``at`` in parts that are read at once.

        Each is a file, its records, and their positions in :attr:`times`; it holds at
        most ``SLAB_ELEMENTS`` values, at ``per_step`` values a record.
        """
        new = (np.diff(self.file[at]) != 0) | (np.diff(self.record[at]) != 1)
        for run in np.split(at, np.flatnonzero(new) + 1):
            file = self.files[self.file[run[0]]]
            step = file._slab_steps(per_step)
            for k in range(0, run.size, step):
                part = run[k : k + step]
                first, last = self.record[part[[0, -1]]]
                yield file, slice(int(first), int(last) + 1), part

    def flow(self, file: RiverInputs, records: slice, part: np.ndarray) -> np.ndarray:
        """Return ``river_volume`` ``(record, entry)``, raising for one no river has."""
        q = file._read(_FLOW, river_time=records)
        _require_flows(q, file.source, self.names, self.times[part])
        return q

    def carried(
        self,
        file: RiverInputs,
        records: slice,
        part: np.ndarray,
        tracers: Sequence[int],
        entries: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the flow of ``entries`` and the concentrations in it.

        They are ``(record, entry)`` and ``(record, tracer, entry)``. A concentration at
        a time without flow is given as 0, whatever the file has. The entries are read as
        one block, from the first to the last.
        """
        q = self.flow(file, records, part)[:, entries]
        first = int(entries.min())
        block = slice(first, int(entries.max()) + 1)
        c = file._read(
            "river_tracer", river_time=records, ntracers=list(tracers), nriver=block
        )[:, :, entries - first]
        c = np.where(q[:, None] > 0, c, 0.0)
        if (bad := unusable(c)).any():
            t, k, i = np.argwhere(bad)[0]
            raise _CouldNotEvaluate(
                FAULT,
                f"{file.source}: {self.tracers[tracers[k]]} is {c[t, k, i]:g} in "
                f"{self.names[entries[i]]!r} at {self.times[part[t]]}",
            )
        return q, c

    def mean_flow(self, at: np.ndarray) -> np.ndarray:
        """Return the mean flow of each entry over the records ``at``."""
        n = len(self.names)
        total = np.zeros(n)
        for file, records, part in self.slabs(at, n):
            total += self.flow(file, records, part).sum(axis=0)
        return total / at.size

    def by_month(
        self, at: np.ndarray, tracers: Sequence[int], entries: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the water of ``entries`` in each calendar month, and what it carries.

        They are ``(month, entry)`` and ``(month, tracer, entry)``, summed over all
        records ``at`` of the month.
        """
        water = np.zeros((12, entries.size))
        load = np.zeros((12, len(tracers), entries.size))
        per_step = len(self.names) * len(tracers)
        for file, records, part in self.slabs(at, per_step):
            q, c = self.carried(file, records, part, tracers, entries)
            month = self.times[part].astype("datetime64[M]").astype("int64") % 12
            np.add.at(water, month, q)
            np.add.at(load, month, q[:, None] * c)
        return water, load

    def without(
        self, at: np.ndarray, tracers: Sequence[int], entries: np.ndarray
    ) -> np.ndarray:
        """Return those of ``entries`` whose water has none of ``tracers`` at any time.

        Every record of every entry is read, also of one already found to have some, so
        that a value that is not finite is never passed over.
        """
        some = np.zeros(entries.size, dtype=bool)
        if entries.size:
            for file, records, part in self.slabs(at, len(self.names) * len(tracers)):
                _, c = self.carried(file, records, part, tracers, entries)
                some |= (c != 0).any(axis=(0, 1))
        return entries[~some]


def _same_file(one: Path, other: Path) -> bool:
    try:
        return one.samefile(other)
    except OSError:
        return False


def _read_flows(ds: xr.Dataset, records: int | slice) -> np.ndarray:
    """Return ``river_volume`` ``(record, entry)``, or ``(entry,)`` of one record."""
    flow = ds[_FLOW].isel(river_time=records).transpose(..., "nriver")
    return flow.values.astype("float64")


def _require_flows(
    flows: np.ndarray, source: str, names: Sequence[str], times: np.ndarray
) -> None:
    """Raise for a flow ``(record, entry)`` that no river has."""
    if not (bad := unusable(flows) | (flows < 0)).any():
        return
    t, i = np.argwhere(bad)[0]
    river = f" in {names[i]!r}" if names else ""
    raise _CouldNotEvaluate(
        FAULT,
        f"{source}: {_FLOW} is {flows[t, i]:g} m3/s{river} at {times[t]}, and in "
        f"{int(bad.sum()) - 1} more values",
    )


def _label(files: _Files) -> str:
    """Return the files as a check record names them."""
    if isinstance(files, str | Path):
        return str(files)
    more = f" and {len(files) - 1} more" if len(files) > 1 else ""
    return f"{files[0]}{more}" if files else ""


def _open_river_file(path: Path) -> xr.Dataset:
    """Open one river file, raising :class:`_CouldNotEvaluate` if it holds no flow."""
    try:
        ds = _open_whole(path, "river file", decode_times=False)
    except (OSError, ValueError) as exc:
        raise _CouldNotEvaluate(FAULT, f"river file {str(path)!r}: {exc}") from exc
    if _FLOW not in ds.variables:
        raise _CouldNotEvaluate(FAULT, f"river file {str(path)!r} has no {_FLOW}")
    if not ds.sizes.get("river_time"):
        raise _CouldNotEvaluate(FAULT, f"river file {str(path)!r} has no records")
    return ds


def _paths(files: _Files) -> list[Path]:
    paths = _resolve_files(files, None)
    if not paths:
        raise _CouldNotEvaluate(FAULT, f"there is no river file {_label(files)!r}")
    return paths


def _require_no_climatology(path: Path, ds: xr.Dataset) -> None:
    """Raise for a river file whose water is not that of given dates."""
    cycles = [n for n in ds.variables if "cycle_length" in ds[n].attrs]
    if cycles or str(ds.attrs.get("climatology", "")).lower() == "true":
        raise _CouldNotEvaluate(
            FAULT,
            f"river file {str(path)!r} is a climatology, which a model repeats every "
            "year, so it has no water of a given date",
        )


def _inputs(path: Path, ds: xr.Dataset, grid: str | Path) -> RiverInputs:
    """Return a river file ready to read, raising unless its times are real dates."""
    _require_no_climatology(path, ds)
    try:
        with _open_whole(grid, "grid", decode_times=False) as g:
            shape = g["lon_rho"].shape
        if "river_index" in ds.variables and ds["river_index"].shape != shape:
            raise ValueError(
                f"river_index is {ds['river_index'].shape} and the grid {shape}"
            )
        inputs = RiverInputs(str(path), ds, str(grid))
    except (KeyError, OSError, ValueError) as exc:
        reason = exc.args[0] if isinstance(exc, KeyError) else exc
        raise _CouldNotEvaluate(
            FAULT, f"river file {str(path)!r} with grid {str(grid)!r}: {reason}"
        ) from exc
    _require_dates(inputs.times, f"river file {str(path)!r}")
    return inputs


def _find_cells(inputs: RiverInputs) -> _Cells:
    """Return the cells ``river_index`` gives to a river."""
    return _cells_of(
        inputs.source,
        inputs._ds,
        inputs.ids,
        inputs._grid_lon,
        inputs._grid_lat,
    )


def _cells_of(
    source: str,
    ds: xr.Dataset,
    ids_of_entries: np.ndarray,
    grid_lon: np.ndarray,
    grid_lat: np.ndarray,
) -> _Cells:
    """:func:`_find_cells` of an open river file, on a grid given as arrays."""
    index = np.nan_to_num(ds["river_index"].values).astype("int64")
    row, col = np.nonzero(index)
    if not row.size:
        raise _CouldNotEvaluate(
            FAULT, f"{source}: river_index has no river in any cell"
        )
    ids = index[row, col]
    order = np.argsort(ids_of_entries, kind="stable")
    at = np.searchsorted(ids_of_entries[order], ids).clip(max=order.size - 1)
    entry = order[at]
    if (unknown := ids_of_entries[entry] != ids).any():
        raise _CouldNotEvaluate(
            FAULT,
            f"{source}: river_index has river {ids[unknown][0]}, and {_FLOW} has "
            "no such river",
        )
    fraction, lon, lat = (
        np.asarray(field, dtype="float64")[row, col]
        for field in (ds["river_fraction"].values, grid_lon, grid_lat)
    )
    for what, bad in (
        ("river_fraction", unusable(fraction) | (fraction < 0)),
        ("the grid's position", unusable(lon) | unusable(lat)),
    ):
        if bad.any():
            k = int(bad.argmax())
            raise _CouldNotEvaluate(
                FAULT,
                f"{source}: {what} is negative or not finite in the river cell "
                f"eta_rho={row[k]}, xi_rho={col[k]}",
            )
    return _Cells(entry=entry, row=row, col=col, lon=lon, lat=lat, fraction=fraction)


def _in_time_order(
    opened: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the records of several river files in time order.

    For each: its time, which file has it, which of that file's records it is, and
    whether it is the first of its time. Raises when two files have a time with
    different flows. The files must have the same entries in the same order.
    """
    times = np.concatenate([f.times for f in opened]).astype("datetime64[s]")
    file = np.repeat(np.arange(len(opened)), [f.n_times for f in opened])
    record = np.concatenate([np.arange(f.n_times) for f in opened])
    order = np.lexsort((file, times))
    times, file, record = times[order], file[order], record[order]
    once = np.r_[True, np.diff(times) > np.timedelta64(0, "s")]
    kept = np.flatnonzero(once)[np.cumsum(once) - 1]
    for k in np.flatnonzero(~once):
        a, b = (_read_flows(opened[file[i]]._ds, int(record[i])) for i in (kept[k], k))
        # roms-tools sets a river to 0 whose mean over the file's own dates is small, so
        # the same day may have it in one file and not in the next
        both = (a > 0) & (b > 0)
        if not np.allclose(a[both], b[both], rtol=1e-6, atol=0):
            raise _CouldNotEvaluate(
                FAULT,
                f"{opened[file[kept[k]]].source} and {opened[file[k]].source} both have "
                f"{times[k]}, with different flows",
            )
    return times, file, record, once


def _open_forcing(files: _Files, grid: str | Path) -> _Forcing:
    """Open the river files and join them along time."""
    opened = [_inputs(path, _open_river_file(path), grid) for path in _paths(files)]
    opened.sort(key=lambda f: f.times[0])
    first = opened[0]
    for other in opened[1:]:
        same = (
            first.names == other.names
            and first.tracers == other.tracers
            and np.array_equal(first.ids, other.ids)
            and all(
                np.array_equal(first._ds[n].values, other._ds[n].values, equal_nan=True)
                for n in ("river_index", "river_fraction")
            )
        )
        if not same:
            raise _CouldNotEvaluate(
                FAULT,
                f"{first.source} and {other.source} do not have the same rivers in the "
                "same cells, so they cannot be joined",
            )
    times, file, record, once = _in_time_order(opened)
    return _Forcing(
        files=opened,
        times=times[once],
        file=file[once],
        record=record[once],
        cells=_find_cells(first),
        twice=int((~once).sum()),
    )


# -- whose water it is --------------------------------------------------------------------


def _owners(
    listed: _RiverList, cells: _Places, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return for each of the ``n`` entries its nearest listed river, and its own.

    The nearest is the one with the smallest mean distance to the entry's cells, each
    weighted by its fraction of the water: one cell of a river spread along the coast may
    lie at another river's mouth. The entry belongs to that river if any of its cells is
    within the river's distance, and to none (-1) if not.
    """
    # an entry with no fraction anywhere has the plain mean of its cells
    dry = np.bincount(cells.entry, cells.fraction, minlength=n) == 0
    weight = np.where(dry[cells.entry], 1.0, cells.fraction)
    total = np.bincount(cells.entry, weight, minlength=n)
    mean = np.full(n, math.inf)
    nearest = np.zeros(n, dtype="int64")
    within = np.zeros(n, dtype=bool)
    for k, river in enumerate(listed.rivers):
        km = cells.km(river)
        # 0 for an entry with no cell, which no one asks for
        far = np.bincount(cells.entry, weight * km, minlength=n) / np.maximum(
            total, 1e-30
        )
        near = np.full(n, math.inf)
        np.minimum.at(near, cells.entry, km)
        closer = far < mean
        mean[closer], nearest[closer] = far[closer], k
        within[closer] = near[closer] <= listed.reach(river)
    return nearest, np.where(within, nearest, -1)


def _said(flow: float) -> str:
    return f"{flow:,.0f} m3/s" if abs(flow) >= 100 else f"{flow:.3g} m3/s"


def _day(time: np.datetime64) -> str:
    """Return a time as a date, with the hour only if it is not midnight."""
    text = str(time)
    return text.removesuffix("T00:00:00")


# -- the flow each river was to have --------------------------------------------------------


@dataclass(frozen=True)
class _ExpectedFlow:
    """The flow each listed river was to have, and where that number is from."""

    flow: np.ndarray  # m3/s, one per listed river; NaN where it is not known
    said: list[str]  # that flow in words, or why it is not known
    carried: str  # what a river that has it carries, in words
    from_stations: bool = False
    # what rivers.total_flow says beside the file's own flow, and why it cannot
    beside: str = ""
    fault: str | None = None
    note: str = ""


def _from_list(listed: _RiverList) -> _ExpectedFlow:
    """Return the ``discharge`` of the list."""
    return _ExpectedFlow(
        flow=np.array([r.discharge for r in listed.rivers], dtype="float64"),
        said=[f"{_said(r.discharge)} are listed" for r in listed.rivers],
        carried="its listed flow",
    )


@contextlib.contextmanager
def _reading(what: str) -> Iterator[None]:
    """Give the reason when a file turns out to be damaged while it is read."""
    try:
        yield
    except _DAMAGED as exc:
        raise _CouldNotEvaluate(FAULT, f"{what} cannot be read: {exc}") from exc


@dataclass(frozen=True)
class _Stations:
    """The file of a river dataset. Only its positions and times are in memory."""

    what: str  # how a message names the file
    ds: xr.Dataset
    places: _Places

    @property
    def size(self) -> int:
        return self.places.entry.size

    def factors(self, factors: Sequence[_Factor]) -> tuple[np.ndarray, np.ndarray]:
        """Return the factor of each station, and whether the list gives it one.

        Raises a ``ValueError`` for what roms-tools refuses too: an entry with no
        station, and a station in two entries.
        """
        factor, of = np.ones(self.size), np.full(self.size, -1)
        for k, entry in enumerate(factors):
            km = self.places.km(entry)
            inside = np.flatnonzero(km <= entry.within_km)
            if not inside.size:
                raise ValueError(
                    f"list of rivers: no station of the dataset is within "
                    f"{entry.within_km:g} km of the factor {entry.name!r}; the nearest "
                    f"is {km.min():.1f} km away"
                )
            if (twice := inside[of[inside] >= 0]).size:
                raise ValueError(
                    f"list of rivers: {self.station(twice[0])} is in two factors, "
                    f"{factors[of[twice[0]]].name!r} and {entry.name!r}"
                )
            factor[inside], of[inside] = entry.factor, k
        return factor, of >= 0

    def station(self, k: int) -> str:
        return (
            f"the station at lon {self.places.lon[k]:.2f}, lat {self.places.lat[k]:.2f}"
        )

    def covering(self, start: np.datetime64, end: np.datetime64) -> np.ndarray:
        """Return the positions of the records of a window; see :func:`_covering`."""
        with _reading(self.what):
            times = xr.decode_cf(self.ds[[_TIME]])[_TIME].values
        _require_dates(times, self.what)
        try:
            return _covering(times.astype("datetime64[s]"), start, end)
        except _CouldNotEvaluate as exc:
            raise _CouldNotEvaluate(exc.cause, f"{self.what}: {exc}") from exc

    def mean_flow(
        self, at: np.ndarray, some: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean flow of each station over the records ``at``, in a row.

        With it comes how many of its values are missing, which count as 0 here. Both are
        0 for a station that is not in ``some``, whose flow is not looked at.
        """
        total, missing = np.zeros(self.size), np.zeros(self.size, dtype="int64")
        if not some.size:
            return total, missing
        # one block of stations, from the first to the last that counts
        block = slice(int(some.min()), int(some.max()) + 1)
        flow = self.ds[_STATION_FLOW].transpose(_TIME, _STATIONS)
        step = max(1, river_inputs.SLAB_ELEMENTS // (block.stop - block.start))
        with _reading(self.what), np.errstate(invalid="ignore", over="ignore"):
            ratio = np.ones(some.size)
            if _STATION_RATIO in self.ds.variables:
                ratio = self.ds[_STATION_RATIO].values.astype("float64")[some]
            for k in range(0, at.size, step):
                part = at[k : k + step]
                records = slice(int(part[0]), int(part[-1]) + 1)
                slab = flow.isel({_TIME: records, _STATIONS: block}).values
                raw = slab[:, some - block.start].astype("float64")
                q = raw * ratio
                gone = np.isnan(q)
                if (bad := np.isinf(raw) | (~gone & (unusable(q) | (q < 0)))).any():
                    t, i = np.argwhere(bad)[0]
                    times = ""
                    if _STATION_RATIO in self.ds.variables:
                        times = f", times a {_STATION_RATIO} of {ratio[i]:g},"
                    raise _CouldNotEvaluate(
                        FAULT,
                        f"{self.what}: {_STATION_FLOW} is {raw[t, i]:g}{times} at "
                        f"{self.station(some[i])}, record {part[t]}, and in "
                        f"{int(bad.sum()) - 1} more values",
                    )
                missing[some] += gone.sum(axis=0)
                total[some] += np.where(gone, 0.0, q).sum(axis=0)
        return total / at.size, missing


def _open_stations(path: str | Path) -> _Stations:
    """Open the file of a river dataset and read the positions of its stations."""
    what = f"stations file {str(path)!r}"
    if not Path(path).expanduser().exists():
        raise _CouldNotEvaluate(FAULT, f"there is no {what}")
    with _reading(what):
        ds = _open_whole(path, "stations file", decode_times=False)
    dims = {
        _STATION_LAT: {_STATIONS},
        _STATION_LON: {_STATIONS},
        _STATION_FLOW: {_TIME, _STATIONS},
        _TIME: {_TIME},
    }
    if _STATION_RATIO in ds.variables:
        dims[_STATION_RATIO] = {_STATIONS}
    for name, meant in dims.items():
        if name not in ds.variables:
            raise _CouldNotEvaluate(FAULT, f"{what} has no {name}")
        if set(ds[name].dims) != meant:
            raise _CouldNotEvaluate(
                FAULT, f"{what}: {name} is over {ds[name].dims}, not {sorted(meant)}"
            )
    for name, kind in ((_STATIONS, "stations"), (_TIME, "records")):
        if not ds.sizes[name]:
            raise _CouldNotEvaluate(FAULT, f"{what} has no {kind}")
    with _reading(what):
        lat, lon = (
            ds[name].values.astype("float64") for name in (_STATION_LAT, _STATION_LON)
        )
    # roms-tools cannot place such a station either, so its river would be lost in both
    if nowhere := int((~((np.abs(lat) <= 90) & (np.abs(lon) <= 360))).sum()):
        raise _CouldNotEvaluate(
            FAULT,
            f"{what}: {nowhere} of its {lat.size} stations have no usable position, so "
            "which river they belong to is not known",
        )
    places = _Places(
        entry=np.arange(lat.size), lon=lon, lat=lat, fraction=np.ones(lat.size)
    )
    return _Stations(what, ds, places)


def _near_coast(grid: str | Path, places: _Places, within_km: float) -> np.ndarray:
    """Return which places are within ``within_km`` of a cell where a river can enter.

    That is a land cell with a wet neighbor to the north, south, east or west.
    """
    what = f"grid {str(grid)!r}"
    with _reading(what), _open_whole(grid, "grid", decode_times=False) as g:
        names = ("lon_rho", "lat_rho", "mask_rho")
        if missing := [name for name in names if name not in g.variables]:
            raise _CouldNotEvaluate(FAULT, f"{what} has no {', '.join(missing)}")
        lon, lat, mask = (g[name].values.astype("float64") for name in names)
        wet = np.pad(mask > 0, 1)
        beside_wet = wet[:-2, 1:-1] | wet[2:, 1:-1] | wet[1:-1, :-2] | wet[1:-1, 2:]
        coast = (mask == 0) & beside_wet
        if not coast.any():
            raise _CouldNotEvaluate(FAULT, f"{what} has no land cell beside a wet one")
        lon, lat = lon[coast], lat[coast]
        x, y = places.lon, places.lat
        _, k = _nearest_indices_many(lon[None], lat[None], x, y)
        return _haversine_km(x, y, lon[k], lat[k]) <= within_km


def _coast_total(
    listed: _RiverList,
    stations: _Stations,
    grid: str | Path,
    at: np.ndarray,
    factor: np.ndarray,
) -> str:
    """Return the flow of all stations near the coast over the records ``at``, in words.

    Raises for a grid without a coast, and for a bad flow at one of these stations.
    """
    what = f"station(s) within {listed.coast_km:g} km of the coast"
    try:
        near = _near_coast(grid, stations.places, listed.coast_km)
        mean, missing = stations.mean_flow(at, np.flatnonzero(near))
    except _CouldNotEvaluate as exc:
        reason = f"the flow of all {what} is not known ({exc})"
        raise _CouldNotEvaluate(exc.cause, reason) from exc
    total = float((mean * factor).sum())
    lost = f", {missing.sum()} missing value(s) taken as 0" if missing.any() else ""
    return f"{_said(total)} at all {near.sum()} {what}{lost}"


def _why_no_flow(river: _River, reach: float, places: _Places, own: int) -> str:
    """Return why the ``own`` stations of a river give no flow to compare it with."""
    if own:
        return f"its {own} station(s) of the dataset have no flow in the window"
    near = float(places.km(river).min())
    where = "belongs to another river" if near <= reach else f"{reach:g} km are allowed"
    return (
        f"no station of the dataset belongs to it: the nearest is {near:.1f} km away, "
        f"and {where}"
    )


def _from_stations(
    listed: _RiverList,
    path: str | Path,
    grid: str | Path,
    window: tuple[np.datetime64, np.datetime64],
) -> _ExpectedFlow:
    """Return the mean flow in the window of the stations that belong to each river.

    Never raises for a file that cannot be read: the flows are then not known, and the
    reason is given. Raises a ``ValueError`` for a mistake in the ``factors`` of the list.
    """
    rivers = listed.rivers
    flow = np.full(len(rivers), math.nan)

    def expected(said: list[str], **fields: Any) -> _ExpectedFlow:
        for k, river in enumerate(rivers):
            if math.isnan(flow[k]):
                said[k] = f"its expected flow is not known ({said[k]})"
            if river.discharge is not None:
                said[k] += f"; {_said(river.discharge)} are listed"
        carried = "the flow of its stations"
        return _ExpectedFlow(flow, said, carried, from_stations=True, **fields)

    try:
        stations = _open_stations(path)
    except _CouldNotEvaluate as exc:
        return expected([str(exc)] * len(rivers), fault=str(exc))
    with stations.ds:
        factor, given = stations.factors(listed.factors)
        _, owner = _owners(listed, stations.places, stations.size)
        some = np.flatnonzero(owner >= 0)
        try:
            at = stations.covering(*window)
            mean, missing = stations.mean_flow(at, some)
        except _CouldNotEvaluate as exc:
            return expected([str(exc)] * len(rivers), fault=str(exc))
        coast, fault = None, None
        if listed.coast_km is not None:
            # a reading of its own, so that a fault in it leaves the rivers alone
            try:
                coast = _coast_total(listed, stations, grid, at, factor)
            except _CouldNotEvaluate as exc:
                fault = str(exc)

    mean *= factor
    said = []
    for k, river in enumerate(rivers):
        mine = np.flatnonzero(owner == k)
        total, gone = float(mean[mine].sum()), int(missing[mine].sum())
        if gone:
            # the river file has lost the same water, so the two would agree
            words = (
                f"{gone} value(s) are missing in the window at its {mine.size} "
                f"station(s) of the dataset, which have {_said(total)} without them"
            )
        elif total > 0:
            flow[k] = total
            words = (
                f"{_said(total)} at {mine.size} station(s) of the dataset, "
                f"{int(given[mine].sum())} of them with a factor"
            )
        else:
            reach = listed.reach(river)
            words = _why_no_flow(river, reach, stations.places, mine.size)
        said.append(words)
    beside = f"{_said(np.nansum(flow))} at the stations of the listed rivers"
    if bare := [rivers[k].name for k in np.flatnonzero(np.isnan(flow))]:
        beside += f" (none for {', '.join(bare)})"
    if coast is not None:
        beside += f"; {coast}"
    note = (
        f"{stations.what}: {at.size} records, {missing.sum()} missing value(s) at the "
        f"{some.size} stations that count"
    )
    return expected(said, beside=beside, fault=fault, note=note)


# -- the comparison ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tracers:
    """The concentrations of the listed tracers by calendar month, over ``entries``."""

    names: list[str]  # those the file has
    entries: np.ndarray
    water: np.ndarray  # (month, entry)
    load: np.ndarray  # (month, tracer, entry)
    when: str

    def of(self, tracer: str, cells: _Cells, some: np.ndarray):
        """Return the water and the load of the cells ``some``: ``(month, cell)`` each."""
        at = np.searchsorted(self.entries, cells.entry[some])
        share = cells.fraction[some]
        k = self.names.index(tracer)
        return self.water[:, at] * share, self.load[:, k, at] * share


def _worst_month(
    water: np.ndarray, load: np.ndarray, expected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the largest difference from ``expected``, in per cent, and its month.

    ``water`` and ``load`` begin with the month. NaN and -1 where no month has water.
    """
    expected = expected.reshape(12, *[1] * (water.ndim - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        off = 100 * np.abs(load / water / expected - 1)
    known = np.where(water > 0, off, -1.0)
    month = known.argmax(axis=0)
    largest = known.max(axis=0)
    dry = largest < 0
    return np.where(dry, math.nan, largest), np.where(dry, -1, month)


@dataclass(frozen=True)
class _Comparison:
    """The file's water against the list: what the records and the table are made of."""

    listed: _RiverList
    expected: _ExpectedFlow
    forcing: _Forcing
    source: str
    when: str
    mean: np.ndarray  # of each entry, m3/s
    nearest: np.ndarray  # of each entry: the nearest listed river
    owner: np.ndarray  # and the one it belongs to, or -1
    tracers: _Tracers
    records_note: str

    # one element per cell
    @functools.cached_property
    def flow(self) -> np.ndarray:
        """The mean flow into each cell in the window."""
        cells = self.forcing.cells
        return self.mean[cells.entry] * cells.fraction

    @functools.cached_property
    def river_of(self) -> np.ndarray:
        """The river each cell's entry belongs to, or -1."""
        return self.owner[self.forcing.cells.entry]

    @functools.cached_property
    def share(self) -> np.ndarray:
        """Each cell's share of its river's flow; NaN without a river or without flow."""
        with np.errstate(invalid="ignore", divide="ignore"):
            share = self.flow / self.river_flow[self.river_of]
        return np.where((self.river_of >= 0) & np.isfinite(share), share, math.nan)

    @functools.cached_property
    def listed_flow(self) -> np.ndarray:
        """The flow into each cell when every listed river carries its expected flow."""
        return np.where(self.river_of >= 0, self.share * self.expected_flow, self.flow)

    @functools.cached_property
    def expected_flow(self) -> np.ndarray:
        """The expected flow of each cell's river; NaN without one, or if not known."""
        return np.where(self.river_of >= 0, self.expected.flow[self.river_of], math.nan)

    # one element per listed river, and one per entry
    @functools.cached_property
    def river_flow(self) -> np.ndarray:
        mine = self.river_of >= 0
        return np.bincount(
            self.river_of[mine], self.flow[mine], minlength=len(self.listed.rivers)
        )

    @functools.cached_property
    def entry_flow(self) -> np.ndarray:
        return np.bincount(
            self.forcing.cells.entry, self.flow, minlength=self.mean.size
        )

    # -- records

    def _record(self, check_id: str, quantity: str, message: str, **fields):
        fields.setdefault("when", self.when)
        return CheckRecord(
            id=check_id,
            source=self.source,
            quantity=quantity,
            message=message,
            **fields,
        )

    def _place(self, cell: int) -> dict[str, float]:
        cells = self.forcing.cells
        return {"lon": float(cells.lon[cell]), "lat": float(cells.lat[cell])}

    def _cell(self, cell: int) -> str:
        cells = self.forcing.cells
        name = self.forcing.names[cells.entry[cell]]
        return (
            f"cell eta_rho={cells.row[cell]}, xi_rho={cells.col[cell]} "
            f"(lon {cells.lon[cell]:.2f}, lat {cells.lat[cell]:.2f}) of entry {name!r}"
        )

    def records(self) -> list[CheckRecord]:
        out = []
        for k, river in enumerate(self.listed.rivers):
            out += self._river(k, river)
        out.append(self._largest_cell())
        unlisted = np.where(
            self.river_of < 0, self.entry_flow[self.forcing.cells.entry], 0
        )
        out.append(
            self._largest_entry(
                "rivers.largest_unlisted_flow", unlisted, "of no listed river"
            )
        )
        cells = self.forcing.cells
        for area in self.listed.areas:
            inside = area.holds(cells.lon, cells.lat)
            out.append(
                self._largest_entry(
                    f"rivers.area_flow.{area.name}",
                    np.where(inside, unlisted, 0),
                    f"of no listed river with a cell in {area.name}",
                )
            )
        out.append(self._total())
        for k, river in enumerate(self.listed.rivers):
            out += [self._tracer(k, river, tracer) for tracer in river.tracers]
        return out

    def _river(self, k: int, river: _River) -> list[CheckRecord]:
        """Return how much of its expected flow a river has, and how far away it enters."""
        cells, reach = self.forcing.cells, self.listed.reach(river)
        mine = np.flatnonzero(self.river_of == k)
        said = self.expected.said[k]
        about: dict[str, Any] = {"where": {"lon": river.lon, "lat": river.lat}}
        if math.isnan(self.expected.flow[k]):
            about |= {"level": UNEVALUATED, "cause": FAULT}
        else:
            about["value"] = float(self.river_flow[k] / self.expected.flow[k])
        expected = "" if river.cells is None else f"; {river.cells} cell(s) are listed"
        flow_id = f"rivers.flow_ratio.{river.name}"
        if not mine.size:
            km = np.where(self.entry_flow[cells.entry] > 0, cells.km(river), math.inf)
            near = int(km.argmin())
            message = (
                f"no water: no entry within {reach:g} km belongs to it, and "
                f"{said}{expected}"
            )
            if math.isfinite(km[near]):
                message += (
                    f". The nearest water is {km[near]:.1f} km away: "
                    f"{_said(self.flow[near])} in {self._cell(near)}"
                )
            return [self._record(flow_id, _FLOW, message, **about)]
        entries = np.unique(cells.entry[mine])
        largest = entries[self.entry_flow[entries].argmax()]
        far = cells.km(river)[mine]
        farthest = int(mine[far.argmax()])
        return [
            self._record(
                flow_id,
                _FLOW,
                f"{_said(self.river_flow[k])}, and {said}: "
                f"{mine.size} cell(s) in {entries.size} entries within {reach:g} km, the "
                f"largest entry {_said(self.entry_flow[largest])} in "
                f"{int((cells.entry[mine] == largest).sum())} cell(s){expected}",
                **about,
            ),
            self._record(
                f"rivers.farthest_cell_km.{river.name}",
                "distance",
                f"{far.max():.1f} km from its position to {self._cell(farthest)}, with "
                f"{_said(self.flow[farthest])}",
                value=float(far.max()),
                where=self._place(farthest),
            ),
        ]

    def _largest_cell(self) -> CheckRecord:
        unknown = (self.river_of >= 0) & np.isnan(self.expected_flow)
        if unknown.any():
            k = int(self.flow.argmax())
            first, *more = np.unique(self.river_of[unknown])
            message = (
                f"{self.listed.rivers[first].name}: {self.expected.said[first]}"
                + (f", and so for {len(more)} more river(s)" if more else "")
                + f"; in the window the largest is {_said(self.flow[k])} into "
                f"{self._cell(k)}"
            )
            return self._record(
                "rivers.largest_cell_flow",
                _FLOW,
                message,
                level=UNEVALUATED,
                cause=FAULT,
            )
        # a river without any flow has no shares, and its ratio of 0 says so
        flow = np.nan_to_num(self.listed_flow)
        k = int(flow.argmax())
        message = f"{_said(flow[k])} into {self._cell(k)}"
        if (of := self.river_of[k]) >= 0:
            message += (
                f", {self.share[k]:.1%} of {self.listed.rivers[of].name}, when that "
                f"carries {self.expected.carried}; {_said(self.flow[k])} in the window"
            )
        else:
            message += ", of no listed river, in the window"
        return self._record(
            "rivers.largest_cell_flow",
            _FLOW,
            message,
            value=float(flow[k]),
            where=self._place(k),
        )

    def _largest_entry(self, check_id: str, flow: np.ndarray, what: str) -> CheckRecord:
        """Return the entry with the largest ``flow``, which is given at each cell."""
        most = float(flow.max())
        if not most > 0:
            return self._record(check_id, _FLOW, f"no water {what}", value=0.0)
        # of its cells, the one with the most water
        k = int(np.where(flow == most, self.flow, -1.0).argmax())
        nearest = self.listed.rivers[self.nearest[self.forcing.cells.entry[k]]]
        km = float(self.forcing.cells.km(nearest)[k])
        others = np.unique(self.forcing.cells.entry[flow > 0]).size - 1
        return self._record(
            check_id,
            _FLOW,
            f"{_said(most)}, the largest entry {what}: {self._cell(k)}, {km:.0f} km from "
            f"{nearest.name}, the nearest listed river; {others} smaller one(s)",
            value=most,
            where=self._place(k),
        )

    def _total(self) -> CheckRecord:
        cells = self.forcing.cells
        placed = np.zeros(self.mean.size, dtype=bool)
        placed[cells.entry] = True
        total, lost = float(self.flow.sum()), float(self.mean[~placed].sum())
        message = f"{_said(total)} in {int(placed.sum())} entries"
        if self.listed.total is not None:
            message += (
                f"; {_said(self.listed.total)} are listed, "
                f"{total / self.listed.total:.2f} times that"
            )
        if lost > 0:
            message += (
                f"; {_said(lost)} more are in entries with no cell and never enter"
            )
        for more in (self.expected.beside, self.expected.fault):
            if more:
                message += f"; {more}"
        judged: dict[str, Any] = {"value": total, "level": "info"}
        if self.expected.fault is not None:
            judged = {"level": UNEVALUATED, "cause": FAULT}
        return self._record(
            "rivers.total_flow",
            _FLOW,
            f"{message}; {self.records_note}; list: {self.listed.source}",
            **judged,
        )

    def tracer_cells(self, k: int, river: _River) -> np.ndarray:
        """Return where a river's tracers are judged, as a mask over the cells."""
        if river.tracers_within_km is None:
            return self.river_of == k
        return self.forcing.cells.km(river) <= river.tracers_within_km

    def _tracer(self, k: int, river: _River, tracer: str) -> CheckRecord:
        cells, got = self.forcing.cells, self.tracers
        check_id = f"rivers.tracer_error_pct.{river.name}.{tracer}"
        about = {"when": got.when, "where": {"lon": river.lon, "lat": river.lat}}
        if tracer not in got.names:
            return self._record(
                check_id,
                tracer,
                f"the file has no tracer {tracer!r}, only {self.forcing.tracers}",
                level=UNEVALUATED,
                cause=FAULT,
                **about,
            )
        some = self.tracer_cells(k, river)
        water, load = (x.sum(axis=1) for x in got.of(tracer, cells, some))
        expected = np.broadcast_to(np.array(river.tracers[tracer], dtype=float), 12)
        worst, month = _worst_month(water, load, expected)
        where = (
            "of its entries"
            if river.tracers_within_km is None
            else f"within {river.tracers_within_km:g} km"
        )
        if month < 0:
            return self._record(
                check_id,
                tracer,
                f"no water {where}, so there is no {tracer} to judge",
                level=UNEVALUATED,
                cause=FAULT,
                **about,
            )
        message = (
            f"{load[month] / water[month]:.5g} in {_MONTHS[month]}, the month that "
            f"differs most, and {expected[month]:.5g} is listed; mean of the "
            f"{int(some.sum())} cell(s) {where}, weighted by their flow"
        )
        if dry := [_MONTHS[m] for m in np.flatnonzero(water <= 0)]:
            message += f"; not judged, without records or water: {', '.join(dry)}"
        # an entry has one concentration, so one of its cells is enough to judge it
        judged = np.isin(cells.entry, cells.entry[some])
        beyond = (self.river_of == k) & ~judged
        if (lost := float(self.flow[beyond].sum())) > 0:
            message += (
                f"; entries of its own with no cell there are not judged: "
                f"{int(beyond.sum())} cell(s), {_said(lost)}"
            )
        return self._record(check_id, tracer, message, value=float(worst), **about)

    def without_carbon(self, bare: np.ndarray) -> CheckRecord:
        """Return the record of the entries ``bare``, which carry neither ALK nor DIC."""
        flow = self.entry_flow[bare]
        message = f"{bare.size} entries with flow have no {' and no '.join(_CARBON)}"
        if bare.size:
            name = self.forcing.names[bare[flow.argmax()]]
            message += f" at any time; the largest is {name!r}, {_said(flow.max())}"
        return self._record(
            "rivers.without_carbon",
            _FLOW,
            message,
            value=float(flow.sum()),
            level="info",
        )

    # -- the table

    def table(self) -> pd.DataFrame:
        """Return one row per cell, the largest flow first."""
        cells = self.forcing.cells
        rivers = np.array([r.name for r in self.listed.rivers], dtype=object)
        nearest = self.nearest[cells.entry]
        km = np.zeros(nearest.size)
        for k, river in enumerate(self.listed.rivers):
            here = nearest == k
            km[here] = cells.km(river)[here]
        in_area = np.full(nearest.size, "", dtype=object)
        for area in self.listed.areas:
            inside = area.holds(cells.lon, cells.lat)
            in_area[inside] = [f"{x} {area.name}".strip() for x in in_area[inside]]
        first = self.forcing.files[0]
        columns = {
            "river": np.where(self.river_of >= 0, rivers[nearest], ""),
            "area": in_area,
            "entry": first.ids[cells.entry],
            "name": np.array(self.forcing.names, dtype=object)[cells.entry],
            "eta_rho": cells.row,
            "xi_rho": cells.col,
            "lon": cells.lon,
            "lat": cells.lat,
            "nearest_listed": rivers[nearest],
            "distance_km": km,
            "share_of_river": self.share,
            "flow_m3s": self.flow,
            "flow_at_listed_m3s": self.listed_flow,
        }
        if self.expected.from_stations:
            columns["station_total_m3s"] = self.expected_flow
        columns |= self._tracer_columns()
        table = pd.DataFrame(columns)
        return table.sort_values("flow_m3s", ascending=False, kind="stable").set_index(
            "river"
        )

    def _tracer_columns(self) -> dict[str, np.ndarray]:
        """Return each listed tracer's largest difference at each cell, in per cent.

        A cell near two rivers that list the tracer is compared with the nearer one.
        """
        cells = self.forcing.cells
        out = {}
        for tracer in self.tracers.names:
            off = np.full(cells.entry.size, math.nan)
            best = np.full(cells.entry.size, math.inf)
            for k, river in enumerate(self.listed.rivers):
                if tracer not in river.tracers:
                    continue
                km = cells.km(river)
                some = np.flatnonzero(self.tracer_cells(k, river) & (km < best))
                expected = np.array(river.tracers[tracer], dtype=float)
                expected = np.broadcast_to(expected, 12)
                water, load = self.tracers.of(tracer, cells, some)
                off[some] = _worst_month(water, load, expected)[0]
                best[some] = km[some]
            out[f"{tracer}_error_pct"] = off
        return out


def _nothing(
    listed: _RiverList, source: str, when: str, reason: str, cause: str | None
) -> list[CheckRecord]:
    """Return every record the check could have given, for a file it could not judge."""
    ids = []
    for r in listed.rivers:
        ids += [f"rivers.flow_ratio.{r.name}", f"rivers.farthest_cell_km.{r.name}"]
    ids += ["rivers.largest_cell_flow", "rivers.largest_unlisted_flow"]
    ids += [f"rivers.area_flow.{a.name}" for a in listed.areas]
    ids += ["rivers.total_flow"]
    ids += [
        f"rivers.tracer_error_pct.{r.name}.{tracer}"
        for r in listed.rivers
        for tracer in r.tracers
    ]
    ids += ["rivers.without_carbon"]
    return [
        CheckRecord(
            id=check_id,
            source=source,
            quantity="(all)",
            message=reason,
            when=when,
            level=UNEVALUATED,
            cause=cause,
        )
        for check_id in ids
    ]


def rivers_expected(
    files: _Files,
    grid: str | Path,
    expected: str | Path,
    *,
    start: str,
    end: str,
    tracers_start: str | None = None,
    tracers_end: str | None = None,
    stations: str | Path | None = None,
) -> CheckResult:
    """Compare the water of a river-forcing file with a list of the rivers that were meant.

    Each entry of the file (one ID of ``river_index``, with all its cells) belongs to the
    listed river nearest to it, by the mean distance of its cells weighted by their water,
    if one of these cells is within the distance the list gives for this river, and to no
    river otherwise. A river's flow is that of all its entries. So a river counts as there wherever roms-tools put it near its position
    and whatever it is called in the file, and also when it is spread over several cells
    or shares one with another station.

    Parameters
    ----------
    files
        The river-forcing file, as roms-tools writes it: a path, a list of paths, or a
        glob. Several files are joined along ``river_time``.
    grid
        The grid file they were made for (``lon_rho``, ``lat_rho``, and ``mask_rho`` for
        ``coast_km``).
    expected
        The list of rivers (YAML): its ``source``, a ``within_km`` in km for the rivers
        that give none, the ``total`` flow if there is one to compare with, and the
        ``rivers``, each with ``name``, ``lat``, ``lon`` and ``discharge`` in m3/s, and
        if wanted ``within_km``, ``cells``, ``tracers`` and ``tracers_within_km``.
        ``areas`` are circles (``lat``, ``lon``, ``within_km``) or a ``polygon`` of
        ``[lon, lat]`` points. With ``stations`` a river needs no ``discharge``, and the
        list may have ``factors``, each with ``name``, ``lat``, ``lon``, ``within_km``
        and ``factor``, and ``coast_km``.
    start, end
        The window of the mean flow, ``end`` not included. The file must cover it.
    tracers_start, tracers_end
        The window of the tracers, if it is another one.
    stations
        The file of the river dataset the forcing was made from, as roms-tools reads it
        (``FLOW`` over ``time`` and ``station``, ``lat_mou``, ``lon_mou``, and if it is
        there ``ratio_m2s``). The expected flow of a river is then not its ``discharge``
        but the mean over the window of the flow of the stations that belong to it: those
        nearest to it of all listed rivers, and within its distance. Before that, the
        flow of every station near a position in ``factors`` is multiplied by the factor
        given there.

    Returns
    -------
    CheckResult
        The records and a table of every river cell, the largest flow first. These
        records have a value and no level, so the limits file decides them:

        * ``rivers.flow_ratio.<river>``, the river's mean flow over its expected flow, which
          is its ``discharge`` or that of its stations. It is 0 for a river that is not
          there;
        * ``rivers.farthest_cell_km.<river>``, from its position to its farthest cell. A
          river that is not there has none;
        * ``rivers.largest_cell_flow``, the largest flow into one cell when every listed
          river carries its expected flow, m3/s;
        * ``rivers.largest_unlisted_flow``, the largest entry of no listed river, m3/s;
        * ``rivers.area_flow.<area>``, the largest of those with a cell in the area;
        * ``rivers.tracer_error_pct.<river>.<tracer>``, the largest difference of any
          calendar month from the listed concentration, in per cent. The mean over a
          river's cells is weighted by their flow.

        ``rivers.total_flow`` and, for a file that has both tracers,
        ``rivers.without_carbon`` (the flow of the entries whose water never has ALK or
        DIC) are ``info``. With ``stations``, the message of ``rivers.total_flow`` also
        has the flow of the stations of all listed rivers, and with ``coast_km`` that of
        every station within this distance of a land cell with a wet neighbor.

        All of them are ``unevaluated`` with the cause ``fault``, and the reason, when the
        file or the grid cannot be read or lacks a variable, when its time axis is a
        climatology or does not cover the window, or when a flow is negative or a value
        not finite. For the same faults in ``stations`` this holds for the ratios,
        ``rivers.largest_cell_flow`` and ``rivers.total_flow``, and the others are judged.
        A station without a position is such a fault too. A river that no station belongs
        to, or whose stations have no flow or a missing value in the window, has an
        ``unevaluated`` ratio. Raises for a mistake in the arguments or in the
        list, and for a position in ``factors`` with no station near it, or with one that
        another has too.
    """
    listed = _read_list(expected, with_stations=stations is not None)
    window = _time("start", start), _time("end", end)
    tracer_window = (
        window[0] if tracers_start is None else _time("tracers_start", tracers_start),
        window[1] if tracers_end is None else _time("tracers_end", tracers_end),
    )
    for a, b in (window, tracer_window):
        if a >= b:
            raise ValueError(f"the window ends at {b}, not after its start, {a}")
    source, when = _label(files), "/".join(map(_day, window))
    # not in the block below, which takes a ValueError for a damaged river file
    flows = (
        _from_list(listed)
        if stations is None
        else _from_stations(listed, stations, grid, window)
    )
    try:
        return _compare(files, grid, listed, flows, window, tracer_window, source, when)
    except _CouldNotEvaluate as exc:
        reason, cause = str(exc), exc.cause
    except _DAMAGED as exc:
        reason, cause = f"the river file cannot be read: {exc}", FAULT
    return CheckResult(_nothing(listed, source, when, reason, cause))


def _compare(
    files: _Files,
    grid: str | Path,
    listed: _RiverList,
    flows: _ExpectedFlow,
    window: tuple[np.datetime64, np.datetime64],
    tracer_window: tuple[np.datetime64, np.datetime64],
    source: str,
    when: str,
) -> CheckResult:
    forcing = _open_forcing(files, grid)
    at = forcing.covering(*window)
    names = [
        name
        for name in dict.fromkeys(t for r in listed.rivers for t in r.tracers)
        if name in forcing.tracers
    ]
    tracers_at = forcing.covering(*tracer_window) if names else at
    nearest, owner = _owners(listed, forcing.cells, len(forcing.names))

    times = forcing.times[at]
    notes = [f"{at.size} records, {_day(times[0])} to {_day(times[-1])}"]
    if forcing.twice:
        notes.append(
            f"{forcing.twice} time(s) are in two files, and the earlier is used"
        )
    if any("discharge_climatology" in f._ds.attrs for f in forcing.files):
        notes.append("the flow is a climatology repeated on these dates")
    if flows.note:
        notes.append(flows.note)

    # the entries whose tracers are judged: those with a cell near a river that lists some
    cells = forcing.cells
    wanted = np.zeros(cells.entry.size, dtype=bool)
    for k, river in enumerate(listed.rivers):
        if river.tracers_within_km is not None:
            wanted |= cells.km(river) <= river.tracers_within_km
        elif river.tracers:
            wanted |= owner[cells.entry] == k
    entries = np.unique(cells.entry[wanted])
    index = [forcing.tracers.index(name) for name in names]
    if names and entries.size:
        water, load = forcing.by_month(tracers_at, index, entries)
    else:
        water = np.zeros((12, entries.size))
        load = np.zeros((12, len(names), entries.size))

    found = _Comparison(
        listed=listed,
        expected=flows,
        forcing=forcing,
        source=source,
        when=when,
        mean=forcing.mean_flow(at),
        nearest=nearest,
        owner=owner,
        tracers=_Tracers(
            names, entries, water, load, "/".join(map(_day, tracer_window))
        ),
        records_note="; ".join(notes),
    )
    records = found.records()
    if all(name in forcing.tracers for name in _CARBON):
        carbon = [forcing.tracers.index(name) for name in _CARBON]
        flowing = np.flatnonzero(found.entry_flow > 0)
        records.append(found.without_carbon(forcing.without(at, carbon, flowing)))
    return CheckResult(records, found.table())


# -- the stations that were adjusted ------------------------------------------------------

#: What roms-tools records of each adjusted station: a variable ``adjusted_<name>`` each.
_STATION = ("entry", "station", "lat", "lon", "distance", "discharge_factor")
_BEFORE_AFTER = ("discharge_before", "discharge_after")
_ADJUSTED_CARBON = ("alk", "dic")


def _adjusted(path: Path, ds: xr.Dataset) -> pd.DataFrame | None:
    """Return a river file's adjusted stations, or ``None`` if it records none."""
    if not any(str(name).startswith("adjusted_") for name in ds.variables):
        return None
    wanted = [f"adjusted_{n}" for n in (*_STATION, *_BEFORE_AFTER, *_ADJUSTED_CARBON)]
    if missing := [name for name in wanted if name not in ds.variables]:
        raise _CouldNotEvaluate(
            FAULT, f"river file {str(path)!r} has adjusted stations, and no {missing}"
        )
    columns: dict[str, Any] = {}
    for name in (*_STATION, *_BEFORE_AFTER):
        values = ds[f"adjusted_{name}"].values
        text = name in ("entry", "station")
        columns[name] = _text(values) if text else values.astype("float64")
        if name in _BEFORE_AFTER and (bad := unusable(columns[name])).any():
            raise _CouldNotEvaluate(
                FAULT,
                f"river file {str(path)!r}: adjusted_{name} is not finite at "
                f"{int(bad.sum())} station(s), the first {columns['station'][int(bad.argmax())]!r}",
            )
    for name in _ADJUSTED_CARBON:
        for month, values in enumerate(ds[f"adjusted_{name}"].values.T, start=1):
            columns[f"{name}_{month:02d}"] = values.astype("float64")
    return pd.DataFrame(columns)


def stations_adjusted(files: _Files) -> CheckResult:
    """Show which stations of the river dataset were adjusted, as the file records it.

    roms-tools can scale the discharge of the stations near a position and set their
    alkalinity and DIC (``station_adjustments`` of its ``RiverForcing``), and then lists
    these stations in the river file, in variables named ``adjusted_*``.

    Parameters
    ----------
    files
        The river-forcing file: a path, a list of paths, or a glob. Several files must
        have adjusted the same stations in the same way. Each records the mean flow over
        its own dates, so the table has the mean of these, weighted by the files' number
        of records.

    Returns
    -------
    CheckResult
        A table with one row per station, and three records of level ``info``:
        ``rivers.adjusted_stations``, how many there are, and
        ``rivers.adjusted_flow_before`` and ``rivers.adjusted_flow_after``, their summed
        mean flow in m3/s before and after. All are 0 for a file in which nothing was
        adjusted. The flows are those of the stations, before roms-tools merges the ones
        that share a cell and sets the smallest to 0.

        They are ``unevaluated`` with the cause ``fault`` when a file is missing or cannot
        be read, when a flow it records is not finite, or when the files differ in what
        was adjusted.
    """
    source = _label(files)

    def record(name: str, quantity: str, message: str, **fields) -> CheckRecord:
        return CheckRecord(
            id=f"rivers.adjusted_{name}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    quantities = {"stations": "stations", "flow_before": _FLOW, "flow_after": _FLOW}
    try:
        table = _joined_stations(_paths(files))
    except _CouldNotEvaluate as exc:
        reason, cause = str(exc), exc.cause
    except (OSError, RuntimeError) as exc:  # what netCDF raises for a damaged file
        reason, cause = f"the river file cannot be read: {exc}", FAULT
    else:
        if table is None:
            return CheckResult(
                [
                    record(name, what, "nothing was adjusted", value=0.0, level="info")
                    for name, what in quantities.items()
                ]
            )
        before, after = (float(table[name].sum()) for name in _BEFORE_AFTER)
        by_entry = "; ".join(
            f"{name}: {len(rows)} station(s), {_said(rows[_BEFORE_AFTER[0]].sum())} "
            f"before and {_said(rows[_BEFORE_AFTER[1]].sum())} after"
            for name, rows in table.groupby("entry", sort=False)
        )
        said = {
            "stations": (len(table), by_entry),
            "flow_before": (before, f"{_said(before)} at {len(table)} station(s)"),
            "flow_after": (after, f"{_said(after)}, and {_said(before)} before"),
        }
        return CheckResult(
            [
                record(name, what, said[name][1], value=said[name][0], level="info")
                for name, what in quantities.items()
            ],
            table.set_index("entry"),
        )
    return CheckResult(
        [
            record(name, what, reason, level=UNEVALUATED, cause=cause)
            for name, what in quantities.items()
        ]
    )


def _joined_stations(paths: list[Path]) -> pd.DataFrame | None:
    """Return the one record of adjusted stations that all the files have."""
    tables, weights = [], []
    for path in paths:
        ds = _open_river_file(path)
        tables.append(_adjusted(path, ds))
        weights.append(ds.sizes["river_time"])
    first = tables[0]
    flows = list(_BEFORE_AFTER)
    for path, other in zip(paths[1:], tables[1:], strict=True):
        if first is None or other is None:
            same = first is other
        else:
            same = first.drop(columns=flows).equals(other.drop(columns=flows))
        if not same:
            raise _CouldNotEvaluate(
                FAULT,
                f"{str(paths[0])!r} and {str(path)!r} do not have the same stations "
                "adjusted in the same way",
            )
    if first is None:
        return None
    means = np.average([t[flows].to_numpy() for t in tables], axis=0, weights=weights)
    return first.assign(**dict(zip(flows, means.T, strict=True)))


# -- the water of two files, year by year -------------------------------------------------


@dataclass(frozen=True)
class _Flows:
    """One river file, for its flow alone: no grid is needed."""

    source: str
    _ds: xr.Dataset
    times: np.ndarray  # datetime64[ns]
    names: list[str]
    ids: np.ndarray

    @property
    def n_times(self) -> int:
        return self.times.size


def _open_flows(path: Path) -> _Flows:
    ds = _open_river_file(path)
    _require_no_climatology(path, ds)
    if set(ds[_FLOW].dims) != {"river_time", "nriver"} or not ds.sizes["nriver"]:
        raise _CouldNotEvaluate(
            FAULT,
            f"river file {str(path)!r}: {_FLOW} is over {ds[_FLOW].dims}, and needs "
            "river_time and at least one nriver",
        )
    # the model takes the numbers as m3/s whatever the label says
    label = str(ds[_FLOW].attrs.get("units", "")).strip()
    unit = units.parse(label) if label else None
    if unit is not None and unit != units.parse("m3/s"):
        raise _CouldNotEvaluate(
            FAULT, f"river file {str(path)!r}: {_FLOW} is in {label!r}, not in m3/s"
        )
    times = _decode_times(ds)
    _require_dates(times, f"river file {str(path)!r}")
    n = ds.sizes["nriver"]
    ids = ds["nriver"].values if "nriver" in ds.variables else np.arange(1, n + 1)
    names = _text(ds["river_name"].values) if "river_name" in ds.variables else []
    return _Flows(str(path), ds, times, names, ids)


@dataclass(frozen=True)
class _Side:
    """The river files of one side, joined along time."""

    files: list[_Flows]
    times: np.ndarray  # datetime64[s], increasing
    file: np.ndarray
    record: np.ndarray

    @property
    def entries(self) -> int:
        return len(self.files[0].ids)

    def total(self, at: np.ndarray) -> np.ndarray:
        """Return the flow of all entries at each of the records ``at``, in m3/s."""
        total = np.zeros(at.size)
        for k, file in enumerate(self.files):
            mine = np.flatnonzero(self.file[at] == k)
            if not mine.size:
                continue
            records = self.record[at[mine]]
            first = int(records.min())
            q = _read_flows(file._ds, slice(first, int(records.max()) + 1))
            q = q[records - first]
            _require_flows(q, file.source, file.names, self.times[at[mine]])
            total[mine] = q.sum(axis=1)
        return total


def _open_side(files: _Files) -> _Side:
    opened = [_open_flows(path) for path in _paths(files)]
    opened.sort(key=lambda f: f.times[0])
    first = opened[0]
    for other in opened[1:]:
        if first.names != other.names or not np.array_equal(first.ids, other.ids):
            raise _CouldNotEvaluate(
                FAULT,
                f"{first.source} and {other.source} do not have the same rivers, so "
                "they cannot be joined",
            )
    times, file, record, once = _in_time_order(opened)
    return _Side(opened, times[once], file[once], record[once])


def _year_difference(one: _Side, other: _Side, year: int) -> tuple[float, str]:
    """Return the difference of a year's mean flow in per cent, and what was found."""
    start, end = (np.datetime64(f"{y:04d}-01-01", "s") for y in (year, year + 1))
    at = []
    for what, side in (("the file", one), ("the reference", other)):
        try:
            at.append(_covering(side.times, start, end))
        except _CouldNotEvaluate as exc:
            raise _CouldNotEvaluate(exc.cause, f"{what}: {exc}") from exc
    here, there = one.times[at[0]], other.times[at[1]]
    if not np.array_equal(here, there):
        odd = np.setxor1d(here, there)
        raise _CouldNotEvaluate(
            FAULT,
            f"not the same record times: {here.size} in the file and {there.size} in "
            f"the reference, and {odd[0]} is only in one",
        )
    flow, reference = (float(s.total(a).mean()) for s, a in zip((one, other), at))
    said = (
        f"{flow:.6g} m3/s in {here.size} records of {one.entries} entries, against "
        f"{reference:.6g} m3/s in {there.size} records of {other.entries} entries of "
        "the reference"
    )
    if not reference:
        raise _CouldNotEvaluate(FAULT, f"the reference has no flow: {said}")
    return 100 * abs(flow - reference) / reference, said


def total_flow(files: _Files, reference: _Files, years: Sequence[int]) -> CheckResult:
    """Say whether two river-forcing files carry the same water, year by year.

    For each year, the flow of all entries is summed at each record and averaged over
    the year's records, in each of the two.

    Parameters
    ----------
    files, reference
        Each a river-forcing file, as roms-tools writes it: a path, a list of paths, or
        a glob. Several files of one side are joined along ``river_time``, and must have
        the same rivers. The two sides may have different entries and cover different
        periods.
    years
        The years to compare, such as ``[2012, 2013]``.

    Returns
    -------
    CheckResult
        For each year ``river_total_flow.difference_pct``, with the year as ``when``:
        the size of the difference in per cent of the reference's flow. It has no level,
        so a limits file decides it. It is ``unevaluated``, cause ``fault``, when a file
        is missing, cannot be read or is on both sides, when its flow is labeled with
        another unit than m3/s, when a side does not cover the year, when the two do not
        have the same record times in it, when a flow is negative or not finite, or when
        the reference has no flow.
    """
    if isinstance(years, str | int) or not list(years):
        raise ValueError(f"years: give a list of years, not {years!r}")
    if wrong := [y for y in years if isinstance(y, bool) or not isinstance(y, int)]:
        raise ValueError(f"years: {wrong[0]!r} is not a year")
    source = f"{_label(files)} against {_label(reference)}"

    def record(year: int, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id="river_total_flow.difference_pct",
            source=source,
            quantity=_FLOW,
            when=str(year),
            message=message,
            **fields,
        )

    def unread(year: int, reason: str, cause: str | None = FAULT) -> CheckRecord:
        return record(
            year, f"could not evaluate: {reason}", level=UNEVALUATED, cause=cause
        )

    try:
        one, other = _open_side(files), _open_side(reference)
        for path, there in itertools.product(_paths(files), _paths(reference)):
            if _same_file(path, there):
                raise _CouldNotEvaluate(
                    FAULT, f"{str(path)!r} is the same file on both sides"
                )
    except _CouldNotEvaluate as exc:
        return CheckResult([unread(y, str(exc), exc.cause) for y in years])
    except _DAMAGED as exc:
        reason = f"a river file cannot be read: {exc}"
        return CheckResult([unread(y, reason) for y in years])
    records = []
    for year in years:
        try:
            value, said = _year_difference(one, other, year)
        except _CouldNotEvaluate as exc:
            records.append(unread(year, str(exc), exc.cause))
        except _DAMAGED as exc:
            records.append(unread(year, f"a river file cannot be read: {exc}"))
        else:
            records.append(record(year, f"{year}: {said}", value=value))
    return CheckResult(records)
