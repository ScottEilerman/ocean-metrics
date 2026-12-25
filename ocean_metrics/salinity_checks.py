r"""Low salinity anywhere in a run, and around many named places, for ``check:`` pages.

Where a river enters a coarse model, salinity can fall close to zero or below, and the
biogeochemistry fails there. A suite's ``check:`` page calls
``ocean_metrics.salinity_checks:low_salinity`` to find the lowest salinity of the whole
run and around each place of a list, and how much of the surface around a site is fresh
in each month, in one pass over the output. If asked, the same pass counts the water
columns below a given salinity, record by record. See "Low salinity" in
``docs/guide/checks.md``.

Points can also widen what is left out "away from the rivers", for a delta that freshens
far more than the cells beside its river cells.

The places, their distances and the salinities counted below are all given by the suite;
only the method is here. Which cells are river cells comes from the river-forcing file
and a list of rivers, as for :func:`ocean_metrics.river_checks.rivers_expected`.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ocean_metrics import roms
from ocean_metrics.align import _haversine_km
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.river_checks import (
    _DAMAGED,
    _cells_of,
    _Files,
    _label,
    _open_river_file,
    _owners,
    _paths,
    _read_list,
    _RiverList,
)
from ocean_metrics.run_reading import (
    Run,
    averaging_windows,
    open_run,
    require_dims,
    unusable,
    valid_times,
    values_of,
)
from ocean_metrics.tide_checks import _NAME, _CouldNotEvaluate, _load_yaml

__all__ = ["low_salinity"]

_QUANTITY = "salt"

#: The name of the group of all wet cells among those of ``columns_below``.
_EVERYWHERE = "anywhere"

#: How far, in all, averaging windows may be from covering a month once.
_WINDOW_SLACK = np.timedelta64(1, "h")

#: How far at most a window may reach into the next month: half a week.
_LONGEST_REACH = np.timedelta64(84, "h")

#: How far apart at most, in seconds, instants must be to give a monthly mean.
_LONGEST_SPACING = 86400.0

_Positive = Annotated[float, Field(gt=0)]
_Lon = Annotated[float, Field(ge=-360, le=360)]
_Lat = Annotated[float, Field(ge=-90, le=90)]


# -- the list of places -------------------------------------------------------------------


class _Listed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _Site(_Listed):
    name: str = Field(pattern=_NAME)
    lat: _Lat
    lon: _Lon


class _Point(_Site):
    within_km: _Positive | None = None
    leave_out_km: _Positive | None = None  # from low_salinity.away_from_rivers

    @field_validator("leave_out_km", mode="before")
    @classmethod
    def _is_a_number(cls, value: Any) -> Any:
        """Refuse a key without a value: it would leave out nothing, unsaid."""
        if value is None or isinstance(value, bool):
            raise ValueError("it must be a number of km above 0")
        return value


class _Sites(_Listed):
    within_km: _Positive
    below: list[float] = Field(min_length=1)
    at: list[_Site] = Field(min_length=1)


class _PlaceList(_Listed):
    source: str = Field(min_length=1)
    within_km: _Positive | None = None
    points: list[_Point] = Field(default_factory=list)
    sites: _Sites | None = None

    @model_validator(mode="after")
    def _names_once_and_distances(self):
        at = self.sites.at if self.sites else []
        for what, group in (("point", self.points), ("site", at)):
            names = [item.name for item in group]
            if twice := sorted({n for n in names if names.count(n) > 1}):
                raise ValueError(f"{what} name(s) given more than once: {twice}")
        bare = [p.name for p in self.points if p.within_km is None]
        if self.within_km is None and bare:
            raise ValueError(f"no within_km for {bare}, and none for the whole list")
        below = self.sites.below if self.sites else []
        if len(set(below)) != len(below):
            raise ValueError(f"sites: below: gives a number twice: {below}")
        return self

    def reach(self, point: _Point) -> float:
        return self.within_km if point.within_km is None else point.within_km

    @property
    def leaving(self) -> list[_Point]:
        """The points around which cells are left out."""
        return [p for p in self.points if p.leave_out_km is not None]

    @property
    def at(self) -> list[_Site]:
        return self.sites.at if self.sites else []


def _read_places(path: str | Path) -> _PlaceList:
    what = f"list of places {str(path)!r}"
    text = Path(path).expanduser().read_text(encoding="utf-8")
    try:
        raw = _load_yaml(text)
        if raw is None:
            raise ValueError("it is empty")
        return _PlaceList.model_validate(raw)
    except (ValidationError, ValueError) as exc:
        raise ValueError(f"{what}: {exc}") from exc


# -- the river cells ----------------------------------------------------------------------


@dataclass(frozen=True)
class _RiverCells:
    """The cells left out around rivers, or why they are not known."""

    near: np.ndarray | None  # of each wet cell: a river cell or beside one
    note: str


def _beside(cells: np.ndarray) -> np.ndarray:
    """Return the ``cells`` of a 2-D mask and the eight around each, without wrapping."""
    padded = np.pad(cells, 1)
    ny, nx = cells.shape
    out = np.zeros_like(cells)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy : dy + ny, dx : dx + nx]
    return out


def _cells_of_listed(
    path: Path, listed: _RiverList, lon: np.ndarray, lat: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Return the cells of a river file's listed rivers, and the rivers without any."""
    with _open_river_file(path) as ds:
        what = f"river file {str(path)!r}"
        for name in ("river_index", "river_fraction"):
            if name not in ds.variables:
                raise _CouldNotEvaluate(FAULT, f"{what} has no {name}")
            if ds[name].shape != lon.shape:
                raise _CouldNotEvaluate(
                    FAULT,
                    f"{what}: {name} is {ds[name].shape} and the run's grid {lon.shape}",
                )
        n = ds.sizes["nriver"]
        ids = ds["nriver"].values if "nriver" in ds.variables else np.arange(1, n + 1)
        cells = _cells_of(str(path), ds, np.asarray(ids, dtype="int64"), lon, lat)
    _, owner = _owners(listed, cells, n)
    of = owner[cells.entry]
    found = np.zeros(lon.shape, dtype=bool)
    found[cells.row[of >= 0], cells.col[of >= 0]] = True
    empty = [r.name for k, r in enumerate(listed.rivers) if not (of == k).any()]
    return found, empty


def _river_cells(files: _Files, listed: _RiverList, run: Run) -> _RiverCells:
    lon = np.asarray(run.ds["lon"].values, dtype="float64")
    lat = np.asarray(run.ds["lat"].values, dtype="float64")
    try:
        first: np.ndarray | None = None
        for path in _paths(files):
            found, empty = _cells_of_listed(path, listed, lon, lat)
            if first is None:
                first, without = found, empty
            elif not np.array_equal(first, found):
                raise _CouldNotEvaluate(
                    FAULT,
                    f"the files of {_label(files)!r} do not have their listed rivers in "
                    "the same cells",
                )
    except _CouldNotEvaluate as exc:
        return _RiverCells(None, str(exc))
    except (*_DAMAGED, KeyError) as exc:
        return _RiverCells(None, f"the river file cannot be read: {exc}")
    if not first.any():
        return _RiverCells(
            None,
            f"no river of the file {_label(files)!r} belongs to a river of the list "
            f"({listed.source})",
        )
    note = f"{int(first.sum())} river cell(s) and the cells around them are left out"
    if without:
        note += f"; no cell for the listed river(s) {', '.join(without)}"
    return _RiverCells(_beside(first)[run.wet], note)


# -- the cells left out around points ---------------------------------------------------


def _left_out_around(points: list[_Point], run: Run) -> tuple[np.ndarray, str]:
    """Return which wet cells are within a point's ``leave_out_km``, and what to say.

    Only points that give ``leave_out_km`` count. A cell within several is one cell.
    """
    out = np.zeros(run.lon.size, dtype=bool)
    named, without = [], []
    for point in points:
        near = _haversine_km(run.lon, run.lat, point.lon, point.lat) <= (
            point.leave_out_km
        )
        out |= near
        if near.any():
            named.append(f"{point.name} ({point.leave_out_km:g} km)")
        else:
            without.append(f"{point.name} ({point.leave_out_km:g} km)")
    said = []
    if named:
        said.append(
            f"{int(out.sum())} wet cell(s) within the leave_out_km of the point(s) "
            f"{', '.join(named)} are left out"
        )
    if without:
        said.append(
            f"no wet cell is within the leave_out_km of the point(s) "
            f"{', '.join(without)}, so nothing is left out for them"
        )
    return out, "; ".join(said)


@dataclass(frozen=True)
class _Circle:
    """The wet cells within ``reach`` km of a place."""

    reach: float
    cells: np.ndarray  # their places among the wet cells
    nearest_km: float  # from the place to the nearest wet cell

    @classmethod
    def around(cls, run: Run, place: _Site, reach: float) -> _Circle:
        km = _haversine_km(run.lon, run.lat, place.lon, place.lat)
        nearest = float(km.min()) if km.size else np.inf
        return cls(reach, np.flatnonzero(km <= reach), nearest)


def _no_wet_cell(name: str, reach: float, nearest_km: float) -> str:
    return (
        f"no wet cell within {reach:g} km of {name}; the nearest is "
        f"{nearest_km:.1f} km away"
    )


def _with_columns(rows: list[dict], column_rows: list[dict]) -> pd.DataFrame:
    """Return the table of a check asked for ``columns_below``.

    It has ``kind``, ``when`` and ``columns`` also when there is no row of that kind, or
    no row at all.
    """
    others = pd.DataFrame(rows)
    table = pd.DataFrame(rows + column_rows)
    for name in ("name", "kind", "when", "columns"):
        if name not in table:
            table[name] = None
    # the two sorts of row lack each other's numbers: keep whole ones whole
    whole = [name for name in others if others[name].dtype.kind == "i"]
    for name in (*whole, "columns"):
        table[name] = table[name].astype("Int64")
    return table.set_index("name")


# -- the months ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Month:
    name: str  # 2012-03
    whole: bool
    held: str  # what the source has of it, in words
    left_out: int  # records at a time already counted


def _windows(run: Run) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the averaging windows of the source's records, or ``None`` if it has none.

    A source without the window variables, or with only fills in them (snapshots), has
    none.
    """
    names = roms.AVG_WINDOW_VARIABLES
    if not all(name in run.ds.variables for name in names):
        return None
    if np.logical_or(*(unusable(run.ds[name].values) for name in names)).all():
        return None
    return averaging_windows(
        run.name, run.ds, run.meta, "a month cannot be judged whole"
    )


def _uncovered(
    windows: tuple[np.ndarray, np.ndarray], first: np.datetime64, last: np.datetime64
) -> np.timedelta64:
    """Return how much of the time from ``first`` to ``last`` no window covers."""
    begin, end = windows
    order = np.argsort(begin)
    reached, gap = first, np.timedelta64(0, "s")
    for a, b in zip(begin[order], end[order], strict=True):
        if min(b, last) > reached:
            gap += max(min(a, last) - reached, np.timedelta64(0, "s"))
            reached = min(b, last)
    return gap + (last - reached)


def _windows_make(
    windows: tuple[np.ndarray, np.ndarray],
    own: np.ndarray,
    start: np.datetime64,
    end: np.datetime64,
) -> bool:
    """Return whether the mean of the ``own`` records is that of ``start`` to ``end``.

    The source's windows must cover the month, and its own ones, which alone are in the
    mean and weigh the same there, must be of one length, follow one another, and begin
    and end where the month does, give or take half a window.
    """
    begin, until = (np.sort(w[own]) for w in windows)
    length = until - begin
    reach = min(length.max() / 2, _LONGEST_REACH)
    off = max(abs(begin[0] - start), abs(until[-1] - end))
    apart = np.abs(begin[1:] - until[:-1]).sum()
    return bool(
        _uncovered(windows, start, end) <= _WINDOW_SLACK
        and length.max() - length.min() <= _WINDOW_SLACK
        and apart <= _WINDOW_SLACK
        and off <= reach + _WINDOW_SLACK
    )


def _instants_make(
    times: np.ndarray, step: float | None, start: np.datetime64, end: np.datetime64
) -> bool:
    """Return whether instants ``step`` seconds apart fill ``start`` to ``end``."""
    if step is None or step > _LONGEST_SPACING:
        return False
    gaps = np.diff(np.concatenate([[start], times, [end]])).astype("int64")
    length = (end - start).astype("int64")
    return bool(times.size == round(length / step) and gaps.max() <= 1.5 * step)


def _months(run: Run) -> tuple[list[_Month], np.ndarray, np.ndarray]:
    """Return the months of the records, the month of each, and which records count.

    A record belongs to the calendar month of its time. Of the records at one time only
    the last in the source's order counts in a monthly mean.
    :func:`_windows_make` and :func:`_instants_make` say when a month is whole.
    """
    stamps = valid_times(run).values.astype("datetime64[s]")
    counted = ~pd.Index(stamps).duplicated(keep="last")
    names, index = np.unique(stamps.astype("datetime64[M]"), return_inverse=True)
    index = index.ravel()
    windows = _windows(run)
    times = np.unique(stamps)
    step = None
    if times.size > 1:
        step = float(np.median(np.diff(times).astype("int64")))
    months = []
    for m, name in enumerate(names):
        start = name.astype("datetime64[s]")
        end = (name + np.timedelta64(1, "M")).astype("datetime64[s]")
        own = counted & (index == m)
        inside = np.sort(stamps[own])
        if windows is not None:
            whole = _windows_make(windows, own, start, end)
        else:
            whole = _instants_make(inside, step, start, end)
        days = inside[[0, -1]].astype("datetime64[D]")
        held = f"{inside.size} record(s), first {days[0]}, last {days[1]}"
        left_out = int((~counted & (index == m)).sum())
        months.append(_Month(str(name), whole, held, left_out))
    return months, index, counted


# -- the pass over the output -------------------------------------------------------------


@dataclass
class _Lowest:
    """The lowest usable value of each wet cell, with its record and layer."""

    value: np.ndarray  # inf where the cell has no usable value
    record: np.ndarray
    layer: np.ndarray

    @classmethod
    def empty(cls, n: int) -> _Lowest:
        return cls(np.full(n, np.inf), np.zeros(n, "int64"), np.zeros(n, "int64"))

    def take(self, x: np.ndarray, record: int, layer: int) -> None:
        """Keep what is lower in ``x``; equal values stay with the earlier."""
        lower = x < self.value
        self.value[lower] = x[lower]
        self.record[lower] = record
        self.layer[lower] = layer

    def of(self, cells: np.ndarray) -> int | None:
        """Return the cell of the lowest value among ``cells`` (a boolean), if any.

        Of equal values, that of the first record, then of the lowest layer.
        """
        at = np.flatnonzero(cells & np.isfinite(self.value))
        if not at.size:
            return None
        at = at[self.value[at] == self.value[at].min()]
        return int(at[np.lexsort((at, self.layer[at], self.record[at]))[0]])


@dataclass
class _Below:
    """The water columns with a salinity below a number, by group of cells.

    A column is below in a record when any of its levels is strictly below the number.
    A record that does not count (see :func:`_months`) is left at 0, and is not in
    ``ever``, ``usable`` or ``bad``.
    """

    number: float
    groups: dict[str, slice | np.ndarray]  # name: its cells among the wet cells
    count: np.ndarray  # (record, group): columns below
    ever: np.ndarray  # of each wet cell: below in a record that counts
    usable: np.ndarray  # with a usable value at some level of one
    bad: np.ndarray  # with an unusable one

    @classmethod
    def empty(
        cls,
        number: float,
        groups: dict[str, slice | np.ndarray],
        records: int,
        n: int,
    ) -> _Below:
        count = np.zeros((records, len(groups)), dtype="int64")
        return cls(number, groups, count, *(np.zeros(n, dtype=bool) for _ in range(3)))

    def take(self, under: np.ndarray, record: int) -> None:
        """Count the columns ``under`` (of each wet cell) of one record."""
        self.ever |= under
        for g, cells in enumerate(self.groups.values()):
            self.count[record, g] = np.count_nonzero(under[cells])


@dataclass
class _Scan:
    """What one pass over the output keeps."""

    column: _Lowest
    surface: _Lowest
    bad_column: np.ndarray  # of each wet cell: an unusable value at any level
    bad_surface: np.ndarray  # and in the top layer
    total: np.ndarray  # (month, site cell): the sum of the surface values
    count: np.ndarray  # (month,): the records summed
    bad_month: np.ndarray  # (month, site cell): an unusable surface value
    layers: int
    below: _Below | None
    n_bad: int = 0
    bad_records: int = 0
    first_bad: tuple[int, int, int] | None = None  # record, layer, cell


def _scan(
    run: Run,
    site_cells: np.ndarray,
    month: np.ndarray,
    counted: np.ndarray,
    months: int,
    below: _Below | None,
) -> _Scan:
    """Read ``salt`` a record at a time and reduce it; see :class:`_Scan`.

    ``month`` is that of each record, and ``counted`` whether it counts in the sums of
    its month and in ``below``; the lowest values take every record.
    """
    da = run.variable(_QUANTITY)
    require_dims(run.name, _QUANTITY, da, (run.tdim, "s_rho", "eta_rho", "xi_rho"))
    n, layers = run.lon.size, da.sizes["s_rho"]
    out = _Scan(
        column=_Lowest.empty(n),
        surface=_Lowest.empty(n),
        bad_column=np.zeros(n, dtype=bool),
        bad_surface=np.zeros(n, dtype=bool),
        total=np.zeros((months, site_cells.size)),
        count=np.zeros(months, dtype="int64"),
        bad_month=np.zeros((months, site_cells.size), dtype=bool),
        layers=layers,
        below=below,
    )
    for i in range(len(run.steps)):
        record = values_of(da.isel({run.tdim: i}))
        found = 0
        under = None
        if below is not None and counted[i]:
            under = np.zeros(n, dtype=bool)
        for k in range(layers):
            x = record[k][run.wet]  # one layer at a time, so that no copy is large
            bad = unusable(x)
            if bad.any():
                found += int(bad.sum())
                out.bad_column |= bad
                if out.first_bad is None:
                    out.first_bad = (i, k, int(bad.argmax()))
                x = np.where(bad, np.inf, x)
            out.column.take(x, i, k)
            if under is not None:
                under |= x < below.number
                below.usable |= ~bad
                below.bad |= bad
            if k == layers - 1:
                out.surface.take(x, i, k)
                out.bad_surface |= bad
                if not counted[i]:
                    continue
                m = month[i]
                out.count[m] += 1
                lost = bad[site_cells]
                out.bad_month[m] |= lost
                out.total[m] += np.where(lost, 0.0, x[site_cells])
        if under is not None:
            below.take(under, i)
        out.n_bad += found
        out.bad_records += bool(found)
        del record
    return out


# -- the records --------------------------------------------------------------------------


@dataclass
class _Found:
    """The records and table rows of one scanned run."""

    run: Run
    scan: _Scan

    def record(self, check_id: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=check_id,
            source=self.run.name,
            quantity=_QUANTITY,
            message=message,
            **fields,
        )

    def said(self, lowest: _Lowest, cell: int) -> str:
        """Return a lowest value with its layer, row, column and time."""
        run, layers = self.run, self.scan.layers
        return (
            f"{lowest.value[cell]:.6g}, at layer {lowest.layer[cell] + 1} of {layers} "
            f"(the top is {layers}), row {run.rows[cell]}, column {run.cols[cell]} "
            f"(counted from 0) at {run.when(int(lowest.record[cell]))}"
        )

    def judged(self, lowest: _Lowest, cell: int) -> dict[str, Any]:
        return {
            "value": float(lowest.value[cell]),
            "where": self.run.where(cell),
            "when": self.run.when(int(lowest.record[cell])),
        }

    def domain(self, check_id: str, cells: np.ndarray, what: str) -> CheckRecord:
        """Return the lowest value of ``cells``, judged on what is usable."""
        lowest = self.scan.column
        cell = lowest.of(cells)
        if cell is None:
            return self.record(
                check_id,
                f"no usable salinity in {what}",
                level=UNEVALUATED,
                cause=FAULT,
            )
        message = (
            f"the lowest salinity of {what} is {self.said(lowest, cell)} (of "
            f"{len(self.run.steps)} records and {int(cells.sum())} wet cells)"
        )
        if self.scan.bad_column[cells].any():
            message += (
                "; some values there are not usable and are not in it "
                "(low_salinity.unusable)"
            )
        return self.record(check_id, message, **self.judged(lowest, cell))

    def away(
        self, check_id: str, river: _RiverCells, leaving: list[_Point]
    ) -> CheckRecord:
        """Return the lowest value away from the rivers and the points left out."""
        cells, what = ~river.near, "any wet cell away from the rivers"
        notes = river.note
        if leaving:
            around, said = _left_out_around(leaving, self.run)
            cells = cells & ~around
            if around.any():
                what += " and the points left out"
            notes += f"; {said}"
        if leaving and not cells.any():
            record = self.record(
                check_id,
                "no wet cell is left to judge away from the rivers and the points left out",
                level=UNEVALUATED,
                cause=FAULT,
            )
        else:
            record = self.domain(check_id, cells, what)
        return record.model_copy(update={"message": f"{record.message}; {notes}"})

    def point(
        self, point: _Point, circle: _Circle
    ) -> tuple[list[CheckRecord], dict[str, Any]]:
        run, scan, reach = self.run, self.scan, circle.reach
        near = np.zeros(run.lon.size, dtype=bool)
        near[circle.cells] = True
        row = {
            "name": point.name,
            "kind": "point",
            "lat": point.lat,
            "lon": point.lon,
            "within_km": reach,
            "wet_cells": int(near.sum()),
        }
        out = []
        for layer, lowest, bad, what in (
            ("surface", scan.surface, scan.bad_surface, "surface salinity"),
            ("column", scan.column, scan.bad_column, "salinity at any level"),
        ):
            check_id = f"low_salinity.{layer}.{point.name}"
            unknown = {"level": UNEVALUATED, "cause": FAULT}
            where = {"where": {"lon": point.lon, "lat": point.lat}}
            if not near.any():
                message = _no_wet_cell(point.name, reach, circle.nearest_km)
                out.append(self.record(check_id, message, **unknown, **where))
                continue
            cell = lowest.of(near)
            lost = int((bad & near).sum())
            rest = (
                "no usable value"
                if cell is None
                else f"the lowest {what} is {self.said(lowest, cell)}"
            )
            if cell is not None:
                row[f"{layer}_lowest"] = float(lowest.value[cell])
                row[f"{layer}_lon"] = float(run.lon[cell])
                row[f"{layer}_lat"] = float(run.lat[cell])
                row[f"{layer}_when"] = run.when(int(lowest.record[cell]))
                row[f"{layer}_layer"] = int(lowest.layer[cell]) + 1
            within = (
                f"within {reach:g} km of {point.name} ({int(near.sum())} wet cells)"
            )
            if lost:
                message = (
                    f"{lost} cell(s) {within} have unusable values; of the rest, {rest}"
                )
                out.append(self.record(check_id, message, **unknown, **where))
            else:
                message = f"{within}, {rest}"
                out.append(self.record(check_id, message, **self.judged(lowest, cell)))
        return out, row

    def site(
        self,
        site: _Site,
        reach: float,
        below: list[float],
        near: np.ndarray,
        columns: np.ndarray,
        nearest_km: float,
        months: list[_Month],
    ) -> tuple[list[CheckRecord], list[dict[str, Any]]]:
        """Judge a site; ``columns`` are its cells among those of all sites."""
        scan = self.scan
        check_id = f"low_salinity.fresh_pct.{site.name}"
        where = {"lon": site.lon, "lat": site.lat}
        out, rows = [], []
        wet = int(near.sum())
        for m, month in enumerate(months):
            fields: dict[str, Any] = {"where": where, "when": month.name}
            row = {
                "name": site.name,
                "kind": "site",
                "month": month.name,
                "lat": site.lat,
                "lon": site.lon,
                "within_km": reach,
                "wet_cells": wet,
                "whole_month": month.whole,
            }
            rows.append(row)
            if not wet:
                message = _no_wet_cell(site.name, reach, nearest_km)
                out.append(
                    self.record(
                        check_id, message, level=UNEVALUATED, cause=FAULT, **fields
                    )
                )
                continue
            usable = columns[~scan.bad_month[m, columns]]
            mean = scan.total[m, usable] / scan.count[m]
            counts = [int((mean < b).sum()) for b in below]
            for b, n in zip(below, counts, strict=True):
                row[f"below_{b:g}"] = n
            lost = wet - usable.size
            row["unusable_cells"] = lost
            said = ", ".join(
                f"{n} below {b:g}" for b, n in zip(below, counts, strict=True)
            )
            message = (
                f"in {month.name}, of {usable.size} wet cells within {reach:g} km of "
                f"{site.name}, by their monthly mean surface salinity: {said}"
            )
            if usable.size:
                row["fresh_pct"] = 100.0 * counts[0] / usable.size
            if lost:
                message += (
                    f"; {lost} more of the {wet} wet cells have unusable values and are "
                    "not counted"
                )
                fields |= {"level": UNEVALUATED, "cause": FAULT}
            if month.left_out:
                message += f"; {month.left_out} record(s) at a time already counted are left out"
            if not month.whole:
                message += f"; the source does not hold the whole month: {month.held}"
                fields.setdefault("level", "info")
            if "level" not in fields:
                fields["value"] = row["fresh_pct"]
            out.append(self.record(check_id, message, **fields))
        return out, rows

    def columns(
        self,
        name: str,
        counted: np.ndarray,
        nowhere: str | None = None,
        **where: Any,
    ) -> tuple[CheckRecord, list[dict[str, Any]]]:
        """Return the record of a group of ``columns_below``, and its table rows.

        ``nowhere`` is what to say of a point with no wet cell in its circle.
        """
        run, below = self.run, self.scan.below
        g = list(below.groups).index(name)
        cells = below.groups[name]
        check_id = f"low_salinity.columns_below.{name}"
        what = "any wet cell" if name == _EVERYWHERE else f"the circle of {name}"
        wet = run.lon[cells].size
        if not below.usable[cells].any():
            message = nowhere or f"no usable salinity in {what}"
            record = self.record(
                check_id, message, level=UNEVALUATED, cause=FAULT, **where
            )
            return record, []
        count = below.count[:, g]
        most = int(count.max())
        message = (
            f"water columns with a salinity below {below.number:g} at any level, in "
            f"{what} ({wet} wet cells): at most {most} in one record; "
            f"{int((count > 0).sum())} of the {len(run.steps)} records read have one "
            f"or more, and {int(below.ever[cells].sum())} different column(s) were "
            "below in any record"
        )
        if left_out := int((~counted).sum()):
            message += f"; {left_out} record(s) at a time already counted are left out"
        if below.bad[cells].any():
            message += (
                "; some values there are not usable and are not in it "
                "(low_salinity.unusable)"
            )
        fields: dict[str, Any] = {"value": most, "level": "info", **where}
        if most:
            fields["when"] = run.when(int(count.argmax()))
        rows = [
            {
                "name": name,
                "kind": "columns",
                "when": run.when(int(i)),
                "columns": int(count[i]),
            }
            for i in np.flatnonzero(count)
        ]
        return self.record(check_id, message, **fields), rows

    def unusable_values(self) -> CheckRecord:
        scan, run = self.scan, self.run
        check_id = "low_salinity.unusable"
        if not scan.n_bad:
            # no value: a limit for many ids must not judge a count of 0
            return self.record(
                check_id,
                f"every salinity of the {run.lon.size} wet cells is usable",
                level="pass",
            )
        record, layer, cell = scan.first_bad
        return self.record(
            check_id,
            f"{scan.n_bad} salinity value(s) of wet cells are not finite or are a fill, "
            f"in {int(scan.bad_column.sum())} cell(s) and {scan.bad_records} record(s); "
            f"the first is at layer {layer + 1} of {scan.layers}, row {run.rows[cell]}, "
            f"column {run.cols[cell]} (counted from 0) at {run.when(record)}",
            value=scan.n_bad,
            where=run.where(cell),
            when=run.when(record),
            level=UNEVALUATED,
            cause=FAULT,
        )


def _nothing(
    places: _PlaceList, with_rivers: bool, with_columns: bool, source: str, reason: str
) -> list[CheckRecord]:
    """Return every record the check could have given, for a source it could not read."""
    ids = ["low_salinity.anywhere"]
    if with_rivers:
        ids.append("low_salinity.away_from_rivers")
    for point in places.points:
        ids += [
            f"low_salinity.surface.{point.name}",
            f"low_salinity.column.{point.name}",
        ]
    ids += [f"low_salinity.fresh_pct.{site.name}" for site in places.at]
    if with_columns:
        for name in (_EVERYWHERE, *(p.name for p in places.points)):
            ids.append(f"low_salinity.columns_below.{name}")
    ids.append("low_salinity.unusable")
    return [
        CheckRecord(
            id=check_id,
            source=source,
            quantity=_QUANTITY,
            message=reason,
            level=UNEVALUATED,
            cause=FAULT,
        )
        for check_id in ids
    ]


def low_salinity(
    source: str,
    places: str | Path,
    *,
    rivers: _Files | None = None,
    rivers_listed: str | Path | None = None,
    columns_below: float | None = None,
) -> CheckResult:
    """Find the lowest salinity of a run and around places, and the fresh share of sites.

    The output is read once, a record at a time, and only ``salt``. A value that is not
    finite or is a fill is left out of every number and reported.

    Parameters
    ----------
    source
        Catalog source of the ROMS output: ``salt`` and the grid. What a value means
        depends on it: the lowest daily mean of a daily-average stream, the lowest
        instantaneous value of a restart. Every record counts.
    places
        The list of places (YAML): its ``source`` (where the numbers are from), a
        ``within_km`` in km for the points that give none, ``points`` (each ``name``,
        ``lat``, ``lon``, and if wanted ``within_km`` and ``leave_out_km``, which needs
        ``rivers``) and ``sites``, with ``within_km``,
        ``below`` (salinities, the first is the one a record's value counts) and ``at``
        (each ``name``, ``lat``, ``lon``). ``points`` and ``sites`` are optional.
    rivers
        The run's river-forcing file, as for
        :func:`~ocean_metrics.river_checks.rivers_expected`: a path, a list of paths, or
        a glob. Only its cells are read.
    rivers_listed
        That check's list of rivers, given with ``rivers`` or not at all. The river cells
        are those of the entries that belong to a listed river.
    columns_below
        A salinity, to count the water columns below it, record by record. A column
        counts in a record when the salinity of any of its levels is strictly below the
        number. Of the records at one time only the last counts. No point of the list
        may then be named ``anywhere``.

    Returns
    -------
    CheckResult
        The records and a table with one row for each point and one for each site and
        month. These records have a value and no level, so the limits file decides them:

        * ``low_salinity.anywhere``, the lowest salinity of any wet cell, level and
          record;
        * ``low_salinity.away_from_rivers``, with ``rivers``, the same without the river
          cells and the eight cells around each, and without the wet cells whose center is
          within a point's ``leave_out_km`` of it (the message counts those and names
          the points); ``unevaluated`` with the cause ``fault`` if no cell is left;
        * ``low_salinity.surface.<point>`` and ``low_salinity.column.<point>``, the
          lowest of the top layer and of any level, of the wet cells whose center is
          within the point's distance;
        * ``low_salinity.fresh_pct.<site>``, one for each calendar month: the per cent of
          the wet cells within the distance whose monthly mean surface salinity is below
          the first number of ``below``. A record belongs to the month of its time (for
          averaged output the middle of its window), and of the records at one time only
          the last counts in the mean. A month is whole when the averaging windows of
          its records are of one length and cover it once; for records without windows,
          when they are at most a day apart and none is missing. A month that is not
          whole gives an ``info`` record with the counts and no value.

        With ``columns_below``, also ``low_salinity.columns_below.anywhere`` (all wet
        cells) and ``low_salinity.columns_below.<point>`` (the cells of
        ``column.<point>``), of level ``info``: the largest number of columns below in
        one record, ``when`` that record (the first of equal ones; none when the number
        is 0). The message has the records with any such column, out of all the records
        read, and how many different columns were below in any record. The count is by
        record: with daily means by day. There is then always a table, with ``kind``,
        ``when`` and ``columns``, and it gets a row of ``kind`` ``columns`` for each
        group and record with at least one. A group with no wet cell, or no usable
        value in the records that count, is ``unevaluated`` with the cause ``fault``.

        ``low_salinity.unusable`` is ``pass``, or ``unevaluated`` with the number of
        values that are not finite or are a fill. A point or site-month with such a value
        in its own cells, or with no wet cell within its distance, is ``unevaluated``
        with the cause ``fault``; a ``columns_below`` record stays ``info`` when only some
        of its values are not usable. So are all records when a file of the source is missing
        or empty, or cannot be read on the way, and ``away_from_rivers`` when the river
        file cannot give its cells. A truncated source file and a source with no records
        or no dates raise, as does a mistake in either list.
    """
    if columns_below is not None and (
        isinstance(columns_below, bool)
        or not isinstance(columns_below, numbers.Real)
        or not np.isfinite(columns_below)
    ):
        raise ValueError(
            f"columns_below must be a finite number, not {columns_below!r}"
        )
    listed_places = _read_places(places)
    if columns_below is not None and any(
        p.name == _EVERYWHERE for p in listed_places.points
    ):
        raise ValueError(
            f"with columns_below, no point may be named {_EVERYWHERE!r}: "
            f"low_salinity.columns_below.{_EVERYWHERE} is that of all wet cells"
        )
    if (rivers is None) != (rivers_listed is None):
        raise ValueError("give rivers and rivers_listed, or neither")
    if listed_places.leaving and rivers is None:
        names = ", ".join(p.name for p in listed_places.leaving)
        raise ValueError(
            f"leave_out_km of the point(s) {names} leaves cells out of "
            "low_salinity.away_from_rivers, which is made only with rivers and "
            "rivers_listed"
        )
    listed = None
    if rivers_listed is not None:
        listed = _read_list(rivers_listed, with_stations=True)
    try:
        return _check(source, listed_places, rivers, listed, columns_below)
    except (OSError, RuntimeError) as exc:  # what netCDF raises for a damaged file
        reason = f"the output cannot be read: {exc}"
    with_columns = columns_below is not None
    return CheckResult(
        _nothing(listed_places, listed is not None, with_columns, source, reason),
        _with_columns([], []) if with_columns else None,
    )


def _check(
    source: str,
    places: _PlaceList,
    rivers: _Files | None,
    listed: _RiverList | None,
    columns_below: float | None,
) -> CheckResult:
    run = open_run(source)
    if not isinstance(run.steps, pd.DatetimeIndex):
        raise ValueError(f"source {source!r}: its record times are not dates")
    months, month, counted = _months(run)
    near_sites, nearest_km = [], []
    for site in places.at:
        circle = _Circle.around(run, site, places.sites.within_km)
        near = np.zeros(run.lon.size, dtype=bool)
        near[circle.cells] = True
        near_sites.append(near)
        nearest_km.append(circle.nearest_km)
    of_a_site = np.zeros(run.lon.size, dtype=bool)
    for near in near_sites:
        of_a_site |= near
    site_cells = np.flatnonzero(of_a_site)
    river = None if listed is None else _river_cells(rivers, listed, run)

    circles = {p.name: _Circle.around(run, p, places.reach(p)) for p in places.points}
    below = None
    if columns_below is not None:
        groups: dict[str, slice | np.ndarray] = {_EVERYWHERE: slice(None)}
        groups |= {name: circle.cells for name, circle in circles.items()}
        below = _Below.empty(columns_below, groups, len(run.steps), run.lon.size)
    found = _Found(run, _scan(run, site_cells, month, counted, len(months), below))
    everywhere = np.ones(run.lon.size, dtype=bool)
    records = [
        found.domain("low_salinity.anywhere", everywhere, "any wet cell at any level")
    ]
    if river is not None:
        check_id = "low_salinity.away_from_rivers"
        if river.near is None:
            records.append(
                found.record(check_id, river.note, level=UNEVALUATED, cause=FAULT)
            )
        else:
            records.append(found.away(check_id, river, places.leaving))
    rows = []
    for point in places.points:
        new, row = found.point(point, circles[point.name])
        records += new
        rows.append(row)
    for site, near, km in zip(places.at, near_sites, nearest_km, strict=True):
        new, more = found.site(
            site,
            places.sites.within_km,
            places.sites.below,
            near,
            np.searchsorted(site_cells, np.flatnonzero(near)),
            km,
            months,
        )
        records += new
        rows += more
    column_rows = []
    if below is not None:
        record, column_rows = found.columns(_EVERYWHERE, counted)
        records.append(record)
        for point in places.points:
            where = {"lon": point.lon, "lat": point.lat}
            circle = circles[point.name]
            nowhere = None
            if not circle.cells.size:
                nowhere = _no_wet_cell(point.name, circle.reach, circle.nearest_km)
            record, more = found.columns(point.name, counted, nowhere, where=where)
            records.append(record)
            column_rows += more
    records.append(found.unusable_values())
    if below is not None:
        table = _with_columns(rows, column_rows)
    else:
        table = pd.DataFrame(rows).set_index("name") if rows else None
    return CheckResult(records, table)
