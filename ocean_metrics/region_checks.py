r"""Region checks for a ROMS run, for ``check:`` pages.

Seven functions that a suite's ``check:`` page calls by name
(``ocean_metrics.region_checks:salinity``, ``...:salinity_beside``,
``...:salinity_minimum``, ``...:sst``, ``...:surface_monthly``,
``...:salt_restoring``, ``...:monthly_difference``). Each reads catalog
sources of ROMS output over a *region*, the cells a mask file or a region table
(:mod:`ocean_metrics.regions`) selects, and returns
:class:`~ocean_metrics.checks.CheckRecord`\ s. What they judge has a number and no level:
the limits file decides it (:func:`ocean_metrics.checks.judge`). Nothing about a site is
written here: the region, the observation source and every limit come from the caller.
See "Region checks" in ``docs/guide/checks.md``.

The source is read with :func:`ocean_metrics.read`, lazily, and reduced one record at a
time, as in :mod:`ocean_metrics.release_checks`.
"""

from __future__ import annotations

import numbers
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import depth_convention, roms, units
from ocean_metrics.align import perimeter_of
from ocean_metrics.build import _open_whole, _resolve_files, _why_no_dates
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    _joint_cause,
)
from ocean_metrics.regions import (
    RegionTable,
    in_ring,
    is_region_table,
    read_region_table,
    region_cells,
)
from ocean_metrics.run_reading import (
    COORD_TOLERANCE,
    Run,
    averaging_windows,
    check_record,
    day_index,
    increasing_times,
    layer_thickness,
    model_days,
    open_run,
    record_days,
    unevaluated_record,
    unusable,
    values_of,
    vtransform2_hc,
)
from ocean_metrics.vocabulary import resolve_name

__all__ = [
    "monthly_difference",
    "salinity",
    "salinity_beside",
    "salinity_minimum",
    "salt_restoring",
    "sst",
    "surface_monthly",
]

#: The span, in days, that ``salinity.rise`` is read over: the last record against the
#: earliest one no more than the larger number before it, which must be at least the
#: smaller (a month).
_RISE_DAYS = (27.0, 32.0)

#: How far apart, in days, two records are for ``salinity.drift_year``: a year.
_DRIFT_DAYS = (360.0, 370.0)

_DAY = np.timedelta64(1, "D")

#: cm/day to m/yr, for a piston velocity.
_M_PER_YR = 365.25 / 100.0

#: A date as a file states it, with its time of day if it has one.
_STATED_DATE = re.compile(
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]+\d{1,2}(?::\d{2}){0,2})?"
)


# -- the region ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Region:
    """A check's region: its wet cells, and its name if a region table gives it."""

    inside: np.ndarray  # (n_wet,), some True
    name: str | None = None

    def named(self, records: list[CheckRecord]) -> list[CheckRecord]:
        """Return the records with the region's name ending their ids, if it has one."""
        if self.name is None:
            return records
        return [
            r.model_copy(
                update={
                    "id": f"{r.id}.{self.name}",
                    "message": f"region {self.name}: {r.message}",
                }
            )
            for r in records
        ]


def _region(run: Run, region_mask: str | Path, variable: str) -> _Region:
    """Return the region ``variable`` of a region table or of a mask file."""
    if not is_region_table(region_mask):
        return _Region(_masked_cells(run, region_mask, variable))
    table = read_region_table(region_mask)
    what = f"region table {str(region_mask)!r}"
    if variable not in table.names:
        raise ValueError(f"{what} has no region {variable!r} (it has {table.names})")
    wet = np.ones(run.lon.shape, dtype=bool)  # a run's lon and lat are its wet cells
    inside = region_cells(table, run.lon, run.lat, wet, variable)[variable]
    if not inside.any():
        raise ValueError(
            f"{what}: region {variable!r} has no wet cell of source {run.name!r}"
        )
    return _Region(inside, variable)


def _masked_cells(run: Run, region_mask: str | Path, variable: str) -> np.ndarray:
    """Return which of the run's wet cells the mask selects: ``(n_wet,)``, some ``True``.

    The mask is a 0/1 variable of the file on the source's rho grid. Cells it selects
    that are land are ignored. Raises if the variable is missing or not 0/1, has a
    different shape from the grid, or selects no wet cell. If the file has 2-D
    longitude and latitude (``lon_rho``/``lat_rho``, ``lon``/``lat`` or
    ``longitude``/``latitude``) of the mask's shape, they must be the grid's; a mask
    without them is taken in the grid's ``(eta_rho, xi_rho)`` order.
    """
    with _open_whole(region_mask, "region mask", decode_times=False) as ds:
        if variable not in ds.variables:
            raise ValueError(
                f"region mask {str(region_mask)!r} has no variable {variable!r} "
                f"(it has {sorted(ds.data_vars)})"
            )
        values = np.asarray(ds[variable].values)
        ds_coords = _mask_coordinates(ds, values.shape)
    if values.shape != run.wet.shape:
        raise ValueError(
            f"region mask {str(region_mask)!r}: {variable!r} has shape {values.shape}, "
            f"but the horizontal grid of source {run.name!r} has shape {run.wet.shape}"
        )
    if not np.isin(values, (0, 1)).all():
        raise ValueError(
            f"region mask {str(region_mask)!r}: {variable!r} must hold only 0 and 1"
        )
    _check_orientation(
        run, ds_coords, f"region mask {str(region_mask)!r}", repr(variable), "mask"
    )
    inside = (values == 1)[run.wet]
    if not inside.any():
        raise ValueError(
            f"region mask {str(region_mask)!r}: {variable!r} selects no wet cell of "
            f"source {run.name!r}"
        )
    return inside


_COORD_NAMES = {
    "lon": ("lon_rho", "lon", "longitude"),
    "lat": ("lat_rho", "lat", "latitude"),
}


def _mask_coordinates(ds: xr.Dataset, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Return the mask file's own 2-D ``lon`` and ``lat`` of ``shape``, if it has both."""
    found = {}
    for key, names in _COORD_NAMES.items():
        for name in names:
            if name in ds.variables and ds[name].shape == shape:
                found[key] = np.asarray(ds[name].values, dtype="float64")
                break
    return found if len(found) == 2 else {}


def _check_orientation(
    run: Run, coords: dict[str, np.ndarray], file: str, of: str, thing: str
) -> None:
    """Raise if a file's latitude and longitude are not the source grid's.

    The error names the ``file``, the variable ``of`` it and the ``thing`` that may be
    flipped. A file without coordinates is taken in the source's ``(eta_rho, xi_rho)``
    order and cannot be checked. The shapes are equal when this is called.
    """
    if not coords:
        return
    grid_lon = np.asarray(run.ds["lon"].values, dtype="float64")
    grid_lat = np.asarray(run.ds["lat"].values, dtype="float64")
    dlon = np.abs((coords["lon"] - grid_lon + 180.0) % 360.0 - 180.0)
    dlat = np.abs(coords["lat"] - grid_lat)
    worst = np.maximum(dlon, dlat)
    if worst.max() > COORD_TOLERANCE:
        row, col = np.unravel_index(int(np.argmax(worst)), worst.shape)
        raise ValueError(
            f"{file}: the longitude and latitude of {of} are not those of source "
            f"{run.name!r}'s grid (largest difference {worst.max():.4g} degrees at row "
            f"{row}, column {col}); is the {thing} flipped or on another grid?"
        )


def _iso(t) -> str:
    return pd.Timestamp(t).isoformat()


def _finite_field(
    run: Run, name: str, record: int, inside: np.ndarray, level: int | None, what: str
) -> np.ndarray:
    """Return one record of a 2-D field, or one layer, at the region's cells.

    Raises, calling it ``what``, for a value that is not finite or is a fill.
    """
    values = run.read(name, record, level=level)[inside]
    if unusable(values).any():
        raise ValueError(
            f"source {run.name!r}: {what} is not finite, or is a fill (at least "
            f"{roms.FILL_FLOOR:g}), in a cell of the region at {run.when(record)}"
        )
    return values


def _cell_area(run: Run, inside: np.ndarray, why: str) -> np.ndarray:
    """Return the area of the cells ``inside``, raising if the grid gives none."""
    if roms.AREA_COORD not in run.ds.coords:
        raise ValueError(
            f"source {run.name!r} has no cell area ({roms.AREA_COORD!r}, from the grid's "
            f"pm and pn), which {why} need"
        )
    area = np.asarray(run.ds[roms.AREA_COORD].values, dtype="float64")
    return area[run.wet][inside]


# -- salinity -----------------------------------------------------------------------------


def _volume_mean_salinity(run: Run, inside: np.ndarray) -> Callable[[int], float]:
    """Return ``mean(record)``: the volume-weighted mean salinity of the cells ``inside``.

    ``sum(salt * dz * area) / sum(dz * area)``, with ``dz`` of the record's own ``zeta``.
    A record is read once, however often its mean is asked.
    """
    hc = vtransform2_hc(run, "the layer thicknesses are only computed for Vtransform 2")
    area = _cell_area(run, inside, "the volume weights")
    h = np.asarray(run.ds["h"].values, dtype="float64")[run.wet][inside]
    means: dict[int, float] = {}

    def mean(i: int) -> float:
        if i not in means:
            salt = run.read("salt", i)[:, inside]
            zeta = run.read("zeta", i)[inside]
            if unusable(salt).any() or unusable(zeta).any():
                raise ValueError(
                    f"source {run.name!r}: salt or zeta is not finite, or is a fill (at "
                    f"least {roms.FILL_FLOOR:g}), in a cell of the region at {run.when(i)}"
                )
            weight = layer_thickness(run, h, zeta, hc) * area
            means[i] = float((salt * weight).sum() / weight.sum())
        return means[i]

    return mean


def salinity(
    source: str, region_mask: str | Path, mask_variable: str = "mask"
) -> list[CheckRecord]:
    """Check the salinity of a region: its level, its monthly rise and yearly drift.

    The region's volume-weighted mean salinity of a record is ``sum(salt * dz * area) /
    sum(dz * area)`` over its wet cells, with ``dz`` the layer thicknesses of the
    record's own free surface (``zeta``; Vtransform 2 only) and ``area`` the grid's
    cell area (``1 / (pm * pn)``). Records are read one at a time, and only those a
    value needs.

    Parameters
    ----------
    source
        Catalog source of the ROMS output: ``salt``, ``zeta``, the grid and its
        ``sigma_w``/``Cs_w``.
    region_mask
        Path of a region table (``.yaml`` or ``.yml``; see
        :mod:`ocean_metrics.regions`), or of a netCDF file holding the 0/1 mask of the
        region on the source's rho grid, in the source's ``(eta_rho, xi_rho)`` order.
        Raises if the region has no wet cell; a mask also if its shape differs from the
        grid's or, when the file has 2-D longitude and latitude, if they are not the
        grid's.
    mask_variable
        The region's name in the table, or the mask's variable in the file.

    Returns
    -------
    list of CheckRecord
        ``salinity.level``: the mean of the last record. ``salinity.rise``: the last
        record's mean minus the mean of the earliest record no more than 32 days before
        it, ``unevaluated`` if that is less than 27 days before it.
        ``salinity.drift_year``: the largest ``|mean(t2) - mean(t1)|`` over record pairs
        360 to 370 days apart (``when`` is the worst pair), an ``info`` record with no
        value when there is no such pair.

        With a region table, every id ends in the region's name
        (``salinity.level.<name>``) and every message begins with it.
    """
    run = open_run(source)
    region = _region(run, region_mask, mask_variable)
    steps = increasing_times(run)
    mean = _volume_mean_salinity(run, region.inside)

    last = len(steps) - 1
    quantity = "salt"
    out = [
        check_record(
            run,
            "salinity.level",
            quantity,
            f"the region's volume-mean salinity is {mean(last):.4g} at {run.when(last)}",
            value=mean(last),
            when=run.when(last),
        )
    ]
    first = int(
        steps.searchsorted(steps[-1] - pd.Timedelta(days=_RISE_DAYS[1]), side="left")
    )
    span = float((steps[-1] - steps[first]) / _DAY)
    if span < _RISE_DAYS[0]:
        # a gap in a record long enough for a rise will not be filled by waiting
        too_short = float((steps[-1] - steps[0]) / _DAY) < _RISE_DAYS[0]
        out.append(
            unevaluated_record(
                run,
                "salinity.rise",
                quantity,
                f"the earliest record within {_RISE_DAYS[1]:g} days of the last is "
                f"{span:.1f} days before it, fewer than the {_RISE_DAYS[0]:g} needed",
                cause=NOT_DUE if too_short else None,
            )
        )
    else:
        rise = mean(last) - mean(first)
        out.append(
            check_record(
                run,
                "salinity.rise",
                quantity,
                f"the region's volume-mean salinity rose by {rise:.4g} over {span:.1f} "
                f"days, {run.when(first)} to {run.when(last)}",
                value=rise,
                when=f"{run.when(first)}/{run.when(last)}",
            )
        )
    days = np.asarray((steps - steps[0]) / _DAY, dtype="float64")
    low = np.searchsorted(days, days + _DRIFT_DAYS[0], side="left")
    high = np.searchsorted(days, days + _DRIFT_DAYS[1], side="right")
    pairs = [(i, j) for i in range(len(days)) for j in range(low[i], high[i])]
    if not pairs:
        out.append(
            check_record(
                run,
                "salinity.drift_year",
                quantity,
                "no two records are "
                f"{_DRIFT_DAYS[0]:g} to {_DRIFT_DAYS[1]:g} days apart: not applicable",
                level="info",
            )
        )
    else:
        # the first of equal drifts: the pairs are in time order
        drift, (i, j) = max(
            ((abs(mean(j) - mean(i)), (i, j)) for i, j in pairs), key=lambda d: d[0]
        )
        out.append(
            check_record(
                run,
                "salinity.drift_year",
                quantity,
                f"the largest year-apart change of the region's volume-mean salinity is "
                f"{drift:.4g}, {run.when(i)} to {run.when(j)} (of {len(pairs)} pairs)",
                value=drift,
                when=f"{run.when(i)}/{run.when(j)}",
            )
        )
    return region.named(out)


# -- salinity beside a reference product --------------------------------------------------


def _outline(run: Run) -> np.ndarray:
    """Return the ring of the outermost rho points of the run's grid, ``(N, 2)``."""
    lon = np.asarray(run.ds["lon"].values, dtype="float64")
    lat = np.asarray(run.ds["lat"].values, dtype="float64")
    # a quarter of max_points to a side, so that no side is thinned
    ring = perimeter_of(lon, lat, max_points=4 * max(lon.shape))
    if ring is None or not np.isfinite(ring).all():
        raise ValueError(
            f"source {run.name!r}: its grid has no outline (it needs two rows and two "
            "columns, with finite longitude and latitude on its edges)"
        )
    return ring


class _ReferenceRegion:
    """The region's cells of a daily product with salinity on depth.

    A column belongs by its center: in the region of the table and inside the outline of
    the model's grid. Only the box around those columns is read. The cells are those of
    the columns that have a value on the first day read.
    """

    def __init__(
        self, reference: str, table: RegionTable, name: str, outline: np.ndarray
    ):
        da, t, x, y, z = _obs_axes(reference, "sea_water_salinity", "TXYZ")
        self.days = _obs_day_index(da, t, reference)
        lon = np.asarray(da[x].values, dtype="float64")
        lat = np.asarray(da[y].values, dtype="float64")
        depth = depth_convention.positive_down_values(da[z].values, da[z].attrs)
        depth = np.asarray(depth, dtype="float64")
        if not (
            depth.size
            and np.isfinite(depth).all()
            and depth[0] >= 0
            and (np.diff(depth) > 0).all()
        ):
            raise ValueError(
                f"reference source {reference!r}: its depths must increase downward "
                "from 0 or more"
            )
        middles = (depth[1:] + depth[:-1]) / 2
        above = middles[-1] if len(middles) else 0.0
        edges = np.concatenate([[0.0], middles, [2 * depth[-1] - above]])

        lons, lats = np.meshgrid(lon, lat)
        # the outline's own box first: a ring of many sides over a global product is slow
        west, south = outline.min(axis=0)
        east, north = outline.max(axis=0)
        near = (
            (lats >= south) & (lats <= north) & ((lons - west) % 360.0 <= east - west)
        )
        columns = region_cells(table, lons, lats, near, name)[name]
        columns[columns] = in_ring(outline, lons[columns], lats[columns])
        rows, cols = np.nonzero(columns)
        self.empty = not rows.size
        if self.empty:
            return
        box = {
            y: slice(int(rows.min()), int(rows.max()) + 1),
            x: slice(int(cols.min()), int(cols.max()) + 1),
        }
        self.da = da.isel(box).transpose(t, z, y, x)
        self.t = t
        self.columns = columns[box[y], box[x]]
        area = np.cos(np.radians(lats[columns]))
        self.weight = np.diff(edges)[:, None] * area[None, :]  # (n_z, n_columns)
        self.cells: np.ndarray | None = None  # set by the first day read

    def read(self, record: int) -> tuple[float | None, int]:
        """Return the region's mean salinity of a record, and how many cells changed.

        The mean is ``None`` if a cell has a value on this day and not on the first day
        read, or the other way around, or if none has a value.
        """
        values = np.asarray(values_of(self.da.isel({self.t: record})), dtype="float64")
        values = values[:, self.columns]
        has = ~unusable(values)
        if self.cells is None:
            self.cells = has
        changed = int((has != self.cells).sum())
        if changed or not has.any():
            return None, changed
        weight = self.weight[has]
        return float((values[has] * weight).sum() / weight.sum()), 0


def salinity_beside(
    source: str,
    reference: str,
    region_mask: str | Path,
    mask_variable: str = "mask",
) -> list[CheckRecord]:
    """Set a region's monthly change of mean salinity beside a reference product's.

    A region's mean salinity changes within a month by season and currents, so its change
    alone says nothing about a drift of the model. The same change of a product the model
    started from says how much of it to expect.

    The model's mean of a day is that of :func:`salinity`, volume-weighted with the
    record's own ``zeta``. The reference's mean is over its cells whose center is in the
    region and inside the outline of the model's grid (the ring of its outermost rho
    points), weighted by layer thickness times the cosine of latitude. The layer edges
    are 0, the middles between the depths, and one as far below the last depth as the
    edge above it is above. The cells are those with a value on the first day read.

    A month's change runs from the last day of the month before (in the first month, from
    the source's first day) to the month's last day. A source that starts on the last day
    of a month has its first month after it.

    Parameters
    ----------
    source
        Catalog source of daily averages of the ROMS output, with what :func:`salinity`
        reads. A record's day is as for :func:`sst`: one stamped 00:00 is of the day
        before.
    reference
        Catalog source of a gridded daily product with ``sea_water_salinity`` on depth
        and a regular 1-D longitude and latitude, its entry stating the axes ``T``,
        ``X``, ``Y`` and ``Z``. A record's day is the date of its time. Its missing data
        must be declared, as for ``obs`` of :func:`sst`. Longitudes in 0 to 360 or -180
        to 180 are both handled. Give one file or one kerchunk reference: of an entry
        that lists several files, more than the region's box is read.
    region_mask
        Path of a region table (``.yaml`` or ``.yml``). A mask file raises: it is on the
        model's grid alone.
    mask_variable
        The region's name in the table.

    Returns
    -------
    list of CheckRecord
        For each month, ``when`` the month (``2020-03``), with ids ending in the region's
        name: ``salinity.change`` (the model), ``salinity.reference_change`` and
        ``salinity.change_beside`` (model minus reference), ``info`` records with a
        value; and ``salinity.change_beside_sum``, the model's change minus the
        reference's from the first day to the month's end, with no level: the limits
        file judges it.

        A record is ``unevaluated`` if a day it needs cannot be had. The cause is
        ``not_due`` for a month the source ends within, and ``fault`` for a last day the
        source lacks though it has later ones, for a day the reference lacks, for a day
        on which the reference's cells are not those of the first day read, and for a
        region without a cell in the reference. A day the source lacks takes away the
        records that need it; the sum of a later month does not.
    """
    if not is_region_table(region_mask):
        raise ValueError(
            f"region_mask {str(region_mask)!r} must be a region table (.yaml or .yml): "
            "a mask file is on the model's grid alone, not on the reference's"
        )
    run = open_run(source)
    region = _region(run, region_mask, mask_variable)
    days_of_model = model_days(run)
    mean = _volume_mean_salinity(run, region.inside)
    product = _ReferenceRegion(
        reference, read_region_table(region_mask), mask_variable, _outline(run)
    )

    first, last = min(days_of_model), max(days_of_model)
    day = pd.Timedelta(days=1)
    # from the month of the second day: a source that starts on a month's end has no
    # change in that month
    months = pd.period_range(
        (first + day).to_period("M"), max(first + day, last).to_period("M"), freq="M"
    )
    spans = [
        (
            month,
            max(first, month.start_time - day),
            month.end_time.floor("D"),
        )
        for month in months
    ]
    needed = {
        d
        for _, start, end in spans
        if end in days_of_model
        for d in (first, start, end)
        if d in days_of_model
    }
    reference_means: dict[pd.Timestamp, float] = {}
    lacking: dict[pd.Timestamp, str] = {}
    empty = f"region {mask_variable} has no cell in the reference {reference!r}"
    for d in sorted(needed):
        if product.empty:
            break
        if d not in product.days:
            lacking[d] = f"the reference {reference!r} has no {d.date()}"
            continue
        value, changed = product.read(product.days[d])
        if not product.cells.any():
            empty += f": none has a value on {d.date()}, the first day read"
            break
        if value is None:  # a day with no value at all has every cell changed
            lacking[d] = (
                f"{changed} cell(s) of the reference {reference!r} have a value on "
                f"{d.date()} and not on the first day read, or the other way around"
            )
        else:
            reference_means[d] = value
    no_cell = product.empty or (product.cells is not None and not product.cells.any())

    n_model = int(region.inside.sum())
    cells = None if no_cell else product.cells  # None too if no day was read
    n_reference = 0 if cells is None else int(cells.any(axis=0).sum())

    def against(since: pd.Timestamp, end: pd.Timestamp) -> str | None:
        """Return why ``since`` to ``end`` cannot be set beside the reference, if so."""
        if since not in days_of_model:
            return f"the source has no {since.date()}"
        if no_cell:
            return empty
        return lacking.get(since) or lacking.get(end)

    out: list[CheckRecord] = []

    def record(check_id: str, month: pd.Period, message: str, **fields) -> None:
        out.append(
            check_record(run, check_id, "salt", message, when=str(month), **fields)
        )

    def model(d: pd.Timestamp) -> float:
        return mean(days_of_model[d])

    ids = (
        "salinity.change",
        "salinity.reference_change",
        "salinity.change_beside",
        "salinity.change_beside_sum",
    )
    for month, start, end in spans:
        if end not in days_of_model:
            cause, why = (
                (NOT_DUE, f"the source ends within {month}, on {last.date()}")
                if end > last
                else (
                    FAULT,
                    f"the source has no {end.date()}, though it has later days",
                )
            )
            for check_id in ids:
                # waiting will not give the region a cell of the reference
                said, so = (
                    (empty, FAULT) if no_cell and check_id != ids[0] else (why, cause)
                )
                record(check_id, month, said, level=UNEVALUATED, cause=so)
            continue

        span = f"{start.date()} to {end.date()}"
        if start not in days_of_model:
            why = f"the source has no {start.date()}"
            record(ids[0], month, why, level=UNEVALUATED, cause=FAULT)
        else:
            change = model(end) - model(start)
            record(
                ids[0],
                month,
                f"the model's mean salinity of the region changed by {change:.4g}, {span}",
                value=change,
                level="info",
            )
        if why := against(start, end):
            for check_id in ids[1:3]:
                record(check_id, month, why, level=UNEVALUATED, cause=FAULT)
        else:
            theirs = reference_means[end] - reference_means[start]
            record(
                ids[1],
                month,
                f"the mean salinity of {reference} in the region changed by "
                f"{theirs:.4g}, {span}",
                value=theirs,
                level="info",
            )
            record(
                ids[2],
                month,
                f"the model's change less the reference's is {change - theirs:.4g}, "
                f"{span}",
                value=change - theirs,
                level="info",
            )
        if why := against(first, end):
            record(ids[3], month, why, level=UNEVALUATED, cause=FAULT)
        else:
            # from the two days themselves, so that a day lacking between does not count
            ours = model(first), model(end)
            beside = reference_means[first], reference_means[end]
            total = (ours[1] - ours[0]) - (beside[1] - beside[0])
            record(
                ids[3],
                month,
                f"since {first.date()} the model's change less the reference's is "
                f"{total:.4g}: the model's mean {ours[0]:.6g} to {ours[1]:.6g} on "
                f"{end.date()} ({n_model} wet cells), that of {reference} "
                f"{beside[0]:.6g} to {beside[1]:.6g} ({n_reference} columns of cells)",
                value=total,
            )
    return region.named(out)


def salinity_minimum(
    source: str, region_mask: str | Path, mask_variable: str = "mask"
) -> list[CheckRecord]:
    """Find the lowest salinity of a region, at the surface and at any depth.

    For a small region around a river's sources, where a cell fresher than the
    biogeochemistry can handle shows up long before it moves the region's mean. Every
    record of the source is read, one at a time, so what a value means depends on the
    source: the lowest daily mean of a daily-average stream, the lowest instantaneous
    value of a restart. A source that spans several months keeps an early low value.

    Parameters
    ----------
    source
        Catalog source of the ROMS output: ``salt`` and the grid.
    region_mask, mask_variable
        The region, as for :func:`salinity`.

    Returns
    -------
    list of CheckRecord
        ``salinity.min_surface``: the lowest salinity of the top layer.
        ``salinity.min``: the lowest of all layers. ``where`` and ``when`` are the cell
        and the record of the value (if several share it, the first record in the source,
        then the lowest layer). The message adds the cell's row and column, counted from 0
        as in the array, and for ``salinity.min`` its layer, counted from 1 at the bottom.
        Raises if a salinity in the region is not finite or is a fill, in any record.
        With a region table the ids end in the region's name, as for :func:`salinity`.
    """
    run = open_run(source)
    region = _region(run, region_mask, mask_variable)
    inside = np.flatnonzero(region.inside)
    records = len(run.steps)
    lowest: dict[str, tuple[float, int, int, int]] = {}
    layers = 0
    for i in range(records):
        salt = run.read("salt", i)[:, inside]
        if unusable(salt).any():
            raise ValueError(
                f"source {source!r}: salt is not finite, or is a fill (at least "
                f"{roms.FILL_FLOOR:g}), in a cell of the region at {run.when(i)}"
            )
        layers = salt.shape[0]
        for check_id, first in (
            ("salinity.min_surface", layers - 1),
            ("salinity.min", 0),
        ):
            block = salt[first:]
            layer, cell = np.unravel_index(int(block.argmin()), block.shape)
            value = float(block[layer, cell])
            if check_id not in lowest or value < lowest[check_id][0]:
                lowest[check_id] = (value, i, first + int(layer), int(inside[cell]))
    out = []
    for check_id, (value, i, layer, cell) in lowest.items():
        what, at = "surface salinity", ""
        if check_id == "salinity.min":
            what, at = (
                "salinity",
                f"layer {layer + 1} of {layers} (the top is {layers}), ",
            )
        out.append(
            check_record(
                run,
                check_id,
                "salt",
                f"the region's lowest {what} is {value:.6g}, at {at}row "
                f"{run.rows[cell]}, column {run.cols[cell]} (counted from 0) at "
                f"{run.when(i)} (of {records} records and {len(inside)} wet cells)",
                value=value,
                where=run.where(cell),
                when=run.when(i),
            )
        )
    return region.named(out)


# -- sst ----------------------------------------------------------------------------------


def _obs_axes(obs: str, variable: str, keys: str):
    """Return a product's ``variable`` and the names of its axes ``keys``.

    The names, in the order of ``keys`` (of ``"TXYZ"``), come from the entry's ``axes``.
    A size-1 extra dimension (a ``zlev`` of the surface) is dropped. Raises if the source
    does not have them as axes.
    """
    from ocean_metrics import sources

    meta = sources.resolve(obs).metadata
    axes = meta.get("axes") or {}
    missing = [a for a in keys if a not in axes]
    if missing:
        raise ValueError(
            f"observation source {obs!r} states no {missing} axes in its metadata"
        )
    # not chunked: a slice of the lazy variable is then read from the file as a slice,
    # where a dask chunk (the whole variable, for a classic or CDF5 file) is read whole
    ds = sources.read(obs, chunks=None)
    if variable not in ds.variables:
        raise ValueError(
            f"observation source {obs!r} has no {variable} "
            f"(it has {sorted(ds.data_vars)})"
        )
    da = ds[variable]
    names = [axes[a] for a in keys]
    t = axes["T"]
    for name in names:
        if name not in da.dims:
            raise ValueError(
                f"observation source {obs!r}: {variable} has dimensions "
                f"{da.dims}, with no {name!r}"
            )
    for name in [d for d in da.dims if d not in names]:
        if da.sizes[name] != 1:
            raise ValueError(
                f"observation source {obs!r}: {variable} has {da.sizes[name]} "
                f"values along {name!r}, not 1"
            )
        da = da.isel({name: 0})
    if da.sizes[t] == 0:
        raise ValueError(f"observation source {obs!r} has no records along {t!r}")
    if not np.issubdtype(ds[t].dtype, np.datetime64):
        if t in ds.variables:
            why = _why_no_dates(ds[t])
        else:
            why = "the source has no variable of that name, only the dimension"
        raise ValueError(f"observation source {obs!r}: {t!r} is not a time axis: {why}")
    return (da, *names)


def _obs_day_index(da: xr.DataArray, t: str, obs: str) -> dict[pd.Timestamp, int]:
    """Return ``{day: record}`` of a daily product."""
    return day_index(pd.DatetimeIndex(da.indexes[t]).floor("D"), f"observation {obs!r}")


def _cell_index(
    axis: np.ndarray, points: np.ndarray, what: str, obs: str
) -> np.ndarray:
    """Return the index along ``axis`` (1-D, monotonic) of the cell holding each point.

    A cell reaches half a spacing to each side of its center. Raises for a point
    beyond the first and last cells.
    """
    order = np.argsort(axis)
    centers = axis[order]
    if (np.diff(centers) <= 0).any():
        raise ValueError(
            f"observation source {obs!r}: its {what} axis is not monotonic"
        )
    edges = np.concatenate(
        [
            [centers[0] - (centers[1] - centers[0]) / 2],
            (centers[1:] + centers[:-1]) / 2,
            [centers[-1] + (centers[-1] - centers[-2]) / 2],
        ]
    )
    outside = (points < edges[0]) | (points > edges[-1])
    if outside.any():
        raise ValueError(
            f"a region cell is outside the {what} range of observation source {obs!r} "
            f"({edges[0]:g} to {edges[-1]:g}): {points[outside][0]:g}"
        )
    found = np.clip(np.searchsorted(edges, points, side="right") - 1, 0, len(axis) - 1)
    return order[found]


def _binned(run: Run, inside: np.ndarray, obs, x: str, y: str, obs_name: str):
    """Return each region cell's obs grid cell, and the distinct cells' indices.

    ``(cell, iy, ix)``: ``cell`` is the position in the distinct cells ``(iy, ix)`` of
    each of the region's wet cells. Longitudes are wrapped to the obs grid's convention:
    0 to 360 if it holds a longitude over 180 and none below 0, else -180 to 180.
    """
    lon_axis = np.asarray(obs[x].values, dtype="float64")
    wrap_360 = lon_axis.max() > 180 and lon_axis.min() >= 0
    lon = run.lon[inside]
    lon = lon % 360 if wrap_360 else (lon + 180) % 360 - 180
    ix = _cell_index(lon_axis, lon, "longitude", obs_name)
    iy = _cell_index(
        np.asarray(obs[y].values, dtype="float64"),
        run.lat[inside],
        "latitude",
        obs_name,
    )
    pair = np.stack([iy, ix], axis=1)
    distinct, cell = np.unique(pair, axis=0, return_inverse=True)
    return cell.ravel(), distinct[:, 0], distinct[:, 1]


def _window_days(run: Run, why: str) -> list[tuple[pd.Period, pd.DatetimeIndex]]:
    """Return each record's month and days, for a run of means over whole days.

    The month is the one that holds the middle of the record's averaging window. Raises
    for a source without windows, completing that error with ``why``, and for a window
    that does not start and end at 00:00, has no length, starts before the one before it
    starts (records out of order) or overlaps it.
    """
    starts, ends = averaging_windows(run.name, run.ds, run.meta, why)
    out = []
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        what = f"source {run.name!r}: the averaging window {_iso(start)} to {_iso(end)}"
        if any(t != t.astype("datetime64[D]") for t in (start, end)):
            raise ValueError(f"{what} does not start and end at 00:00")
        if end <= start:
            raise ValueError(f"{what} has no length")
        if i and start < starts[i - 1]:
            raise ValueError(
                f"{what} is out of order: it starts before the one before it, which "
                f"starts at {_iso(starts[i - 1])}"
            )
        if i and start < ends[i - 1]:
            raise ValueError(
                f"{what} overlaps the one before it, which ends at {_iso(ends[i - 1])}"
            )
        middle = pd.Timestamp(start + (end - start) // 2)
        days = pd.date_range(start, end, freq="D", inclusive="left")
        out.append((middle.to_period("M"), days))
    return out


def sst(
    source: str,
    obs: str,
    region_mask: str | Path,
    mask_variable: str = "mask",
    min_days: int = 28,
    *,
    window_means: bool = False,
) -> list[CheckRecord]:
    """Check the model's sea surface temperature over a region against a daily SST product.

    A model day is a record's time minus 12 hours plus 1 second, floored to the day, so
    a daily average stamped at its center or its end falls on its own day. For each
    model day that the observations have, the region's wet cells are binned into the
    observation grid cells holding them and averaged per observation cell (the model
    cells unweighted); observation cells with no data are skipped. For each calendar
    month the model and the observation are averaged per observation cell over the
    matched days, ``bias`` is the mean over cells of model minus observation and
    ``rmse`` the root of the mean over cells of its square. A day counts as matched only
    if the observations have data in at least one of the region's cells that day. The
    model must be daily averages: a record stamped at 00:00 falls on the day before.
    Only the top layer of ``temp`` is read, a record at a time, and only for matched
    days; a month's observations are read once, over the region's bounding box (a
    region across the 0/360 seam of the observation grid reads its full width).

    With ``window_means`` each record is instead a mean over whole days, those of its
    averaging window (``avg_begin_time`` to ``avg_end_time``), and the observations are
    averaged over the same days, each day weighing the same. A window must start and end
    at 00:00, have a length, come in order and not overlap the one before it (else a
    ``ValueError`` naming it). An observation cell counts in a window only if it has a
    value on every day of the window, and a window is matched only if the observations
    have a record of each of its days and at least one of the region's cells counts. A
    month is the windows whose middle lies in it (a middle at 00:00 of the first belongs
    to the later month), whole and weighted by their days: per observation cell the sums
    run over windows times days, and ``bias`` and ``rmse`` are formed from them as above.
    ``min_days`` is not used: a month is judged only if none of its days is without a
    window, every window of it is matched, and it has at least one window.

    Parameters
    ----------
    source
        Catalog source of the ROMS output (``temp``, the grid).
    obs
        Catalog source of a gridded daily SST product with a regular 1-D longitude and
        latitude (``sea_surface_temperature``), such as the shipped ``ncdcOisst21Agg``.
        A site can register a local file in its own catalog (``build.add_source``).
        Its missing data must be declared (``_FillValue`` or ``missing_value``): a value
        below 1e30 that is undeclared is read as data.
        Longitudes in 0 to 360 or -180 to 180 are both handled.
    region_mask, mask_variable
        As for :func:`salinity`.
    min_days
        The fewest matched days a month needs to be judged; not used with
        ``window_means``.
    window_means
        Whether the records are means over the whole days of their averaging windows,
        of any lengths, not one a day (see above).

    Returns
    -------
    list of CheckRecord
        ``sst.bias`` and ``sst.rmse`` for each calendar month of the source, ``when``
        the month (``2020-03``); ``unevaluated`` for a month with fewer than
        ``min_days`` matched days, saying how many, with the cause ``not_due`` when
        the source ends in that month, every day of it so far is matched, and the days
        left in it can still make up the rest. With no matched day in the whole source,
        one ``unevaluated`` record of each, with no ``when`` and no cause.
        ``sst.error_two_months`` for each pair of consecutive evaluated months: the
        smaller of the two months' ``max(|bias|, rmse)``, ``when`` the two months; an
        ``info`` record with no value when there is no such pair. A region cell with a
        model SST that is not finite or is a fill raises. With a region table the ids
        end in the region's name, as for :func:`salinity`.

        With ``window_means``, a month is ``unevaluated`` when a day of it lies in no
        window of the source, or a window of the month is not matched, saying how many
        days of the month have no window and how many of its windows are not matched,
        with the first of each; and when no window of the source has its middle in it,
        though windows of other months cover its days. The cause is ``not_due`` only
        when every window of the month is matched and the only days in no window are
        those after the source's last window. Every month from that of the first window
        to that of the last is reported. ``sst.bias`` is judged as above. ``sst.rmse`` and
        ``sst.error_two_months`` inform, at level ``info`` with their value: a mean
        over days varies less than a day does, so limits set for daily values do not
        apply. A limits file entry that matches their ids judges them all the same, so
        give them none.
    """
    if min_days < 1:
        raise ValueError(f"min_days must be at least 1, not {min_days!r}")
    run = open_run(source, by_layer=True)
    region = _region(run, region_mask, mask_variable)
    inside = region.inside
    if window_means:
        windows = _window_days(
            run,
            "window_means averages the observations over each record's window; leave "
            "it off for a source of daily averages without them",
        )
    else:
        days_of_model = model_days(run)
    da, t, x, y = _obs_axes(obs, "sea_surface_temperature", "TXY")
    cell, iy, ix = _binned(run, inside, da.coords, x, y, obs)
    obs_days = _obs_day_index(da, t, obs)
    n_cells = len(iy)
    counts = np.bincount(cell, minlength=n_cells)
    ylo, xlo = int(iy.min()), int(ix.min())
    box = {
        y: slice(ylo, int(iy.max()) + 1),
        x: slice(xlo, int(ix.max()) + 1),
    }
    # by month, each record to match: it, and the observation records of its days
    by_month: dict[pd.Period, list[tuple[int, list[int]]]] = {}
    # by month, the days of each of its windows that is not matched
    unmatched: dict[pd.Period, list[pd.DatetimeIndex]] = {}
    if window_means:
        for month in pd.period_range(windows[0][0], windows[-1][0], freq="M"):
            by_month[month], unmatched[month] = [], []
        for i, (month, days) in enumerate(windows):
            if all(day in obs_days for day in days):
                by_month[month].append((i, [obs_days[day] for day in days]))
            else:
                unmatched[month].append(days)
    else:
        for day, i in days_of_model.items():
            records = by_month.setdefault(day.to_period("M"), [])
            if day in obs_days:
                records.append((i, [obs_days[day]]))
    months: dict[pd.Period, dict] = {}
    for month, matched in by_month.items():
        acc = months[month] = {
            "records": 0,
            "days": 0,
            "n": np.zeros(n_cells),
            "model": np.zeros(n_cells),
            "obs": np.zeros(n_cells),
        }
        if not matched:
            continue
        # the month's observations in one read: its days over the region's bounding box
        first = min(min(js) for _, js in matched)
        last = max(max(js) for _, js in matched)
        block = np.asarray(
            da.isel({t: slice(first, last + 1), **box}).values, dtype="float64"
        )
        for i, js in matched:
            seen = block[np.asarray(js)[:, None] - first, iy - ylo, ix - xlo]
            # a cell counts only with a value on every day that the record is a mean of
            valid = (np.isfinite(seen) & (np.abs(seen) < roms.FILL_FLOOR)).all(axis=0)
            if not valid.any():  # the observations have no data in the region
                if window_means:
                    unmatched[month].append(windows[i][1])
                continue
            days = len(js)
            acc["records"] += 1
            acc["days"] += days
            model = _finite_field(run, "temp", i, inside, -1, "the top-layer temp")
            mean_model = np.bincount(cell, weights=model, minlength=n_cells) / counts
            acc["n"] += valid * days
            acc["model"] += np.where(valid, mean_model * days, 0.0)
            acc["obs"] += np.where(valid, seen.sum(axis=0), 0.0)

    quantity = "sea_surface_temperature"
    out: list[CheckRecord] = []
    errors: dict[pd.Period, float] = {}
    informs = "info" if window_means else None

    def unevaluated(
        month: pd.Period | None, message: str, cause: str | None = None
    ) -> None:
        for check_id in ("sst.bias", "sst.rmse"):
            out.append(
                CheckRecord(
                    id=check_id,
                    source=source,
                    quantity=quantity,
                    when=None if month is None else str(month),
                    level=UNEVALUATED,
                    cause=cause,
                    message=message,
                )
            )

    def too_few(month: pd.Period, m: dict) -> tuple[str, str | None] | None:
        """Return why a month of daily records is not judged, and the cause."""
        if m["days"] >= min_days:
            return None
        last_day = max(days_of_model)
        begin = max(min(days_of_model), month.start_time)
        so_far = (last_day - begin).days + 1
        # not due only while the days left in the month can still make up the rest,
        # and no day so far is lost
        due_later = (
            last_day.to_period("M") == month
            and m["days"] == so_far
            and so_far + month.days_in_month - last_day.day >= min_days
        )
        return (
            f"{m['days']} matched days with observations in {month}, fewer than "
            f"the {min_days} needed",
            NOT_DUE if due_later else None,
        )

    def incomplete(month: pd.Period, m: dict) -> tuple[str, str | None] | None:
        """Return why a month of window means is not judged, and the cause."""
        calendar = pd.date_range(month.start_time, periods=month.days_in_month)
        uncovered = calendar.difference(covered)
        lost = unmatched[month]
        why = []
        if len(uncovered):
            why.append(
                f"{len(uncovered)} days of it are in no window of the source, the first "
                f"{uncovered[0].date()}"
            )
        if lost:  # whole windows: their days may lie in a neighboring month
            first = min(lost, key=lambda days: days[0])
            why.append(
                f"{len(lost)} of its windows are not matched with observations in "
                f"{obs!r}, the first that of {first[0].date()} to {first[-1].date()}"
            )
        if why:
            # not due: every window is matched, and only days after the last are open
            due_later = not lost and uncovered[0] > covered.max()
            return (
                f"{month} is not complete: {'; '.join(why)}",
                NOT_DUE if due_later else None,
            )
        if not m["days"]:  # its days are all in the windows of other months
            return f"no window of the source has its middle in {month}", None
        return None

    of_means = " of window means" if window_means else ""
    if not any(m["days"] for m in months.values()):
        what = "window" if window_means else "model day"
        unevaluated(
            None,
            f"no {what} of the source has observations of the region in {obs!r}",
        )
    else:
        if window_means:
            covered = pd.DatetimeIndex(np.concatenate([d for _, d in windows]))
        for month, m in sorted(months.items()):
            have = m["n"] > 0
            why = (incomplete if window_means else too_few)(month, m)
            if why is not None:
                unevaluated(month, *why)
            else:
                diff = (m["model"][have] - m["obs"][have]) / m["n"][have]
                bias, rmse = float(diff.mean()), float(np.sqrt((diff**2).mean()))
                errors[month] = max(abs(bias), rmse)
                over = f"{int(have.sum())} observation cells"
                if window_means:
                    over += f", {m['records']} windows"
                for check_id, value, word, level in (
                    ("sst.bias", bias, "bias", None),
                    # the limits are set for days, and a mean over days varies less
                    ("sst.rmse", rmse, f"rmse{of_means}", informs),
                ):
                    out.append(
                        check_record(
                            run,
                            check_id,
                            quantity,
                            f"{word} of the model's SST against {obs} in {month}: "
                            f"{value:.4g} over {over} and {m['days']} days",
                            value=value,
                            when=str(month),
                            level=level,
                        )
                    )
    pairs = [(a, a + 1) for a in sorted(errors) if a + 1 in errors]
    for a, b in pairs:
        out.append(
            check_record(
                run,
                "sst.error_two_months",
                quantity,
                f"the error{of_means} of {a} is {errors[a]:.4g} and of {b} is "
                f"{errors[b]:.4g}; the smaller is {'given' if window_means else 'judged'}",
                value=min(errors[a], errors[b]),
                when=f"{a}/{b}",
                level=informs,
            )
        )
    if not pairs:
        out.append(
            check_record(
                run,
                "sst.error_two_months",
                quantity,
                f"no two consecutive months{of_means} are evaluated: not applicable",
                level="info",
            )
        )
    return region.named(out)


# -- a monthly product --------------------------------------------------------------------

#: The spellings of the units of a dry-air mole fraction, which is not a partial pressure.
_MOLE_FRACTIONS = ("ppm", "ppmv")


def _water_vapor_pressure(temp: np.ndarray, salt: np.ndarray) -> np.ndarray:
    """Return the vapor pressure of water over sea water, atm (Weiss and Price, 1980).

    ``temp`` is in degrees Celsius and ``salt`` the salinity.
    """
    kelvin = temp + 273.15
    return np.exp(
        24.4543
        - 67.4509 * (100.0 / kelvin)
        - 4.8489 * np.log(kelvin / 100.0)
        - 0.000544 * salt
    )


def _conversion(have, want, what: str) -> str | None:
    """Return how values in ``have`` become values in ``want``.

    ``"pressure"`` from a mole fraction to a partial pressure and ``"fraction"`` the
    other way, both of which need the water vapor pressure; ``None`` when the units
    registry can do it. Raises when it cannot be done or cannot be verified.
    """
    fraction = [str(u).strip().lower() in _MOLE_FRACTIONS for u in (have, want)]
    if all(fraction):
        return None
    pressure = [units.compatible(u, "uatm") is True for u in (have, want)]
    if fraction[0] and pressure[1]:
        return "pressure"
    if pressure[0] and fraction[1]:
        return "fraction"
    if units.compatible(have, want) is not True:
        raise ValueError(
            f"{what}: the source's units {have!r} cannot be converted to the "
            f"product's {want!r}"
        )
    return None


def _in_units(values: np.ndarray, have, want) -> np.ndarray:
    """Return ``values`` of units ``have`` in ``want``."""
    return np.asarray(units.to_units(xr.DataArray(values, attrs={"units": have}), want))


def _density_exponent(have, want) -> int:
    """Return how a conversion from ``have`` to ``want`` depends on the density.

    1 from an amount per mass to one per volume (it multiplies by the density), -1 the
    other way, 0 where no density is used.
    """
    ua, ub = units.parse(have), units.parse(want)
    if ua is None or ub is None or ua.is_compatible_with(ub):
        return 0
    if units.compatible(have, want) is not True:
        return 0
    return -1 if "[length]" in ua.dimensionality else 1


def _surface_density(
    temp: np.ndarray, salt: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """Return the density of surface sea water, kg/m3 (TEOS-10, :mod:`ocean_metrics.mld`).

    A salinity below 0, which advection can leave beside a river, counts as fresh water:
    TEOS-10 has no value for it. Raises for a density that is still not finite.
    """
    from ocean_metrics.mld import potential_density

    fields = (temp, np.maximum(salt, 0.0), np.zeros_like(temp), lon, lat)
    sigma0 = potential_density(*(xr.DataArray(f, dims="cell") for f in fields))
    rho = 1000.0 + np.asarray(sigma0)
    if (bad := ~np.isfinite(rho)).any():
        i = int(np.argmax(bad))
        raise ValueError(
            f"TEOS-10 has no density for a surface temp of {temp[i]:g} and salt of "
            f"{salt[i]:g} at {lat[i]:g} N, {lon[i]:g} E, and in {int(bad.sum()) - 1} "
            "more cells of the region"
        )
    return rho


def _top(run: Run, name: str) -> int | None:
    """Return the ``level`` of :meth:`Run.read` for the top of a variable."""
    return -1 if "s_rho" in run.variable(name).dims else None


def _records_by_day(run: Run) -> dict[pd.Timestamp, list[int]]:
    out: dict[pd.Timestamp, list[int]] = {}
    for i, day in enumerate(record_days(run)):
        out.setdefault(day, []).append(i)
    return out


def _not_once(
    records: dict[pd.Timestamp, list[int]], days, name: str
) -> tuple[str, list, list] | None:
    """Return why ``days`` are not each in ``records`` once: ``(why, missing, doubled)``."""
    missing = [d for d in days if d not in records]
    doubled = [d for d in days if len(records.get(d, ())) > 1]
    if not (missing or doubled):
        return None
    why = [
        f"{len(found)} day(s) {word}, the first {found[0].date()}"
        for word, found in (("missing", missing), ("more than once", doubled))
        if found
    ]
    return f"source {name!r} has {' and '.join(why)}", missing, doubled


def _lacking_cause(missing: list, doubled: list, last: pd.Timestamp) -> str:
    """Return the cause of days a source does not hold once, its last day ``last``.

    ``not_due`` only if the missing days are all after it, so that they can still come.
    """
    return FAULT if doubled or any(d <= last for d in missing) else NOT_DUE


def _run_on_grid(source: str, run: Run, argument: str) -> Run:
    """Open the ``source`` given as ``argument``, which must be on the run's grid."""
    other = open_run(source, by_layer=True)
    same = np.array_equal(other.wet, run.wet)
    if same:
        dlon = np.abs((other.lon - run.lon + 180.0) % 360.0 - 180.0)
        dlat = np.abs(other.lat - run.lat)
        same = max(dlon.max(), dlat.max()) <= COORD_TOLERANCE
    if not same:
        raise ValueError(
            f"{argument} {source!r} is not on the grid of source {run.name!r}"
        )
    return other


def _product_record(run: Run, obs: str, quantity: str, check_id: str) -> CheckRecord:
    """Return the ``info`` record that names the product ``obs``."""
    import intake

    from ocean_metrics import sources

    ref = sources.resolve(obs)
    entry = intake.from_yaml_file(str(ref.path))[ref.name]
    attrs = sources.read(obs, chunks=None).attrs
    said = [f"file {', '.join(Path(u).name for u in sources._urls(entry))}"]
    said += [
        f"{key} {attrs[key]}"
        for key in ("title", "version", "product_version")
        if key in attrs
    ]
    return check_record(
        run,
        check_id,
        quantity,
        f"the product is {obs}: {'; '.join(said)}",
        level="info",
    )


def surface_monthly(
    source: str,
    obs: str,
    quantity: str,
    region_mask: str | Path,
    mask_variable: str = "mask",
    *,
    vapor_source: str | None = None,
    vapor_window_means: bool = False,
    min_cells: int = 1,
    name: str | None = None,
) -> list[CheckRecord]:
    """Check a surface field of a run over a region against a monthly gridded product.

    The model's mean of a calendar month is the mean of its daily means, and is had
    only when the source holds every day of the month once; a record's day is as for
    :func:`sst`. Each day the region's wet cells are averaged, unweighted, within the
    product cell that holds them. A month is compared with the product's record stamped
    in that month and year, never with a climatology. Product cells without a value in
    it are left out of both sides, and the regional mean over the others is weighted by
    the cosine of the latitude of the product cell. Records are read one day of one
    field at a time.

    A partial pressure and a dry-air mole fraction (units ``ppmv`` or ``ppm``) differ
    by the water vapor at the sea surface. When one side is each, the model's values
    are converted day by day and cell by cell with ``pressure = fraction x (1 - pH2O)``
    at 1 atm, ``pH2O`` of Weiss and Price (1980) from the model's surface ``temp``
    (degrees Celsius) and ``salt``. Other units are converted by the units registry. Between
    an amount per volume and one per mass the density is the model's own surface
    density of the day and cell (TEOS-10, needs gsw) if ``vapor_source`` is given, else
    1025 kg/m3; the messages say which.

    With ``vapor_window_means`` the records of ``vapor_source`` are means over whole
    days, those of their averaging windows, and a day of ``source`` takes the ``temp``
    and ``salt`` of the record whose window holds it, for the water vapor pressure and
    the density alike. The windows follow the rules of ``window_means`` of :func:`sst`
    (else a ``ValueError``), a day that no window holds is one that ``vapor_source``
    lacks, and each record is read once. Nothing else changes: ``source`` and ``obs``
    are read and matched as without it.

    Parameters
    ----------
    source
        Catalog source of daily means on the model grid, ``(time, eta_rho, xi_rho)``,
        or with levels, of which the top one is read.
    obs
        Catalog source of a gridded monthly product with a regular 1-D longitude and
        latitude, its entry stating the axes ``T``, ``X`` and ``Y``, such as the
        shipped ``oceansoda``. Its missing data must be NaN or declared, as for
        :func:`sst`.
    quantity
        The standard name (or vocabulary key) to compare, which both sides must have.
        A model variable that the package does not know is named in its catalog entry's
        ``standard_names``.
    region_mask, mask_variable
        As for :func:`salinity`.
    vapor_source
        Catalog source of daily means with the model's ``temp`` and ``salt``, on the
        grid of ``source``, matched to it by day. Read only for a conversion between a
        mole fraction and a pressure, which raises without it, and for one between an
        amount per volume and one per mass.
    vapor_window_means
        Whether the records of ``vapor_source`` are means over the whole days of their
        averaging windows (``avg_begin_time`` to ``avg_end_time``), of any lengths,
        not one a day. Without effect where ``vapor_source`` is not read.
    min_cells
        The fewest product cells with a value that a month's bias is judged on.
    name
        What the comparison is, ending the ids before the region's name
        (``surface_monthly.bias.<name>``), so that two quantities or two products can
        have limits of their own.

    Returns
    -------
    list of CheckRecord
        For each calendar month from the source's first day to its last, ``when`` the
        month (``2020-03``): ``surface_monthly.bias``, the model's regional mean minus
        the product's, with no level (the limits file judges it); and
        ``surface_monthly.change``, ``info``, the model's mean over all the region's
        product cells, with or without a value, minus that of its first day.
        Then one ``info`` record, ``surface_monthly.product``, that names the product.

        A record is ``unevaluated`` if it cannot be had. For a month that lacks a day
        or has one twice the cause is ``not_due`` when the source ends in it and it can
        still be completed, else ``fault``. A day that ``vapor_source`` lacks, or has
        twice, is a ``fault``, and so is, for the bias alone, a month that the product
        lacks or has too few cells in. The change also needs the first day.

        With a region table the ids end in the region's name, as for :func:`salinity`.
    """
    from ocean_metrics import sources

    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"name: give a name for the comparison, not {name!r}")
    suffix = "" if name is None else f".{name}"

    if min_cells < 1:
        raise ValueError(f"min_cells must be at least 1, not {min_cells!r}")
    quantity = resolve_name(quantity)
    run = open_run(source, by_layer=True)
    region = _region(run, region_mask, mask_variable)

    found = []
    for side, ds in ((source, run.ds), (obs, sources.read(obs, chunks=None))):
        variable = units.find_variable(ds, quantity)
        if variable is None:
            raise ValueError(f"source {side!r} has no {quantity}")
        found.append(variable)
    native = str(found[0].name)
    have = found[0].attrs.get("units")
    da, t, x, y = _obs_axes(obs, str(found[1].name), "TXY")
    da = da.transpose(t, y, x)
    want = da.attrs.get("units")
    convert = _conversion(have, want, f"{quantity} of source {source!r} and {obs!r}")
    by_density = 0 if convert else _density_exponent(have, want)
    if convert and vapor_source is None:
        raise ValueError(
            f"source {source!r} is in {have!r} and {obs!r} in {want!r}: a dry-air "
            "mole fraction is not a partial pressure. Give vapor_source, a source "
            "of the model's daily temp and salt (or of their means over several days, "
            "with vapor_window_means), for the water vapor pressure"
        )
    vapor, vapor_days = None, {}
    if vapor_source is not None and (convert or by_density):
        vapor = _run_on_grid(vapor_source, run, "vapor_source")
        if vapor_window_means:
            windows = _window_days(
                vapor,
                "vapor_window_means takes the temp and salt of the record whose window "
                "holds the day; leave it off for a source of daily averages without them",
            )
            vapor_days = {d: [j] for j, (_, held) in enumerate(windows) for d in held}
        else:
            vapor_days = _records_by_day(vapor)
    note = ""
    converted = f"; the model's values were converted from {have} to {want} with"
    if convert:
        note = (
            f"{converted} the water vapor pressure of Weiss and Price (1980) at 1 atm, "
            f"from the temp and salt of {vapor_source}"
        )
    elif vapor:
        same_day = "" if vapor_window_means else " of the same day"
        note = (
            f"{converted} the model's own surface density{same_day} (TEOS-10), "
            f"from the temp and salt of {vapor_source}"
        )
    elif by_density:
        note = f"{converted} a density of {units.RHO_SEAWATER:g} kg/m3"

    if vapor and vapor_window_means:
        note += ", means over several days"

    cell, iy, ix = _binned(run, region.inside, da.coords, x, y, obs)
    n_cells = len(iy)
    counts = np.bincount(cell, minlength=n_cells)
    weight = np.cos(np.radians(np.asarray(da[y].values, dtype="float64")[iy]))
    ylo, xlo = int(iy.min()), int(ix.min())
    box = {y: slice(ylo, int(iy.max()) + 1), x: slice(xlo, int(ix.max()) + 1)}
    obs_months: dict[pd.Period, int] = {}
    for j, month in enumerate(pd.DatetimeIndex(da.indexes[t]).to_period("M")):
        if month in obs_months:
            raise ValueError(
                f"observation source {obs!r} has two records in {month}: it must be "
                "monthly"
            )
        obs_months[month] = j

    def regional(values: np.ndarray, have_value: np.ndarray) -> float:
        w = weight[have_value]
        return float((values[have_value] * w).sum() / w.sum())

    def read(of: Run, name: str, i: int) -> np.ndarray:
        values = _finite_field(
            of, name, i, region.inside, _top(of, name), f"the surface {name}"
        )
        return np.asarray(values, dtype="float64")

    days = _records_by_day(run)
    held: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # one record of vapor_source

    def temp_and_salt(j: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the surface ``temp`` and ``salt`` of record ``j`` of vapor_source."""
        # a mean over several days serves them all, and they come in order
        if not (vapor_window_means and j in held):
            held.clear()
            held[j] = read(vapor, "temp", j), read(vapor, "salt", j)
        return held[j]

    def daily(day: pd.Timestamp) -> np.ndarray:
        """Return the model's mean of a day in each product cell, in ``want``."""
        values = read(run, native, days[day][0])
        if convert:
            dry = 1.0 - _water_vapor_pressure(*temp_and_salt(vapor_days[day][0]))
            if convert == "pressure":  # ppm of 1 atm is uatm
                values = _in_units(values * dry, "uatm", want)
            else:
                values = _in_units(values, have, "uatm") / dry
        else:
            values = _in_units(values, have, want)  # at the registry's one density
            if vapor:
                rho = _surface_density(
                    *temp_and_salt(vapor_days[day][0]),
                    run.lon[region.inside],
                    run.lat[region.inside],
                )
                values = values * (rho / units.RHO_SEAWATER) ** by_density
        return np.bincount(cell, weights=values, minlength=n_cells) / counts

    first, last = min(days), max(days)
    every_cell = np.ones(n_cells, dtype=bool)
    no_start = _not_once(days, [first], source)
    if not no_start and vapor:
        no_start = _not_once(vapor_days, [first], vapor_source)
    start = None if no_start else regional(daily(first), every_cell)

    out: list[CheckRecord] = []

    def record(check_id: str, month: pd.Period, message: str, **fields) -> None:
        out.append(
            check_record(
                run, check_id + suffix, quantity, message, when=str(month), **fields
            )
        )

    for month in pd.period_range(first.to_period("M"), last.to_period("M"), freq="M"):
        expected = pd.date_range(month.start_time, periods=month.days_in_month)
        incomplete = None  # (why, cause)
        if lacking := _not_once(days, expected, source):
            why, missing, doubled = lacking
            incomplete = (why, _lacking_cause(missing, doubled, last))
        if vapor:
            have_days = [d for d in expected if d in days]
            if lacking := _not_once(vapor_days, have_days, vapor_source):
                incomplete = (lacking[0], FAULT)

        model = None
        if not incomplete:
            model = sum(daily(d) for d in expected) / len(expected)

        unfit, seen, valid = None, None, None
        if month not in obs_months:
            unfit = f"the product {obs!r} has no {month}"
        else:
            block = np.asarray(
                da.isel({t: obs_months[month], **box}).values, dtype="float64"
            )
            seen = block[iy - ylo, ix - xlo]
            valid = ~unusable(seen)
            if valid.sum() < min_cells:
                unfit = (
                    f"{int(valid.sum())} of the region's {n_cells} cells of the product "
                    f"{obs!r} have a value in {month}, fewer than the {min_cells} needed"
                )

        if unfit:  # waiting for the run's days will not give the product a value
            record("surface_monthly.bias", month, unfit, level=UNEVALUATED, cause=FAULT)
        elif incomplete:
            why, cause = incomplete
            record("surface_monthly.bias", month, why, level=UNEVALUATED, cause=cause)
        else:
            ours, theirs = regional(model, valid), regional(seen, valid)
            record(
                "surface_monthly.bias",
                month,
                f"in {month} the model's mean is {ours:.6g} and that of {obs} is "
                f"{theirs:.6g} {want}: a difference of {ours - theirs:.4g} over "
                f"{int(valid.sum())} product cells and {len(expected)} days{note}",
                value=ours - theirs,
            )

        if incomplete or no_start:
            why, cause = incomplete or (f"no first day: {no_start[0]}", FAULT)
            record("surface_monthly.change", month, why, level=UNEVALUATED, cause=cause)
        else:
            ours = regional(model, every_cell)
            record(
                "surface_monthly.change",
                month,
                f"the model's mean of {month} is {ours:.6g} {want}, {ours - start:.4g} "
                f"from that of {first.date()}, {start:.6g}{note}",
                value=ours - start,
                level="info",
            )
    out.append(_product_record(run, obs, quantity, "surface_monthly.product" + suffix))
    return region.named(out)


# -- salinity restoring -------------------------------------------------------------------


def _open_target(path: Path) -> xr.Dataset:
    return _open_whole(path, "forcing file", decode_times=False, decode_timedelta=False)


def _reference_date(run: Run) -> pd.Timestamp:
    """Return when the source counts its time from, raising if it does not state it."""
    tcoord = run.meta.get("time_coord", "ocean_time")
    attrs = run.ds[tcoord].attrs if tcoord in run.ds.variables else {}
    epoch = roms.time_epoch(attrs, run.meta)
    if epoch is None:
        raise ValueError(
            f"source {run.name!r} states no reference date, from which the model "
            "counts 'sss_time'"
        )
    return pd.Timestamp(epoch)


def _target_times(path: Path, ds: xr.Dataset, reference: pd.Timestamp) -> np.ndarray:
    """Return ``sss_time`` as the model takes it: days from its reference date.

    A file whose unit is not days, or that states another time than ``reference`` to
    count from, raises: the model would read its values all the same.
    """
    what = f"forcing file {str(path)!r}"
    time = ds["sss_time"]
    words = str(time.attrs.get("units", "")).split()
    per = roms.time_unit_seconds(words[0]) if words else None
    if per != roms.TIME_UNIT_SECONDS["days"]:
        unit = words[0] if words else "no unit"
        raise ValueError(
            f"{what}: 'sss_time' is in {unit!r}, and the model reads it as days"
        )
    attrs = f"{time.attrs.get('units', '')} {time.attrs.get('long_name', '')}"
    stated = _STATED_DATE.search(attrs)
    said, claims = attrs, "since" in attrs.lower()
    if not (stated or claims):
        said = str(ds.attrs.get("model_reference_date", ""))
        stated, claims = _STATED_DATE.search(said), bool(said.strip())
    start = pd.to_datetime(stated[0], errors="coerce") if stated else pd.NaT
    if (claims or stated) and pd.isna(start):
        raise ValueError(
            f"{what}: the date 'sss_time' counts from cannot be read in {said.strip()!r}"
        )
    if stated and start != reference:
        raise ValueError(
            f"{what}: 'sss_time' counts from {start}, and the model counts it from the "
            f"reference date of the source, {reference}"
        )
    values = np.asarray(time.values, dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError(f"{what}: 'sss_time' has a value that is not finite")
    return roms.decode_relative_time(values, per, reference.isoformat())


class _Target:
    """The restoring target ``sss`` of forcing files, one series in time.

    Only the region's cells are read, a record when a day needs it, and the two records
    around the last day asked for are kept. No file is held open.
    """

    def __init__(self, target, run: Run, inside: np.ndarray):
        specs = [target] if isinstance(target, str | Path) else list(target)
        looked = f"salinity restoring target {[str(s) for s in specs]}"
        paths: dict[Path, None] = {}
        for spec in specs:
            found = _resolve_files(spec, None)
            if not found:
                raise ValueError(f"{looked}: no file matches {str(spec)!r}")
            paths.update(dict.fromkeys(found))
        rows, cols = run.rows[inside], run.cols[inside]
        self._box = {
            "eta_rho": slice(int(rows.min()), int(rows.max()) + 1),
            "xi_rho": slice(int(cols.min()), int(cols.max()) + 1),
        }
        self._cells = (rows - rows.min(), cols - cols.min())
        self._held: dict[int, np.ndarray] = {}
        reference = _reference_date(run)
        records = [r for path in paths for r in self._records(path, run, reference)]
        if not records:
            raise ValueError(f"{looked}: no file with 'sss' and at least one record")
        records.sort(key=lambda r: r[0])
        times = np.array([r[0] for r in records], dtype="datetime64[s]")
        self.times, first = np.unique(times, return_index=True)
        #: the (path, record) pairs of each time
        self._at = [
            [r[1:] for r in records[i:j]]
            for i, j in zip(first, [*first[1:], len(records)], strict=True)
        ]

    def _records(
        self, path: Path, run: Run, reference: pd.Timestamp
    ) -> list[tuple[np.datetime64, Path, int]]:
        """Return ``(time, path, record)`` of each record of one file, ``[]`` with no sss."""
        what = f"forcing file {str(path)!r}"
        with _open_target(path) as ds:
            if "sss" not in ds.variables:
                return []
            sss = ds["sss"]
            if "sss_time" not in ds.variables:
                raise ValueError(f"{what} has 'sss' and no 'sss_time'")
            time = ds["sss_time"]
            horizontal = ("eta_rho", "xi_rho")
            if time.ndim != 1 or sss.dims != (*time.dims, *horizontal):
                raise ValueError(
                    f"{what}: 'sss' has the dimensions {sss.dims}, not those of "
                    f"'sss_time' {time.dims} followed by {horizontal}"
                )
            if sss.shape[1:] != run.wet.shape:
                raise ValueError(
                    f"{what}: 'sss' is on a grid of shape {sss.shape[1:]}, but that of "
                    f"source {run.name!r} is {run.wet.shape}"
                )
            _check_orientation(
                run, _mask_coordinates(ds, run.wet.shape), what, "'sss'", "file"
            )
            climatology = str(ds.attrs.get("climatology", "")).lower() == "true"
            if climatology or "cycle_length" in time.attrs:
                raise ValueError(
                    f"{what} is a climatology, which a model repeats every year; the "
                    "check takes a target of given dates"
                )
            times = _target_times(path, ds, reference)
        return [(t, path, i) for i, t in enumerate(times)]

    def covers(self, start: np.datetime64, end: np.datetime64) -> bool:
        return bool(self.times[0] <= start and end <= self.times[-1])

    def span(self) -> str:
        return f"the target's records run from {self.times[0]} to {self.times[-1]}"

    def used(self, start: np.datetime64, end: np.datetime64) -> tuple[int, float]:
        """Return how many records give the target from ``start`` to ``end``, covered.

        With them the longest time between two that follow each other, in days.
        """
        i = int(np.searchsorted(self.times, start, side="right")) - 1
        j = int(np.searchsorted(self.times, end, side="left"))
        apart = np.diff(self.times[i : j + 1]) / _DAY
        return j - i + 1, float(apart.max(initial=0.0))

    def _record(self, j: int) -> np.ndarray:
        """Return the target of time ``j`` at the region's cells."""
        if j not in self._held:
            found: list[np.ndarray] = []
            for path, i in self._at[j]:
                with _open_target(path) as ds:
                    sss = ds["sss"]
                    box = sss.isel({sss.dims[0]: i, **self._box}).values
                values = np.asarray(box, dtype="float64")[self._cells]
                if unusable(values).any():
                    raise ValueError(
                        f"forcing file {str(path)!r}: 'sss' is not finite, or is a "
                        f"fill (at least {roms.FILL_FLOOR:g}), in a cell of the region "
                        f"at {self.times[j]}"
                    )
                if found and not np.array_equal(values, found[0]):
                    other = self._at[j][0][0]
                    raise ValueError(
                        f"forcing files {str(other)!r} and {str(path)!r} both have "
                        f"'sss' at {self.times[j]}, with different values"
                    )
                found.append(values)
            self._held[j] = found[0]
        return self._held[j]

    def at(self, when: np.datetime64) -> np.ndarray:
        """Return the target at ``when``, linear in time between its records.

        ``when`` is covered, and no earlier than that of the call before.
        """
        j = int(np.searchsorted(self.times, when, side="right")) - 1
        self._held = {k: v for k, v in self._held.items() if k >= j}
        before = self._record(j)
        if self.times[j] == when:
            return before
        part = (when - self.times[j]) / (self.times[j + 1] - self.times[j])
        return before + part * (self._record(j + 1) - before)


@dataclass
class _Sums:
    """A period's sums over its days, of which the flux is made."""

    difference: np.ndarray  # S - S* of each cell
    salt: float = 0.0  # the area mean of S
    days: int = 0
    records: int = 0  # of the source

    def add(self, other: _Sums) -> None:
        self.difference += other.difference
        self.salt += other.salt
        self.days += other.days
        self.records += other.records


def salt_restoring(
    source: str,
    target: str | Path | list[str | Path],
    rate: float,
    region_mask: str | Path,
    mask_variable: str = "mask",
    *,
    window_means: bool = False,
) -> list[CheckRecord]:
    r"""Check how much fresh water the salinity restoring puts into a region.

    A run that restores its surface salinity adds the salt flux ``-rate * (S - S*)`` to
    its top layer, and writes neither that flux nor the target ``S*``. The check
    computes it from the daily mean salinity of the top layer, ``S``, and the ``sss`` of
    the forcing files, linear in time between its records and taken at 12:00 of each
    day. Over the days of a period and the region's wet cells, weighted by cell area
    (``1 / (pm * pn)``)::

        flux [m/yr] = rate/100 * 365.25 * mean(S - S*) / mean(S)

    Both means are taken before the division, so that a cell beside a river, where ``S``
    is near 0, does not run away. **Positive: the restoring adds fresh water** (the run
    is saltier than its target). The message also gives what the flux averages cell by
    cell, without the sign (the absolute value of each cell's mean difference is taken
    before the area mean), since a region can cancel in itself.

    With ``window_means`` each record is instead a mean over whole days, those of its
    averaging window (``avg_begin_time`` to ``avg_end_time``), and windows of different
    lengths may follow one another. A window must start and end at 00:00, have a length,
    come in order and not overlap the one before it (else a ``ValueError`` naming it).
    A record's salinity counts once for each day of its window and the target is taken
    at 12:00 of each of those days, so a window of ``n`` days adds
    ``n * S - sum(S*)`` to the days' ``S - S*`` and ``n * mean(S)`` to the salinity.
    A month is the windows whose middle lies in it (a middle at 00:00 of the first
    belongs to the later month), whole, so its days may reach into the months beside
    it. A year is the windows that lie in it.

    One record of salinity is read at a time, and of the target the records its days
    need, at the region's cells.

    Parameters
    ----------
    source
        Catalog source of daily means (or of window means, see ``window_means``) with
        the model's ``salt``, of which the top level is read, on a grid with ``pm`` and
        ``pn``. A daily record's day is as for :func:`sst`.
    target
        The forcing files that hold ``sss`` on ``sss_time``: a path, a glob, or a list
        of them, read as one series in time. Matched files without ``sss`` are passed
        over. ``sss_time`` is read as the model reads it, in days from the source's
        reference date; a file that states another date to count from (in the variable's
        attributes, else ``model_reference_date``), or one that cannot be read, or
        another unit, raises. Two records
        of one time are compared only if a day needs them: they count once if their
        values in the region are the same, and raise if they are not.
    rate
        The piston velocity of the restoring in cm/day, the namelist's ``dSSSdt``.
    region_mask, mask_variable
        As for :func:`salinity`.
    window_means
        Whether the records are means over the whole days of their averaging windows,
        of any lengths, not one a day (see above).

    Returns
    -------
    list of CheckRecord
        ``salt_restoring.month`` for each calendar month from the source's first day to
        its last (``when`` ``2020-03``), and ``salt_restoring.year`` for each calendar
        year of those days (``when`` ``2020``), over all days of the year. The value is
        the flux in m/yr, with no level (the limits file judges it).

        A record is ``unevaluated`` if it cannot be had. A period with a day that is not
        between the target's first and last record is a ``fault``. One that lacks a day
        or has one twice is ``not_due`` when the source ends in it and it can still be
        completed, else ``fault``. A region with no salt at all is a ``fault``.

        With ``window_means``, a month is ``unevaluated`` when a day of it lies in no
        window, saying how many and the first; when no window has its middle in it; and
        when the target does not cover 12:00 of the first to 12:00 of the last day of
        its windows. A year is ``unevaluated`` when a day of it lies in no window, when
        a window lies over its beginning or its end (a window over New Year leaves both
        years unevaluated), and when the target does not cover it. The cause is
        ``fault`` for a target that does not cover, or a day in no window that is not
        after the source's last day. Else it is ``not_due`` when the days in no window
        all come after that day, except for a year with a window over its beginning.
        That year, a year with a window over its end, and a month with every day in a
        window and no window's middle have no cause, if nothing is at fault; the message
        then names the window over the year's edge. A month's message gives its first
        and last day where its windows' days are not the calendar month's.

        With a region table the ids end in the region's name, as for :func:`salinity`.

    Raises
    ------
    ValueError
        For a ``rate`` that is not a finite number above 0; for no target file, or none
        with ``sss``; for a target that is a climatology or is not on the run's grid;
        for an ``sss_time`` that is not in days from the source's reference date, or a
        source that states none; with ``window_means``, for a source without averaging
        windows or with a window that cannot be used (see above); and
        for ``salt`` or ``sss`` that is not finite in a cell of the region.
    """
    if (
        isinstance(rate, bool)
        or not isinstance(rate, numbers.Real)
        or not np.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError(f"rate: give a finite number of cm/day above 0, not {rate!r}")
    run = open_run(source, by_layer=True)
    region = _region(run, region_mask, mask_variable)
    area = _cell_area(run, region.inside, "the area weights")
    weight = area / area.sum()
    windows = None
    if window_means:
        windows = _window_days(
            run,
            "window_means sums the restoring over the days of each record's window; "
            "leave it off for a source of daily averages without them",
        )
    series = _Target(target, run, region.inside)
    records = _restoring_records(
        run, series, float(rate), region.inside, weight, windows
    )
    return region.named(records)


def _restoring_records(
    run: Run,
    series: _Target,
    rate: float,
    inside: np.ndarray,
    weight: np.ndarray,
    windows: list[tuple[pd.Period, pd.DatetimeIndex]] | None,
) -> list[CheckRecord]:
    """Return the month and year records of :func:`salt_restoring`, in one pass.

    ``windows`` is that of :func:`_window_days`, or ``None`` for daily averages.
    """
    if windows is None:
        days = _records_by_day(run)
    else:
        days = {day: [i] for i, (_, span) in enumerate(windows) for day in span}
    first, last = min(days), max(days)
    noon = np.timedelta64(12, "h")

    def noons(expected: pd.DatetimeIndex) -> np.ndarray:
        """Return 12:00 of the first and the last of the days ``expected``."""
        return expected[[0, -1]].to_numpy().astype("datetime64[s]") + noon

    def unfit(
        whole: pd.DatetimeIndex,
        summed: pd.DatetimeIndex,
        of: str,
        straddles: str | None = None,
    ) -> tuple[str, str | None] | None:
        """Return why a period cannot be had, and the cause.

        The period needs a record for each day of ``whole`` and the target for the days
        ``summed``, ``of`` which its message speaks. ``straddles`` says that a window
        lies over the period's beginning or end.
        """
        if len(summed):
            ends = noons(summed)
            if not series.covers(*ends):
                return (
                    f"{series.span()}, and the period needs {ends[0]} to {ends[1]} "
                    f"(12:00 of {of})",
                    FAULT,
                )
        lacking = _not_once(days, whole, run.name)
        cause = _lacking_cause(*lacking[1:], last) if lacking else None
        # a period that a window lies over cannot be completed: it is never not_due
        if straddles and cause != FAULT:
            return straddles, None
        return (lacking[0], cause) if lacking else None

    def read(i: int, span: pd.DatetimeIndex) -> _Sums:
        """Return the sums of record ``i``, a mean over the days ``span``."""
        salt = _finite_field(
            run, "salt", i, inside, _top(run, "salt"), "the surface salt"
        )
        salt = np.asarray(salt, dtype="float64")
        target = sum(
            series.at(day.to_datetime64().astype("datetime64[s]") + noon)
            for day in span
        )
        n = len(span)
        return _Sums(n * salt - target, float(weight @ salt) * n, n, 1)

    def none() -> _Sums:
        return _Sums(np.zeros(len(weight)))

    out: list[CheckRecord] = []

    def record(
        kind: str, summed: pd.DatetimeIndex, period: pd.Period, why, sums: _Sums
    ) -> None:
        check_id = f"salt_restoring.{kind}"
        if not why:
            salt = sums.salt / sums.days
            if not salt > 0:
                why = (f"the region's mean salinity is {salt:g}, not above 0", FAULT)
        if why:
            out.append(
                check_record(
                    run,
                    check_id,
                    "salt",
                    why[0],
                    level=UNEVALUATED,
                    cause=why[1],
                    when=str(period),
                )
            )
            return
        difference = sums.difference / sums.days
        mean = float(weight @ difference)
        scale = rate * _M_PER_YR / salt
        flux, size = scale * mean, scale * float(weight @ np.abs(difference))
        verb = "removes" if flux < 0 else "adds"
        n_records, apart = series.used(*noons(summed))
        over = f"{sums.days} days"
        if windows is not None:
            plural = "" if sums.records == 1 else "s"
            over += f" in {sums.records} window{plural}"
            ends = summed[0], summed[-1]
            if ends != (period.start_time, period.end_time.normalize()):
                over += f", {ends[0].date()} to {ends[1].date()}"
        out.append(
            check_record(
                run,
                check_id,
                "salt",
                f"in {period} the restoring {verb} fresh water: {flux:+.4g} m/yr, from "
                f"a mean salinity of {salt:.6g} in the model and {salt - mean:.6g} in "
                f"the target over {over}, the target from {n_records} records "
                f"at most {apart:.6g} days apart; cell by cell, without the sign, the "
                f"flux averages {size:.4g} m/yr",
                value=flux,
                when=str(period),
            )
        )

    months = pd.period_range(first.to_period("M"), last.to_period("M"), freq="M")
    for year in range(first.year, last.year + 1):
        total = none()
        for month in months[months.year == year]:
            expected = pd.date_range(month.start_time, periods=month.days_in_month)
            sums = none()
            if windows is None:
                summed = expected
                why = unfit(expected, summed, "its first and last day")
                members = []
                if not why:
                    members = [
                        (days[d][0], expected[[k]]) for k, d in enumerate(expected)
                    ]
            else:
                members = [(i, w) for i, (m, w) in enumerate(windows) if m == month]
                summed = pd.DatetimeIndex([d for _, w in members for d in w])
                why = unfit(expected, summed, "the first and last day of its windows")
                if not (why or members):
                    why = (f"no window of the source has its middle in {month}", None)
            if not why:
                for i, span in members:
                    sums.add(read(i, span))
                total.add(sums)
            record("month", summed, month, why, sums)
        # In a year that can be had, each month is judged or has no window's middle and
        # so no window of its own: the total is all the year's windows.
        whole = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        over = []
        for _, w in windows or ():
            edges = [
                edge
                for edge, beyond in (
                    ("beginning", w[0].year < year),
                    ("end", w[-1].year > year),
                )
                if beyond
            ]
            if edges and w[0].year <= year <= w[-1].year:
                over.append(
                    f"the window of {w[0].date()} to {w[-1].date()} lies over the "
                    f"{' and '.join(edges)} of {year}"
                )
        straddles = ", and ".join(over) or None
        why = unfit(whole, whole, "its first and last day", straddles)
        record("year", whole, pd.Period(year=year, freq="Y"), why, total)
    return out


# -- one month beside another -------------------------------------------------------------


@dataclass(frozen=True)
class _Records:
    """The records of a source: the whole days each is a mean over, by day and month."""

    run: Run
    days: list[pd.DatetimeIndex]  # of each record
    by_day: dict[pd.Timestamp, list[int]]
    by_month: dict[pd.Period, list[int]]  # by the month that holds its middle
    instants: int  # records at an instant, which have no days


def _whole_day_records(run: Run) -> _Records:
    """Return the days of a source's records.

    Those of its averaging windows (:func:`_window_days`) if it has them, else each
    record's one model day. A record at an instant (a window that ends where it
    starts, as begins and ends a segment's sensitivity file) is passed over.
    """
    names = roms.AVG_WINDOW_VARIABLES
    held = all(n in run.ds.variables for n in names)
    if held:
        begin, end = (np.asarray(run.ds[n].values, dtype="float64") for n in names)
        held = not (unusable(begin).all() and unusable(end).all())
    if held:
        instant = (begin == end) & ~unusable(begin)
        if instant.all():
            raise ValueError(
                f"source {run.name!r}: every record is at an instant "
                f"({' equals '.join(names)}), with no days to be a mean over"
            )
        kept = np.flatnonzero(~instant)
        windows = _window_days(
            replace(run, ds=run.ds.isel({run.tdim: kept})),
            "a record with them is a mean over the days of its window",
        )
        spans = dict(zip(kept.tolist(), windows, strict=True))
        count = len(instant)
    else:
        spans = {
            i: (d.to_period("M"), pd.DatetimeIndex([d]))
            for i, d in enumerate(record_days(run))
        }
        count = len(spans)
    by_day: dict[pd.Timestamp, list[int]] = {}
    by_month: dict[pd.Period, list[int]] = {}
    for i, (month, days) in spans.items():
        by_month.setdefault(month, []).append(i)
        for day in days:
            by_day.setdefault(day, []).append(i)
    days = [spans[i][1] if i in spans else pd.DatetimeIndex([]) for i in range(count)]
    return _Records(run, days, by_day, by_month, count - len(spans))


def _month_lacks(records: _Records, month: pd.Period) -> tuple[str, str | None] | None:
    """Return why a source does not hold a calendar month, and the cause."""
    calendar = pd.date_range(month.start_time, periods=month.days_in_month)
    name = records.run.name
    if lacking := _not_once(records.by_day, calendar, name):
        why, missing, doubled = lacking
        return why, _lacking_cause(missing, doubled, max(records.by_day))
    if month not in records.by_month:  # its days are in the windows of other months
        return f"no window of source {name!r} has its middle in {month}", None
    return None


def _salt_records_lack(
    salt: _Records, days: pd.DatetimeIndex
) -> tuple[list[int], str | None]:
    """Return the records of ``salt`` that together fill ``days``, or why none do."""
    name = salt.run.name
    if lacking := _not_once(salt.by_day, days, name):
        return [], f"the salinity's {lacking[0]}, of the days of the field's records"
    found = sorted({salt.by_day[d][0] for d in days})
    for j in found:
        if not salt.days[j].isin(days).all():
            return [], (
                f"the window of the salinity's source {name!r} of "
                f"{salt.days[j][0].date()} to "
                f"{salt.days[j][-1].date()} reaches beyond the days of the field's "
                "records"
            )
    return found, None


@dataclass(frozen=True)
class _MonthSums:
    """What a month's records add up to in each cell of the region."""

    total: np.ndarray  # of value x days
    days: int
    zero: np.ndarray | None  # a record holds exactly 0; only with skip_zero


@dataclass(frozen=True)
class _Side:
    """One of the two sources compared: its field, and its salinity if one is asked."""

    records: _Records
    variable: str
    salt: _Records | None


def _same_units(a, b) -> bool:
    """Return whether two ``units`` attributes name one unit, however it is spelled."""
    if a == b:
        return True
    parsed = units.parse(a), units.parse(b)
    return parsed[0] is not None and parsed[0] == parsed[1]


def _asked_month(value, argument: str) -> pd.Period | None:
    if value is None:
        return None
    if not (isinstance(value, str) and re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value)):
        raise ValueError(f"{argument}: give a month as '2012-03', not {value!r}")
    return pd.Period(value, freq="M")


def _check_line(value, argument: str) -> None:
    """Raise unless a line is ``None`` or a finite number above 0."""
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{argument}: give a finite number above 0, not {value!r}")


def _months_text(months: list[pd.Period]) -> str:
    """Return how many months, and the first and the last of them in order."""
    first, last = months[0], months[-1]
    span = str(first) if first == last else f"{first} to {last}"
    return f"{len(months)} month(s), {span}"


def _year_records(
    year: int,
    had: dict[pd.Period, float],
    lacks: list[tuple[pd.Period, str, str | None]],
    *,
    line: float,
    variable: str,
    unit: str,
) -> list[tuple[str, dict[str, Any]]]:
    """Return a year's three records: each its kind and its fields.

    ``had`` are the differences of the months had, in calendar order, and ``lacks``
    the other months of the year, each with why it lacks and the cause.
    """
    kinds = ("year", "months_above", "months_below")
    if lacks:
        first, why, _ = lacks[0]
        causes = [cause for _, _, cause in lacks]
        cause = _joint_cause(causes)
        message = (
            f"{year} lacks {len(lacks)} of its 12 months, the first {first}: {why}"
        )
        # the month that gives the cause, where it is not the first
        if cause != causes[0]:
            month, its_why, _ = lacks[causes.index(cause)]
            message += f"; the cause is that of {month}: {its_why}"
        told = {"message": message, "level": UNEVALUATED, "cause": cause}
        return [(kind, told) for kind in kinds]
    above = [m for m, v in had.items() if v > line]
    below = [m for m, v in had.items() if v < -line]
    beyond = ", ".join(f"{m} ({had[m]:+.6g})" for m in had if m in above + below)
    mean = sum(had.values()) / len(had)
    message = (
        f"in {year} the mean of the twelve monthly differences of {variable} is "
        f"{mean:+.4g}{unit}; {len(above)} month(s) are above {line:g}{unit} and "
        f"{len(below)} below -{line:g}{unit}"
        + (f": {beyond}" if beyond else ", none beyond the line")
    )
    values = (mean, len(above), len(below))
    return [
        (kind, {"message": message, "value": value})
        for kind, value in zip(kinds, values, strict=True)
    ]


def monthly_difference(
    source: str,
    reference: str,
    variable: str,
    region_mask: str | Path,
    mask_variable: str = "mask",
    *,
    name: str,
    reference_variable: str | None = None,
    years_later: int = 0,
    first: str | None = None,
    last: str | None = None,
    relative: bool = False,
    salt_source: str | None = None,
    reference_salt_source: str | None = None,
    within: float | None = None,
    skip_zero: bool = False,
    year_line: float | None = None,
) -> list[CheckRecord]:
    r"""Check one month's surface field of a run against another's, over a region.

    For the drift of a run from one year to the next (``years_later=1``, ``reference``
    the run itself) and for the difference of two runs (``years_later=0``).

    A record is a mean over whole days: those of its averaging window
    (``avg_begin_time`` to ``avg_end_time``, by the rules of ``window_means`` of
    :func:`sst`) if the source has them, else its one day as for :func:`sst`. A month is
    the records whose middle lies in it (a middle at 00:00 of the first belongs to the
    later month), weighted by their days, and can be had only if no day of the calendar
    month is without a record. A record at an instant (a window that ends where it
    starts) is passed over, and the messages of ``mean`` and ``within`` of the months
    had say how many were. The month's field is then averaged over the region's wet
    cells, weighted by cell area (``1 / (pm * pn)``).

    One record's top level is read at a time, and each record once.

    Parameters
    ----------
    source, reference
        Catalog sources on one grid; they may be the same. Daily means, or means over
        windows of whole days.
    variable
        The field's name in ``source``. Of a field with levels the top one is read.
    region_mask, mask_variable
        As for :func:`salinity`.
    name
        What is compared, ending the ids before the region's name.
    reference_variable
        The field's name in ``reference``, if it is another. Its units must be those of
        ``variable``.
    years_later
        A month of ``source`` is compared with the month this many years earlier in
        ``reference``: 1 is this year minus last, 0 is for two runs. With 0 the two
        months must be made of windows of the same days, so that the difference is the
        mean of the differences window by window.
    first, last
        The first and last month of ``source`` to compare (``"2012-03"``); by default
        all of its months. A month whose counterpart is before ``reference`` begins is
        left out, and ``largest`` names it.
    relative
        Give the difference of the two regional means in per cent of the size of
        ``reference``'s.
    salt_source
        Catalog source with the surface ``salt`` of ``source``, on its grid, to give
        the field at salinity 35: ``35 x mean(field) / mean(salt)``, both the region's
        means over the very days of the field's records. Its records may be daily or
        windows that together fill those days. The regional means are divided, not the
        cells, so that a cell beside a river, where ``salt`` is near 0, does not run
        away.
    reference_salt_source
        That of ``reference``. Needed if ``reference`` is another source than
        ``source``, else ``salt_source`` by default.
    within
        A line in the field's unit: also give the per cent of the region's cells whose
        own month difference is at most this in size. The cells are counted, not
        weighted by area.
    skip_zero
        For a field in which exactly 0 means "no value": a cell with a 0 in any record
        of either month is left out of both months, and of their salinity.
    year_line
        A line in the unit of the difference (per cent with ``relative``): also give,
        for each calendar year of ``source`` with a month asked for, the mean of its
        twelve monthly differences and the number of months beyond the line.

    Returns
    -------
    list of CheckRecord
        For each month, ``when`` the month of ``source``:
        ``monthly_difference.mean.<name>``, the regional mean in ``source`` minus that
        in ``reference``, and with ``within``, ``monthly_difference.within.<name>``,
        in per cent; neither has a level (the limits file judges them). With
        ``year_line``, then for each calendar year of ``source`` of which a month is
        asked for (all those of ``source`` with a counterpart, or ``first`` to
        ``last``), ``when`` the year (``"2014"``), without a level:
        ``monthly_difference.year.<name>``, the plain mean of the twelve monthly
        differences (each month counts the same);
        ``monthly_difference.months_above.<name>``, how many are above ``year_line``;
        and ``monthly_difference.months_below.<name>``, how many are below minus
        ``year_line`` (both strictly, as a limit's ``above`` and ``below``). Last,
        ``monthly_difference.largest.<name>``, ``info``: the difference largest in size
        over the months, ``when`` its month.

        The three records of a year are ``unevaluated``, never a mean over fewer, if
        one of its twelve months could not be had or was not compared; the message
        says how many lack and names the first. The cause is that of the months by
        the rules below: ``fault`` if one is, ``not_due`` only if every month that lacks
        is still to come, else none. A month left out by ``first`` or ``last``, one
        before ``source`` begins and one whose counterpart is before ``reference``
        begins have no cause: nothing is broken, and no later output brings them in.
        For the year, a month still to come in ``source`` is ``not_due``, whatever
        ``reference`` lacks. A year of which no month is asked for gives no record.

        A record is ``unevaluated`` if it cannot be had. A month that ``source`` does
        not hold is ``not_due`` when the only days it lacks are after its last record,
        else ``fault``; one whose days all lie in windows of other months has no cause,
        as in :func:`sst`. A month that ``reference`` lacks is a ``fault``, but where
        ``reference`` is ``source`` and the run has only not come so far, it is
        ``not_due``. A ``fault`` too are windows that differ with ``years_later=0``,
        salinity records that do not fill the field's days, a mean salinity not above
        0, a region whose cells are all left out, and ``relative`` with a mean of 0 in
        ``reference``. ``largest`` is
        ``unevaluated``, with the number of months not had and the first of them with
        its reason and cause, if a month could not be had. It names the months of
        ``source`` whose counterpart is before ``reference`` begins and, with
        ``years_later=0`` only, those of ``reference`` that ``source`` does not hold.

        With a region table the ids end in the region's name, as for :func:`salinity`.

    Raises
    ------
    ValueError
        For an argument that does not fit (see above), sources that are not on one
        grid, fields of unequal units, windows that are not whole days in order, and a
        value that is not finite or is a fill in a cell of the region.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name: give a name for the comparison, not {name!r}")
    if (
        isinstance(years_later, bool)
        or not isinstance(years_later, numbers.Integral)
        or years_later < 0
    ):
        raise ValueError(
            f"years_later: give a whole number of years, 0 or more, not {years_later!r}"
        )
    start, end = _asked_month(first, "first"), _asked_month(last, "last")
    if start is not None and end is not None and start > end:
        raise ValueError(f"first ({first}) is after last ({last})")
    _check_line(within, "within")
    _check_line(year_line, "year_line")
    if within is not None:
        if relative or salt_source is not None:
            raise ValueError(
                "within is a line in the field's unit for each cell: it cannot be "
                "combined with relative or salt_source"
            )
    if salt_source is None:
        if reference_salt_source is not None:
            raise ValueError("reference_salt_source is given without salt_source")
    elif reference_salt_source is None:
        if reference != source:
            raise ValueError(
                f"reference {reference!r} is another source than {source!r}: give its "
                "salinity as reference_salt_source"
            )
        reference_salt_source = salt_source

    run = open_run(source, by_layer=True)
    region = _region(run, region_mask, mask_variable)
    opened = {source: run}

    def records_of(other: str, argument: str) -> _Records:
        if other not in opened:
            opened[other] = _run_on_grid(other, run, argument)
        return _whole_day_records(opened[other])

    sides = [
        _Side(
            records_of(of, argument),
            field,
            None if salt is None else records_of(salt, salt_argument),
        )
        for of, argument, field, salt, salt_argument in (
            (source, "source", variable, salt_source, "salt_source"),
            (
                reference,
                "reference",
                reference_variable or variable,
                reference_salt_source,
                "reference_salt_source",
            ),
        )
    ]
    ours, theirs = (
        s.records.run.variable(s.variable).attrs.get("units") for s in sides
    )
    if not _same_units(ours, theirs):
        raise ValueError(
            f"the units differ: {variable!r} of source {source!r} is in {ours!r}, and "
            f"{sides[1].variable!r} of {reference!r} in {theirs!r}"
        )
    records = _difference_records(
        run,
        region.inside,
        *sides,
        name=name,
        unit=ours,
        years_later=int(years_later),
        first=start,
        last=end,
        relative=relative,
        within=within,
        skip_zero=skip_zero,
        year_line=year_line,
    )
    return region.named(records)


def _difference_records(
    run: Run,
    inside: np.ndarray,
    one: _Side,
    two: _Side,
    *,
    name: str,
    unit: str | None,
    years_later: int,
    first: pd.Period | None,
    last: pd.Period | None,
    relative: bool,
    within: float | None,
    skip_zero: bool,
    year_line: float | None,
) -> list[CheckRecord]:
    """Return the records of :func:`monthly_difference`, ``one`` minus ``two``."""
    area = _cell_area(run, inside, "the area weights")
    source, reference = one.records.run.name, two.records.run.name
    kinds = ["mean"] + ([] if within is None else ["within"])
    said = "" if not unit else f" {unit}"
    if one.salt is not None:
        said += " at salinity 35"
    in_difference = " per cent" if relative else said
    # by source, field and records: the month they are of, and their sums
    cache: dict[tuple[str, str, tuple[int, ...]], tuple[pd.Period, _MonthSums]] = {}

    def sums(
        of: _Records, field: str, month: pd.Period, found: list[int]
    ) -> _MonthSums:
        key = (of.run.name, field, tuple(found))
        if key not in cache:
            total = np.zeros(len(area))
            zero = np.zeros(len(area), dtype=bool) if skip_zero else None
            for i in found:
                values = _finite_field(
                    of.run,
                    field,
                    i,
                    inside,
                    _top(of.run, field),
                    f"the surface {field}",
                )
                values = np.asarray(values, dtype="float64")
                total += values * len(of.days[i])
                if skip_zero:
                    zero |= values == 0
            n_days = sum(len(of.days[i]) for i in found)
            cache[key] = month, _MonthSums(total, n_days, zero)
        return cache[key][1]

    def spans(of: _Records, month: pd.Period) -> set[tuple[pd.Timestamp, pd.Timestamp]]:
        return {(of.days[i][0], of.days[i][-1]) for i in of.by_month[month]}

    def held_by(of: _Records, found: list[int]) -> str:
        """Return how many records, and the first and last day they cover."""
        first_day = min(of.days[i][0] for i in found)
        last_day = max(of.days[i][-1] for i in found)
        return f"{len(found)} records, {first_day.date()} to {last_day.date()}"

    sources = [one.records, two.records, one.salt, two.salt]
    passed = {r.run.name: r.instants for r in sources if r is not None and r.instants}
    instants = "".join(
        f"; {n} record(s) of {of} at an instant are passed over"
        for of, n in passed.items()
    )

    def compare(month: pd.Period, other: pd.Period):
        """Return ``(values, message)`` of a month, or ``(None, (why, cause))``."""
        unfit = _month_lacks(one.records, month)
        lacks = _month_lacks(two.records, other)
        if lacks:
            why, cause = lacks
            # of one source, days still to come are not lost; and with no years
            # between, what the reference lacks is the source's own
            own = source == reference and (cause == NOT_DUE or not years_later)
            cause = cause if own else FAULT
            if unfit is None or (cause == FAULT and unfit[1] != FAULT):
                unfit = (f"{other}, to compare with: {why}", cause)
        if unfit:
            return None, unfit
        if not years_later:
            a, b = spans(one.records, month), spans(two.records, other)
            if a != b:
                odd = min(a ^ b)
                return None, (
                    "the two months are not made of the same windows: the first that "
                    f"differs is that of {odd[0].date()} to {odd[1].date()}, in "
                    f"{source if odd in a else reference} alone",
                    FAULT,
                )
        picked = []  # (side, its field's records, its salinity's records)
        for side, when in ((one, month), (two, other)):
            field = side.records.by_month[when]
            salt = None
            if side.salt is not None:
                days = pd.DatetimeIndex(
                    sorted(d for i in field for d in side.records.days[i])
                )
                salt, why = _salt_records_lack(side.salt, days)
                if why:
                    return None, (why, FAULT)
            picked.append((side, field, salt))
        of_field = [
            sums(side.records, side.variable, when, field)
            for (side, field, _), when in zip(picked, (month, other), strict=True)
        ]
        keep = np.ones(len(area), dtype=bool)
        if skip_zero:
            keep = ~(of_field[0].zero | of_field[1].zero)
            if not keep.any():
                return None, (
                    f"all {len(keep)} cells of the region hold a 0 in a record of "
                    f"{month} or {other}",
                    FAULT,
                )
        weight = area[keep] / area[keep].sum()
        means = []
        for (side, _, salt), field, when in zip(
            picked, of_field, (month, other), strict=True
        ):
            mean = float(weight @ (field.total[keep] / field.days))
            if salt is not None:
                salinity = sums(side.salt, "salt", when, salt)
                of_salt = float(weight @ (salinity.total[keep] / salinity.days))
                if not of_salt > 0:
                    return None, (
                        f"the region's mean salinity of {side.salt.run.name!r} is "
                        f"{of_salt:g}, not above 0",
                        FAULT,
                    )
                mean = 35.0 * mean / of_salt
            means.append(mean)
        a, b = means
        if relative and b == 0:
            return None, (
                f"the region's mean of {reference} in {other} is 0: there is no per "
                "cent of it",
                FAULT,
            )
        values = {"mean": 100.0 * (a - b) / abs(b) if relative else a - b}
        messages = {
            "mean": f"in {month} the region's mean of {one.variable} is {a:.6g}{said} "
            f"in {source} ({held_by(one.records, picked[0][1])}), and in {other} "
            f"that of {two.variable} is {b:.6g}{said} in {reference} "
            f"({held_by(two.records, picked[1][1])}): a difference of "
            f"{values['mean']:+.4g}{in_difference}"
        }
        if within is not None:
            x, y = of_field
            cells = x.total / x.days - y.total / y.days
            near, used = int((np.abs(cells[keep]) <= within).sum()), int(keep.sum())
            values["within"] = 100.0 * near / used
            of_cells = (
                f"the {used} cells used, of the region's {len(keep)},"
                if skip_zero
                else f"{used} cells of the region"
            )
            messages["within"] = (
                f"{near} of {of_cells} differ by at most "
                f"{within:g}{said} between {month} of {source} "
                f"({len(picked[0][1])} records) and {other} of {reference} "
                f"({len(picked[1][1])} records), whose means are {a:.6g} and "
                f"{b:.6g}{said}: {values['within']:.4g} per cent"
            )
        if skip_zero:
            left = f"; {int((~keep).sum())} cell(s) with a 0 are left out of both"
            messages = {k: m + left for k, m in messages.items()}
        return values, {k: m + instants for k, m in messages.items()}

    out: list[CheckRecord] = []

    def record(kind: str, message: str, **fields) -> None:
        check_id = f"monthly_difference.{kind}.{name}"
        out.append(check_record(run, check_id, one.variable, message, **fields))

    begins = min(two.records.by_month)
    held = min(one.records.by_month), max(one.records.by_month)
    start = first if first is not None else min(held[0], last or held[0])
    end = last if last is not None else max(held[1], first or held[1])
    asked = pd.period_range(start, end, freq="M")
    months = [m for m in asked if m - 12 * years_later >= begins]
    left_out = [m for m in asked if m not in months]
    # months that one source does not reach, which no record would name
    unreached = []
    if left_out:
        unreached.append(
            f"{_months_text(left_out)} of {source}, whose counterparts are before "
            f"{reference} begins ({begins})"
        )
    if not years_later:
        theirs = [
            m
            for m in sorted(two.records.by_month)
            if (first is None or m >= first) and (last is None or m <= last)
        ]
        for found in (
            [m for m in theirs if m < held[0] and m not in asked],
            [m for m in theirs if m > held[1] and m not in asked],
        ):
            if found:
                unreached.append(
                    f"{_months_text(found)} of {reference}, which {source} does not "
                    "hold"
                )
    before = f"; not compared: {'; '.join(unreached)}" if unreached else ""

    means: dict[pd.Period, float] = {}
    failed: list[tuple[pd.Period, str, str | None]] = []
    for month in months:
        values, told = compare(month, month - 12 * years_later)
        # no later month compares with one this far back
        for key in [k for k, (m, _) in cache.items() if m <= month - 12 * years_later]:
            del cache[key]
        if values is None:
            why, cause = told
            failed.append((month, why, cause))
            for kind in kinds:
                record(kind, why, level=UNEVALUATED, cause=cause, when=str(month))
        else:
            means[month] = values["mean"]
            for kind in kinds:
                record(kind, told[kind], value=values[kind], when=str(month))

    if not months:
        why = (
            f"no month of {source} from {start} to {end} has its counterpart, "
            f"{years_later} year(s) earlier, at or after the first of {reference}, "
            f"{begins}"
        )
        # a source that runs on will have one, unless no later month is asked for
        cause = NOT_DUE if last is None else FAULT
        for kind in kinds:
            record(kind, why, level=UNEVALUATED, cause=cause)
        record("largest", why + before, level=UNEVALUATED, cause=cause)
        return out

    def lacking(month: pd.Period) -> tuple[str, str | None]:
        """Return why a month of a year is not among ``means``, and the cause."""
        why, cause = reason(month)
        # before either source begins: nothing is broken, and it is never due
        if month < held[0] or month - 12 * years_later < begins:
            return why, None
        cut = (first is not None and month < first) or (
            last is not None and month > last
        )
        # a month still to come in source is not due, whatever reference lacks
        ahead = None if cut else _month_lacks(one.records, month)
        if ahead and ahead[1] == NOT_DUE:
            return ahead
        return why, cause

    def reason(month: pd.Period) -> tuple[str, str | None]:
        for lost, why, cause in failed:
            if lost == month:
                return why, cause
        for bound, argument, cut in (
            (first, "first", first is not None and month < first),
            (last, "last", last is not None and month > last),
        ):
            if cut:
                return f"not compared, by {argument} ({bound})", None
        # not asked for: one of the sources does not reach it, so nothing is read
        return compare(month, month - 12 * years_later)[1]

    if year_line is not None:
        for year in sorted({m.year for m in months}):
            calendar = pd.period_range(f"{year}-01", f"{year}-12", freq="M")
            lacks = [(m, *lacking(m)) for m in calendar if m not in means]
            for kind, told in _year_records(
                year,
                {m: means[m] for m in calendar if m in means},
                lacks,
                line=year_line,
                variable=one.variable,
                unit=in_difference,
            ):
                record(kind, when=str(year), **told)

    largest = None
    if means:
        month = max(means, key=lambda m: abs(means[m]))
        largest = f"{means[month]:+.4g}{in_difference} in {month}"
    if failed:
        # a month that is lost outranks one that is still to come
        lost, why, cause = next((f for f in failed if f[2] != NOT_DUE), failed[0])
        which = "the first" if lost == failed[0][0] else "the first lost"
        # not said again where the reason already names the month (not a date in it)
        named = "" if re.search(rf"{lost}(?!-\d)", why) else f" {lost}"
        others = (
            f"of the {len(means)} had, the difference largest in size is {largest}"
            if means
            else "none was had"
        )
        record(
            "largest",
            f"{len(failed)} month(s) could not be had, {which}{named}: {why}; "
            f"{others}{before}",
            level=UNEVALUATED,
            cause=cause,
            when=str(lost),
        )
    else:
        record(
            "largest",
            f"of the {len(means)} month(s) had, the difference largest in size is "
            f"{largest}{before}",
            value=means[month],
            level="info",
            when=str(month),
        )
    return out
