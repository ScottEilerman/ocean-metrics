r"""Region checks for a ROMS run, for ``check:`` pages.

Three functions that a suite's ``check:`` page calls by name
(``ocean_metrics.region_checks:salinity``, ``...:salinity_minimum``, ``...:sst``). Each
reads a catalog source of ROMS output over a *region*, the cells a mask file or a region
table (:mod:`ocean_metrics.regions`) selects, and returns
:class:`~ocean_metrics.checks.CheckRecord`\ s with a number and no level: the limits
file decides the level (:func:`ocean_metrics.checks.judge`). Nothing about a site is
written here: the region, the observation source and every limit come from the caller.
See "Region checks" in ``docs/guide/checks.md``.

The source is read with :func:`ocean_metrics.read`, lazily, and reduced one record at a
time, as in :mod:`ocean_metrics.release_checks`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import roms
from ocean_metrics.build import _open_whole, _why_no_dates
from ocean_metrics.checks import NOT_DUE, UNEVALUATED, CheckRecord
from ocean_metrics.regions import is_region_table, read_region_table, region_cells
from ocean_metrics.run_reading import (
    COORD_TOLERANCE,
    Run,
    check_record,
    day_index,
    increasing_times,
    layer_thickness,
    model_days,
    open_run,
    unevaluated_record,
    unusable,
    vtransform2_hc,
)

__all__ = ["salinity", "salinity_minimum", "sst"]

#: The span, in days, that ``salinity.rise`` is read over: the last record against the
#: earliest one no more than the larger number before it, which must be at least the
#: smaller (a month).
_RISE_DAYS = (27.0, 32.0)

#: How far apart, in days, two records are for ``salinity.drift_year``: a year.
_DRIFT_DAYS = (360.0, 370.0)

_DAY = np.timedelta64(1, "D")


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
    _check_orientation(run, ds_coords, region_mask, variable)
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
    run: Run, coords: dict[str, np.ndarray], region_mask: str | Path, variable: str
) -> None:
    """Raise if the mask file's latitude and longitude are not the source grid's.

    A mask without coordinates is taken in the source's ``(eta_rho, xi_rho)`` order and
    cannot be checked. The shapes are equal when this is called.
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
            f"region mask {str(region_mask)!r}: the longitude and latitude of "
            f"{variable!r} are not those of source {run.name!r}'s grid (largest "
            f"difference {worst.max():.4g} degrees at row {row}, column {col}); is the "
            "mask flipped or on another grid?"
        )


def _iso(t) -> str:
    return pd.Timestamp(t).isoformat()


# -- salinity -----------------------------------------------------------------------------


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
    inside = region.inside
    steps = increasing_times(run)
    hc = vtransform2_hc(run, "the layer thicknesses are only computed for Vtransform 2")
    if roms.AREA_COORD not in run.ds.coords:
        raise ValueError(
            f"source {source!r} has no cell area ({roms.AREA_COORD!r}, from the grid's "
            "pm and pn), which the volume weights need"
        )
    h = np.asarray(run.ds["h"].values, dtype="float64")[run.wet][inside]
    area = np.asarray(run.ds[roms.AREA_COORD].values, dtype="float64")[run.wet][inside]
    means: dict[int, float] = {}

    def mean(i: int) -> float:
        if i not in means:
            salt = run.read("salt", i)[:, inside]
            zeta = run.read("zeta", i)[inside]
            if unusable(salt).any() or unusable(zeta).any():
                raise ValueError(
                    f"source {source!r}: salt or zeta is not finite, or is a fill (at "
                    f"least {roms.FILL_FLOOR:g}), in a cell of the region at {run.when(i)}"
                )
            weight = layer_thickness(run, h, zeta, hc) * area
            means[i] = float((salt * weight).sum() / weight.sum())
        return means[i]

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


def _obs_axes(obs: str):
    """Return the observation source's SST on ``(time, lat, lon)`` and those axes' names.

    The names come from the entry's ``axes`` (``T``, ``X``, ``Y``); the variable is
    ``sea_surface_temperature``. A size-1 extra dimension (a ``zlev`` of the surface) is
    dropped. Raises if the source does not have them as axes.
    """
    from ocean_metrics import sources

    meta = sources.resolve(obs).metadata
    axes = meta.get("axes") or {}
    missing = [a for a in "TXY" if a not in axes]
    if missing:
        raise ValueError(
            f"observation source {obs!r} states no {missing} axes in its metadata"
        )
    # not chunked: a slice of the lazy variable is then read from the file as a slice,
    # where a dask chunk (the whole variable, for a classic or CDF5 file) is read whole
    ds = sources.read(obs, chunks=None)
    if "sea_surface_temperature" not in ds.variables:
        raise ValueError(
            f"observation source {obs!r} has no sea_surface_temperature "
            f"(it has {sorted(ds.data_vars)})"
        )
    da = ds["sea_surface_temperature"]
    t, x, y = axes["T"], axes["X"], axes["Y"]
    for name in (t, x, y):
        if name not in da.dims:
            raise ValueError(
                f"observation source {obs!r}: sea_surface_temperature has dimensions "
                f"{da.dims}, with no {name!r}"
            )
    for name in [d for d in da.dims if d not in (t, x, y)]:
        if da.sizes[name] != 1:
            raise ValueError(
                f"observation source {obs!r}: sea_surface_temperature has {da.sizes[name]} "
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
    return da, t, x, y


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


def sst(
    source: str,
    obs: str,
    region_mask: str | Path,
    mask_variable: str = "mask",
    min_days: int = 28,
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
        The fewest matched days a month needs to be judged.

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
    """
    if min_days < 1:
        raise ValueError(f"min_days must be at least 1, not {min_days!r}")
    run = open_run(source, by_layer=True)
    region = _region(run, region_mask, mask_variable)
    inside = region.inside
    days_of_model = model_days(run)
    da, t, x, y = _obs_axes(obs)
    cell, iy, ix = _binned(run, inside, da.coords, x, y, obs)
    obs_days = day_index(
        pd.DatetimeIndex(da.indexes[t]).floor("D"), f"observation {obs!r}"
    )
    n_cells = len(iy)
    counts = np.bincount(cell, minlength=n_cells)
    ylo, xlo = int(iy.min()), int(ix.min())
    box = {
        y: slice(ylo, int(iy.max()) + 1),
        x: slice(xlo, int(ix.max()) + 1),
    }
    by_month: dict[pd.Period, list[tuple[int, int]]] = {}
    for day, i in days_of_model.items():
        records = by_month.setdefault(day.to_period("M"), [])
        if day in obs_days:
            records.append((i, obs_days[day]))
    months: dict[pd.Period, dict] = {}
    for month, matched in by_month.items():
        acc = months[month] = {
            "days": 0,
            "n": np.zeros(n_cells),
            "model": np.zeros(n_cells),
            "obs": np.zeros(n_cells),
        }
        if not matched:
            continue
        # the month's observations in one read: its days over the region's bounding box
        first = min(j for _, j in matched)
        last = max(j for _, j in matched)
        block = np.asarray(
            da.isel({t: slice(first, last + 1), **box}).values, dtype="float64"
        )
        for i, j in matched:
            seen = block[j - first, iy - ylo, ix - xlo]
            valid = np.isfinite(seen) & (np.abs(seen) < roms.FILL_FLOOR)
            if not valid.any():  # a day the observations have no data in the region
                continue
            acc["days"] += 1
            model = run.read("temp", i, level=-1)[inside]
            if unusable(model).any():
                raise ValueError(
                    f"source {source!r}: the top-layer temp is not finite, or is a fill "
                    f"(at least {roms.FILL_FLOOR:g}), in a cell of the region at "
                    f"{run.when(i)}"
                )
            mean_model = np.bincount(cell, weights=model, minlength=n_cells) / counts
            acc["n"] += valid
            acc["model"] += np.where(valid, mean_model, 0.0)
            acc["obs"] += np.where(valid, seen, 0.0)

    quantity = "sea_surface_temperature"
    out: list[CheckRecord] = []
    errors: dict[pd.Period, float] = {}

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

    if not any(m["days"] for m in months.values()):
        unevaluated(
            None,
            f"no model day of the source has observations of the region in {obs!r}",
        )
    else:
        last_day = max(days_of_model)
        for month, m in sorted(months.items()):
            have = m["n"] > 0
            begin = max(min(days_of_model), month.start_time)
            so_far = (last_day - begin).days + 1
            if m["days"] < min_days:
                unevaluated(
                    month,
                    f"{m['days']} matched days with observations in {month}, fewer than "
                    f"the {min_days} needed",
                    # only while the days left in the month can still make up the
                    # rest, and no day so far is lost
                    cause=NOT_DUE
                    if last_day.to_period("M") == month
                    and m["days"] == so_far
                    and so_far + month.days_in_month - last_day.day >= min_days
                    else None,
                )
            else:
                diff = (m["model"][have] - m["obs"][have]) / m["n"][have]
                bias, rmse = float(diff.mean()), float(np.sqrt((diff**2).mean()))
                errors[month] = max(abs(bias), rmse)
                for check_id, value, word in (
                    ("sst.bias", bias, "bias"),
                    ("sst.rmse", rmse, "rmse"),
                ):
                    out.append(
                        check_record(
                            run,
                            check_id,
                            quantity,
                            f"{word} of the model's SST against {obs} in {month}: "
                            f"{value:.4g} over {int(have.sum())} observation cells and "
                            f"{m['days']} days",
                            value=value,
                            when=str(month),
                        )
                    )
    pairs = [(a, a + 1) for a in sorted(errors) if a + 1 in errors]
    for a, b in pairs:
        out.append(
            check_record(
                run,
                "sst.error_two_months",
                quantity,
                f"the error of {a} is {errors[a]:.4g} and of {b} is {errors[b]:.4g}; "
                "the smaller is judged",
                value=min(errors[a], errors[b]),
                when=f"{a}/{b}",
            )
        )
    if not pairs:
        out.append(
            check_record(
                run,
                "sst.error_two_months",
                quantity,
                "no two consecutive months are evaluated: not applicable",
                level="info",
            )
        )
    return region.named(out)
