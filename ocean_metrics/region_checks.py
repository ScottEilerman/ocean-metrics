r"""Region checks for a ROMS run, for ``check:`` pages.

Two functions that a suite's ``check:`` page calls by name
(``ocean_metrics.region_checks:salinity``, ``...:sst``). Each reads a catalog source of
ROMS output over a *region*, the cells a mask file selects, and returns
:class:`~ocean_metrics.checks.CheckRecord`\ s with a number and no level: the limits
file decides the level (:func:`ocean_metrics.checks.judge`). Nothing about a site is
written here: the mask, the observation source and every limit come from the caller.
See "Region checks" in ``docs/guide/checks.md``.

The source is read with :func:`ocean_metrics.read`, lazily, and reduced one record at a
time, as in :mod:`ocean_metrics.release_checks`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import roms
from ocean_metrics.checks import UNEVALUATED, CheckRecord
from ocean_metrics.run_reading import (
    Run,
    check_record,
    layer_thickness,
    open_run,
    unevaluated_record,
    unusable,
    vtransform2_hc,
)

__all__ = ["salinity", "sst"]

#: The span, in days, between a run's first and last record that ``salinity.rise`` is
#: read over: a month.
_RISE_DAYS = (27.0, 32.0)

#: How far apart, in days, two records are for ``salinity.drift_year``: a year.
_DRIFT_DAYS = (360.0, 370.0)

_DAY = np.timedelta64(1, "D")


# -- the region ---------------------------------------------------------------------------


def _region_cells(run: Run, region_mask: str | Path, variable: str) -> np.ndarray:
    """Return which of the run's wet cells the mask selects: ``(n_wet,)``, some ``True``.

    The mask is a 0/1 variable of the file on the source's rho grid. Cells it selects
    that are land are ignored. Raises if the variable is missing, not 2-D or not 0/1,
    has a different shape from the grid, or selects no wet cell.
    """
    with xr.open_dataset(region_mask, decode_times=False) as ds:
        if variable not in ds.variables:
            raise ValueError(
                f"region mask {str(region_mask)!r} has no variable {variable!r} "
                f"(it has {sorted(ds.data_vars)})"
            )
        values = np.asarray(ds[variable].values)
    if values.shape != run.wet.shape:
        raise ValueError(
            f"region mask {str(region_mask)!r}: {variable!r} has shape {values.shape}, "
            f"but the horizontal grid of source {run.name!r} has shape {run.wet.shape}"
        )
    if not np.isin(values, (0, 1)).all():
        raise ValueError(
            f"region mask {str(region_mask)!r}: {variable!r} must hold only 0 and 1"
        )
    inside = (values == 1)[run.wet]
    if not inside.any():
        raise ValueError(
            f"region mask {str(region_mask)!r}: {variable!r} selects no wet cell of "
            f"source {run.name!r}"
        )
    return inside


def _increasing(run: Run) -> pd.DatetimeIndex:
    """Return the run's record times, raising unless they increase."""
    steps = run.steps
    if not steps.is_monotonic_increasing or steps.has_duplicates:
        raise ValueError(f"source {run.name!r}: its record times do not increase")
    return steps


def _iso(t) -> str:
    return pd.Timestamp(t).isoformat()


# -- salinity -----------------------------------------------------------------------------


def salinity(
    source: str, region_mask: str | Path, mask_variable: str = "mask"
) -> list[CheckRecord]:
    """Check the salinity of a region: its level, its rise over a month and its yearly drift.

    The region's volume-weighted mean salinity of a record is ``sum(salt * dz * area) /
    sum(dz * area)`` over its wet cells, with ``dz`` the layer thicknesses of the
    record's own free surface (``zeta``; Vtransform 2 only) and ``area`` ``1 / (pm *
    pn)``. Records are read one at a time, and only those a value needs.

    Parameters
    ----------
    source
        Catalog source of the ROMS output: ``salt``, ``zeta``, the grid and its
        ``sigma_w``/``Cs_w``.
    region_mask
        Path of a netCDF file holding the 0/1 mask of the region on the source's rho
        grid. Raises if its shape differs from the grid's or it selects no wet cell.
    mask_variable
        The mask's variable in that file.

    Returns
    -------
    list of CheckRecord
        ``salinity.level``: the mean of the last record. ``salinity.rise``: the last
        record's mean minus the first's, ``unevaluated`` if the span between them is not
        27 to 32 days. ``salinity.drift_year``: the largest ``|mean(t2) - mean(t1)|``
        over record pairs 360 to 370 days apart (``when`` is the worst pair), an
        ``info`` record with no value when there is no such pair.
    """
    run = open_run(source)
    inside = _region_cells(run, region_mask, mask_variable)
    steps = _increasing(run)
    hc = vtransform2_hc(run)
    h = np.asarray(run.ds["h"].values, dtype="float64")[run.wet][inside]
    area = 1.0 / (
        np.asarray(run.ds["pm"].values, dtype="float64")[run.wet][inside]
        * np.asarray(run.ds["pn"].values, dtype="float64")[run.wet][inside]
    )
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
    span = float((steps[-1] - steps[0]) / _DAY)
    if not _RISE_DAYS[0] <= span <= _RISE_DAYS[1]:
        out.append(
            unevaluated_record(
                run,
                "salinity.rise",
                quantity,
                f"the first and last records are {span:.1f} days apart, not "
                f"{_RISE_DAYS[0]:g} to {_RISE_DAYS[1]:g}",
            )
        )
    else:
        rise = mean(last) - mean(0)
        out.append(
            check_record(
                run,
                "salinity.rise",
                quantity,
                f"the region's volume-mean salinity rose by {rise:.4g} over {span:.1f} "
                f"days, {run.when(0)} to {run.when(last)}",
                value=rise,
                when=f"{run.when(0)}/{run.when(last)}",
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
    return out


# -- sst ----------------------------------------------------------------------------------


def _obs_axes(obs: str):
    """Return the observation source's SST on ``(time, lat, lon)`` and those axes' names.

    The names come from the entry's ``axes`` (``T``, ``X``, ``Y``); the variable is
    ``sea_surface_temperature``. A size-1 extra dimension (a ``zlev`` of the surface) is
    dropped. Raises if the source does not have them as 1-D axes.
    """
    from ocean_metrics import sources

    meta = sources.resolve(obs).metadata
    axes = meta.get("axes") or {}
    missing = [a for a in "TXY" if a not in axes]
    if missing:
        raise ValueError(
            f"observation source {obs!r} states no {missing} axes in its metadata"
        )
    ds = sources.read(obs)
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
    for name in (x, y):
        if ds[name].ndim != 1:
            raise ValueError(f"observation source {obs!r}: {name!r} is not 1-D")
    if not np.issubdtype(ds[t].dtype, np.datetime64):
        raise ValueError(f"observation source {obs!r}: {t!r} is not a time axis")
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


def _day_index(times: pd.DatetimeIndex, what: str) -> dict[pd.Timestamp, int]:
    """Return ``{day: record}``, raising if two records fall on one day."""
    out: dict[pd.Timestamp, int] = {}
    for i, day in enumerate(times):
        if day in out:
            raise ValueError(
                f"{what}: records {out[day]} and {i} both fall on {day.date()}"
            )
        out[day] = i
    return out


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
    ``rmse`` the root of the mean over cells of its square. Only the top layer of
    ``temp`` is read, a record at a time, and only for matched days.

    Parameters
    ----------
    source
        Catalog source of the ROMS output (``temp``, the grid).
    obs
        Catalog source of a gridded daily SST product with a regular 1-D longitude and
        latitude (``sea_surface_temperature``), such as the shipped ``ncdcOisst21Agg``.
        A site can register a local file in its own catalog (``build.add_source``).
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
        ``min_days`` matched days (or none of the region's cells with data), saying
        how many. With no matched day in the whole source, one ``unevaluated`` record of
        each, with no ``when``. ``sst.error_two_months`` for each pair of consecutive
        evaluated months: the smaller of the two months' ``max(|bias|, rmse)``, ``when``
        the two months; an ``info`` record with no value when there is no such pair.
        A region cell with a model SST that is not finite or is a fill raises.
    """
    if min_days < 1:
        raise ValueError(f"min_days must be at least 1, not {min_days!r}")
    run = open_run(source)
    inside = _region_cells(run, region_mask, mask_variable)
    steps = _increasing(run)
    da, t, x, y = _obs_axes(obs)
    cell, iy, ix = _binned(run, inside, da.coords, x, y, obs)
    model_days = _day_index(
        pd.DatetimeIndex(
            steps - pd.Timedelta(hours=12) + pd.Timedelta(seconds=1)
        ).floor("D"),
        f"source {source!r}",
    )
    obs_days = _day_index(
        pd.DatetimeIndex(da.indexes[t]).floor("D"), f"observation {obs!r}"
    )
    n_cells = len(iy)
    pick = {y: xr.DataArray(iy, dims="cell"), x: xr.DataArray(ix, dims="cell")}
    counts = np.bincount(cell, minlength=n_cells)
    months: dict[pd.Period, dict] = {}
    for day, i in model_days.items():
        month = months.setdefault(
            day.to_period("M"),
            {
                "days": 0,
                "n": np.zeros(n_cells),
                "model": np.zeros(n_cells),
                "obs": np.zeros(n_cells),
            },
        )
        if day not in obs_days:
            continue
        month["days"] += 1
        model = run.read("temp", i, level=-1)[inside]
        if unusable(model).any():
            raise ValueError(
                f"source {source!r}: the top-layer temp is not finite, or is a fill (at "
                f"least {roms.FILL_FLOOR:g}), in a cell of the region at {run.when(i)}"
            )
        seen = np.asarray(da.isel({t: obs_days[day], **pick}).values, dtype="float64")
        valid = np.isfinite(seen) & (np.abs(seen) < roms.FILL_FLOOR)
        mean_model = np.bincount(cell, weights=model, minlength=n_cells) / counts
        month["n"] += valid
        month["model"] += np.where(valid, mean_model, 0.0)
        month["obs"] += np.where(valid, seen, 0.0)

    quantity = "sea_surface_temperature"
    out: list[CheckRecord] = []
    errors: dict[pd.Period, float] = {}

    def unevaluated(month: pd.Period | None, message: str) -> None:
        for check_id in ("sst.bias", "sst.rmse"):
            out.append(
                CheckRecord(
                    id=check_id,
                    source=source,
                    quantity=quantity,
                    when=None if month is None else str(month),
                    level=UNEVALUATED,
                    message=message,
                )
            )

    if not any(m["days"] for m in months.values()):
        unevaluated(
            None, f"no model day of the source has a day in observation source {obs!r}"
        )
    else:
        for month, m in sorted(months.items()):
            have = m["n"] > 0
            if m["days"] < min_days:
                unevaluated(
                    month,
                    f"{m['days']} matched days in {month}, fewer than the {min_days} needed",
                )
            elif not have.any():
                unevaluated(
                    month, f"the observations have no data in the region in {month}"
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
    return out
