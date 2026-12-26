r"""A run's mixed layer against a monthly climatology, for a ``check:`` page.

:func:`mixed_layer` (``ocean_metrics.mixed_layer_checks:mixed_layer``) finds the mixed
layer of each column of the model from that day's temperature and salinity
(:func:`ocean_metrics.mld.mld_density_threshold`), averages it over the days of each
month and the cells of a region, and divides that by the climatology's mean over the
same cells. A cell too often mixed to the bottom is left out of both sides. The ratio
has a number and no level: the limits file decides it. The region, the products and
every limit come from the caller. See "Mixed layer against a climatology" in
``docs/guide/checks.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import depth_convention, mld, roms, units
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
)
from ocean_metrics.region_checks import (
    _cell_index,
    _obs_axes,
    _obs_day_index,
    _outline,
    _region,
)
from ocean_metrics.regions import (
    in_ring,
    is_region_table,
    read_region_table,
    region_cells,
)
from ocean_metrics.run_reading import (
    Run,
    check_record,
    increasing_times,
    open_run,
    record_days,
    unusable,
    values_of,
)

__all__ = ["mixed_layer"]

#: The deepest a mixed layer of a product can be, in m; a value beyond it, or not above
#: 0, is a fill that the file does not declare.
_DEEPEST = 12_000.0

#: The columns that one call of the mixed-layer calculator gets, which bounds the memory
#: of its temporaries.
_BLOCK = 20_000

#: A salinity at or below this is not an overshoot of advection but, say, a fill.
_LEAST_SALT = -10.0

_LAT = (("lat", "latitude"), ("degrees_north", "degree_north", "degrees_n", "degree_n"))
_LON = (("lon", "longitude"), ("degrees_east", "degree_east", "degrees_e", "degree_e"))

#: What a column without a mixed layer on a day is counted as.
_SHALLOW, _BOTTOM, _BELOW = 0, 1, 2

_COLUMNS = (
    "region",
    "month",
    "boxes_with_profile",
    "boxes_judged",
    "boxes_mixed_to_bottom",
    "share_to_bottom_judged",
    "share_to_bottom_all",
    "share_shallower_than_ref",
    "model_mean",
    "product_mean",
    "ratio",
    "ratio_beside",
    "ratio_reanalysis",
    "ratio_lower_bound",
)


# -- the mixed layer of columns -----------------------------------------------------------


def _column_layers(
    temp: np.ndarray,
    salt: np.ndarray,
    z: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    threshold: float,
    ref_depth: float,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Return each column's mixed layer (m), why it has none, and a bad column.

    ``temp``, ``salt`` and ``z`` (m, negative down) are ``(level, column)``; a level
    without a value is NaN. A salinity below 0, which advection can leave beside a
    river, counts as fresh water: TEOS-10 has no value for it. One at or below
    :data:`_LEAST_SALT` is no overshoot and has no density. The second array is ``-1``
    for a column with a mixed layer, else :data:`_SHALLOW`, :data:`_BOTTOM` or
    :data:`_BELOW`. The last is the first column with a density that is not finite at a
    level with values, or ``None``.
    """
    n = temp.shape[1]
    layer = np.empty(n)
    bad = np.zeros(n, dtype=bool)
    valid = np.isfinite(temp) & np.isfinite(salt)
    for start in range(0, n, _BLOCK):
        cut = slice(start, start + _BLOCK)
        water = salt[:, cut]
        water = np.where((water < 0) & (water > _LEAST_SALT), 0.0, water)
        fields = (temp[:, cut], water, z[:, cut])
        t, s, height = (xr.DataArray(f, dims=("s_rho", "cell")) for f in fields)
        x, y = (xr.DataArray(f[cut], dims="cell") for f in (lon, lat))
        sigma0 = mld.potential_density(t, s, height, x, y).transpose("s_rho", "cell")
        # a level without a density would drop out of its column in silence
        bad[cut] = (valid[:, cut] & ~np.isfinite(sigma0.values)).any(axis=0)
        layer[cut] = mld.mld_threshold(
            sigma0, height, threshold=threshold, ref_depth=ref_depth
        ).values
    deepest = np.where(valid, -z, -np.inf).max(axis=0)
    shallowest = np.where(valid, -z, np.inf).min(axis=0)
    why = np.full(n, _BOTTOM, dtype="int8")
    why[shallowest > ref_depth] = _BELOW
    why[deepest < ref_depth] = _SHALLOW
    why[np.isfinite(layer)] = -1
    return layer, why, int(np.argmax(bad)) if bad.any() else None


@dataclass
class _Month:
    """A month's running sums over one region's cells of the product."""

    total: np.ndarray  # (n_cells,), the sum over days of the cell's mean
    days: np.ndarray  # (n_cells,), the days with a mean
    bottom: np.ndarray  # (n_cells,), column-days mixed to the bottom
    reach: np.ndarray  # (n_cells,), column-days of columns that reach ref_depth
    none: np.ndarray  # (3,), column-days without a mixed layer, by why
    column_days: int = 0

    @classmethod
    def empty(cls, n_cells: int) -> _Month:
        return cls(*(np.zeros(n_cells) for _ in range(4)), np.zeros(3, dtype="int64"))

    def add(self, layer: np.ndarray, why: np.ndarray, cell: np.ndarray) -> None:
        """Add a day: ``layer`` and ``why`` of columns, in the cells ``cell``."""
        n = len(self.total)
        has = np.isfinite(layer)
        count = np.bincount(cell[has], minlength=n)
        total = np.bincount(cell[has], weights=layer[has], minlength=n)
        seen = count > 0
        self.total[seen] += total[seen] / count[seen]
        self.days += seen
        self.bottom += np.bincount(cell[why == _BOTTOM], minlength=n)
        self.reach += np.bincount(cell[why != _SHALLOW], minlength=n)
        self.none += np.bincount(why[why >= 0], minlength=3)
        self.column_days += len(layer)

    def means(self) -> np.ndarray:
        """Return each cell's mean over its days, NaN for a cell without one."""
        out = np.full(len(self.total), np.nan)
        return np.divide(self.total, self.days, out=out, where=self.days > 0)

    def too_mixed(self, largest: float) -> np.ndarray:
        """Return the cells with more than ``largest`` of their column-days mixed.

        The share is of the column-days of the columns that reach ``ref_depth``.
        """
        share = np.zeros(len(self.total))
        np.divide(self.bottom, self.reach, out=share, where=self.reach > 0)
        return share > largest

    def share_to_bottom(self, cells: np.ndarray) -> float:
        """Return the share of the ``cells``' column-days mixed to the bottom.

        NaN if they have no column that reaches ``ref_depth``.
        """
        reach = self.reach[cells].sum()
        return float(self.bottom[cells].sum() / reach) if reach else np.nan

    def share_of_region(self, why: int) -> float:
        """Return the share of the region's column-days counted as ``why``."""
        return float(self.none[why] / self.column_days)


def _verdict_words(row: dict, month: _Month, ref_depth: float) -> str:
    """Return what a region and month's ratio rests on, for its message."""
    with_profile, judged = row["boxes_with_profile"], row["boxes_judged"]
    out = f"{judged} of the {with_profile} boxes with a profile are judged"
    if row["boxes_mixed_to_bottom"]:
        out += f" ({row['boxes_mixed_to_bottom']} left out as mixed to the bottom)"
    if row["share_to_bottom_all"] > 0:
        of_judged = row["share_to_bottom_judged"]
        said = "none" if np.isnan(of_judged) else f"{of_judged:.1%}"
        out += (
            f"; mixed to the bottom: {said} of the column-days in the boxes judged, "
            f"{row['share_to_bottom_all']:.1%} in all boxes with a profile"
        )
    if month.none[_SHALLOW]:
        out += (
            f"; {month.share_of_region(_SHALLOW):.1%} of the region's column-days do "
            f"not reach {ref_depth:g} m"
        )
    if month.none[_BELOW]:
        out += (
            f"; {month.share_of_region(_BELOW):.1%} have no level as shallow as "
            f"{ref_depth:g} m"
        )
    if 2 * judged < with_profile:
        out += (
            "; fewer than half are judged: the result speaks for the region's deeper "
            "part"
        )
    return out


# -- the climatology ------------------------------------------------------------------------


def _find_axis(ds: xr.Dataset, da: xr.DataArray, kind, what: str, obs: str) -> str:
    """Return the 1-D variable along a dimension of ``da`` that is a ``what``."""
    names, units = kind
    found = [
        name
        for name, v in ds.variables.items()
        if v.ndim == 1
        and v.dims[0] in da.dims
        and (
            str(name).lower() in names or str(v.attrs.get("units", "")).lower() in units
        )
    ]
    if len(found) != 1:
        raise ValueError(
            f"observation source {obs!r}: {len(found)} variables are a {what} of "
            f"{da.name!r} by name or units ({found}), not 1"
        )
    return found[0]


def _find_time(ds: xr.Dataset, dims: list, obs: str) -> str:
    found = [
        name
        for name, v in ds.variables.items()
        if v.ndim == 1
        and v.dims[0] in dims
        and (
            str(name).lower() == "time"
            or " since " in str(v.attrs.get("units", ""))
            or np.issubdtype(v.dtype, np.datetime64)
        )
    ]
    if len(found) != 1:
        raise ValueError(
            f"observation source {obs!r}: {len(found)} variables are a time ({found}), "
            "not 1"
        )
    return found[0]


def _calendar_months(time: xr.DataArray, obs: str) -> list[int]:
    """Return the calendar month of each record, from its own time (year 1 included)."""
    values = np.asarray(time.values)
    if np.issubdtype(values.dtype, np.datetime64):
        return [int(m) for m in pd.DatetimeIndex(values).month]
    units = str(time.attrs.get("units", ""))
    try:
        if values.dtype != object:
            import cftime

            values = cftime.num2date(
                values, units, calendar=time.attrs.get("calendar", "standard")
            )
        return [int(v.month) for v in values]
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"observation source {obs!r}: the calendar month of its records cannot be "
            f"read from {time.name!r} (units {units!r}): {exc}"
        ) from exc


class _Climatology:
    """A monthly climatology on a regular longitude and latitude grid.

    Its entry's ``axes`` are used where it has them; else latitude, longitude and time
    are found by name or units. Fields go by their name in the file.
    """

    def __init__(self, obs: str, variables: list[str]):
        from ocean_metrics import sources

        self.name = obs
        meta = sources.resolve(obs).metadata
        renamed = meta.get("standard_names") or {}
        axes = meta.get("axes") or {}
        # not chunked, as in _obs_axes: a record is then read as a slice of the file
        ds = sources.read(obs, chunks=None)
        fields = {}
        for variable in variables:
            found = next(
                (n for n in (renamed.get(variable), variable) if n in ds.variables),
                None,
            )
            if found is None:
                raise ValueError(
                    f"observation source {obs!r} has no {variable} "
                    f"(it has {sorted(ds.data_vars)})"
                )
            fields[variable] = ds[found]
        first = fields[variables[0]]
        x = axes.get("X") or _find_axis(ds, first, _LON, "longitude", obs)
        y = axes.get("Y") or _find_axis(ds, first, _LAT, "latitude", obs)
        self.x, self.y = ds[x].dims[0], ds[y].dims[0]
        rest = [d for d in first.dims if d not in (self.x, self.y)]
        t = axes.get("T") or _find_time(ds, rest, obs)
        if t not in ds.variables:
            raise ValueError(f"observation source {obs!r} has no time {t!r}")
        self.t = ds[t].dims[0]
        for variable, da in fields.items():
            extra = [d for d in da.dims if d not in (self.t, self.y, self.x)]
            if any(da.sizes[d] != 1 for d in extra) or not {
                self.t,
                self.y,
                self.x,
            } <= set(da.dims):
                raise ValueError(
                    f"observation source {obs!r}: {variable} has dimensions "
                    f"{dict(da.sizes)}, not ({self.t!r}, {self.y!r}, {self.x!r})"
                )
            fields[variable] = da.isel(dict.fromkeys(extra, 0)).transpose(
                self.t, self.y, self.x
            )
        for variable, da in fields.items():
            label = da.attrs.get("units")
            if label is not None and units.compatible(label, "m") is not True:
                raise ValueError(
                    f"observation source {obs!r}: {variable} has the units {label!r}, "
                    "which are not a length"
                )
        self.fields = fields
        months = _calendar_months(ds[t], obs)
        if sorted(months) != list(range(1, 13)):
            raise ValueError(
                f"observation source {obs!r} must hold 12 records, one for each "
                f"calendar month; its records are of the months {months}"
            )
        self.record = {month: i for i, month in enumerate(months)}
        self.lon = np.asarray(ds[x].values, dtype="float64")
        self.lat = np.asarray(ds[y].values, dtype="float64")
        step = np.diff(self.lon)
        if not (
            self.lon.size > 1
            and self.lat.size > 1
            and np.allclose(step, np.median(step), rtol=1e-3, atol=0)
        ):
            raise ValueError(
                f"observation source {obs!r}: its longitudes are not a regular grid"
            )
        self.file = ds.encoding.get("source") or first.encoding.get("source")
        self.attrs = {
            str(k): str(v)
            for k, v in ds.attrs.items()
            if "title" in str(k).lower() or "version" in str(k).lower()
        }

    def bin(self, lon: np.ndarray, lat: np.ndarray):
        """Return ``(cell, iy, ix)``: each point's cell among the distinct cells.

        ``iy`` and ``ix`` index the product's latitude and longitude. A longitude is
        taken modulo 360 from the first cell's western edge, so a cell may cross the
        meridian.
        """
        west = self.lon.min() - abs(self.lon[1] - self.lon[0]) / 2
        ix = _cell_index(self.lon, west + (lon - west) % 360.0, "longitude", self.name)
        iy = _cell_index(self.lat, lat, "latitude", self.name)
        pair = np.stack([iy, ix], axis=1)
        distinct, cell = np.unique(pair, axis=0, return_inverse=True)
        return cell.ravel(), distinct[:, 0], distinct[:, 1]

    def require_regular_rows(self, iy: np.ndarray) -> None:
        """Raise unless the rows ``iy`` and their neighbors are a regular step apart."""
        step = np.abs(np.diff(self.lat))
        regular = np.isclose(step, np.median(step), rtol=1e-3, atol=0)
        beside = np.concatenate([iy - 1, iy])  # the steps below and above each row
        beside = beside[(beside >= 0) & (beside < len(step))]
        if not regular[beside].all():
            bad = self.lat[beside[~regular[beside]][0]]
            raise ValueError(
                f"observation source {self.name!r}: a region needs rows that are not on "
                f"its regular latitude step, near {bad:g}"
            )

    def values(
        self, variable: str, month: int, iy: np.ndarray, ix: np.ndarray
    ) -> np.ndarray:
        """Return a month's values at the cells, NaN where a cell has none."""
        da = self.fields[variable]
        field = np.asarray(da.isel({self.t: self.record[month]}).values)
        picked = field[iy, ix]
        out = picked.astype("float64")
        if "mask_value" in da.attrs:  # in the field's own type, or 1e9 may not match
            fill = np.asarray(da.attrs["mask_value"], dtype="float64").ravel()
            out[np.isin(picked, fill.astype(field.dtype))] = np.nan
        label = da.attrs.get("units")
        if label is not None:  # without one, the values are taken as m
            out = np.asarray(units.to_units(xr.DataArray(out, attrs=da.attrs), "m"))
        bad = ~np.isnan(out) & ((out <= 0) | (out > _DEEPEST))
        if bad.any():
            raise ValueError(
                f"observation source {self.name!r}: {variable} holds {out[bad][0]:g} in "
                f"month {month}, not a depth above 0 and up to {_DEEPEST:g} m (an "
                "undeclared fill?)"
            )
        return out


# -- the reanalysis -------------------------------------------------------------------------


class _Reanalysis:
    """The regions' columns of a daily product with temperature and salinity on depth.

    A column belongs as in ``salinity_beside``: its center is in the region of the
    table and inside the outline of the model's grid.
    """

    def __init__(self, name: str, table, names: list[str], outline: np.ndarray):
        from ocean_metrics import sources

        self.name = name
        have = sources.read(name, chunks=None).variables
        salinity = next(
            (
                n
                for n in ("sea_water_salinity", "sea_water_practical_salinity")
                if n in have
            ),
            "sea_water_salinity",
        )
        temp, t, x, y, z = _obs_axes(name, "sea_water_potential_temperature", "TXYZ")
        salt = _obs_axes(name, salinity, "TXYZ")[0]
        self.days = _obs_day_index(temp, t, name)
        lon = np.asarray(temp[x].values, dtype="float64")
        lat = np.asarray(temp[y].values, dtype="float64")
        depth = np.asarray(
            depth_convention.positive_down_values(temp[z].values, temp[z].attrs),
            dtype="float64",
        )
        if not (
            depth.size
            and np.isfinite(depth).all()
            and depth[0] >= 0
            and (np.diff(depth) > 0).all()
        ):
            raise ValueError(
                f"reanalysis source {name!r}: its depths must increase downward from 0 "
                "or more"
            )
        lons, lats = np.meshgrid(lon, lat)
        west, south = outline.min(axis=0)
        east, north = outline.max(axis=0)
        near = (
            (lats >= south) & (lats <= north) & ((lons - west) % 360.0 <= east - west)
        )
        inside = []
        for region in names:
            columns = region_cells(table, lons, lats, near, region)[region]
            columns[columns] = in_ring(outline, lons[columns], lats[columns])
            inside.append(columns)
        union = np.logical_or.reduce(inside)
        rows, cols = np.nonzero(union)
        box = {
            y: slice(int(rows.min()), int(rows.max()) + 1) if rows.size else slice(0),
            x: slice(int(cols.min()), int(cols.max()) + 1) if cols.size else slice(0),
        }
        self.columns = union[box[y], box[x]]
        self.inside = [columns[union] for columns in inside]  # of the union, by region
        self.lon, self.lat, self.depth = lons[union], lats[union], depth
        self.temp = temp.isel(box).transpose(t, z, y, x)
        self.salt = salt.isel(box).transpose(t, z, y, x)
        self.t = t
        self.has: np.ndarray | None = None  # the levels with a value, of the first day

    def read(self, day: pd.Timestamp):
        """Return ``(temp, salt, why)`` of a day: ``(level, column)``, or why not."""
        if day not in self.days:
            return None, None, f"the reanalysis {self.name!r} has no {day.date()}"
        pick = {self.t: self.days[day]}
        temp, salt = (
            np.array(values_of(da.isel(pick)), dtype="float64")[:, self.columns]
            for da in (self.temp, self.salt)
        )
        temp[unusable(temp)] = np.nan
        salt[unusable(salt)] = np.nan
        has = np.isfinite(temp)
        if self.has is None:
            self.has = has
        if (has != np.isfinite(salt)).any() or (has != self.has).any():
            return (
                None,
                None,
                f"on {day.date()} the reanalysis {self.name!r} has temperature and "
                "salinity at other points than each other, or than on the first day read",
            )
        return temp, salt, None


# -- the check ------------------------------------------------------------------------------


def _months_of(days: pd.DatetimeIndex):
    """Return ``{month: (records, why, cause)}`` from the run's first to last month.

    ``why`` is ``None`` for a month with every day once, and ``records`` then holds them.
    """
    of = days.to_period("M")
    last = days[-1]
    out = {}
    for month in pd.period_range(of[0], of[-1], freq="M"):
        records = np.flatnonzero(of == month)
        present = [int(d) for d in days[records].day]
        if present == list(range(1, month.days_in_month + 1)):
            out[month] = (records, None, None)
            continue
        doubled = len(present) - len(set(present))
        why = (
            f"the source has {len(set(present))} of the {month.days_in_month} days of "
            f"{month}"
            + (f" and {doubled} record(s) on a day it has already" if doubled else "")
        )
        # not yet due: the source ends in the month, with every day so far there once
        ends = month == of[-1] and present == list(range(1, last.day + 1))
        out[month] = (records, why, NOT_DUE if ends else FAULT)
    return out


def _model_day(run: Run, columns: np.ndarray, grid, record: int):
    """Return ``(temp, salt, z, water)`` of the columns on a record.

    The first three are ``(level, column)``; ``z`` is each level's height above the
    sea surface (m, negative down) and ``water`` each column's depth below it.
    """
    h, sigma, cs, hc, vtransform = grid
    temp = run.read("temp", record)[:, columns].astype("float64")
    salt = run.read("salt", record)[:, columns].astype("float64")
    zeta = run.read("zeta", record)[columns].astype("float64")
    if unusable(temp).any() or unusable(salt).any() or unusable(zeta).any():
        raise ValueError(
            f"source {run.name!r}: temp, salt or zeta is not finite, or is a fill (at "
            f"least {roms.FILL_FLOOR:g}), in a cell of a region at {run.when(record)}"
        )
    z = roms._s_to_z(sigma[:, None], cs[:, None], h[None, :], zeta, hc, vtransform)
    return temp, salt, z - zeta, h + zeta


def _vertical_grid(run: Run, columns: np.ndarray):
    missing = [n for n in ("h", "sigma_r", "Cs_r") if n not in run.ds.variables]
    if missing:
        raise ValueError(
            f"source {run.name!r} has no {missing}, which the level depths need"
        )
    hc, vtransform = roms._vertical_params(run.ds, run.meta)
    return (
        np.asarray(run.ds["h"].values, dtype="float64")[run.wet][columns],
        np.asarray(run.ds["sigma_r"].values, dtype="float64"),
        np.asarray(run.ds["Cs_r"].values, dtype="float64"),
        hc,
        vtransform,
    )


def _ratio(mine, theirs, keep, weight, min_cells):
    """Return ``(model mean, other mean, cells)`` over the cells with both values.

    The means are ``None`` with fewer than ``min_cells`` of them.
    """
    both = keep & np.isfinite(mine) & np.isfinite(theirs)
    n = int(both.sum())
    if n < min_cells:
        return None, None, n
    total = weight[both].sum()
    return (
        float((mine[both] * weight[both]).sum() / total),
        float((theirs[both] * weight[both]).sum() / total),
        n,
    )


def mixed_layer(
    source: str,
    obs: str,
    region_mask: str | Path,
    mask_variable: str | list[str] = "mask",
    *,
    obs_variable: str,
    obs_beside: str | None = None,
    reanalysis: str | None = None,
    min_cells: int = 1,
    max_mixed_to_bottom: float = 0.1,
    threshold: float = mld.DENSITY_THRESHOLD,
    ref_depth: float = mld.REF_DEPTH,
) -> CheckResult:
    """Compare a region's monthly mixed layer with a monthly climatology's.

    For each day of the run, the mixed layer of each wet column of the region is found
    from that day's temperature and salinity: the depth where potential density (sigma0)
    exceeds its value at ``ref_depth`` by ``threshold``
    (:func:`ocean_metrics.mld.mld_density_threshold`), with level depths from the
    record's own ``zeta``. On each day the columns with a mixed layer are averaged
    within each cell of the product, each cell is averaged over the month's days, and
    the region's mean is over cells, weighted by the cosine of the cell's latitude. A
    cell without a value on either side is left out of both. A column that does not
    reach ``ref_depth``, or in which the threshold is never crossed (mixed to the
    bottom), is left out that day. A cell in which more than ``max_mixed_to_bottom``
    of the month's column-days (of the columns that reach ``ref_depth``) are mixed to
    the bottom is left out of both sides for that month, so the result is of
    stratified water.

    A model day is a record's time minus 12 hours plus 1 second, floored to the day, as
    for ``sst``: a daily average stamped at 00:00 falls on the day before.

    Parameters
    ----------
    source
        Catalog source of daily averages of the ROMS output: ``temp``, ``salt``,
        ``zeta`` on model levels, and the grid with its ``sigma_r``/``Cs_r``.
    obs
        Catalog source of a climatology with 12 records, one for each calendar month, on
        a regular longitude and latitude grid (rows that no region needs may be off the
        step). Its entry's ``axes`` are used if it has them; else latitude, longitude
        and time are found by name or units. A value equal to a field's ``mask_value``
        attribute is missing.
    region_mask, mask_variable
        As for :func:`~ocean_metrics.region_checks.salinity`. With a region table,
        ``mask_variable`` may be a list of region names; the run is then read once.
    obs_variable
        The field of ``obs`` that is judged, by its name in the file.
    obs_beside
        Another field of ``obs``, reported and never judged.
    reanalysis
        Catalog source of daily potential temperature and salinity on depth levels, its
        entry stating the axes ``T``, ``X``, ``Y`` and ``Z``. The same steps are done on
        its columns whose center is in the region and inside the outline of the model's
        grid, for the same months and product cells. It needs a region table. Reported,
        never judged.
    min_cells
        The fewest product cells a region and month needs, of those that remain.
    max_mixed_to_bottom
        The largest share, 0 to 1, of a cell's column-days that may be mixed to the
        bottom; a cell at exactly the share stays.
    threshold, ref_depth
        The density criterion: kg/m3 above the value at ``ref_depth`` (m).

    Returns
    -------
    CheckResult
        Its records, and a table with one row for each region and month:
        ``boxes_with_profile`` (cells with a value of ``obs_variable``),
        ``boxes_judged``, ``boxes_mixed_to_bottom`` (with a profile, left out for
        that reason), ``share_to_bottom_judged`` and ``share_to_bottom_all`` (of the
        column-days, in the cells judged and in all with a profile),
        ``share_shallower_than_ref`` (of the region's column-days), ``model_mean``
        and ``product_mean`` (m, of the cells judged) and the ratios. A month that is
        not evaluated, and a mean or ratio that there is none of, are empty.

        With a region table every id ends in the region's name.
        ``mixed_layer.product``: an ``info`` record naming the product and the
        criterion. Then for each calendar month of the source (``when`` is the
        month): ``mixed_layer.ratio``, the model's mean over the product's, with no
        level (the limits file judges it); and these ``info`` records:
        ``mixed_layer.ratio_beside`` (with ``obs_beside``),
        ``mixed_layer.ratio_reanalysis`` (with ``reanalysis``; a cell left out on the
        model's side is left out here too) and ``mixed_layer.ratio_lower_bound``. The
        last is over all cells with a profile, each column-day mixed to the bottom
        counted at its water depth (``h`` plus ``zeta``): a lower bound of the
        model's mixed layer over the product's.

        A month without every day once is ``unevaluated``, with the cause ``not_due``
        if the source ends in it with every day so far, else ``fault``; so is a region
        and month with fewer than ``min_cells`` cells (``fault``). A product that
        cannot be read as above, and a ``temp``, ``salt`` or ``zeta`` of a region that
        is missing or a fill, raise.
    """
    if min_cells < 1:
        raise ValueError(f"min_cells must be at least 1, not {min_cells!r}")
    if not 0 <= max_mixed_to_bottom <= 1:
        raise ValueError(
            f"max_mixed_to_bottom is a share, 0 to 1, not {max_mixed_to_bottom!r}"
        )
    names = [mask_variable] if isinstance(mask_variable, str) else list(mask_variable)
    table = is_region_table(region_mask)
    if not names or len(set(names)) != len(names):
        raise ValueError(f"mask_variable must name each region once, not {names}")
    if not table and len(names) > 1:
        raise ValueError(
            "several regions need a region table (.yaml or .yml), whose names tell "
            "their records apart"
        )
    if not table and reanalysis is not None:
        raise ValueError(
            "reanalysis needs a region table (.yaml or .yml): a mask file is on the "
            "model's grid alone"
        )
    run = open_run(source)
    regions = [_region(run, region_mask, name) for name in names]
    columns = np.flatnonzero(np.logical_or.reduce([r.inside for r in regions]))
    increasing_times(run)  # the months are told from the first day to the last
    days = record_days(run)
    months = _months_of(days)

    fields = [obs_variable] + ([obs_beside] if obs_beside is not None else [])
    product = _Climatology(obs, fields)
    cells = []  # by region: each column's cell, the cells' rows and columns
    for region in regions:
        cell, iy, ix = product.bin(run.lon[region.inside], run.lat[region.inside])
        product.require_regular_rows(iy)
        cells.append((cell, iy, ix))
    # before the run is read, so that a product that cannot be used fails at once
    observed = {
        (i, field, month): product.values(field, month.month, iy, ix)
        for i, (_, iy, ix) in enumerate(cells)
        for field in fields
        for month, (_, why, _) in months.items()
        if why is None
    }

    other = None
    if reanalysis is not None:
        other = _Reanalysis(
            reanalysis, read_region_table(region_mask), names, _outline(run)
        )
        others = []  # by region: each of its columns' cell among the model's, or -1
        for i, (_, iy, ix) in enumerate(cells):
            at = {pair: k for k, pair in enumerate(zip(iy, ix, strict=True))}
            inside = other.inside[i]
            if not inside.any():
                others.append(np.empty(0, dtype=int))
                continue
            cell, oy, ox = product.bin(other.lon[inside], other.lat[inside])
            found = [at.get(pair, -1) for pair in zip(oy, ox, strict=True)]
            others.append(np.asarray(found, dtype=int)[cell])

    grid = _vertical_grid(run, columns)
    lon, lat = run.lon[columns], run.lat[columns]
    where = [r.inside[columns] for r in regions]  # of the union, by region

    def model_month(records: np.ndarray):
        """Return each region's sums, and those of the lower bound."""
        sums, bounds = ([_Month.empty(len(iy)) for _, iy, _ in cells] for _ in range(2))
        for record in records:  # one day of the run at a time
            temp, salt, z, water = _model_day(run, columns, grid, int(record))
            layer, why, bad = _column_layers(
                temp, salt, z, lon, lat, threshold, ref_depth
            )
            if bad is not None:
                cell = columns[bad]
                raise ValueError(
                    f"source {run.name!r}: the density is not finite on "
                    f"{days[record].date()} in the cell at row {run.rows[cell]}, column "
                    f"{run.cols[cell]} (counted from 0)"
                )
            floored = np.where(why == _BOTTOM, water, layer)
            for mine, bound, inside, (cell, _, _) in zip(
                sums, bounds, where, cells, strict=True
            ):
                mine.add(layer[inside], why[inside], cell)
                bound.add(floored[inside], why[inside], cell)
        return sums, bounds

    def reanalysis_month(month: pd.Period):
        """Return each region's sums of the reanalysis, or why there are none."""
        sums = [_Month.empty(len(iy)) for _, iy, _ in cells]
        if not other.lon.size:
            return sums, None
        for day in pd.date_range(month.start_time, periods=month.days_in_month):
            temp, salt, lacking = other.read(day)
            if lacking is not None:
                return None, lacking
            z = np.broadcast_to(-other.depth[:, None], temp.shape)
            wet = np.isfinite(temp).any(axis=0)  # not the product's land
            layer = np.full(wet.shape, np.nan)
            why = np.full(wet.shape, -1, dtype="int8")
            layer[wet], why[wet], bad = _column_layers(
                temp[:, wet],
                salt[:, wet],
                z[:, wet],
                other.lon[wet],
                other.lat[wet],
                threshold,
                ref_depth,
            )
            if bad is not None:
                cell = np.flatnonzero(wet)[bad]
                return None, (
                    f"the reanalysis {reanalysis!r}: the density is not finite on "
                    f"{day.date()} in the cell at latitude {other.lat[cell]:g}, "
                    f"longitude {other.lon[cell]:g}"
                )
            for mine, inside, cell in zip(sums, other.inside, others, strict=True):
                take = (cell >= 0) & wet[inside]
                mine.add(layer[inside][take], why[inside][take], cell[take])
        return sums, None

    quantity = mld._STANDARD_NAMES["density_threshold"]
    out: list[list[CheckRecord]] = [[] for _ in regions]

    def record(i: int, check_id: str, message: str, **kw) -> None:
        out[i].append(check_record(run, check_id, quantity, message, **kw))

    described = ", ".join(f"{k} {v!r}" for k, v in product.attrs.items())
    for i in range(len(regions)):
        record(
            i,
            "mixed_layer.product",
            f"the product is {obs} (file {Path(str(product.file)).name}; "
            f"{described or 'no title or version attribute'}), field {obs_variable}"
            + (f", {obs_beside} beside it" if obs_beside is not None else "")
            + f"; the mixed layer of the model is where sigma0 exceeds its value at "
            f"{ref_depth:g} m by {threshold:g} kg/m3",
            level="info",
        )

    ids = ["mixed_layer.ratio"]
    if obs_beside is not None:
        ids.append("mixed_layer.ratio_beside")
    if other is not None:
        ids.append("mixed_layer.ratio_reanalysis")
    ids.append("mixed_layer.ratio_lower_bound")

    rows: list[list[dict]] = [[] for _ in regions]
    for month, (records, why, cause) in months.items():
        when = str(month)
        for i, name in enumerate(names):
            rows[i].append({"region": name, "month": when})
        if why is not None:
            for i in range(len(regions)):
                for check_id in ids:
                    record(i, check_id, why, when=when, level=UNEVALUATED, cause=cause)
            continue
        sums, bounds = model_month(records)
        theirs, lacking = (None, None) if other is None else reanalysis_month(month)
        for i, (_, iy, _) in enumerate(cells):
            row, mine = rows[i][-1], sums[i].means()
            weight = np.cos(np.radians(product.lat[iy]))
            seen = observed[i, obs_variable, month]
            profile = np.isfinite(seen)
            kept = ~sums[i].too_mixed(max_mixed_to_bottom)
            judged = kept & profile & np.isfinite(mine)
            row.update(
                boxes_with_profile=int(profile.sum()),
                boxes_judged=int(judged.sum()),
                boxes_mixed_to_bottom=int((profile & ~kept).sum()),
                share_to_bottom_judged=sums[i].share_to_bottom(judged),
                share_to_bottom_all=sums[i].share_to_bottom(profile),
                share_shallower_than_ref=sums[i].share_of_region(_SHALLOW),
            )
            rests_on = _verdict_words(row, sums[i], ref_depth)
            # (id, the model's cell means, the other's, the cells, the other's name)
            compared = [("mixed_layer.ratio", mine, seen, kept, obs_variable)]
            if obs_beside is not None:
                beside = observed[i, obs_beside, month]
                compared.append(
                    ("mixed_layer.ratio_beside", mine, beside, kept, obs_beside)
                )
            if other is not None:
                missing = lacking
                if missing is None and not other.inside[i].any():
                    missing = (
                        f"the region has no column in the reanalysis {reanalysis!r}"
                    )
                if missing is not None:
                    record(
                        i,
                        "mixed_layer.ratio_reanalysis",
                        missing,
                        when=when,
                        level=UNEVALUATED,
                        cause=FAULT,
                    )
                else:
                    compared.append(
                        (
                            "mixed_layer.ratio_reanalysis",
                            mine,
                            theirs[i].means(),
                            judged & ~theirs[i].too_mixed(max_mixed_to_bottom),
                            reanalysis,
                        )
                    )
            everywhere = np.ones(len(iy), dtype=bool)
            compared.append(
                (
                    "mixed_layer.ratio_lower_bound",
                    bounds[i].means(),
                    seen,
                    everywhere,
                    obs_variable,
                )
            )
            for check_id, model, field, keep, what in compared:
                ours, value, n = _ratio(model, field, keep, weight, min_cells)
                main = check_id == "mixed_layer.ratio"
                bound = check_id == "mixed_layer.ratio_lower_bound"
                if ours is None:
                    message = (
                        f"{n} product cell(s) of the region have a mixed layer of both "
                        f"the model and {what} in {month}, fewer than the {min_cells} "
                        "needed"
                    )
                    record(
                        i,
                        check_id,
                        f"{message}; {rests_on}",
                        when=when,
                        level=UNEVALUATED,
                        cause=FAULT,
                    )
                    continue
                row[check_id.partition(".")[2]] = ours / value
                if main:
                    row.update(model_mean=ours, product_mean=value)
                message = (
                    f"the model's mean mixed layer of {month} is {ours:.4g} m and that "
                    f"of {what} {value:.4g} m, over {n} product cells and "
                    f"{len(records)} days"
                )
                if main:
                    message += f"; {rests_on}"
                elif bound:
                    message = (
                        "a lower bound, with a column-day mixed to the bottom at its "
                        f"water depth, over all boxes with a profile: {message}"
                    )
                record(
                    i,
                    check_id,
                    message,
                    value=ours / value,
                    when=when,
                    level=None if main else "info",
                )
    records_out = [
        r for region, got in zip(regions, out, strict=True) for r in region.named(got)
    ]
    table = pd.DataFrame(
        [row for by_month in rows for row in by_month], columns=_COLUMNS
    ).astype(dict.fromkeys([c for c in _COLUMNS if c.startswith("boxes_")], "Int64"))
    return CheckResult(records_out, table)
