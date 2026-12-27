"""Reading a source for checks: its dataset, its wet cells and what a record needs.

Shared by the check modules (:mod:`ocean_metrics.release_checks`,
:mod:`ocean_metrics.budget_checks`, :mod:`ocean_metrics.region_checks`,
:mod:`ocean_metrics.section_checks`, :mod:`ocean_metrics.tide_checks`,
:mod:`ocean_metrics.salinity_checks`, :mod:`ocean_metrics.model_log`,
:mod:`ocean_metrics.column_checks`).
:func:`open_run` reads a catalog source with :func:`ocean_metrics.read`, lazily;
:meth:`Run.read` loads one record of one variable at the wet cells, so a check reduces a
run a record at a time. :func:`averaging_windows` and :func:`read_release_forcing` read
what the checks of a release need of its output times and its forcing file.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import roms
from ocean_metrics.build import _open_whole
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord

__all__ = [
    "COORD_TOLERANCE",
    "Run",
    "averaging_windows",
    "check_record",
    "column_thickness",
    "day_index",
    "increasing_times",
    "layer_thickness",
    "model_days",
    "open_records",
    "open_run",
    "read_release_forcing",
    "record_days",
    "require_dims",
    "require_vertical_grid",
    "unevaluated_record",
    "unusable",
    "unusable_cause",
    "valid_times",
    "values_of",
    "vtransform2_hc",
    "windows_if_any",
]


#: How far apart, in degrees, two longitudes or latitudes may be and still be the same
#: grid point.
COORD_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Run:
    """What a check needs of a source: its dataset and its wet cells, flattened.

    ``lon`` and ``lat`` hold the wet cells only, in the order of the last axis of
    :meth:`read`'s arrays; ``rows`` and ``cols`` are those cells' grid indices.
    """

    name: str
    ds: xr.Dataset
    meta: dict[str, Any]
    tdim: str
    wet: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    rows: np.ndarray
    cols: np.ndarray

    @property
    def steps(self) -> pd.DatetimeIndex:
        return self.ds.indexes[self.tdim]

    def variable(self, native: str) -> xr.DataArray:
        """Return the variable the model calls ``native``, under whatever name it has now."""
        mapped = (self.meta.get("standard_names") or {}).get(native, native)
        for name in (mapped, native):
            if name in self.ds.variables:
                return self.ds[name]
        raise ValueError(
            f"source {self.name!r} has no variable {native!r} "
            f"(looked for {mapped!r} and {native!r})"
        )

    def read(self, native: str, record: int, level: int | None = None) -> np.ndarray:
        """Return one record of a variable at the wet cells: ``(..., n_wet)``.

        ``level`` picks one ``s_rho`` layer (``-1`` is the surface), so only that layer
        is read; the result is then ``(n_wet,)``.
        """
        da = self.variable(native)
        if da.dims[-2:] != ("eta_rho", "xi_rho") or self.tdim not in da.dims:
            raise ValueError(
                f"source {self.name!r}: {native!r} has dimensions {da.dims}, not "
                f"({self.tdim!r}, ..., 'eta_rho', 'xi_rho')"
            )
        pick = {self.tdim: record}
        if level is not None:
            if "s_rho" not in da.dims:
                raise ValueError(
                    f"source {self.name!r}: {native!r} has dimensions {da.dims}, "
                    "with no 's_rho' layer to pick"
                )
            pick["s_rho"] = level
        return values_of(da.isel(pick))[..., self.wet]

    def where(self, cell: int) -> dict[str, float]:
        return {"lon": float(self.lon[cell]), "lat": float(self.lat[cell])}

    def when(self, record: int) -> str:
        return pd.Timestamp(self.steps[record]).isoformat()


def values_of(picked: xr.DataArray | xr.Variable) -> np.ndarray:
    """Return ``picked.values``, at the cost of the chunks ``picked`` holds.

    ``picked`` is a selection, such as one record of a source. Where the source's array
    is combined with another one, as every field of a source with a land mask is, dask
    plans the whole source to compute any of it: a time that grows with the records, and
    so a check's time with their square. So the graph is cut to the chunks asked for
    before dask sees it. A small cost that grows with the number of chunks is left; it is
    larger for a source of many netCDF files, where dask's cut leaves the plans of the
    files after the one read whole (they are written out, not computed). An
    array that is not dask's (or has no graph of layers to cut) is read as
    ``picked.values``.
    """
    if picked.chunks is None:  # .data would load such an array, and .values again
        return picked.values
    import dask.array
    from dask.core import flatten
    from dask.highlevelgraph import HighLevelGraph

    x = picked.data
    graph = x.__dask_graph__() if isinstance(x, dask.array.Array) else None
    if not isinstance(graph, HighLevelGraph):
        return picked.values
    # a plain dict: dask's optimizer looks for the layers that the cut left out
    # to_dict, not dict(): that looks every key up through every layer, and a source of
    # many files has a layer a file
    tasks = graph.cull(set(flatten(x.__dask_keys__()))).to_dict()
    cut = dask.array.Array(tasks, x.name, x.chunks, dtype=x.dtype)
    return picked.copy(deep=False, data=cut).values


def open_records(
    source: str, *, records: int = 1, by_layer: bool = False
) -> tuple[xr.Dataset, dict[str, Any], str]:
    """Open a catalog source lazily: its dataset, metadata and time dimension.

    A dask chunk holds ``records`` records and, with ``by_layer``, one layer. Raises for
    a source with no records.
    """
    from ocean_metrics import sources

    meta = sources.resolve(source).metadata
    tdim = meta.get("time_dim", "time")
    chunks = {tdim: records}
    s_dim = (meta.get("vertical") or {}).get("s_dim")
    if by_layer and s_dim:
        chunks[s_dim] = 1
    with warnings.catch_warnings():
        # chunks smaller than a store's own are meant here
        warnings.filterwarnings(
            "ignore", message="The specified chunks separate the stored chunks"
        )
        ds = sources.read(source, chunks=chunks)
    if tdim not in ds.dims or ds.sizes[tdim] == 0:
        raise ValueError(f"source {source!r} has no records along {tdim!r}")
    return ds, meta, tdim


def open_run(source: str, *, by_layer: bool = False) -> Run:
    """Open a catalog source for a check that reads it one record at a time.

    The source is read with one record to a dask chunk, so :meth:`Run.read` fetches
    only that record, also from a file that is not stored in chunks (a classic or CDF5
    netCDF file, which dask would otherwise read whole as one chunk). With ``by_layer``
    a layer is a chunk too, for a check that reads one layer (``level`` of
    :meth:`Run.read`). A store whose own chunks hold several records (or layers) is
    read a stored chunk at a time.

    A read computes the chunks it asks for and no others (:func:`values_of`, which also
    says what cost still grows with the source).
    """
    ds, meta, tdim = open_records(source, by_layer=by_layer)
    missing = [n for n in ("mask_rho", "lon", "lat") if n not in ds.coords]
    if missing:
        raise ValueError(
            f"source {source!r}: the checks need the grid fields {missing} "
            "(a grid file with mask_rho and lon/lat)"
        )
    wet = np.asarray(ds["mask_rho"].values == 1)
    rows, cols = np.nonzero(wet)
    return Run(
        name=source,
        ds=ds,
        meta=meta,
        tdim=tdim,
        wet=wet,
        lon=np.asarray(ds["lon"].values, dtype=float)[wet],
        lat=np.asarray(ds["lat"].values, dtype=float)[wet],
        rows=rows,
        cols=cols,
    )


def valid_times(run: Run) -> pd.DatetimeIndex:
    """Return the run's record times, in file order, raising unless all are valid."""
    if run.steps.hasnans:
        raise ValueError(f"source {run.name!r} has a record with no valid time")
    return run.steps


def increasing_times(run: Run) -> pd.DatetimeIndex:
    """Return the run's record times, raising unless they increase."""
    steps = run.steps
    if not steps.is_monotonic_increasing or steps.has_duplicates:
        raise ValueError(f"source {run.name!r}: its record times do not increase")
    return steps


def day_index(times: pd.DatetimeIndex, what: str) -> dict[pd.Timestamp, int]:
    """Return ``{day: record}``, raising if two records fall on one day."""
    out: dict[pd.Timestamp, int] = {}
    for i, day in enumerate(times):
        if day in out:
            raise ValueError(
                f"{what}: records {out[day]} and {i} both fall on {day.date()}"
            )
        out[day] = i
    return out


def record_days(run: Run) -> pd.DatetimeIndex:
    """Return the model day of each record of a run of daily averages, in file order.

    A model day is a record's time minus 12 hours plus 1 second, floored to the day, so
    a daily average stamped at its center or its end falls on its own day. Raises for a
    record with no valid time.
    """
    shift = pd.Timedelta(seconds=1) - pd.Timedelta(hours=12)
    return pd.DatetimeIndex(valid_times(run) + shift).floor("D")


def model_days(run: Run) -> dict[pd.Timestamp, int]:
    """Return ``{model day: record}`` for a run of daily averages.

    A record's day is as :func:`record_days` gives it. Raises unless the times increase
    and each record has its own day.
    """
    increasing_times(run)
    return day_index(record_days(run), f"source {run.name!r}")


def require_dims(
    source: str, name: str, da: xr.DataArray, dims: tuple[str, ...]
) -> None:
    """Raise unless ``da``, the source's ``name``, has exactly ``dims``."""
    if da.dims != dims:
        raise ValueError(
            f"source {source!r}: {name!r} has dimensions {da.dims}, not {dims}"
        )


def unusable(x: np.ndarray) -> np.ndarray:
    """Return where ``x`` is not finite or is a fill."""
    return ~np.isfinite(x) | (np.abs(x) >= roms.FILL_FLOOR)


def unusable_cause(*fields: np.ndarray) -> str | None:
    """Return the ``cause`` of a record that could not be judged for its ``fields``.

    It is ``fault`` when one of them has no usable value at all, as a record that was
    never written has none, and ``None`` when each has some.
    """
    return FAULT if any(unusable(x).all() for x in fields) else None


def check_record(
    run: Run, check_id: str, quantity: str, message: str, **fields: Any
) -> CheckRecord:
    return CheckRecord(
        id=check_id, source=run.name, quantity=quantity, message=message, **fields
    )


def unevaluated_record(
    run: Run, check_id: str, quantity: str, message: str, cause: str | None = None
) -> CheckRecord:
    return check_record(
        run, check_id, quantity, message, level=UNEVALUATED, cause=cause
    )


def vtransform2_hc(run: Run, why: str) -> float:
    """Return ``hc``, raising unless ``Vtransform`` is 2 (a source that states none is 2).

    ``why`` completes the error: ``Vtransform is 1; <why>``.
    """
    hc, vtransform = roms._vertical_params(run.ds, run.meta)
    if vtransform != 2:
        raise ValueError(f"source {run.name!r}: Vtransform is {vtransform}; {why}")
    return hc


def require_vertical_grid(run: Run, what: str) -> None:
    """Raise unless the source has ``sigma_w`` and ``Cs_w``, which ``what`` needs."""
    for name in ("sigma_w", "Cs_w"):
        if name not in run.ds.variables:
            raise ValueError(
                f"source {run.name!r} has no sigma_w and Cs_w, which {what} need"
            )


def layer_thickness(
    run: Run, h: np.ndarray, zeta: np.ndarray | float, hc: float
) -> np.ndarray:
    """Return the layer thicknesses ``(n_z, ...)`` of columns of depth ``h`` and surface ``zeta``.

    From the grid's ``sigma_w`` and ``Cs_w`` (Vtransform 2, so ``hc`` is from
    :func:`vtransform2_hc`); ``h`` and ``zeta`` broadcast against each other.
    """
    require_vertical_grid(run, "the layer thicknesses")
    return column_thickness(
        run.ds["sigma_w"].values, run.ds["Cs_w"].values, h, zeta, hc
    )


def column_thickness(
    sigma_w: np.ndarray,
    cs_w: np.ndarray,
    h: np.ndarray,
    zeta: np.ndarray | float,
    hc: float,
) -> np.ndarray:
    """Return :func:`layer_thickness` for a grid's ``sigma_w`` and ``Cs_w`` themselves."""
    sigma_w = np.asarray(sigma_w, dtype="float64")
    cs_w = np.asarray(cs_w, dtype="float64")
    z_w = roms._s_to_z(sigma_w[:, None], cs_w[:, None], h[None, :], zeta, hc, 2)
    return np.diff(z_w, axis=0)


def _decode_time_axis(values, attrs: dict[str, Any], what: str) -> np.ndarray:
    """Return a forcing time axis as ``datetime64[s]``, from its own ``units`` attribute."""
    units = attrs.get("units")
    per = roms.time_unit_seconds(str(units).split()[0]) if units else None
    epoch = roms.time_epoch(attrs, {})
    if per is None or epoch is None:
        raise ValueError(
            f"{what}: its 'units' attribute ({units!r}) and long_name "
            f"({attrs.get('long_name')!r}) do not give a unit and a 'since <date>' epoch"
        )
    return roms.decode_relative_time(values, per, epoch)


def averaging_windows(
    name: str, ds: xr.Dataset, meta: dict[str, Any], why: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return each record's averaging window ``(start, end)``, ``datetime64[s]``.

    ``name``, ``ds`` and ``meta`` are the source's. ``why`` completes the error of a
    source with no windows: ``source has no averaging windows (...): <why>``.
    """
    tcoord = meta.get("time_coord", "ocean_time")
    attrs = ds[tcoord].attrs
    unit = meta.get("time_units", "seconds")
    per = roms.time_unit_seconds(unit)
    epoch = roms.time_epoch(attrs, meta)
    if per is None or epoch is None:
        raise ValueError(
            f"source {name!r}: {tcoord!r} has no usable time unit ({unit!r}) and "
            "epoch (the entry's reference_date, or 'since <date>' in its attributes)"
        )
    windows = roms.record_windows(ds, per, epoch)
    if windows is None:
        raise ValueError(
            f"source {name!r} has no averaging windows "
            f"({' and '.join(roms.AVG_WINDOW_VARIABLES)}): {why}"
        )
    return windows


def windows_if_any(run: Run, why: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the averaging windows of the run's records, or ``None`` if it has none.

    A source without the window variables, or with only fills in them (snapshots), has
    none. ``why`` is that of :func:`averaging_windows`.
    """
    names = roms.AVG_WINDOW_VARIABLES
    if not all(name in run.ds.variables for name in names):
        return None
    if np.logical_or(*(unusable(run.ds[name].values) for name in names)).all():
        return None
    return averaging_windows(run.name, run.ds, run.meta, why)


def read_release_forcing(forcing: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return a CDR forcing file's times and the total ALK release rate at each.

    The times are ``cdr_time`` as ``datetime64[s]``; the rate is the ALK row of
    ``cdr_trcflx`` summed over the release sources. Raises for a file with no times.
    """
    with _open_whole(forcing, "forcing", decode_times=False) as f:
        missing = [n for n in ("tracer_name", "cdr_trcflx", "cdr_time") if n not in f]
        if missing:
            raise ValueError(f"forcing {str(forcing)!r} has no {missing}")
        names = [
            (x.decode() if isinstance(x, bytes) else str(x)).strip("\x00 ")
            for x in f["tracer_name"].values.ravel()
        ]
        flux = f["cdr_trcflx"].values
        if "ALK" not in names:
            raise ValueError(
                f"forcing {str(forcing)!r} has no ALK tracer in tracer_name ({names})"
            )
        if flux.ndim != 3 or flux.shape[1] != len(names):
            raise ValueError(
                f"forcing {str(forcing)!r}: cdr_trcflx has shape {flux.shape}, not "
                f"(time, {len(names)} tracers, sources)"
            )
        rate = flux[:, names.index("ALK"), :].sum(axis=1).astype("float64")
        times = _decode_time_axis(
            f["cdr_time"].values,
            f["cdr_time"].attrs,
            f"forcing {str(forcing)!r}: cdr_time",
        )
    if not len(times):
        raise ValueError(f"forcing {str(forcing)!r} has no records: cdr_time is empty")
    if not np.isfinite(rate).all() or (np.diff(times) <= np.timedelta64(0, "s")).any():
        raise ValueError(
            f"forcing {str(forcing)!r}: the ALK release rate is not finite, or "
            "cdr_time does not increase"
        )
    return times, rate
