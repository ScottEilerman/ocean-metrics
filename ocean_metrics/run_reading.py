"""Reading a source for checks: its dataset, its wet cells and what a record needs.

Shared by the check modules (:mod:`ocean_metrics.release_checks`,
:mod:`ocean_metrics.region_checks`). :func:`open_run` reads a catalog source with
:func:`ocean_metrics.read`, lazily; :meth:`Run.read` loads one record of one variable at
the wet cells, so a check reduces a run a record at a time.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import roms
from ocean_metrics.checks import UNEVALUATED, CheckRecord

__all__ = [
    "Run",
    "check_record",
    "layer_thickness",
    "open_run",
    "require_vertical_grid",
    "unevaluated_record",
    "unusable",
    "vtransform2_hc",
]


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
        return np.asarray(da.isel(pick).values)[..., self.wet]

    def where(self, cell: int) -> dict[str, float]:
        return {"lon": float(self.lon[cell]), "lat": float(self.lat[cell])}

    def when(self, record: int) -> str:
        return pd.Timestamp(self.steps[record]).isoformat()


def open_run(source: str, *, by_layer: bool = False) -> Run:
    """Open a catalog source for a check that reads it one record at a time.

    The source is read with one record to a dask chunk, so :meth:`Run.read` fetches
    only that record, also from a file that is not stored in chunks (a classic or CDF5
    netCDF file, which dask would otherwise read whole as one chunk). With ``by_layer``
    a layer is a chunk too, for a check that reads one layer (``level`` of
    :meth:`Run.read`). A store whose own chunks hold several records (or layers) is
    read a stored chunk at a time.
    """
    from ocean_metrics import sources

    ref = sources.resolve(source)
    meta = ref.metadata
    tdim = meta.get("time_dim", "time")
    chunks = {tdim: 1}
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


def unusable(x: np.ndarray) -> np.ndarray:
    """Return where ``x`` is not finite or is a fill."""
    return ~np.isfinite(x) | (np.abs(x) >= roms.FILL_FLOOR)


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
    sigma_w = np.asarray(run.ds["sigma_w"].values, dtype="float64")
    cs_w = np.asarray(run.ds["Cs_w"].values, dtype="float64")
    z_w = roms._s_to_z(sigma_w[:, None], cs_w[:, None], h[None, :], zeta, hc, 2)
    return np.diff(z_w, axis=0)
