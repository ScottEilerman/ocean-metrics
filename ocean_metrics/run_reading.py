"""Reading a source for checks: its dataset, its wet cells and what a record needs.

Shared by the check modules (:mod:`ocean_metrics.release_checks`,
:mod:`ocean_metrics.region_checks`). :func:`open_run` reads a catalog source with
:func:`ocean_metrics.read`, lazily; :meth:`Run.read` loads one record of one variable at
the wet cells, so a check reduces a run a record at a time.
"""

from __future__ import annotations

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


def open_run(source: str) -> Run:
    from ocean_metrics import sources

    ref = sources.resolve(source)
    ds = sources.read(source)
    meta = ref.metadata
    tdim = meta.get("time_dim", "time")
    if tdim not in ds.dims or ds.sizes[tdim] == 0:
        raise ValueError(f"source {source!r} has no records along {tdim!r}")
    missing = [n for n in ("mask_rho", "lon", "lat") if n not in ds.coords]
    if missing:
        raise ValueError(
            f"source {source!r}: the release checks need the grid fields {missing} "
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
    run: Run, check_id: str, quantity: str, message: str
) -> CheckRecord:
    return check_record(run, check_id, quantity, message, level=UNEVALUATED)


def vtransform2_hc(run: Run) -> float:
    """Return ``hc``, raising unless ``Vtransform`` is 2 (a source that states none is 2)."""
    hc, vtransform = roms._vertical_params(run.ds, run.meta)
    if vtransform != 2:
        raise ValueError(
            f"source {run.name!r}: Vtransform is {vtransform}; the layer thicknesses "
            "are only computed for Vtransform 2"
        )
    return hc


def layer_thickness(
    run: Run, h: np.ndarray, zeta: np.ndarray | float, hc: float
) -> np.ndarray:
    """Return the layer thicknesses ``(n_z, ...)`` of columns of depth ``h`` and surface ``zeta``.

    From the grid's ``sigma_w`` and ``Cs_w`` (Vtransform 2, so ``hc`` is from
    :func:`vtransform2_hc`); ``h`` and ``zeta`` broadcast against each other.
    """
    for name in ("sigma_w", "Cs_w"):
        if name not in run.ds.variables:
            raise ValueError(
                f"source {run.name!r} has no sigma_w and Cs_w, which the layer "
                "thicknesses need"
            )
    sigma_w = np.asarray(run.ds["sigma_w"].values, dtype="float64")
    cs_w = np.asarray(run.ds["Cs_w"].values, dtype="float64")
    z_w = roms._s_to_z(sigma_w[:, None], cs_w[:, None], h[None, :], zeta, hc, 2)
    return np.diff(z_w, axis=0)
