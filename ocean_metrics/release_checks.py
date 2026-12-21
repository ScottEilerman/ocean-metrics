r"""Release checks for a marine CDR (alkalinity release) run, for ``check:`` pages.

Three functions that a suite's ``check:`` page calls by name
(``ocean_metrics.release_checks:release_source``, ``...:delta_omega``,
``...:zero_test``). Each reads a catalog source of ROMS output and returns
:class:`~ocean_metrics.checks.CheckRecord`\ s with a number and, normally, no level: the
limits file decides the level (:func:`ocean_metrics.checks.judge`). Only the quantities
that must be exactly zero on any run of this kind have shipped limits (``cdr.alt_source``,
``cdr.source_while_off``, ``cdr.zero_test``); a site's limits file supplies the rest.

The source is read with :func:`ocean_metrics.read`, lazily, and reduced one record at a
time: a record of the variables a check needs is loaded, reduced to scalars and the
index of its worst cell, and dropped before the next is read. Nothing holds more than one
record of a 3-D variable. See "Release checks" in ``docs/guide/checks.md`` for each id.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics.checks import UNEVALUATED, CheckRecord

__all__ = ["delta_omega", "release_source", "zero_test"]

#: A release column is one whose total is at least this share of the largest column's.
_RELEASE_COLUMN_SHARE = 0.01

#: A model value this large in magnitude is a fill, not a number.
_FILL_FLOOR = 1e30


# -- reading a source ---------------------------------------------------------------------


@dataclass(frozen=True)
class _Run:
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

    def read(self, native: str, record: int) -> np.ndarray:
        """Return one record of a variable at the wet cells: ``(..., n_wet)``."""
        da = self.variable(native)
        if da.dims[-2:] != ("eta_rho", "xi_rho") or self.tdim not in da.dims:
            raise ValueError(
                f"source {self.name!r}: {native!r} has dimensions {da.dims}, not "
                f"({self.tdim!r}, ..., 'eta_rho', 'xi_rho')"
            )
        return np.asarray(da.isel({self.tdim: record}).values)[..., self.wet]

    def where(self, cell: int) -> dict[str, float]:
        return {"lon": float(self.lon[cell]), "lat": float(self.lat[cell])}

    def when(self, record: int) -> str:
        return pd.Timestamp(self.steps[record]).isoformat()


def _open(source: str) -> _Run:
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
    return _Run(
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


def _max_abs(x: np.ndarray) -> tuple[float, int]:
    """Return the largest ``|x|`` of ``(..., n_wet)`` and the wet cell it is at.

    A NaN is the largest, so it reaches the caller as the value.
    """
    flat = int(np.argmax(np.abs(x)))
    return float(abs(x.flat[flat])), flat % x.shape[-1]


def _record(run: _Run, id: str, quantity: str, message: str, **fields: Any):
    return CheckRecord(
        id=id, source=run.name, quantity=quantity, message=message, **fields
    )


def _unevaluated(run: _Run, id: str, quantity: str, message: str) -> CheckRecord:
    return _record(run, id, quantity, message, level=UNEVALUATED)


# -- time and the forcing -----------------------------------------------------------------


def _decode(values, attrs: dict[str, Any], what: str, per_name: str) -> np.ndarray:
    """Return a forcing time axis as ``datetime64[s]``, from its own ``units`` attribute."""
    from ocean_metrics import roms

    units = attrs.get(per_name)
    per = roms.time_unit_seconds(str(units).split()[0]) if units else None
    epoch = roms.time_epoch(attrs, {})
    if per is None or epoch is None:
        raise ValueError(
            f"{what}: its {per_name!r} attribute ({units!r}) and long_name "
            f"({attrs.get('long_name')!r}) do not give a unit and a 'since <date>' epoch"
        )
    return roms.decode_relative_time(values, per, epoch)


def _window_starts(run: _Run) -> np.ndarray:
    """Return each record's averaging-window start, ``datetime64[s]``."""
    from ocean_metrics import roms

    tcoord = run.meta.get("time_coord", "ocean_time")
    attrs = run.ds[tcoord].attrs
    unit = run.meta.get("time_units", "seconds")
    per = roms.time_unit_seconds(unit)
    epoch = roms.time_epoch(attrs, run.meta)
    if per is None or epoch is None:
        raise ValueError(
            f"source {run.name!r}: {tcoord!r} has no usable time unit ({unit!r}) and "
            "epoch (the entry's reference_date, or 'since <date>' in its attributes)"
        )
    windows = roms.record_windows(run.ds, per, epoch)
    if windows is None:
        raise ValueError(
            f"source {run.name!r} has no averaging windows "
            f"({' and '.join(roms.AVG_WINDOW_VARIABLES)}): the nominal release rate of "
            "a record is read at its window start"
        )
    return windows[0]


def _nominal_rates(forcing: str | Path, starts: np.ndarray) -> np.ndarray:
    """Return the nominal ALK release rate at each window start.

    The ALK row of ``cdr_trcflx`` summed over the release sources, as a step function:
    the value of the last forcing record at or before the window start.
    """
    with xr.open_dataset(forcing, decode_times=False) as f:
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
        times = _decode(
            f["cdr_time"].values,
            f["cdr_time"].attrs,
            f"forcing {str(forcing)!r}: cdr_time",
            "units",
        )
    if not np.isfinite(rate).all() or (np.diff(times) <= np.timedelta64(0, "s")).any():
        raise ValueError(
            f"forcing {str(forcing)!r}: the ALK release rate is not finite, or "
            "cdr_time does not increase"
        )
    index = np.searchsorted(times, starts, side="right") - 1
    if (index < 0).any():
        raise ValueError(
            f"forcing {str(forcing)!r} starts at {times[0]}, after the first record's "
            f"averaging window starts ({starts[index < 0][0]})"
        )
    return rate[index]


# -- release_source -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Source:
    """One record's release numbers: each a value and the wet cell it is at."""

    total: float
    peak_cell: int
    dic: tuple[float, int]
    alt: tuple[float, int]
    profile: tuple[float, int] | None


def _profile_deviation(run: _Run, alk: np.ndarray, columns: np.ndarray):
    """Return the largest departure from uniform per unit volume and its wet cell.

    ``alk`` is ``(n_z, n_wet)``. For each release column the source per unit of
    thickness, ``c_k = alk_k / dz_k``, is compared with the column's mean ``ref``
    (``sum alk / sum dz``): the deviation is ``max_k |c_k / ref - 1|``; the cell area
    cancels within a column. The thickness ``dz`` is that at ``zeta = 0``: for
    Vtransform 2 every layer of a column scales by the same ``(h + zeta) / h``.
    """
    from ocean_metrics import roms

    z_w = roms.add_interface_coord(run.ds, run.meta, zero_zeta=True)["z_w"]
    take = {
        "eta_rho": xr.DataArray(run.rows[columns], dims="column"),
        "xi_rho": xr.DataArray(run.cols[columns], dims="column"),
    }
    dz = np.diff(z_w.isel(take).transpose("s_w", "column").values, axis=0)
    a = alk[:, columns].astype("float64")
    if dz.shape != a.shape:
        raise ValueError(
            f"source {run.name!r}: ALK_source has {a.shape[0]} levels but the grid "
            f"has {dz.shape[0]} layers between its interfaces"
        )
    deviation = np.abs((a / dz) / (a.sum(axis=0) / dz.sum(axis=0)) - 1).max(axis=0)
    worst = int(np.argmax(deviation))
    return float(deviation[worst]), int(columns[worst])


def _source_record(run: _Run, record: int, release_on: bool) -> _Source:
    alk = run.read("ALK_source", record)
    column = alk.sum(axis=0, dtype="float64")
    total = float(column.sum())
    peak = int(np.argmax(column))
    profile = None
    if release_on:
        if column[peak] > 0:
            columns = np.flatnonzero(column >= _RELEASE_COLUMN_SHARE * column[peak])
            profile = _profile_deviation(run, alk, columns)
        else:  # nothing released: no profile to judge
            profile = (float("nan"), peak)
    del alk
    dic = _max_abs(run.read("DIC_source", record))
    alt = max(
        _max_abs(run.read("ALK_ALT_source", record)),
        _max_abs(run.read("DIC_ALT_source", record)),
    )
    return _Source(total, peak, dic, alt, profile)


def release_source(source: str, forcing: str | Path) -> list[CheckRecord]:
    """Check what a CDR run's release put into the water, against what was asked of it.

    Reads the run's ``_cdr`` daily averages (``ALK_source``, ``DIC_source``,
    ``ALK_ALT_source``, ``DIC_ALT_source``) record by record. The nominal rate of a
    record is the ALK row of ``forcing``'s ``cdr_trcflx`` (summed over the release
    sources) as a step function, read at the record's averaging-window start: the
    value of the last forcing record at or before it. A record is release-on when its
    nominal rate is not 0.

    Parameters
    ----------
    source
        Catalog source of the ``_cdr`` output.
    forcing
        Path of the CDR forcing file.

    Returns
    -------
    list of CheckRecord
        ``cdr.source_rate``, ``cdr.source_spread``, ``cdr.source_while_off``,
        ``cdr.dic_source``, ``cdr.alt_source`` and ``cdr.depth_profile`` (see the
        checks guide). The ones that need release-on (or release-off) records have an
        ``info`` record with no value when there are none.
    """
    from ocean_metrics import roms

    run = _open(source)
    nominal = _nominal_rates(forcing, _window_starts(run))
    on = nominal != 0
    if on.any():
        _, vtransform = roms._vertical_params(run.ds, run.meta)
        if vtransform != 2:
            raise ValueError(
                f"source {source!r}: Vtransform is {vtransform}; the depth profile is "
                "read at zeta = 0, which only holds for Vtransform 2"
            )
        if "sigma_w" not in run.ds.variables or "Cs_w" not in run.ds.variables:
            raise ValueError(
                f"source {source!r} has no sigma_w and Cs_w, which the layer "
                "thicknesses of the depth profile need"
            )
    rows = [_source_record(run, i, bool(on[i])) for i in range(len(nominal))]
    totals = np.array([r.total for r in rows])
    records: list[CheckRecord] = []

    def worst(values: np.ndarray, subset: np.ndarray) -> int:
        """Return the record of ``subset`` where ``values`` is largest."""
        return int(np.flatnonzero(subset)[np.argmax(values[subset])])

    def peak_at(i: int) -> dict[str, Any]:
        return {"where": run.where(rows[i].peak_cell), "when": run.when(i)}

    def release_off(id: str, quantity: str, message: str) -> CheckRecord:
        return _record(run, id, quantity, message, level="info")

    if on.any():
        ratio = np.abs(totals / np.where(on, nominal, 1.0) - 1)
        i = worst(ratio, on)
        records.append(
            _record(
                run,
                "cdr.source_rate",
                "ALK_source",
                f"the daily ALK source total is within {ratio[i]:.3g} (relative) of "
                f"the nominal rate at the worst of {int(on.sum())} release-on record(s)",
                value=float(np.max(ratio[on])),
                **peak_at(i),
            )
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            spread = (totals[on].max() - totals[on].min()) / totals[on].mean()
        i = worst(totals, on)
        records.append(
            _record(
                run,
                "cdr.source_spread",
                "ALK_source",
                f"the daily ALK source totals vary by {spread:.3g} of their mean "
                f"over {int(on.sum())} release-on record(s) ((max - min) / mean)",
                value=float(spread),
                **peak_at(i),
            )
        )
        profile = np.array([r.profile[0] if r.profile else np.nan for r in rows])
        i = worst(profile, on)
        records.append(
            _record(
                run,
                "cdr.depth_profile",
                "ALK_source",
                f"the release departs from uniform per unit volume by {np.max(profile[on]):.3g} "
                "(relative, per-column maximum over release columns and records)",
                value=float(np.max(profile[on])),
                where=run.where(rows[i].profile[1]),
                when=run.when(i),
            )
        )
    else:
        for id in ("cdr.source_rate", "cdr.source_spread", "cdr.depth_profile"):
            records.append(
                release_off(id, "ALK_source", "not applicable: the release was off")
            )
    if (~on).any():
        i = worst(np.abs(totals), ~on)
        records.append(
            _record(
                run,
                "cdr.source_while_off",
                "ALK_source",
                f"the largest |total ALK source| over {int((~on).sum())} release-off "
                f"record(s) is {abs(totals[i]):.3g} (must be 0)",
                value=float(np.max(np.abs(totals[~on]))),
                **peak_at(i),
            )
        )
    else:
        records.append(
            release_off(
                "cdr.source_while_off",
                "ALK_source",
                "not applicable: the release was on in every record",
            )
        )
    for id, quantity, pick, what in (
        ("cdr.dic_source", "DIC_source", "dic", "|DIC_source|"),
        (
            "cdr.alt_source",
            "ALK_ALT_source",
            "alt",
            "|ALK_ALT_source| or |DIC_ALT_source|",
        ),
    ):
        values = np.array([getattr(r, pick)[0] for r in rows])
        i = int(np.argmax(values))
        records.append(
            _record(
                run,
                id,
                quantity,
                f"the largest {what} in any cell and record is {values[i]:.3g} "
                "(must be 0)",
                value=float(values[i]),
                where=run.where(getattr(rows[i], pick)[1]),
                when=run.when(i),
            )
        )
    return records


# -- delta_omega --------------------------------------------------------------------------


def _domega_record(run: _Run, record: int) -> tuple[float, int] | None:
    """Return the day's largest ΔΩ and its wet cell, or ``None`` with no valid cell."""
    co3 = run.read("CO3", record)
    alt = run.read("CO3_ALT_CO2", record)
    sat = run.read("co3_sat_arag", record)
    valid = (
        np.isfinite(co3)
        & np.isfinite(alt)
        & (sat > 0)
        & (np.abs(co3) < _FILL_FLOOR)
        & (np.abs(alt) < _FILL_FLOOR)
    )
    found = np.flatnonzero(valid)
    if not found.size:
        return None
    delta = (co3.ravel()[found].astype("float64") - alt.ravel()[found]) / sat.ravel()[
        found
    ]
    best = int(np.argmax(delta))
    return float(delta[best]), int(found[best] % co3.shape[-1])


def delta_omega(source: str) -> list[CheckRecord]:
    """Check how far the release raises the aragonite saturation state.

    Per record, ΔΩ_arag = (``CO3`` - ``CO3_ALT_CO2``) / ``co3_sat_arag`` over the wet
    cells where ``co3_sat_arag`` is above 0 and both ``CO3`` values are finite and
    below 1e30 in magnitude, from the run's ``_cdr`` daily averages. The record's
    value is its largest ΔΩ.

    Returns
    -------
    list of CheckRecord
        ``cdr.domega_max``, the largest daily value, and ``cdr.domega_second_max``, the
        second largest (a limit on it reads "above X on more than one day"; with one
        record it is an ``info`` record with no value). A record with no valid cell
        leaves both ``unevaluated``.
    """
    run = _open(source)
    days = [_domega_record(run, i) for i in range(len(run.steps))]
    empty = [run.when(i) for i, day in enumerate(days) if day is None]
    if empty:
        return [
            _unevaluated(
                run,
                id,
                "delta_omega_arag",
                f"no valid cell (co3_sat_arag > 0, finite CO3 and CO3_ALT_CO2) in "
                f"record(s) at {', '.join(empty)}",
            )
            for id in ("cdr.domega_max", "cdr.domega_second_max")
        ]
    order = sorted(range(len(days)), key=lambda i: days[i][0], reverse=True)
    top = order[0]
    records = [
        _record(
            run,
            "cdr.domega_max",
            "delta_omega_arag",
            f"the largest daily maximum of ΔΩ_arag is {days[top][0]:.3g}",
            value=days[top][0],
            where=run.where(days[top][1]),
            when=run.when(top),
        )
    ]
    if len(order) == 1:
        records.append(
            _record(
                run,
                "cdr.domega_second_max",
                "delta_omega_arag",
                "not applicable: the source has one record",
                level="info",
            )
        )
    else:
        second = order[1]
        records.append(
            _record(
                run,
                "cdr.domega_second_max",
                "delta_omega_arag",
                f"the second-largest daily maximum of ΔΩ_arag is {days[second][0]:.3g}",
                value=days[second][0],
                where=run.where(days[second][1]),
                when=run.when(second),
            )
        )
    return records


# -- zero_test ----------------------------------------------------------------------------

#: The pairs ``zero_test`` differences: the real run's field and its counterfactual.
_ZERO_PAIRS = (("ALK", "ALK_ALT_CO2"), ("FG_CO2", "FG_ALT_CO2"))


def zero_test(source: str) -> list[CheckRecord]:
    """Check that a run with no release matches its counterfactual exactly.

    ``cdr.zero_test`` is the largest of ``|ALK - ALK_ALT_CO2|`` and
    ``|FG_CO2 - FG_ALT_CO2|`` over the wet cells of every record of ``source``, which
    is whichever stream holds those four variables. A missing variable raises; a
    value that is not finite makes the record ``unevaluated``.
    """
    run = _open(source)
    best = (-1.0, "", 0, 0)  # value, quantity, record, cell
    for i in range(len(run.steps)):
        for real, alt in _ZERO_PAIRS:
            diff = run.read(real, i).astype("float64") - run.read(alt, i)
            value, cell = _max_abs(diff)
            if not np.isfinite(diff).all():
                return [
                    _unevaluated(
                        run,
                        "cdr.zero_test",
                        f"{real} - {alt}",
                        f"{real} - {alt} is not finite in a wet cell of the record at "
                        f"{run.when(i)}",
                    )
                ]
            if value > best[0]:
                best = (value, f"{real} - {alt}", i, cell)
    value, quantity, i, cell = best
    return [
        _record(
            run,
            "cdr.zero_test",
            quantity,
            f"the largest difference from the counterfactual is {value:.3g}, in "
            f"{quantity} (must be 0)",
            value=value,
            where=run.where(cell),
            when=run.when(i),
        )
    ]
