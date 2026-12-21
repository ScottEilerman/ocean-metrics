r"""Release checks for a marine CDR (alkalinity release) run, for ``check:`` pages.

Three functions that a suite's ``check:`` page calls by name
(``ocean_metrics.release_checks:release_source``, ``...:delta_omega``,
``...:zero_test``). Each reads a catalog source of ROMS output and returns
:class:`~ocean_metrics.checks.CheckRecord`\ s with a number and, normally, no level: the
limits file decides the level (:func:`ocean_metrics.checks.judge`). Only the quantities
that must be exactly zero have shipped limits; see "Release checks" in
``docs/guide/checks.md`` for each id and for what a site's limits file supplies.

The source is read with :func:`ocean_metrics.read`, lazily, and reduced one record at a
time: a record of the variables a check needs is loaded, reduced to scalars and the
index of its worst cell, and dropped before the next is read. That holds one record of
a variable in memory only if the file has one record per chunk. A plain ``.nc`` file
opens as one dask chunk, so each read loads the whole variable and peaks at about twice
its size.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import roms
from ocean_metrics.checks import UNEVALUATED, CheckRecord

__all__ = ["delta_omega", "release_source", "zero_test"]

#: A release column is one whose total is at least this share of the largest column's.
_RELEASE_COLUMN_SHARE = 0.01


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


def _unusable(x: np.ndarray) -> np.ndarray:
    """Return where ``x`` is not finite or is a fill."""
    return ~np.isfinite(x) | (np.abs(x) >= roms.FILL_FLOOR)


def _max_abs(x: np.ndarray) -> tuple[float, int]:
    """Return the largest ``|x|`` of ``(..., n_wet)`` and the wet cell it is at.

    A NaN is the largest, so it reaches the caller as the value.
    """
    flat = int(np.argmax(np.abs(x)))
    return float(abs(x.flat[flat])), flat % x.shape[-1]


def _record(
    run: _Run, check_id: str, quantity: str, message: str, **fields: Any
) -> CheckRecord:
    return CheckRecord(
        id=check_id, source=run.name, quantity=quantity, message=message, **fields
    )


def _unevaluated(run: _Run, check_id: str, quantity: str, message: str) -> CheckRecord:
    return _record(run, check_id, quantity, message, level=UNEVALUATED)


def _not_applicable(
    run: _Run, check_id: str, quantity: str, reason: str
) -> CheckRecord:
    """Return the ``info`` record of a check that has nothing to judge."""
    return _record(run, check_id, quantity, f"not applicable: {reason}", level="info")


# -- time and the forcing -----------------------------------------------------------------


def _decode(values, attrs: dict[str, Any], what: str) -> np.ndarray:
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


def _windows(run: _Run) -> tuple[np.ndarray, np.ndarray]:
    """Return each record's averaging window ``(start, end)``, ``datetime64[s]``."""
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
            f"({' and '.join(roms.AVG_WINDOW_VARIABLES)}): the release rate of a "
            "record is read over its window"
        )
    return windows


@dataclass(frozen=True)
class _WindowRates:
    """What the model's release rate comes to over each output window.

    ``steady`` windows have one rate throughout. ``judged`` windows have a nominal rate
    to judge the source against: ``restart`` if the window starts a run segment,
    ``midsegment`` if it starts inside one (equal in a steady window). The rest are not
    judged, and ``why`` says why; ``no_step`` marks those whose rate changes but could
    not be placed for want of a usable step length.
    """

    steady: np.ndarray
    judged: np.ndarray
    restart: np.ndarray
    midsegment: np.ndarray
    why: list[str]
    no_step: np.ndarray


def _step_length(given: float | None, attr: Any) -> tuple[float | None, str]:
    """Return the model step in seconds, else ``None`` and why there is none.

    ``given`` (the caller's) wins over ``attr`` (the source's ``dt`` attribute). A bad
    ``given``, or one that differs from a usable ``attr``, raises.
    """
    if given is not None and (not np.isfinite(given) or given <= 0):
        raise ValueError(f"dt must be a positive number of seconds, not {given!r}")
    found: float | None = None
    why = "no usable dt was given or found in the source"
    if attr is not None:
        try:
            found = float(attr)
        except (TypeError, ValueError):
            found = float("nan")
        if not np.isfinite(found) or found <= 0:
            found, why = None, f"the source's dt ({attr!r}) is not a positive number"
    if (
        given is not None
        and found is not None
        and not np.isclose(given, found, rtol=1e-6)
    ):
        raise ValueError(f"dt={given!r} was given, but the source states dt={found!r}")
    dt = given if given is not None else found
    return dt, ("" if dt is not None else why)


def _window_rates(
    forcing: str | Path,
    starts: np.ndarray,
    ends: np.ndarray,
    dt: float | None,
    no_dt: str,
) -> _WindowRates:
    """Classify the ALK release rate the model applies in each window ``[start, end)``.

    The rate is the ALK row of ``cdr_trcflx`` summed over the release sources, as a step
    function (``cdr_time_interpolation = .true.`` is not supported). In step ``k`` of a
    run segment ucla-roms uses the last record with a time strictly before the step's
    start; at a restart, step 0 uses the last record at or before the start. So a record
    at a window's start is first applied one step late. A record in the window's last
    step is first applied in the next window.

    ``seg`` is the records from the last one at or before the window's start up to the
    first one in its last step (``dt`` seconds long; without a usable one, up to
    the window's end). A window is steady when ``seg`` has one rate and the record
    before the start has it too. When ``seg`` has one rate that differs from the
    one before the start, the window begins at a restart (nominal rate ``seg``) or
    inside a segment (that rate for all but the first of its ``N`` steps), and is judged
    against whichever fits; if the rate turns off the two cannot be told apart and it is
    not judged. A window with several rates in ``seg`` is not judged, nor is a start
    change when there is no ``dt`` (``no_dt`` says why).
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
        )
    if not np.isfinite(rate).all() or (np.diff(times) <= np.timedelta64(0, "s")).any():
        raise ValueError(
            f"forcing {str(forcing)!r}: the ALK release rate is not finite, or "
            "cdr_time does not increase"
        )
    inclusive = np.searchsorted(times, starts, side="right") - 1
    if (inclusive < 0).any():
        raise ValueError(
            f"forcing {str(forcing)!r} starts at {times[0]}, after the first record's "
            f"averaging window starts ({starts[inclusive < 0][0]})"
        )
    strict = np.maximum(np.searchsorted(times, starts, side="left") - 1, 0)
    n = len(starts)
    out = _WindowRates(
        steady=np.zeros(n, bool),
        judged=np.zeros(n, bool),
        restart=np.full(n, np.nan),
        midsegment=np.full(n, np.nan),
        why=[""] * n,
        no_step=np.zeros(n, bool),
    )
    times_ms = times.astype("datetime64[ms]")
    for i in range(n):
        inc = int(inclusive[i])
        before = rate[strict[i]]
        stop = max(int(np.searchsorted(times, ends[i], side="left")), inc + 1)
        seg = rate[inc:stop]
        steps = 0
        problem = no_dt
        if (seg.min() != seg.max() or before != seg[0]) and dt is not None:
            length = float((ends[i] - starts[i]) / np.timedelta64(1, "s"))
            steps = round(length / dt)
            if steps >= 1 and abs(length / dt - steps) <= 1e-6:
                cutoff = ends[i].astype("datetime64[ms]") - np.timedelta64(
                    round(dt * 1000), "ms"
                )
                stop = max(int(np.searchsorted(times_ms, cutoff, side="left")), inc + 1)
                seg = rate[inc:stop]
                problem = ""
            else:
                problem = f"the window is not a whole number of dt ({dt:g} s) steps"
        low, high = float(seg.min()), float(seg.max())
        if low == high and before == seg[0]:
            out.steady[i] = out.judged[i] = True
            out.restart[i] = out.midsegment[i] = seg[0]
        elif low != high:
            out.no_step[i] = bool(problem)
            out.why[i] = (
                "the nominal ALK release rate changes inside the window, between "
                f"{low:.6g} and {high:.6g}"
                + (
                    f"; {problem}, so a record in its last step is counted"
                    if problem
                    else "; cdr.source_spread judges the steady release-on windows on "
                    "either side"
                )
            )
        elif problem:
            out.no_step[i] = True
            out.why[i] = (
                "the nominal ALK release rate changes at the window start, from "
                f"{before:.6g} to {low:.6g}, and {problem}"
            )
        else:
            restart = low
            midsegment = before / steps + low * (steps - 1) / steps
            if restart == 0 or midsegment == 0:
                out.why[i] = (
                    "the nominal ALK release rate turns off at the window start: a "
                    f"restart (rate {restart:.6g}) and a step inside a segment (rate "
                    f"{midsegment:.6g}) cannot be told apart; cdr.source_while_off "
                    "judges the release-off windows after it"
                )
            else:
                out.judged[i] = True
                out.restart[i], out.midsegment[i] = restart, midsegment
    return out


# -- release_source -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Source:
    """One record's release numbers: each a value and the wet cell it is at.

    ``alt_fault`` says why the counterfactual sources could not be read, else ``""``.
    """

    total: float
    peak_cell: int
    dic: tuple[float, int]
    alt: tuple[float, int]
    alt_fault: str
    profile: tuple[float, int] | None


def _profile_deviation(
    run: _Run, alk: np.ndarray, columns: np.ndarray, hc: float
) -> tuple[float, int]:
    """Return the largest departure from uniform per unit volume and its wet cell.

    ``alk`` is ``(n_z, n_wet)``. For each release column the source per unit of
    thickness, ``c_k = alk_k / dz_k``, is compared with the column's mean ``ref``
    (``sum alk / sum dz``): the deviation is ``max_k |c_k / ref - 1|``; the cell area
    cancels within a column. ``dz`` is the layer thickness at ``zeta = 0``, computed
    for the release columns only: for Vtransform 2 every layer of a column scales by
    the same ``(h + zeta) / h``.
    """
    take = {
        "eta_rho": xr.DataArray(run.rows[columns], dims="column"),
        "xi_rho": xr.DataArray(run.cols[columns], dims="column"),
    }
    h = np.asarray(run.ds["h"].isel(take).values, dtype="float64")
    sigma_w = np.asarray(run.ds["sigma_w"].values, dtype="float64")
    cs_w = np.asarray(run.ds["Cs_w"].values, dtype="float64")
    z_w = roms._s_to_z(sigma_w[:, None], cs_w[:, None], h[None, :], 0.0, hc, 2)
    dz = np.diff(z_w, axis=0)
    a = alk[:, columns].astype("float64")
    if dz.shape != a.shape:
        raise ValueError(
            f"source {run.name!r}: ALK_source has {a.shape[0]} levels but the grid "
            f"has {dz.shape[0]} layers between its interfaces"
        )
    deviation = np.abs((a / dz) / (a.sum(axis=0) / dz.sum(axis=0)) - 1).max(axis=0)
    worst = int(np.argmax(deviation))
    return float(deviation[worst]), int(columns[worst])


def _alt_source(run: _Run, record: int) -> tuple[tuple[float, int], str]:
    """Return the largest counterfactual source magnitude and cell, and a fault if any.

    The fault names the field and the record when a wet cell is not finite or is a fill.
    """
    largest = (0.0, 0)
    for name in ("ALK_ALT_source", "DIC_ALT_source"):
        x = run.read(name, record)
        if _unusable(x).any():
            return largest, (
                f"{name} is not finite, or is a fill (at least {roms.FILL_FLOOR:g}), in a "
                f"wet cell of the record at {run.when(record)}"
            )
        largest = max(largest, _max_abs(x))
    return largest, ""


def _source_record(run: _Run, record: int, release_on: bool, hc: float) -> _Source:
    alk = run.read("ALK_source", record)
    column = alk.sum(axis=0, dtype="float64")
    total = float(column.sum())
    peak = int(np.argmax(column))
    profile = None
    if release_on:
        if column[peak] > 0:
            columns = np.flatnonzero(column >= _RELEASE_COLUMN_SHARE * column[peak])
            profile = _profile_deviation(run, alk, columns, hc)
        else:  # nothing released: no profile to judge
            profile = (float("nan"), peak)
    del alk
    dic = _max_abs(run.read("DIC_source", record))
    alt, fault = _alt_source(run, record)
    return _Source(total, peak, dic, alt, fault, profile)


def _hc_for_profile(run: _Run) -> float:
    """Return ``hc``, raising unless ``Vtransform`` is 2 (a source that states none is 2)."""
    hc, vtransform = roms._vertical_params(run.ds, run.meta)
    if vtransform != 2:
        raise ValueError(
            f"source {run.name!r}: Vtransform is {vtransform}; the depth profile is "
            "read at zeta = 0, which only holds for Vtransform 2"
        )
    return hc


def release_source(
    source: str, forcing: str | Path, *, dt: float | None = None
) -> list[CheckRecord]:
    """Check what a CDR run's release put into the water, against what was asked of it.

    Reads the run's ``_cdr`` daily averages (``ALK_source``, ``DIC_source``,
    ``ALK_ALT_source``, ``DIC_ALT_source``) record by record. The nominal rate of a
    record is the ALK row of ``forcing``'s ``cdr_trcflx`` (summed over the release
    sources) that the model applies over the record's averaging window, with the model's
    one-step delay (see :func:`_window_rates`). A window is judged when that rate is
    known: one rate throughout, or a rate that starts at the window start and is held
    to the restart or the mid-segment value, whichever fits. A window that is not
    judged gets an ``info`` record.

    Parameters
    ----------
    source
        Catalog source of the ``_cdr`` output.
    forcing
        Path of the CDR forcing file.
    dt
        The model time step in seconds, needed only to judge a window whose rate
        changes at its start or in its last step. Defaults to the source's ``dt``
        attribute, which GPU output does not write. Raises if both are present and
        differ.

    Returns
    -------
    list of CheckRecord
        ``cdr.source_rate``, ``cdr.source_spread``, ``cdr.source_while_off``,
        ``cdr.dic_source``, ``cdr.alt_source``, ``cdr.depth_profile`` and one
        ``cdr.release_transition`` for each window not judged (see the checks guide):
        ``unevaluated`` when the rate changes and no usable ``dt`` places the change,
        else ``info``.
        The ones that need release-on (or release-off) records have an ``info`` record
        with no value when there are none.
    """
    run = _open(source)
    starts, ends = _windows(run)
    step, no_step = _step_length(dt, run.ds.attrs.get("dt"))
    rates = _window_rates(forcing, starts, ends, step, no_step)
    on = rates.judged & (rates.restart != 0)
    steady_on = rates.steady & on
    off = rates.steady & (rates.restart == 0)
    hc = float("nan")
    if on.any():
        hc = _hc_for_profile(run)
        if "sigma_w" not in run.ds.variables or "Cs_w" not in run.ds.variables:
            raise ValueError(
                f"source {source!r} has no sigma_w and Cs_w, which the layer "
                "thicknesses of the depth profile need"
            )
    rows = [_source_record(run, i, bool(on[i]), hc) for i in range(len(on))]
    totals = np.array([r.total for r in rows])
    records: list[CheckRecord] = []

    def worst(values: np.ndarray, subset: np.ndarray) -> int:
        """Return the record of ``subset`` where ``values`` is largest."""
        return int(np.flatnonzero(subset)[np.argmax(values[subset])])

    def peak_at(i: int) -> dict[str, Any]:
        return {"where": run.where(rows[i].peak_cell), "when": run.when(i)}

    if on.any():
        ratio = np.minimum(
            np.abs(totals / np.where(on, rates.restart, 1.0) - 1),
            np.abs(totals / np.where(on, rates.midsegment, 1.0) - 1),
        )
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
        if steady_on.any():
            with np.errstate(divide="ignore", invalid="ignore"):
                spread = (totals[steady_on].max() - totals[steady_on].min()) / totals[
                    steady_on
                ].mean()
            i = worst(totals, steady_on)
            records.append(
                _record(
                    run,
                    "cdr.source_spread",
                    "ALK_source",
                    f"the daily ALK source totals vary by {spread:.3g} of their mean "
                    f"over {int(steady_on.sum())} record(s) with one constant release "
                    "rate ((max - min) / mean)",
                    value=float(spread),
                    **peak_at(i),
                )
            )
        else:
            records.append(
                _not_applicable(
                    run,
                    "cdr.source_spread",
                    "ALK_source",
                    "no window has one constant release rate throughout",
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
        for check_id in ("cdr.source_rate", "cdr.source_spread", "cdr.depth_profile"):
            records.append(
                _not_applicable(
                    run,
                    check_id,
                    "ALK_source",
                    "no window has the release on throughout",
                )
            )
    if off.any():
        i = worst(np.abs(totals), off)
        records.append(
            _record(
                run,
                "cdr.source_while_off",
                "ALK_source",
                f"the largest |total ALK source| over {int(off.sum())} release-off "
                f"record(s) is {abs(totals[i]):.3g} (must be 0)",
                value=float(np.max(np.abs(totals[off]))),
                **peak_at(i),
            )
        )
    else:
        records.append(
            _not_applicable(
                run,
                "cdr.source_while_off",
                "ALK_source",
                "no window has the release off throughout",
            )
        )
    values = np.array([r.dic[0] for r in rows])
    i = int(np.argmax(values))
    records.append(
        _record(
            run,
            "cdr.dic_source",
            "DIC_source",
            f"the largest |DIC_source| in any cell and record is {values[i]:.3g} "
            "(must be 0)",
            value=float(values[i]),
            where=run.where(rows[i].dic[1]),
            when=run.when(i),
        )
    )
    faults = [r.alt_fault for r in rows if r.alt_fault]
    if faults:
        records.append(_unevaluated(run, "cdr.alt_source", "ALK_ALT_source", faults[0]))
    else:
        values = np.array([r.alt[0] for r in rows])
        i = int(np.argmax(values))
        records.append(
            _record(
                run,
                "cdr.alt_source",
                "ALK_ALT_source",
                f"the largest |ALK_ALT_source| or |DIC_ALT_source| in any cell and "
                f"record is {values[i]:.3g} (must be 0)",
                value=float(values[i]),
                where=run.where(rows[i].alt[1]),
                when=run.when(i),
            )
        )
    for i in np.flatnonzero(~rates.judged):
        records.append(
            _record(
                run,
                "cdr.release_transition",
                "ALK_source",
                f"the window [{pd.Timestamp(starts[i]).isoformat()}, "
                f"{pd.Timestamp(ends[i]).isoformat()}) is not judged by the rate checks "
                f"or cdr.source_while_off: {rates.why[i]}",
                level=UNEVALUATED if rates.no_step[i] else "info",
                when=run.when(int(i)),
            )
        )
    return records


# -- delta_omega --------------------------------------------------------------------------


def _domega_record(run: _Run, record: int) -> tuple[float, int] | None:
    """Return the day's largest ΔΩ and its wet cell, or ``None`` with no valid cell."""
    co3 = run.read("CO3", record)
    alt = run.read("CO3_ALT_CO2", record)
    sat = run.read("co3_sat_arag", record)
    valid = ~_unusable(co3) & ~_unusable(alt) & (sat > 0)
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
    not a fill, from the run's ``_cdr`` daily averages. The record's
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
                check_id,
                "delta_omega_arag",
                f"no valid cell (co3_sat_arag > 0, finite CO3 and CO3_ALT_CO2) in "
                f"record(s) at {', '.join(empty)}",
            )
            for check_id in ("cdr.domega_max", "cdr.domega_second_max")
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
            _not_applicable(
                run,
                "cdr.domega_second_max",
                "delta_omega_arag",
                "the source has one record",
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
    value that is not finite or is a fill makes the check ``unevaluated``.
    """
    run = _open(source)
    best = (-1.0, "", 0, 0)  # value, quantity, record, cell
    for i in range(len(run.steps)):
        for real, alt in _ZERO_PAIRS:
            a = run.read(real, i).astype("float64")
            b = run.read(alt, i).astype("float64")
            if _unusable(a).any() or _unusable(b).any():
                return [
                    _unevaluated(
                        run,
                        "cdr.zero_test",
                        f"{real} - {alt}",
                        f"{real} or {alt} is not finite, or is a fill (at least "
                        f"{roms.FILL_FLOOR:g}), in a wet cell of the record at {run.when(i)}",
                    )
                ]
            value, cell = _max_abs(a - b)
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
