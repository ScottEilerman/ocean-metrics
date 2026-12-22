r"""Budget check for a marine CDR (alkalinity release) run, for ``check:`` pages.

A suite's ``check:`` page calls ``ocean_metrics.budget_checks:budget_closure`` by name.
See "Budget check for a CDR run" in ``docs/guide/checks.md``.

The 3-D fields are read one record at a time (the restart's last record only), and the
hourly boundary export in blocks of records, so memory does not grow with the length of
the run.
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
    averaging_windows,
    check_record,
    layer_thickness,
    open_records,
    open_run,
    read_release_forcing,
    unusable,
    vtransform2_hc,
)

__all__ = ["budget_closure"]

MEQ_PER_MOL = 1000.0
#: how far a window edge may miss the next one, the release start or the restart
_TIME_TOLERANCE = np.timedelta64(1, "s")
#: the export records loaded at once: a day of hourly averages
_EXPORT_BLOCK = 24
#: each boundary's export variable and the dimension it runs along
_SIDES = {
    "ALK_add_east": "eta_rho",
    "ALK_add_west": "eta_rho",
    "ALK_add_north": "xi_rho",
    "ALK_add_south": "xi_rho",
}
_TRACERS = ("ALK", "ALK_ALT_CO2")


def _iso(t: np.datetime64) -> str:
    return pd.Timestamp(t).isoformat()


def _require_dims(
    source: str, name: str, da: xr.DataArray, dims: tuple[str, ...]
) -> None:
    """Raise unless ``da``, the source's ``name``, has exactly ``dims``."""
    if da.dims != dims:
        raise ValueError(
            f"source {source!r}: {name!r} has dimensions {da.dims}, not {dims}"
        )


def _coverage_fault(
    stream: str,
    starts: np.ndarray,
    ends: np.ndarray,
    t_on: np.datetime64,
    t: np.datetime64,
) -> str:
    """Return why the windows do not run unbroken from ``t_on`` to ``t``, else ``""``."""
    if not len(starts):
        return (
            f"{stream}: no averaging window begins at or after the release start "
            f"{_iso(t_on)}"
        )
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    if starts[0] - t_on > _TIME_TOLERANCE:
        return (
            f"{stream}: the first window after the release start {_iso(t_on)} begins at "
            f"{_iso(starts[0])}: a file may be missing, or the release starts inside a "
            "window"
        )
    gaps = starts[1:] - ends[:-1]
    if (np.abs(gaps) > _TIME_TOLERANCE).any():
        i = int(np.argmax(np.abs(gaps)))
        kind, why = "gap", "a file may be missing"
        if gaps[i] < np.timedelta64(0, "s"):
            kind, why = "overlap", "a file may be there twice"
        return (
            f"{stream}: the largest {kind}, {abs(gaps[i]) / np.timedelta64(1, 's'):.0f} s, "
            f"is between a window that ends at {_iso(ends[i])} and the next, which begins "
            f"at {_iso(starts[i + 1])}: {why}"
        )
    if ends[-1] - t > _TIME_TOLERANCE:
        return (
            f"{stream}: the windows run to {_iso(ends[-1])}, past the last restart at "
            f"{_iso(t)}: a restart file may be missing or unreadable, or the run has "
            "written output since its last restart"
        )
    if t - ends[-1] > _TIME_TOLERANCE:
        return (
            f"{stream}: the last window ends at {_iso(ends[-1])}, before the last "
            f"restart at {_iso(t)}: a file may be missing"
        )
    return ""


def _covering(
    stream: str,
    windows: tuple[np.ndarray, np.ndarray],
    t_on: np.datetime64,
    t: np.datetime64,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return the records to sum, their lengths in seconds and any coverage fault.

    Every window since the release start is used, also one past the restart: that is a
    fault, since the restart is then not the run's last state.
    """
    starts, ends = windows
    used = np.flatnonzero(starts >= t_on - _TIME_TOLERANCE)
    fault = _coverage_fault(stream, starts[used], ends[used], t_on, t)
    seconds = (ends[used] - starts[used]) / np.timedelta64(1, "s")
    return used, seconds, fault


def _inventory(run: Run, record: int, hc: float) -> tuple[float, str]:
    """Return the excess alkalinity (meq) inside the outer rho ring, or why not."""
    ny, nx = run.wet.shape
    inner = (run.rows > 0) & (run.rows < ny - 1) & (run.cols > 0) & (run.cols < nx - 1)
    alk, alt = (run.read(name, record)[..., inner] for name in _TRACERS)
    zeta = run.read("zeta", record)[inner].astype("float64")
    h = np.asarray(run.ds["h"].values, dtype="float64")[run.wet][inner]
    area = np.asarray(run.ds[roms.AREA_COORD].values, dtype="float64")[run.wet][inner]
    dz = layer_thickness(run, h, zeta, hc)
    if alk.shape != dz.shape or alt.shape != dz.shape:
        raise ValueError(
            f"source {run.name!r}: ALK and ALK_ALT_CO2 have {alk.shape[0]} and "
            f"{alt.shape[0]} levels but the grid has {dz.shape[0]} layers"
        )
    bad = [
        name
        for name, x in (("ALK", alk), ("ALK_ALT_CO2", alt), ("zeta", zeta))
        if unusable(x).any()
    ]
    if bad:
        return np.nan, (
            f"{', '.join(bad)} not finite, or a fill, in a wet cell of the restart at "
            f"{run.when(record)}"
        )
    excess = alk.astype("float64") - alt.astype("float64")
    total = float((excess * dz * area).sum())
    if not np.isfinite(total):
        return np.nan, "the inventory is not finite: check h, pm and pn of the grid"
    return total, ""


def _dose(
    run: Run,
    windows: tuple[np.ndarray, np.ndarray],
    t_on: np.datetime64,
    t: np.datetime64,
) -> tuple[float, str]:
    """Return the alkalinity (meq) the model released from ``t_on`` to ``t``, or why not."""
    stream = f"the release diagnostics ({run.name!r})"
    used, seconds, fault = _covering(stream, windows, t_on, t)
    if fault:
        return np.nan, fault
    total = 0.0
    for i, length in zip(used, seconds, strict=True):
        x = run.read("ALK_source", int(i))
        if unusable(x).any():
            return np.nan, (
                "ALK_source is not finite, or is a fill, in a wet cell of the record "
                f"at {run.when(int(i))}"
            )
        total += float(x.sum(dtype="float64")) * float(length)
    return total, ""


def _open_export(source: str) -> tuple[xr.Dataset, str, list[str], tuple]:
    """Return the export's dataset, time dimension, sides present and windows."""
    ds, meta, tdim = open_records(source, records=_EXPORT_BLOCK)
    sides = [name for name in _SIDES if name in ds.variables]
    if not sides:
        raise ValueError(
            f"source {source!r} has no boundary export (none of {', '.join(_SIDES)})"
        )
    for name in sides:
        _require_dims(source, name, ds[name], (tdim, "s_rho", _SIDES[name]))
    windows = averaging_windows(
        source, ds, meta, "the export of a record is summed over its window"
    )
    return ds, tdim, sides, windows


def _export(
    source: str,
    ds: xr.Dataset,
    tdim: str,
    sides: list[str],
    windows: tuple[np.ndarray, np.ndarray],
    t_on: np.datetime64,
    t: np.datetime64,
) -> tuple[float, str]:
    """Return the alkalinity (meq) exported from ``t_on`` to ``t``, or why not."""
    stream = f"the boundary export ({source!r})"
    used, seconds, fault = _covering(stream, windows, t_on, t)
    if fault:
        return np.nan, fault
    fields = ds[sides].reset_coords(drop=True)
    total = 0.0
    for k in range(0, len(used), _EXPORT_BLOCK):
        block = fields.isel({tdim: used[k : k + _EXPORT_BLOCK]}).compute()
        for name in sides:
            x = block[name].values
            if unusable(x).any():
                first = int(np.flatnonzero(unusable(x).any(axis=(1, 2)))[0])
                return np.nan, (
                    f"{name} is not finite, or is a fill, in the record of the window "
                    f"that begins at {_iso(windows[0][used[k + first]])}"
                )
            rates = x.sum(axis=(1, 2), dtype="float64")
            total += float(rates @ seconds[k : k + _EXPORT_BLOCK])
    return total, ""


def budget_closure(
    restart: str, release: str, export: str, forcing: str | Path
) -> list[CheckRecord]:
    """Check that the alkalinity a CDR run released is all accounted for.

    At the time of the last restart record, the excess alkalinity still in the domain
    plus what has left through the open boundaries should equal what the model released.
    The inventory is ``(ALK - ALK_ALT_CO2)`` times layer thickness and cell area over
    the wet cells inside the outer rho ring, whose inner face is where the export is
    measured. The dose and the export are summed over the averaging windows from the
    release start (the first forcing time with an ALK rate above 0) on; they must run
    without a gap or an overlap to the restart, and end there.

    Parameters
    ----------
    restart
        Catalog source of the ``_rst`` restart files.
    release
        Catalog source of the ``_cdr`` output (``ALK_source``).
    export
        Catalog source of the ``_uscl`` output (``ALK_add_east``, ``_west``,
        ``_north``, ``_south``: those of the open boundaries).
    forcing
        Path of the CDR forcing file, read only for the release start.

    Returns
    -------
    list of CheckRecord
        ``cdr.budget_closure``, ``|(inventory + export) / dose - 1|`` with no level, so
        the limits file decides it, or ``unevaluated`` with the reason; then
        ``cdr.budget_inventory``, ``cdr.budget_export`` and ``cdr.budget_dose``,
        ``info`` records in mol, each present when it could be computed.
    """
    # every input is checked before the long reads
    rst = open_run(restart)
    for name in (*_TRACERS, "zeta"):
        levels = () if name == "zeta" else ("s_rho",)
        dims = (rst.tdim, *levels, "eta_rho", "xi_rho")
        _require_dims(restart, name, rst.variable(name), dims)
    for name in ("h", roms.AREA_COORD):
        if name not in rst.ds.variables:
            raise ValueError(
                f"source {restart!r} has no {name}, which the inventory needs (h, pm "
                "and pn of the grid file)"
            )
    hc = vtransform2_hc(rst, "the layer thicknesses are only built for Vtransform 2")
    cdr = open_run(release)
    source = cdr.variable("ALK_source")
    _require_dims(
        release, "ALK_source", source, (cdr.tdim, "s_rho", "eta_rho", "xi_rho")
    )
    release_windows = averaging_windows(
        release, cdr.ds, cdr.meta, "the dose of a record is summed over its window"
    )
    exp, exp_tdim, sides, export_windows = _open_export(export)
    times, rate = read_release_forcing(forcing)

    last = int(np.argmax(rst.steps))
    t = np.datetime64(rst.steps[last], "s")
    when = rst.when(last)
    inventory, fault = _inventory(rst, last, hc)
    faults = [fault]
    dose = exported = np.nan
    on = np.flatnonzero(rate > 0)
    if not on.size:
        faults.append("the forcing never releases alkalinity: nothing to close")
    elif times[on[0]] >= t:
        faults.append(
            f"the release starts at {_iso(times[on[0]])}, not before the restart at "
            f"{_iso(t)}: nothing to close"
        )
    else:
        t_on = times[on[0]]
        dose, fault = _dose(cdr, release_windows, t_on, t)
        if not fault and dose <= 0:
            fault = (
                f"the dose is {dose / MEQ_PER_MOL:.6g} mol although the forcing "
                "releases alkalinity: check ALK_source"
            )
        faults.append(fault)
        exported, fault = _export(export, exp, exp_tdim, sides, export_windows, t_on, t)
        faults.append(fault)

    reason = "; ".join(f for f in faults if f)
    quantity = "alkalinity budget"
    if reason:
        closure = check_record(
            rst,
            "cdr.budget_closure",
            quantity,
            reason,
            when=when,
            level=UNEVALUATED,
        )
    else:
        miss = abs((inventory + exported) / dose - 1)
        closure = check_record(
            rst,
            "cdr.budget_closure",
            quantity,
            f"inventory plus export differs from the dose by {miss:.3g} (relative)",
            value=miss,
            when=when,
        )
    records = [closure]
    for check_id, name, field, value, what in (
        (
            "cdr.budget_inventory",
            restart,
            "ALK - ALK_ALT_CO2",
            inventory,
            "excess alkalinity inside the outer rho ring",
        ),
        (
            "cdr.budget_export",
            export,
            "ALK_add",
            exported,
            "net alkalinity exported through the open boundaries since the release start",
        ),
        (
            "cdr.budget_dose",
            release,
            "ALK_source",
            dose,
            "alkalinity released since the release start",
        ),
    ):
        if np.isfinite(value):
            mol = value / MEQ_PER_MOL
            records.append(
                CheckRecord(
                    id=check_id,
                    source=name,
                    quantity=field,
                    message=f"{what}: {mol:.6g} mol",
                    value=mol,
                    when=when,
                    level="info",
                )
            )
    return records
