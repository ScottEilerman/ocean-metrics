r"""Budget check for a marine CDR (alkalinity release) run, for ``check:`` pages.

A suite's ``check:`` page calls ``ocean_metrics.budget_checks:budget_closure`` by name.
See "Budget check for a CDR run" in ``docs/guide/checks.md``.

The 3-D fields are read one record at a time (the restart's last record only), and the
hourly boundary export in blocks of records, so memory does not grow with the length of
the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import roms
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, CheckRecord
from ocean_metrics.run_reading import (
    Run,
    averaging_windows,
    check_record,
    layer_thickness,
    open_records,
    open_run,
    read_release_forcing,
    require_dims,
    unusable,
    unusable_cause,
    valid_times,
    vtransform2_hc,
)

__all__ = ["budget_closure"]

MEQ_PER_MOL = 1000.0
#: how far a window edge may miss the next one, the release start or the restart
_TIME_TOLERANCE = np.timedelta64(1, "s")
#: how far from the start of a month a monthly window may close: a model time step
_MONTH_TOLERANCE = np.timedelta64(3600, "s")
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


class _Problem(NamedTuple):
    """Why an amount could not be had, and the ``cause`` that gives its record."""

    message: str
    cause: str | None = None


def _worst(problems: list[_Problem]) -> _Problem | None:
    """Return the first problem that is a fault, else the first, else ``None``."""
    return min(problems, key=lambda p: p.cause != FAULT, default=None)


def _joint_cause(problems: list[_Problem]) -> str | None:
    """Return a fault's cause if there is one; not yet due only if that is all there is."""
    causes = {p.cause for p in problems}
    if FAULT in causes:
        return FAULT
    return NOT_DUE if causes == {NOT_DUE} else None


def _next_end(starts: np.ndarray, ends: np.ndarray, i: int) -> np.datetime64:
    """Return when the window after window ``i`` should end; they are in time order.

    The model averages over calendar months, or over one length of time from the start
    of the run. A run can start inside a month, so its neighbors tell whether a window
    that ends with a month is a month's. One with no neighbor is taken for a month's.
    The length can change where a run goes on: the shorter of this window's and the next
    one's counts.
    """
    month = (ends + _MONTH_TOLERANCE).astype("datetime64[M]")
    began = (starts + _MONTH_TOLERANCE).astype("datetime64[M]")
    past = ends - month
    monthly = (np.abs(past) < _MONTH_TOLERANCE) & (
        month - began == np.timedelta64(1, "M")
    )
    if monthly[max(i - 1, 0) : i + 2].all():
        # a model that closes its months a step early does so every time
        early = min(past[i], np.timedelta64(0, "s"))
        return (month[i] + np.timedelta64(1, "M")).astype(ends.dtype) + early
    return ends[i] + (ends - starts)[i : i + 2].min()


def _coverage_problem(
    stream: str,
    starts: np.ndarray,
    ends: np.ndarray,
    t_on: np.datetime64,
    t: np.datetime64,
) -> _Problem | None:
    """Return why the windows do not run unbroken from ``t_on`` to ``t``, if they do not.

    It is a fault where a file may be missing: a whole window could have ended in the
    time not covered, or the windows run past ``t`` (the last restart). The rest come
    from how the run is set up, and have no cause: a release, the last restart or the
    restart that a run continues from inside a window, and an overlap.
    """
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]

    def uncovered(i: int, until: np.datetime64) -> tuple[str, str | None]:
        """Say what the time from the end of window ``i`` to ``until`` may be."""
        if i < 0 or until >= _next_end(starts, ends, i) - _TIME_TOLERANCE:
            return "a file may be missing", FAULT
        return (
            "too short for a whole window: the run continues or ends inside one, or a "
            "file may be missing"
        ), None

    first = int(np.argmax(ends > t_on + _TIME_TOLERANCE))
    if ends[first] <= t_on + _TIME_TOLERANCE:
        why, cause = uncovered(len(ends) - 1, t)
        return _Problem(
            f"{stream}: no averaging window ends between the release start {_iso(t_on)} "
            f"and the last restart at {_iso(t)}: {why}",
            cause,
        )
    problems = []
    late = starts[first] - t_on
    if late > _TIME_TOLERANCE:
        why, cause = uncovered(first - 1, starts[first])
        if first == 0:
            why += ", or the run starts after the release"
        problems.append(
            _Problem(
                f"{stream}: the first window after the release start {_iso(t_on)} "
                f"begins at {_iso(starts[first])}: {why}",
                cause,
            )
        )
    elif late < -_TIME_TOLERANCE:
        problems.append(
            _Problem(
                f"{stream}: the release starts at {_iso(t_on)}, inside the window from "
                f"{_iso(starts[first])} to {_iso(ends[first])}"
            )
        )
    gaps = starts[first + 1 :] - ends[first:-1]
    found = []
    for i in np.flatnonzero(gaps > _TIME_TOLERANCE):
        k = first + int(i)
        why, cause = uncovered(k, starts[k + 1])
        found.append(("a gap", gaps[i], k, why, cause))
    if (-gaps > _TIME_TOLERANCE).any():
        i = int(np.argmin(gaps))
        found.append(
            ("an overlap", -gaps[i], first + i, "a file may be there twice", None)
        )
    found.sort(key=lambda f: f[1], reverse=True)
    for kind, size, k, why, cause in found:
        problems.append(
            _Problem(
                f"{stream}: {kind} of {size / np.timedelta64(1, 's'):.0f} s is "
                f"between a window that ends at {_iso(ends[k])} and the next, which "
                f"begins at {_iso(starts[k + 1])}: {why}",
                cause,
            )
        )
    if ends[-1] - t > _TIME_TOLERANCE:
        problems.append(
            _Problem(
                f"{stream}: the windows run to {_iso(ends[-1])}, past the last restart "
                f"at {_iso(t)}: a restart file may be missing or unreadable, or the run "
                "has written output since its last restart",
                FAULT,
            )
        )
    elif t - ends[-1] > _TIME_TOLERANCE:
        why, cause = uncovered(len(ends) - 1, t)
        problems.append(
            _Problem(
                f"{stream}: the last window ends at {_iso(ends[-1])}, before the last "
                f"restart at {_iso(t)}: {why}",
                cause,
            )
        )
    return _worst(problems)


def _covering(
    stream: str,
    windows: tuple[np.ndarray, np.ndarray],
    t_on: np.datetime64,
    t: np.datetime64,
) -> tuple[np.ndarray, np.ndarray, _Problem | None]:
    """Return the records to sum, their lengths in seconds and any coverage problem.

    Every window that ends after the release start is used, also one past the restart:
    that is a fault, since the restart is then not the run's last state.
    """
    starts, ends = windows
    used = np.flatnonzero(ends > t_on + _TIME_TOLERANCE)
    problem = _coverage_problem(stream, starts, ends, t_on, t)
    seconds = (ends[used] - starts[used]) / np.timedelta64(1, "s")
    return used, seconds, problem


def _inventory(run: Run, record: int, hc: float) -> tuple[float, _Problem | None]:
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
        return np.nan, _Problem(
            f"{', '.join(bad)} not finite, or a fill, in a wet cell of the restart at "
            f"{run.when(record)}",
            unusable_cause(alk, alt, zeta),
        )
    excess = alk.astype("float64") - alt.astype("float64")
    total = float((excess * dz * area).sum())
    if not np.isfinite(total):
        return np.nan, _Problem(
            "the inventory is not finite: check h, pm and pn of the grid",
            unusable_cause(h, area),
        )
    return total, None


def _release_stream(source: str) -> str:
    return f"the release diagnostics ({source!r})"


def _export_stream(source: str) -> str:
    return f"the boundary export ({source!r})"


def _dose(
    run: Run,
    windows: tuple[np.ndarray, np.ndarray],
    t_on: np.datetime64,
    t: np.datetime64,
) -> tuple[float, _Problem | None]:
    """Return the alkalinity (meq) the model released from ``t_on`` to ``t``, or why not."""
    used, seconds, problem = _covering(_release_stream(run.name), windows, t_on, t)
    if problem:
        return np.nan, problem
    total, bad = 0.0, []
    for i, length in zip(used, seconds, strict=True):
        x = run.read("ALK_source", int(i))
        if unusable(x).any():
            bad.append(
                _Problem(
                    "ALK_source is not finite, or is a fill, in a wet cell of the record "
                    f"at {run.when(int(i))}",
                    unusable_cause(x),
                )
            )
            if bad[-1].cause == FAULT:
                return np.nan, bad[-1]
        elif not bad:
            total += float(x.sum(dtype="float64")) * float(length)
    return (np.nan, bad[0]) if bad else (total, None)


def _open_export(source: str) -> tuple[xr.Dataset, str, list[str], tuple]:
    """Return the export's dataset, time dimension, sides present and windows."""
    ds, meta, tdim = open_records(source, records=_EXPORT_BLOCK)
    sides = [name for name in _SIDES if name in ds.variables]
    if not sides:
        raise ValueError(
            f"source {source!r} has no boundary export (none of {', '.join(_SIDES)})"
        )
    for name in sides:
        require_dims(source, name, ds[name], (tdim, "s_rho", _SIDES[name]))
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
) -> tuple[float, _Problem | None]:
    """Return the alkalinity (meq) exported from ``t_on`` to ``t``, or why not."""
    used, seconds, problem = _covering(_export_stream(source), windows, t_on, t)
    if problem:
        return np.nan, problem
    fields = ds[sides].reset_coords(drop=True)
    total, bad = 0.0, []
    for k in range(0, len(used), _EXPORT_BLOCK):
        block = fields.isel({tdim: used[k : k + _EXPORT_BLOCK]}).compute()
        for name in sides:
            x = block[name].values
            for i in np.flatnonzero(unusable(x).any(axis=(1, 2))):
                bad.append(
                    _Problem(
                        f"{name} is not finite, or is a fill, in the record of the "
                        f"window that begins at {_iso(windows[0][used[k + i]])}",
                        unusable_cause(x[i]),
                    )
                )
                if bad[-1].cause == FAULT:
                    return np.nan, bad[-1]
            if not bad:
                rates = x.sum(axis=(1, 2), dtype="float64")
                total += float(rates @ seconds[k : k + _EXPORT_BLOCK])
    return (np.nan, bad[0]) if bad else (total, None)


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
        ``info`` records in mol, each present when it could be computed. The cause of an
        ``unevaluated`` closure is ``fault`` when a file may be missing or a field of a
        record has no usable value, and ``not_due`` when the release starts at or after
        the last restart and nothing else is wrong. Raises on malformed input.
    """
    # every input is checked before the long reads
    rst = open_run(restart)
    for name in (*_TRACERS, "zeta"):
        levels = () if name == "zeta" else ("s_rho",)
        dims = (rst.tdim, *levels, "eta_rho", "xi_rho")
        require_dims(restart, name, rst.variable(name), dims)
    for name in ("h", roms.AREA_COORD):
        if name not in rst.ds.variables:
            raise ValueError(
                f"source {restart!r} has no {name}, which the inventory needs (h, pm "
                "and pn of the grid file)"
            )
    hc = vtransform2_hc(rst, "the layer thicknesses are only built for Vtransform 2")
    cdr = open_run(release)
    source = cdr.variable("ALK_source")
    require_dims(
        release, "ALK_source", source, (cdr.tdim, "s_rho", "eta_rho", "xi_rho")
    )
    release_windows = averaging_windows(
        release, cdr.ds, cdr.meta, "the dose of a record is summed over its window"
    )
    exp, exp_tdim, sides, export_windows = _open_export(export)
    times, rate = read_release_forcing(forcing)

    last = int(np.argmax(valid_times(rst)))
    t = np.datetime64(rst.steps[last], "s")
    when = rst.when(last)
    inventory, problem = _inventory(rst, last, hc)
    problems = [problem]
    dose = exported = np.nan
    on = np.flatnonzero(rate > 0)
    if on.size and times[on[0]] < t:
        t_on = times[on[0]]
        dose, problem = _dose(cdr, release_windows, t_on, t)
        if not problem and dose <= 0:
            problem = _Problem(
                f"the dose is {dose / MEQ_PER_MOL:.6g} mol although the forcing "
                "releases alkalinity: check ALK_source"
            )
        problems.append(problem)
        exported, problem = _export(
            export, exp, exp_tdim, sides, export_windows, t_on, t
        )
        problems.append(problem)
    else:
        if on.size:
            why = _Problem(
                f"the release starts at {_iso(times[on[0]])}, not before the restart at "
                f"{_iso(t)}: nothing to close yet",
                NOT_DUE,
            )
        else:
            why = _Problem("the forcing never releases alkalinity: nothing to close")
        problems.append(why)
        # with a file missing, the run may be further on than its files say
        for stream, (starts, ends) in (
            (_release_stream(release), release_windows),
            (_export_stream(export), export_windows),
        ):
            problems.append(_coverage_problem(stream, starts, ends, starts.min(), t))

    problems = [p for p in problems if p]
    quantity = "alkalinity budget"
    if problems:
        closure = check_record(
            rst,
            "cdr.budget_closure",
            quantity,
            "; ".join(p.message for p in problems),
            when=when,
            level=UNEVALUATED,
            cause=_joint_cause(problems),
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
