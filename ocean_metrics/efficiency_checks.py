"""The efficiency of an explicit release, and the difference between two efficiencies.

A run with MARBL can carry one *explicit* release: it adds to the model's own ``ALK`` or
``DIC``, and the twins ``ALK_ALT_CO2`` and ``DIC_ALT_CO2`` go on without it.
``FG_CO2 - FG_ALT_CO2`` is then the CO2 flux that the release caused, as ``FG_CDR_*`` is
for a CDR-Lite tracer, so the two efficiencies can be laid side by side.

* :func:`explicit_efficiency` writes the table of
  :func:`ocean_metrics.cdr_lite.release_efficiency` for the explicit release, for a
  suite's ``check:`` page.
* :func:`difference` compares two such tables at the ends of the months.
* :func:`calcite_closure` asks whether what the release's budget lacks is calcite buried
  at the sea floor: twice as much alkalinity as DIC.

Both fluxes are in mmol/m^2/s and positive into the ocean: roms-marbl-gpu writes them to
``_cdr`` files itself (``src/host/cdr_out.F90``) and to ``_bgc_dia_avg`` files with
MARBL's unit of a concentration flux (``src/host/bgc_out.F90``; MARBL runs in mks), and
the flux is the piston velocity times CO2* of the air less CO2* of the sea
(``src/device/marbl_sflux.F90``). See "Against an explicit release" in
``docs/guide/cdr-lite.md``.

The inventory way reads the restarts and the ``_uscl`` files instead, with the pieces of
:mod:`ocean_metrics.cdr_lite_budget`.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import cdr_lite, cdr_lite_budget
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
)
from ocean_metrics.run_reading import unusable

__all__ = ["calcite_closure", "difference", "explicit_efficiency"]

_WAYS = ("flux", "inventory")
_STREAMS = ("bgc_dia_avg", "cdr")
_FLUXES = ("FG_CO2", "FG_ALT_CO2")
_UNITS = "mmol/m^2/s"

#: What an explicit release adds to, and the twins it must leave alone.
_CARRIERS = ("ALK", "DIC")
_TWINS = ("ALK_ALT_CO2", "DIC_ALT_CO2")

_TITLE = "Explicit release efficiency"

_TWINS_TAKEN = (
    "the twins are taken to have been equal at the release's start: there is no "
    "restart at or before it"
)
_NO_USCL = "what left the domain is not counted: there are no _uscl files"
_UNKNOWN_EXPORT = "there is no _uscl file, and what left the domain is not known"

#: Two release places are one within this, in degrees and in m.
_PLACE_DEGREES = 0.01
_DEPTH_M = 0.01

_SECOND = np.timedelta64(1, "s")

# what :func:`ocean_metrics.cdr_lite._uptake` says of the windows marked here
_ABSENT = (
    "FG_CO2 and FG_ALT_CO2 are equal in every cell of the window that starts at {begin}, "
    "after the release began: the release is not in this run"
)
_NOT_WRITTEN = (
    "FG_CO2 or FG_ALT_CO2 is 0 everywhere in the window that starts at {begin}: the "
    "record was not written"
)
_EARLY = (
    "FG_CO2 and FG_ALT_CO2 differ in the window that starts at {begin}, before the "
    "release begins at {start}: another release is in this run, or the twins did not "
    "start equal"
)


# -- the release --------------------------------------------------------------------------


def _read_release(
    forcing: str | Path, scanned: list
) -> tuple[np.ndarray, cdr_lite._Release]:
    """Return the forcing's record times and what it adds to ``ALK`` and ``DIC``.

    The release points of CDR-Lite tracers are left alone.
    """
    times, read = cdr_lite._read_release_file(forcing, scanned, lite=False)
    rates = {
        name: read.flux[:, read.tracers.index(name), :]
        if name in read.tracers
        else np.zeros((len(times), read.flux.shape[2]))
        for name in (*_CARRIERS, *_TWINS)
    }
    alk, dic = rates["ALK"], rates["DIC"]
    feeding, names = cdr_lite._feeding(read.names, alk, dic)
    fed = [name for name in _CARRIERS if (rates[name] != 0).any()]
    twins = [name for name in _TWINS if (rates[name] != 0).any()]
    problem, cause = "", None
    if not all(np.isfinite(rate).all() for rate in rates.values()):
        problem, cause = "its release rate is not finite at some time", FAULT
    elif twins:
        problem = (
            f"the forcing adds to {' and '.join(twins)}, which must go on without the "
            "release"
        )
    elif not feeding.size:
        problem = "the forcing adds nothing to ALK or DIC"
    elif len(names) > 1:
        problem = (
            f"{len(names)} releases of different names go into ALK or DIC "
            f"({', '.join(names[:3])}{', ...' if len(names) > 3 else ''}): their fluxes "
            "cannot be told apart"
        )
    elif read.names is None and feeding.size > 1:
        problem = (
            f"{feeding.size} release points add to ALK or DIC, and the forcing has no "
            "release_name to say whether they are one release"
        )
    elif not alk.sum(axis=1).any() and not dic.sum(axis=1).any():
        problem = (
            "the rates of the release's points add up to 0 in ALK and DIC at every time"
        )
    return times, cdr_lite._Release(
        name=" + ".join(names) or "+".join(fed) or "(none)",
        kind="dor" if "ALK" not in fed else "mixed" if "DIC" in fed else "oae",
        alk="ALK" if "ALK" in fed else None,
        dic="DIC",
        alk_rate=alk.sum(axis=1),
        dic_rate=dic.sum(axis=1),
        problem=problem,
        cause=cause,
        fed=bool(feeding.size),
        **cdr_lite._release_place(read, feeding),
    )


def _what_was_read(files: str | Path | Sequence[str | Path], n: int) -> str:
    """Return the table's ``files`` attribute: what was named, and how many files."""
    return f"{cdr_lite._name_files(files)} ({n} files read)"


# -- the fluxes ---------------------------------------------------------------------------


def _read_fluxes(
    scanned: list, cells: cdr_lite._Grid
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each window's flux of the release (mol/s), and what its cells show.

    ``total`` is NaN where either flux is not finite, or is a fill, in an ocean cell
    inside the outer ring. ``blank`` marks the windows in which one of the two is 0 in
    every such cell, and ``same`` those in which they are equal in every one.
    """
    area = cells.area[cells.inside]
    n = sum(len(f.begin) for f in scanned)
    total = np.full(n, np.nan)
    blank, same = np.zeros(n, bool), np.zeros(n, bool)
    record = 0
    for file in scanned:
        if missing := [v for v in _FLUXES if v not in file.variables]:
            raise ValueError(f"{file.path.name} has no {' or '.join(missing)}")
        with cdr_lite._open(file.path, "output file") as ds:
            for name in _FLUXES:
                units = str(ds[name].attrs.get("units", "")).strip()
                if units != _UNITS:
                    raise ValueError(
                        f"{file.path.name}: {name} is in {units!r}, not {_UNITS!r}"
                    )
            for i in range(len(file.begin)):
                co2, alt = (
                    np.asarray(ds[v].isel(time=i).values)[cells.inside].astype(
                        "float64"
                    )
                    for v in _FLUXES
                )
                blank[record] = not co2.any() or not alt.any()
                same[record] = np.array_equal(co2, alt)
                if not (unusable(co2).any() or unusable(alt).any()):
                    total[record] = float((co2 - alt) @ area) * 1e-3  # mmol to mol
                record += 1
    return total, blank, same


def _flux_uptake(
    total: np.ndarray,
    blank: np.ndarray,
    same: np.ndarray,
    begin: np.ndarray,
    end: np.ndarray,
    start: np.datetime64,
) -> tuple[np.ndarray, str, str | None]:
    """Return the cumulative uptake, why it is not known, and the cause."""
    first = int(np.searchsorted(end, start, side="right"))
    if blank[:first].any():
        k = int(np.argmax(blank[:first]))
        lost = np.full(len(total), np.nan)
        return lost, _NOT_WRITTEN.format(begin=begin[k]), FAULT
    marks = (
        (same & (begin > start + cdr_lite._JOIN), _ABSENT),
        (blank, _NOT_WRITTEN),
    )
    return cdr_lite._uptake(
        total,
        begin,
        end,
        start,
        marks,
        False,
        early=~same | np.isnan(total),
        early_text=_EARLY,
    )


# -- the efficiency -----------------------------------------------------------------------


def _flux_table(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    stream: str,
    time_interpolation: bool,
) -> tuple[xr.Dataset, list[str | None]]:
    cells = cdr_lite._read_grid(grid)
    scanned = cdr_lite._scan_all(cdr_lite._find(files, stream), cells.wet.shape)
    begin, end = cdr_lite._window_times(
        scanned, f"averaged output (the _{stream} stream written as averages)"
    )
    times, release = _read_release(forcing, scanned)
    cdr_lite._check_covers(forcing, times, begin, end)
    total, blank, same = _read_fluxes(scanned, cells)

    n = len(begin)
    data = {name: np.full((1, n), np.nan) for name in cdr_lite._VARIABLES}
    starts = np.full(1, np.datetime64("NaT", "s"))
    ends = starts.copy()
    problem, cause = release.problem, release.cause
    if not problem:
        seconds, window_end = ((t - times[0]) / _SECOND for t in (times, end))
        starts[0], ends[0], alk, dic = cdr_lite._timing(
            release, times, seconds, time_interpolation
        )
        uptake, problem, cause = _flux_uptake(total, blank, same, begin, end, starts[0])
        out = {name: values[0] for name, values in data.items()}
        out["days_since_start"][:] = (end - starts[0]) / cdr_lite._DAY
        cdr_lite._fill_efficiency(
            out, uptake, alk.total(window_end), 0 - dic.total(window_end)
        )
    table = cdr_lite._dataset(
        data,
        [release],
        [problem],
        starts,
        ends,
        begin,
        end,
        _TITLE,
        forcing,
        grid,
        time_interpolation,
    )
    table.attrs |= {"way": "flux", "stream": stream}
    table.attrs["files"] = _what_was_read(files, len(scanned))
    return table, [cause]


# -- the inventory way --------------------------------------------------------------------


def _from_start(begin: np.ndarray, end: np.ndarray, start: np.datetime64) -> Any:
    """Return from when the windows count: one that ``start`` falls in counts whole."""
    around = (begin < start) & (end > start)
    return begin[around].min() if around.any() else start


def _not_in_run(
    held: _Difference, name: str, t: np.datetime64, start: np.datetime64, dt: float
) -> str:
    """Say that the release is not in the run, if the twins are still equal at ``t``.

    Within one time step of ``start`` they may be.
    """
    if not held.equal or t <= start + np.timedelta64(round(dt * 1000), "ms"):
        return ""
    return (
        f"{name} and {name}_ALT_CO2 are equal in every cell at {t}, after the release "
        "began: the release is not in this run"
    )


@dataclass(frozen=True)
class _Difference:
    """What the domain holds of a tracer less its twin in one restart record, in mol.

    ``equal`` is whether the two are the same in every ocean cell inside the outer ring.
    """

    value: float = np.nan
    equal: bool = False
    problem: str = ""


def _read_difference(
    found: tuple[Any, int, str],
    cells: cdr_lite._Grid,
    column: cdr_lite_budget._Column,
    carrier: str = "DIC",
) -> _Difference:
    """Return ``carrier`` less its twin, over the domain, in one restart record."""
    file, record, broken = found
    at = f"the restart {file.path.name} at {file.end[record]}"
    if broken:
        return _Difference(problem=broken)
    names = (carrier, f"{carrier}_ALT_CO2")
    both = " or ".join(names)
    if missing := [name for name in names if name not in file.variables]:
        return _Difference(problem=f"{at} has no {' or '.join(missing)}")
    try:
        with cdr_lite._open(file.path, "restart file") as ds:
            volume = cdr_lite_budget._volumes(ds, file, record, cells, column)
            own, alt = (
                cdr_lite_budget._layers(ds, name, record, cells, len(volume))
                for name in names
            )
    except (OSError, RuntimeError, ValueError) as exc:
        return _Difference(problem=f"{at} cannot be read: {exc}")
    total, equal = 0.0, True
    for one, two, size in zip(own, alt, volume, strict=True):
        if unusable(one).any() or unusable(two).any():
            return _Difference(problem=f"{at}: {both} is not finite in an ocean cell")
        # cell by cell: the two totals are far larger than their difference
        less = one.astype("float64") - two.astype("float64")
        total += float(np.dot(less, size))
        equal = equal and not less.any()
    if not own.any() or not alt.any():
        return _Difference(problem=f"{at}: {both} is 0 everywhere: it was not written")
    return _Difference(total * 1e-3, equal)


def _shared_time(restarts: list) -> str:
    """Return which two restart files hold one time, or ``""``."""
    held = sorted((t, str(f.path)) for f in restarts for t in f.end)
    for (before, one), (t, two) in itertools.pairwise(held):
        if one != two and t - before <= cdr_lite._JOIN:
            return (
                f"the restarts {one} and {two} both hold the time {t}, and which is "
                "the run's cannot be told"
            )
    return ""


class _Export:
    """What has left the domain of ``carrier`` less its twin, from ``_uscl``."""

    def __init__(
        self,
        scanned: list,
        start: np.datetime64,
        final: np.datetime64,
        carrier: str = "DIC",
        read: tuple | None = None,  # ``_read_export``'s, for more than one carrier
    ):
        self.start, self.carrier = start, carrier
        self.windows = None
        if not scanned:
            return
        # upscale_out.F90 writes <carrier>_add_<side> as the tracer less its twin
        self.windows, opened = read or cdr_lite_budget._read_export(
            scanned, lambda name: name == carrier
        )
        if carrier not in self.windows.totals:
            raise ValueError(f"no _uscl file has {carrier}_add_<side>")
        if uneven := cdr_lite_budget._uneven_sides(opened, start, final):
            raise ValueError("; ".join(uneven))

    def until(self, t: np.datetime64) -> tuple[float, str]:
        """Return the mol that left from the release's start to ``t``, or why not."""
        windows = self.windows
        if windows is None:
            return 0.0, ""
        # a window that the release begins in counts whole: nothing left before it did
        since = _from_start(windows.begin, windows.end, self.start)
        picked, gap = windows.between(since, t)
        if gap:
            return np.nan, gap
        values = windows.totals[self.carrier]
        if (bad := picked[np.isnan(values[picked])]).size:
            why = windows.why.get(int(bad[0]), "")
            return np.nan, (
                f"the _uscl record of the window that starts at {windows.begin[bad[0]]} "
                "lacks a side, is not finite or was not written"
                + (f": {why}" if why else "")
            )
        return float(values[picked] @ windows.seconds[picked]), ""


@dataclass(frozen=True)
class _Chain:
    """A run's restarts and ``_uscl`` files, its grid, and its explicit release."""

    streams: dict[str, list[Path]]
    cells: cdr_lite._Grid
    column: cdr_lite_budget._Column
    restarts: list
    uscl: list
    times: np.ndarray
    release: cdr_lite._Release  # its problem and cause are the run's
    start: np.datetime64
    end_of_release: np.datetime64
    alk: cdr_lite._Schedule | None
    dic: cdr_lite._Schedule | None
    #: ``_restart_times``: the restarts to judge, and every restart record
    ends: dict
    records: dict
    unbegun: bool  # no restart is after the release's start


def _read_chain(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    time_interpolation: bool,
    dt: float,
    more: tuple[str, ...] = (),
) -> _Chain:
    """Return what the inventory of a run needs; ``more`` are other streams to find."""
    cells = cdr_lite._read_grid(grid)
    column = cdr_lite_budget._read_column(grid, cells)
    streams = cdr_lite_budget._streams(files, ("rst", "uscl", *more))
    if not streams["rst"]:
        raise ValueError("there is no restart file (_rst)")
    restarts = cdr_lite._scan_all(streams["rst"], cells.wet.shape)
    if shared := _shared_time(restarts):
        raise ValueError(shared)
    uscl = sorted(
        (cdr_lite._scan(p, cells.wet.shape, lines=True) for p in streams["uscl"]),
        key=lambda f: (f.begin[0], f.end[-1]),
    )
    times, release = _read_release(forcing, [*restarts, *uscl])
    seconds = (times - times[0]) / _SECOND
    start = end_of_release = np.datetime64("NaT", "s")
    alk = dic = None
    if not release.problem:
        start, end_of_release, alk, dic = cdr_lite._timing(
            release, times, seconds, time_interpolation
        )
        if time_interpolation and release.dic_rate.any():
            release = replace(
                release,
                problem="the release adds DIC, and what the model added of it is known "
                "only where each forcing record holds until the next",
            )
    # without a release to evaluate, the rows are all the restart times
    after = restarts[0].begin[0] - _SECOND * 2 if np.isnat(start) else start
    ends, records = cdr_lite_budget._restart_times(restarts, after, dt)
    # a release that has not begun by the last restart has a row for each of them
    unbegun = not ends and not np.isnat(start)
    if unbegun:
        if uscl and (reach := max(f.end[-1] for f in uscl)) > start + cdr_lite._JOIN:
            raise ValueError(
                f"the _uscl files reach {reach}, and there is no restart after the "
                f"release's start, {start}"
            )
        ends, _ = cdr_lite_budget._restart_times(
            restarts, restarts[0].begin[0] - _SECOND * 2, dt
        )
    rows = list(ends)
    if not np.isnat(start) and times[-1] < rows[-1] - cdr_lite._JOIN:
        raise ValueError(
            f"forcing {str(forcing)!r} covers {times[0]} to {times[-1]}, not all of "
            f"{start} to {rows[-1]}"
        )

    return _Chain(
        streams=streams,
        cells=cells,
        column=column,
        restarts=restarts,
        uscl=uscl,
        times=times,
        release=release,
        start=start,
        end_of_release=end_of_release,
        alk=alk,
        dic=dic,
        ends=ends,
        records=records,
        unbegun=unbegun,
    )


def _twins_at_start(chain: _Chain) -> tuple[list[str], np.datetime64 | None]:
    """Return why the twins were not equal at the release's start, and when seen.

    The time is that of the last restart at or before the start; ``None`` without one.
    """
    start, records = chain.start, chain.records
    lost: list[str] = []
    if not (before := [t for t in records if t <= start + cdr_lite._JOIN]):
        return lost, None
    last = max(before)
    for name in _CARRIERS:  # another release may have changed one alone so far
        first = _read_difference(records[last], chain.cells, chain.column, name)
        if first.problem:
            lost.append(first.problem)
        elif not first.equal:
            lost.append(
                f"{name} and {name}_ALT_CO2: they differ at {last}, before the "
                "release begins: another release is in this run, or the twins "
                "did not start equal"
            )
    return lost, last


def _inventory_table(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    time_interpolation: bool,
    dt: float,
) -> tuple[xr.Dataset, list[str | None], str]:
    """Return the table by the inventory way, its cause, and what the message adds."""
    chain = _read_chain(files, grid, forcing, time_interpolation, dt)
    cells, column = chain.cells, chain.column
    restarts, uscl = chain.restarts, chain.uscl
    times, release = chain.times, chain.release
    problem, cause = release.problem, release.cause
    start, end_of_release = chain.start, chain.end_of_release
    alk, dic, ends = chain.alk, chain.dic, chain.ends
    unbegun, rows = chain.unbegun, list(ends)

    n = len(rows)
    data = {name: np.full((1, n), np.nan) for name in cdr_lite._VARIABLES}
    out = {name: values[0] for name, values in data.items()}
    said = ["way: inventory"]
    if not uscl:
        said.append(_NO_USCL)
    twins = _TWINS_TAKEN
    if not problem:
        clock = cdr_lite_budget._Clock.make(times, rows[0], dt)
        # a release can only be told apart if the twins were equal when it began
        lost, seen = _twins_at_start(chain)
        if seen is None:
            said.append(twins)
        else:
            twins = f"the twins are equal in the restart at {seen}"
        proven = not lost
        days = (np.array(rows) - start) / cdr_lite._DAY
        out["days_since_start"][:] = np.minimum(days, 0) if unbegun else days
        since = np.array([(t - times[0]) / _SECOND for t in rows])
        added, removed = alk.total(since), 0 - dic.total(since)
        uptake = np.full(n, 0.0 if unbegun else np.nan)
        if not unbegun:
            export = _Export(uscl, start, rows[-1])
            for i, t in enumerate(rows):
                now = _read_difference(ends[t], cells, column)
                left, gap = export.until(t)
                why = [now.problem, gap, _not_in_run(now, "DIC", t, start, dt)]
                if why := [w for w in why if w]:
                    lost += why
                    continue
                dosed = clock.total(release.dic_rate, clock.seconds(t))
                uptake[i] = now.value + left - dosed
                out["dic_in_domain"][i] = now.value
                if uscl:
                    out["dic_left"][i] = left
        if not proven:
            uptake[:] = np.nan
        cdr_lite._fill_efficiency(out, uptake, added, removed)
        if lost:
            problem, cause = lost[0], FAULT
    table = cdr_lite._dataset(
        data,
        [release],
        [problem],
        np.array([start]),
        np.array([end_of_release]),
        np.full(n, np.datetime64("NaT", "s")),
        np.array(rows),
        _TITLE,
        forcing,
        grid,
        time_interpolation,
    )
    table["time"].attrs["long_name"] = "restart time"
    table["dic_in_domain"].attrs["long_name"] = "DIC - DIC_ALT_CO2 in the domain"
    table["dic_left"].attrs["long_name"] = (
        "DIC - DIC_ALT_CO2 that left the domain since the release began, from _uscl"
    )
    table.attrs |= {
        "way": "inventory",
        "export": "from the _uscl files" if uscl else "not counted: no _uscl files",
        "twins_at_start": twins,
        "files": _what_was_read(files, len(restarts) + len(uscl)),
    }
    return table, [cause], "; ".join(said)


def explicit_efficiency(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    output: str | Path,
    *,
    way: str = "flux",
    stream: str = "bgc_dia_avg",
    time_interpolation: bool = False,
    time_step: float | None = None,
) -> list[CheckRecord]:
    """Write the efficiency table of a run's explicit release, and report its value.

    For a suite's ``check:`` page.

    Parameters
    ----------
    files
        The run's output: a file, a folder, a glob pattern, or a list of them (the
        segments of a chain). For ``way="flux"``, averaged output with ``FG_CO2`` and
        ``FG_ALT_CO2``; for ``way="inventory"``, the restarts (``_rst``) and, to count
        what left the domain, the boundary fluxes (``_uscl``).
    grid
        The run's ROMS grid file (``pm``, ``pn``, ``mask_rho``; for the inventory way
        also ``h``, ``sigma_w``, ``Cs_w`` and ``hc``).
    forcing
        The run's CDR forcing file. The release is what it adds to ``ALK`` and ``DIC``;
        the release points of CDR-Lite tracers in it are left alone.
    output
        Absolute path of the table, without a suffix, as for
        :func:`ocean_metrics.cdr_lite.efficiency`: ``<output>.nc`` and ``<output>.csv``.
    way
        ``"flux"``: the uptake is the sum of ``(FG_CO2 - FG_ALT_CO2)`` over the ocean
        inside the outer ring and over the windows. ``"inventory"``: at each restart
        time, what the domain holds of ``DIC - DIC_ALT_CO2``, plus what left, less the
        DIC added. The two must be equal in the last restart at or before the release's
        start; without one among ``files`` they are taken to have been.
    stream
        For ``way="flux"``, which files hold the two fluxes: ``"bgc_dia_avg"`` or
        ``"cdr"``.
    time_interpolation
        Whether the run interpolated the forcing in time
        (``cdr_time_interpolation``).
    time_step
        The model's time step in seconds, as
        :func:`ocean_metrics.cdr_lite_budget.closure` takes it: needed for
        ``way="inventory"``, and not read otherwise.

    Returns
    -------
    list of CheckRecord
        One ``cdr.explicit_efficiency``: the efficiency at the end of the output, at
        level ``info`` unless a limits file has an entry for it. A release that has not
        begun by then has an ``info`` record with no value. What cannot be evaluated is
        ``unevaluated``, with the cause ``fault`` for files that are missing, damaged or
        do not fit the run, and no cause where the forcing has no release of its own to
        evaluate. The table and every message say which way was taken.

    Raises
    ------
    ValueError
        If ``way`` or ``stream`` is not one of the above, or the inventory way has no
        usable ``time_step``. A file that cannot be used does not raise.
    """
    # first, so that a wrong argument leaves no earlier table to be read as its result
    refused = None
    try:
        paths = cdr_lite._table_paths(output)
        cdr_lite._remove_table(*paths, _TITLE)
    except (OSError, ValueError) as exc:
        refused = exc
    if way not in _WAYS:
        raise ValueError(f"way must be one of {list(_WAYS)}, not {way!r}")
    if stream not in _STREAMS:
        raise ValueError(f"stream must be one of {list(_STREAMS)}, not {stream!r}")
    dt = np.nan
    if way == "inventory":
        dt = cdr_lite_budget._step_seconds(time_step)
        if np.isnan(dt):
            raise ValueError(
                f"time_step: the inventory way needs seconds above 0, not {time_step!r}"
            )

    source = cdr_lite._name_files(files)
    how = f"way: flux, from the _{stream} files" if way == "flux" else f"way: {way}"

    def record(quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id="cdr.explicit_efficiency",
            source=source,
            quantity=quantity,
            message=f"{message} ({how})",
            **fields,
        )

    try:
        if refused:
            raise refused
        if way == "flux":
            table, causes = _flux_table(
                files, grid, forcing, stream, time_interpolation=time_interpolation
            )
        else:
            table, causes, how = _inventory_table(
                files, grid, forcing, time_interpolation, dt
            )
        cdr_lite._write_table(table, *paths)
    except (OSError, ValueError) as exc:
        message = f"could not evaluate: {exc}"
        return [record("(all)", message, level=UNEVALUATED, cause=FAULT)]
    return cdr_lite._release_records(table, causes, record)


# -- the calcite closure ------------------------------------------------------------------


def calcite_closure(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    *,
    stream: str = "bgc_dia_avg",
    time_step: float,
    time_interpolation: bool = False,
) -> list[CheckRecord]:
    """Check whether what an explicit release's budget lacks is calcite, buried.

    For a suite's ``check:`` page. With the omega option of its
    ``caco3_bury_thres_opt``, MARBL buries calcite that reaches the sea floor in water
    above a saturation (it has a fixed-depth option too). A release changes the
    saturation, so the release's run and its twin bury different amounts. Each mol of
    calcite takes 2 mol of alkalinity and 1 mol of DIC. At the time of each restart
    after the release's start, in mol from the start to then, over the ocean inside the
    outer ring::

        alk_short = ALK added - (ALK - ALK_ALT_CO2 in the domain) - (what left of it)
        dic_short = DIC added + (FG_CO2 - FG_ALT_CO2) - (DIC - DIC_ALT_CO2 in the domain)
                    - (what left of it)

    Parameters
    ----------
    files
        The run's output, as :func:`explicit_efficiency` takes it: the restarts
        (``_rst``), the files of ``stream``, and the boundary fluxes (``_uscl``).
    grid, forcing, time_step, time_interpolation
        As for :func:`explicit_efficiency`.
    stream
        Which files hold ``FG_CO2`` and ``FG_ALT_CO2``: ``"bgc_dia_avg"`` or
        ``"cdr"``.

    Returns
    -------
    list of CheckRecord
        For each restart after the release's start, ``cdr.calcite_closure``,
        ``|dic_short - alk_short / 2|`` over the larger of the ``|ALK added|`` and
        ``|DIC added|`` by then, with no level: the limits file decides. Then
        ``cdr.calcite_closure.alkalinity`` and ``cdr.calcite_closure.carbon``, ``info``
        records of each shortfall in mol, positive when the budget lacks it, each
        present when it could be computed. What cannot be judged is ``unevaluated``,
        with the cause ``fault``, or with none where the files are sound and the forcing
        has no release of its own to judge. Without any ``_uscl`` file no restart is
        judged. Flux or ``_uscl`` windows that run past the last restart add an
        ``unevaluated`` record, ``fault``, at the time they reach. Without a restart after the start
        there is one record, ``not_due`` if the files show that the run has not got
        there.

    Raises
    ------
    ValueError
        If ``stream`` is not one of the above, or ``time_step`` is not usable. A file
        that cannot be used does not raise.
    """
    if stream not in _STREAMS:
        raise ValueError(f"stream must be one of {list(_STREAMS)}, not {stream!r}")
    dt = cdr_lite_budget._step_seconds(time_step)
    if np.isnan(dt):
        raise ValueError(f"time_step: give seconds above 0, not {time_step!r}")
    source = cdr_lite._name_files(files)

    def record(quantity: str, message: str, part: str = "", **fields: Any):
        return CheckRecord(
            id=f"cdr.calcite_closure{part}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    def unknown(quantity: str, why: str, cause: str | None, **fields: Any):
        message = f"could not evaluate: {why}"
        return record(quantity, message, level=UNEVALUATED, cause=cause, **fields)

    try:
        chain = _read_chain(
            files, grid, forcing, time_interpolation, dt, more=(stream,)
        )
    except (OSError, ValueError) as exc:
        return [unknown("(all)", str(exc), FAULT)]
    release, start, rows = chain.release, chain.start, list(chain.ends)
    if release.problem:
        return [unknown(release.name, release.problem, release.cause)]
    lost, seen = _twins_at_start(chain)
    if lost:
        return [unknown(release.name, "; ".join(lost), FAULT)]

    # the fluxes: without them there is still the alkalinity
    flux_problem = ""
    try:
        if not (found := chain.streams[stream]):
            raise ValueError(f"there is no _{stream} file")
        scanned = cdr_lite._scan_all(found, chain.cells.wet.shape)
        if snapshots := [f.path.name for f in scanned if not f.averaged]:
            raise ValueError(f"{snapshots[0]} holds instantaneous records, not means")
        if {f.epoch for f in scanned} != {f.epoch for f in chain.restarts}:
            raise ValueError(
                f"the _{stream} files and the restarts count their time from different "
                "dates"
            )
        windows = cdr_lite_budget._Windows(
            f"_{stream}", *cdr_lite_budget._empty(scanned), {}, {}
        )
        total, blank, same = _read_fluxes(scanned, chain.cells)
        uptake, lost_from, _ = _flux_uptake(
            total, blank, same, windows.begin, windows.end, start
        )
    except (OSError, ValueError) as exc:
        windows, flux_problem = None, str(exc)

    if chain.unbegun:
        why = f"there is no restart after the release's start, {start}"
        if flux_problem:
            return [unknown(release.name, f"{why}; {flux_problem}", FAULT)]
        if (reach := windows.end.max()) > start + cdr_lite._JOIN:
            why += f", and the _{stream} files reach {reach}"
            return [unknown(release.name, why, FAULT)]
        return [unknown(release.name, why, NOT_DUE)]

    try:
        if not chain.uscl:
            raise ValueError(_UNKNOWN_EXPORT)
        read = cdr_lite_budget._read_export(chain.uscl, lambda n: n in _CARRIERS)
    except (OSError, ValueError) as exc:
        exports = dict.fromkeys(_CARRIERS, (None, str(exc)))
    else:
        exports = {}
        for name in _CARRIERS:
            try:
                export = _Export(chain.uscl, start, rows[-1], name, read)
                exports[name] = export, ""
            except ValueError as exc:
                exports[name] = None, str(exc)
    said = "" if seen is not None else f"; {_TWINS_TAKEN}"
    clock = cdr_lite_budget._Clock.make(chain.times, rows[0], dt)
    fed = {"ALK": release.alk is not None, "DIC": True}

    out = []
    for t in rows:
        when = pd.Timestamp(t).isoformat()
        since = (t - chain.times[0]) / _SECOND
        alk, dic = float(chain.alk.total(since)), float(chain.dic.total(since))
        amount = max(abs(alk), abs(dic))
        # what the model's steps added; an interpolated release has ALK alone
        added = {"DIC": clock.total(release.dic_rate, clock.seconds(t))}
        added["ALK"] = (
            alk
            if time_interpolation
            else clock.total(release.alk_rate, clock.seconds(t))
        )

        now, left, why = {}, {}, {}
        absent = ""
        for name in _CARRIERS:
            export, problem = exports[name]
            now[name] = _read_difference(chain.ends[t], chain.cells, chain.column, name)
            left[name], gap = export.until(t) if export else (np.nan, problem)
            why[name] = [now[name].problem, gap]
            if fed[name]:
                absent = _not_in_run(now[name], name, t, start, dt) or absent

        taken = np.nan
        if windows is None:
            why["DIC"].append(flux_problem)
        else:
            since_start = _from_start(windows.begin, windows.end, start)
            picked, gap = windows.between(since_start, t)
            if not gap:
                taken = uptake[picked[-1]]
            why["DIC"].append(gap or (lost_from if np.isnan(taken) else ""))

        short, shortfalls = {}, []
        for name, part, gained in (
            ("ALK", "alkalinity", 0.0),
            ("DIC", "carbon", taken),
        ):
            why[name] = [w for w in (*why[name], absent) if w]
            if why[name]:
                continue
            short[name] = added[name] + gained - now[name].value - left[name]
            air = ""
            if name == "DIC":
                air = f", plus {gained:.6g} mol taken up from the air"
            shortfalls.append(
                record(
                    release.name,
                    f"the budget lacks {short[name]:.6g} mol of {name}: "
                    f"{added[name]:.6g} mol added{air}, less {now[name].value:.6g} mol "
                    f"of {name} - {name}_ALT_CO2 in the domain, less "
                    f"{left[name]:.6g} mol that left{said}",
                    f".{part}",
                    value=short[name],
                    when=when,
                    level="info",
                )
            )

        problems = list(dict.fromkeys(why["ALK"] + why["DIC"]))
        cause = FAULT
        if not problems and not amount:
            problems, cause = ["what was added adds up to 0"], None
        if problems:
            out.append(unknown(release.name, "; ".join(problems), cause, when=when))
            out += shortfalls
            continue
        value = abs(short["DIC"] - short["ALK"] / 2) / amount
        if abs(short["DIC"]) < 1e-6 * amount:
            ratio = "there is no shortfall of DIC to speak of, so no ratio"
        else:
            ratio = f"alkalinity to DIC {short['ALK'] / short['DIC']:.3g}"
        out.append(
            record(
                release.name,
                f"the DIC shortfall differs from half the alkalinity shortfall "
                f"(calcite's 2 to 1) by {value:.3g} of {amount:.6g} mol, the larger "
                f"of the alkalinity and the DIC added: the budget lacks "
                f"{short['ALK']:.6g} mol of alkalinity and {short['DIC']:.6g} mol of "
                f"DIC; {ratio}{said}",
                value=value,
                when=when,
            )
        )
        out += shortfalls
    reached = {"uscl": max((f.end[-1] for f in chain.uscl), default=rows[-1])}
    if windows is not None:
        reached[stream] = windows.end.max()
    longest = max(reached, key=reached.get)
    if (reach := reached[longest]) > rows[-1] + cdr_lite._JOIN:
        why = (
            f"the _{longest} files reach {reach}, past the last restart, at {rows[-1]}: "
            "the last restart is missing, or the run has written output since"
        )
        when = pd.Timestamp(reach).isoformat()
        out.append(unknown(release.name, why, FAULT, when=when))
    return out


# -- the difference -----------------------------------------------------------------------


def _month(t: np.datetime64) -> np.datetime64:
    """Return the month of ``t``, taking a second before a month's start as in it."""
    return (t + _SECOND).astype("datetime64[M]")


def _made(attrs: dict) -> str:
    """Return what an efficiency table is, from its attributes."""
    if attrs.get("title") == cdr_lite._TITLE:
        return "CDR-Lite"
    if attrs.get("way") == "flux":
        return f"explicit by flux, from the _{attrs.get('stream')} files"
    out = f"explicit by {attrs.get('way', 'an unstated way')}"
    if str(attrs.get("export", "")).startswith("not counted"):
        out += ", what left the domain not counted"
    return out


class _Curve:
    """One release of an efficiency table: what it is, and its values at month ends."""

    def __init__(self, path: str | Path, release: str | None, what: str):
        where = f"the {what} table {str(path)!r}"
        with cdr_lite._open(path, f"the {what} table") as raw:
            if raw.attrs.get("title") not in (cdr_lite._TITLE, _TITLE):
                raise ValueError(f"{where} is not an efficiency table")
            ds = xr.decode_cf(raw, decode_timedelta=False).load()
        self.made = _made(ds.attrs)
        needed = (
            *("release", "time", "kind", "release_start", "release_end"),
            *("lon", "lat", "depth"),
            *("efficiency", "amount_added", "problem"),
        )
        if missing := [v for v in needed if v not in ds.variables]:
            raise ValueError(f"{where} has no {', '.join(missing)}")
        names = [str(name) for name in ds["release"].values]
        if release is None:
            if len(names) != 1:
                raise ValueError(
                    f"{where} has {len(names)} releases ({', '.join(names[:3])}"
                    f"{', ...' if len(names) > 3 else ''}): name one"
                )
            picked = 0
        else:
            found = [i for i, name in enumerate(names) if name == release]
            if len(found) != 1:
                raise ValueError(
                    f"{where} has {len(found)} releases named {release!r}, not one"
                )
            picked = found[0]
        row = ds.isel(release=picked)
        self.name = names[picked]
        if problem := str(row["problem"].values):
            raise ValueError(f"{where}: {self.name} has a problem: {problem}")
        self.kind = str(row["kind"].values)
        self.start = row["release_start"].values
        if np.isnat(self.start):
            raise ValueError(f"{where}: {self.name} has no release_start")
        self.end = row["release_end"].values
        self.place = {k: float(row[k].values) for k in ("lon", "lat", "depth")}
        times = row["time"].values.astype("datetime64[ns]")
        if not times.size or np.isnat(times).any():
            raise ValueError(f"{where} has no rows, or a row without a time")
        self.reach = times.max()
        #: ``{month's first instant: (efficiency, amount added)}``
        self.ends: dict[np.datetime64, tuple[float, float]] = {}
        for t, value, added in zip(
            times, row["efficiency"].values, row["amount_added"].values
        ):
            month = _month(t)
            if abs(t - month.astype("datetime64[ns]")) > _SECOND:
                continue
            if month in self.ends:
                raise ValueError(f"{where} has two rows for {month}-01")
            self.ends[month] = (float(value), float(added))

    def value(self, month: np.datetime64) -> float:
        """Return the efficiency at the start of ``month``, NaN without one."""
        return self.ends.get(month, (np.nan, np.nan))[0]


def _unlike(a: _Curve, b: _Curve) -> list[str]:
    """Return what says that two curves are not of one release."""
    out = []
    if a.kind != b.kind:
        out.append(f"kind ({a.kind}, {b.kind})")
    if abs(a.start - b.start) > _SECOND:
        out.append(f"release_start ({a.start}, {b.start})")
    open_ends = np.isnat(a.end), np.isnat(b.end)
    if open_ends[0] != open_ends[1] or (
        not open_ends[0] and abs(a.end - b.end) > _SECOND
    ):
        out.append(f"release_end ({a.end}, {b.end})")
    lon = (a.place["lon"] - b.place["lon"] + 180) % 360 - 180
    for key, off, tolerance in (
        ("lon", lon, _PLACE_DEGREES),
        ("lat", a.place["lat"] - b.place["lat"], _PLACE_DEGREES),
        ("depth", a.place["depth"] - b.place["depth"], _DEPTH_M),
    ):
        if not abs(off) <= tolerance:  # also unknown: NaN, for several points
            out.append(f"{key} ({a.place[key]:g}, {b.place[key]:g})")
    return out


def difference(
    table: str | Path,
    reference: str | Path,
    name: str,
    *,
    first_month: int,
    min_months: int,
    release: str | None = None,
    reference_release: str | None = None,
    every_month: bool = True,
) -> CheckResult:
    """Return the largest difference between two efficiency curves at month ends.

    For a suite's ``check:`` page. Month 1 is the calendar month in which the release
    begins, and its end is the first instant of the next one. The rows read are those
    whose ``time`` is within a second of a month's end, from ``first_month`` to the last
    month end that both tables reach.

    Parameters
    ----------
    table, reference
        Two ``.nc`` tables of :func:`ocean_metrics.cdr_lite.efficiency` or
        :func:`explicit_efficiency`, of the same release.
    name
        What the comparison is: the record is ``cdr.efficiency_difference.<name>``, so
        that a limits file can judge each comparison by its own entry.
    first_month
        The first month end compared.
    min_months
        The number that the last month end compared must have, counted from the month of
        the release (not how many are compared).
    release, reference_release
        The release, if its table has more than one.
    every_month
        Every month end from ``first_month`` to the last must be in both tables, with a
        number. ``False`` compares those both have (for a table made from restarts).

    Returns
    -------
    CheckResult
        One record, of the largest ``abs(table - reference)``, with no level: the limits
        file decides. It is ``unevaluated``, with the cause ``fault``, when a table
        cannot be read, has a problem with the release, or lacks a month, or the two are
        not of the same release (kind, start and end, place to 0.01 degree, depth to
        0.01 m; the amounts may differ), or are one release of one file; and with no
        cause when the last month compared is below ``min_months``. The table has a row
        per month compared.

    Raises
    ------
    ValueError
        If ``name`` is empty, or the months are not whole numbers with
        ``1 <= first_month <= min_months``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name: give a name for the comparison, not {name!r}")
    whole = all(type(m) is int for m in (first_month, min_months))
    if not (whole and 1 <= first_month <= min_months):
        raise ValueError(
            "first_month and min_months: give whole numbers with 1 <= first_month <= "
            f"min_months, not {first_month!r} and {min_months!r}"
        )
    source = f"{table}, {reference}"
    tables = ""  # what the two are, once read

    def result(
        quantity: str, message: str, rows: list | None = None, **fields: Any
    ) -> CheckResult:
        record = CheckRecord(
            id=f"cdr.efficiency_difference.{name}",
            source=source,
            quantity=quantity,
            message=message + tables,
            **fields,
        )
        frame = None if rows is None else pd.DataFrame(rows)
        return CheckResult([record], table=frame)

    def not_judged(quantity: str, message: str, cause: str | None = FAULT, **kw):
        message = f"could not evaluate: {message}"
        return result(quantity, message, level=UNEVALUATED, cause=cause, **kw)

    try:
        same = os.path.samefile(Path(table).expanduser(), Path(reference).expanduser())
    except OSError:
        same = False  # what is not there is said next
    try:
        one = _Curve(table, release, "first")
        two = _Curve(reference, reference_release, "reference")
    except (OSError, ValueError) as exc:
        return not_judged("(all)", str(exc))
    if same and one.name == two.name:
        return not_judged(
            one.name,
            "table and reference are one file, which cannot differ from itself",
        )
    tables = f" [the first table: {one.made}; the reference: {two.made}]"
    if unlike := _unlike(one, two):
        return not_judged(
            one.name, f"the two are not the same release: {', '.join(unlike)} differ"
        )
    began = _month(one.start)
    last = int((_month(min(one.reach, two.reach)) - began).astype(int))
    rows, lacking = [], []
    for number in range(first_month, last + 1):
        month = began + np.timedelta64(number, "M")
        values = one.value(month), two.value(month)
        if not np.isfinite(values).all():
            lacking.append(f"{month}-01")
            continue
        rows.append(
            {
                "month": number,
                "time": f"{month}-01",
                "efficiency": values[0],
                "reference": values[1],
                "amount_added": one.ends[month][1],
                "reference_amount_added": two.ends[month][1],
                "difference": values[0] - values[1],
            }
        )
    if every_month and lacking:
        return not_judged(
            one.name,
            f"a table lacks, or has no number for, the month end(s) "
            f"{', '.join(lacking[:6])}{', ...' if len(lacking) > 6 else ''}",
            rows=rows,
        )
    if not rows:
        return not_judged(
            one.name,
            "no month end was compared: the last that both tables reach is that of "
            f"month {max(last, 0)}, first_month is {first_month} and min_months "
            f"{min_months}",
            cause=None,
            rows=rows,
        )
    reached = rows[-1]["month"]
    if reached < min_months:
        return not_judged(
            one.name,
            f"the last month end compared is that of month {reached}, and it must be "
            f"that of month {min_months} or later",
            cause=None,
            rows=rows,
        )
    worst = max(rows, key=lambda r: abs(r["difference"]))
    value = abs(worst["difference"])
    return result(
        one.name,
        f"{value:.4g} at the end of month {worst['month']} ({worst['time']}): "
        f"{worst['efficiency']:.4g} against {worst['reference']:.4g}, difference "
        f"{worst['difference']:+.4g}; {len(rows)} month end(s) compared, up to "
        f"{rows[-1]['time']}, the end of month {reached} (at least {min_months} asked)",
        rows=rows,
        value=value,
        when=worst["time"],
    )
