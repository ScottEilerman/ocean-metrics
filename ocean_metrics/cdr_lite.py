r"""CDR efficiency, and the health of the output files, of a CDR-Lite run.

A CDR-Lite run carries the anomalies a carbon dioxide removal (CDR) release makes as
passive tracers: an alkalinity and a DIC tracer for each ocean alkalinity enhancement
(OAE) release, a DIC tracer for each direct ocean removal (DOR) release. UCLA-ROMS and
roms-marbl-gpu write them to ``_cdrtrc`` files, and the carbonate sensitivities such a run
needs to ``_cdrgas`` files.

* :func:`release_efficiency` reduces a run's ``_cdrtrc`` files to one table: for every
  release, against time since it began, the extra CO2 taken up, the amount added, their
  ratio (the CDR efficiency), and what is still in the domain.
* :func:`efficiency` does the same for a suite's ``check:`` page and writes the table.
* :func:`output_files` checks that the files are there, finite and complete in time.
* :func:`sensitivities` checks the values of the ``_cdrgas`` sensitivities a run will read.
* :func:`repeated_year` checks that ``_cdrgas`` files repeat one year of others.

:mod:`ocean_metrics.cdr_lite_budget` checks that a run's tracer budget closes with the
export through its open boundaries, and :mod:`ocean_metrics.cdr_lite_late_days` counts
how much of each release lies in cells that exchange gas slowly or not at all.

``python -m ocean_metrics.cdr_lite`` writes the table from the command line. See
``docs/guide/cdr-lite.md`` for the definitions, the table's layout and a worked example.

The files are read directly, not through a catalog source: a check of the files has to
see the ones that are missing, and records that share a time. One record of one variable
is in memory at a time; :func:`sensitivities` holds both fields of one record.
"""

from __future__ import annotations

import argparse
import calendar
import contextlib
import fnmatch
import glob
import numbers
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import cdr_forcing, roms
from ocean_metrics.align import _haversine_km
from ocean_metrics.checks import (
    FAULT,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
    describe,
)
from ocean_metrics.run_reading import unusable
from ocean_metrics.salinity_checks import _PlaceList, _Point, _read_places, _Sites

__all__ = [
    "efficiency",
    "output_files",
    "release_efficiency",
    "repeated_year",
    "sensitivities",
]

#: A CDR-Lite tracer's name: its family (group 1) and number (group 2).
_TRACER = re.compile(rf"^({'|'.join(roms.CDR_LITE_TRACERS)})(\d+)$")

#: Any field of a CDR-Lite tracer (``FG_CDR_OAE_DIC1``, ``int_z_CDR_DOR_DIC2``, ...).
_CDR_FIELD = re.compile(rf"({'|'.join(roms.CDR_LITE_TRACERS)})\d+")

#: The output streams :func:`output_files` knows, and the variables each must hold.
_STREAMS: dict[str, tuple[str, ...]] = {
    "cdrtrc": (),  # what is written is a run's choice; at least one CDR-Lite variable
    "cdrgas": ("ddic_dco2", "ddic_dalk"),
}

#: Two windows join when one ends within this of the next one's start (each time is
#: rounded to the second on its own).
_JOIN = np.timedelta64(1, "s")

_DAY = np.timedelta64(86400, "s")

#: The default ``time_step``, s: at least as long as the model's time step.
_TIME_STEP = 3600.0

#: DIC in the domain, over the alkalinity added, above which a flux must have brought
#: it. Below it a flux can be real and still 0 in the file, in single precision: a
#: release far below the surface, long before its plume is at the surface.
_CARRIED = 1e-9

#: Marks a table as this module's, so that nothing else is ever replaced.
_TITLE = "CDR-Lite release efficiency"

#: The table's variables, in the order of the CSV's columns: units and long name.
_VARIABLES = {
    "days_since_start": ("days", "time since the release began, at the window's end"),
    "co2_uptake": (
        "mol",
        "cumulative extra air-sea CO2 uptake since the release began",
    ),
    "alkalinity_added": ("mol", "cumulative alkalinity added (mol of equivalents)"),
    "dic_removed": ("mol", "cumulative DIC removed (negative: DIC added)"),
    "amount_added": ("mol", "alkalinity_added + dic_removed"),
    "efficiency": ("1", "CDR efficiency: co2_uptake / amount_added"),
    "alkalinity_in_domain": ("mol", "alkalinity anomaly in the domain, window mean"),
    "dic_in_domain": ("mol", "DIC anomaly in the domain, window mean"),
    "alkalinity_left": (
        "mol",
        "alkalinity anomaly that left the domain, window mean: a residual",
    ),
    "dic_left": ("mol", "DIC anomaly that left the domain, window mean: a residual"),
    "share_left": (
        "1",
        "share of the alkalinity added (DOR: of the DIC removed) that left the domain, "
        "window mean: a residual",
    ),
}


# -- files and their records --------------------------------------------------------------


def _find(files: str | Path | Sequence[str | Path], stream: str) -> list[Path]:
    """Return the ``stream`` files of ``files``: paths, folders and glob patterns.

    Raises when any of them has none, naming it: one segment's missing output must not be
    passed over because the others have theirs.
    """
    items = [files] if isinstance(files, (str, Path)) else list(files)
    found: dict[Path, None] = {}
    for item in items:
        path = Path(item).expanduser()
        if path.is_dir():
            what = f"*_{stream}.*.nc"
            matches = sorted(path.glob(what))
            if not matches:
                raise ValueError(f"no {what} file in the folder {str(path)!r}")
        elif path.exists():
            matches = [path]
        else:
            matches = [Path(p) for p in sorted(glob.glob(str(path), recursive=True))]
            if not matches:
                raise ValueError(f"no file is, or matches, {str(path)!r}")
        found.update(dict.fromkeys(p.resolve() for p in matches))
    if not found:
        raise ValueError(f"no {stream} files were given")
    return list(found)


@contextlib.contextmanager
def _open(path: str | Path, what: str) -> Iterator[xr.Dataset]:
    """Open a netCDF file with its times as numbers.

    A file that cannot be opened, or is damaged where it is then read, raises a
    :class:`ValueError` that names it. The variables get no chunk cache: netCDF would
    keep up to 64 MB of each until the file is closed, and a file can have 256 of them.
    """
    import netCDF4

    cache = netCDF4.get_chunk_cache()
    netCDF4.set_chunk_cache(0, 1)  # what a variable gets is settled as the file opens
    try:
        ds = xr.open_dataset(path, decode_times=False, engine="netcdf4")
    except (OSError, ValueError) as exc:
        raise ValueError(f"{what} {str(path)!r} cannot be read: {exc}") from exc
    finally:
        netCDF4.set_chunk_cache(*cache)
    with ds:
        try:
            yield ds
        except RuntimeError as exc:  # how netCDF4 reports a damaged chunk
            raise ValueError(f"{what} {str(path)!r} cannot be read: {exc}") from exc


@dataclass(frozen=True)
class _File:
    """One output file: its variables on the grid, and the time of each record.

    ``begin`` and ``end`` are the averaging windows, equal for an instantaneous record.
    ``averaged`` is whether the file holds windows at all, and ``epoch`` the date
    (``YYYY-MM-DD``) its times count from: the run's reference date.
    """

    path: Path
    variables: tuple[str, ...]
    begin: np.ndarray
    end: np.ndarray
    averaged: bool
    epoch: str


def _scan(path: Path, shape: tuple[int, int], *, lines: bool = False) -> _File:
    """Read a file's variables and record times, and check that it is on the grid.

    A file of boundary ``lines`` has a horizontal dimension only if a side along it is
    open, so only those it has are compared.
    """
    with _open(path, "output file") as ds:
        if ds.sizes.get("time", 0) == 0:
            raise ValueError(f"output file {str(path)!r} has no records")
        on_file = (ds.sizes.get("eta_rho"), ds.sizes.get("xi_rho"))
        if lines and on_file != (None, None):
            on_file = tuple(n if n is not None else m for n, m in zip(on_file, shape))
        if on_file != shape:
            raise ValueError(
                f"output file {str(path)!r} is {on_file} (eta_rho, xi_rho) and the grid "
                f"{shape}: another domain, a piece of a file not yet joined, or a "
                "periodic domain, which is not supported"
            )
        if "ocean_time" not in ds.variables:
            raise ValueError(f"output file {str(path)!r} has no ocean_time")
        attrs = ds["ocean_time"].attrs
        per = roms.time_unit_seconds(attrs.get("units", "second"))
        epoch = roms.time_epoch(attrs, {})
        if per is None or epoch is None:
            raise ValueError(
                f"output file {str(path)!r}: ocean_time's units ({attrs.get('units')!r}) "
                f"and long_name ({attrs.get('long_name')!r}) do not give a time unit and "
                "a date to count from"
            )
        windows = roms.record_windows(ds, per, epoch)
        if windows is None:
            begin = end = roms.decode_relative_time(ds["ocean_time"].values, per, epoch)
        else:
            begin, end = windows
        if np.isnat(begin).any() or np.isnat(end).any():
            raise ValueError(f"output file {str(path)!r} has a record with no time")
        variables = tuple(
            str(name)
            for name, da in ds.data_vars.items()
            if da.dims[:1] == ("time",) and da.dims[-2:] == ("eta_rho", "xi_rho")
        )
    return _File(path, variables, begin, end, windows is not None, epoch)


def _scan_all(paths: list[Path], shape: tuple[int, int]) -> list[_File]:
    """Return the files in time order."""
    return sorted(
        (_scan(p, shape) for p in paths), key=lambda f: (f.begin[0], f.end[-1])
    )


@dataclass(frozen=True)
class _Grid:
    """The ocean cells of a grid and their areas in m2.

    ``wet`` is the whole grid's ocean; ``inside`` leaves out the outermost ring of cells,
    which holds the boundary condition and is not part of the model's budget.
    """

    wet: np.ndarray
    inside: np.ndarray
    area: np.ndarray


def _read_grid(grid: str | Path) -> _Grid:
    with _open(grid, "grid file") as ds:
        missing = [n for n in ("pm", "pn", "mask_rho") if n not in ds.variables]
        if missing:
            raise ValueError(f"grid file {str(grid)!r} has no {', '.join(missing)}")
        wet = np.asarray(ds["mask_rho"].values == 1)
        area = 1.0 / (
            np.asarray(ds["pm"].values, dtype="float64")
            * np.asarray(ds["pn"].values, dtype="float64")
        )
    if wet.ndim != 2:
        raise ValueError(f"grid file {str(grid)!r}: mask_rho is not a 2-D field")
    ring = np.ones(wet.shape, bool)
    ring[1:-1, 1:-1] = False
    inside = wet & ~ring
    if not inside.any():
        raise ValueError(f"grid file {str(grid)!r} has no ocean inside its outer ring")
    if not (np.isfinite(area[inside]) & (area[inside] > 0)).all():
        raise ValueError(f"grid file {str(grid)!r}: pm or pn is not usable everywhere")
    return _Grid(wet, inside, area)


# -- the release forcing ------------------------------------------------------------------


@dataclass(frozen=True)
class _Schedule:
    """One tracer's release rate, and what it adds up to.

    ``seconds`` are the forcing's record times and ``rate`` the rate from each one on,
    changing by ``slope`` a second until the next (0 when the model holds each record).
    """

    seconds: np.ndarray
    rate: np.ndarray
    slope: np.ndarray

    @classmethod
    def make(
        cls, seconds: np.ndarray, rate: np.ndarray, *, interpolate: bool
    ) -> _Schedule:
        slope = np.zeros(len(rate))
        if interpolate:
            slope[:-1] = np.diff(rate) / np.diff(seconds)
        return cls(seconds, rate, slope)

    def _integrals(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the amount released by ``t``, and the integral of that amount."""
        dt = np.diff(self.seconds)
        r, s = self.rate[:-1], self.slope[:-1]
        amount = np.concatenate([[0.0], np.cumsum(r * dt + s * dt**2 / 2)])
        summed = np.concatenate(
            [
                [0.0],
                np.cumsum(amount[:-1] * dt + r * dt**2 / 2 + s * dt**3 / 6),
            ]
        )
        k = np.clip(np.searchsorted(self.seconds, t, side="right") - 1, 0, None)
        x = t - self.seconds[k]
        r, s = self.rate[k], self.slope[k]
        return (
            amount[k] + r * x + s * x**2 / 2,
            summed[k] + amount[k] * x + r * x**2 / 2 + s * x**3 / 6,
        )

    def total(self, t: np.ndarray) -> np.ndarray:
        """Return the amount released by each time ``t``."""
        return self._integrals(t)[0]

    def mean_total(self, begin: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Return the mean over each window of the amount released so far."""
        return (self._integrals(end)[1] - self._integrals(begin)[1]) / (end - begin)


@dataclass(frozen=True)
class _Release:
    """One release: the tracers that carry it and what the forcing adds to them.

    ``alk`` is ``None`` for a DOR release. Rates are in mmol/s (meq/s for alkalinity) at
    the forcing's record times. ``problem`` says why it cannot be evaluated, else ``""``,
    and ``cause`` is that record's :attr:`~ocean_metrics.checks.CheckRecord.cause`.
    """

    name: str
    kind: str
    alk: str | None
    dic: str
    alk_rate: np.ndarray
    dic_rate: np.ndarray
    lon: float
    lat: float
    depth: float
    problem: str
    cause: str | None
    fed: bool  # whether the forcing releases anything into its tracers


def _read_release_file(
    forcing: str | Path, scanned: list[_File], *, lite: bool = True
) -> tuple[np.ndarray, cdr_forcing.Forcing]:
    """Return the forcing's record times, to the second, and what it holds.

    ``scanned`` are the output files, whose times give the run's reference date, and
    ``lite`` is that of :func:`ocean_metrics.cdr_forcing.read`.
    """
    where = f"forcing {str(forcing)!r}"
    epochs = sorted({f.epoch for f in scanned})
    if len(epochs) > 1:
        raise ValueError(
            f"the output files count their time from different dates, {', '.join(epochs)}"
        )
    try:
        read = cdr_forcing.read(forcing, date.fromisoformat(epochs[0]), lite=lite)
    except cdr_forcing.DAMAGED as exc:
        raise ValueError(f"{where} cannot be used: {exc}") from exc
    if read.cyclic:  # what was added would depend on the model
        raise ValueError(
            f"{where}: cdr_time repeats in a cycle, which is not supported"
        )
    times = (read.times + np.timedelta64(500, "ms")).astype("datetime64[s]")
    if (times[1:] <= times[:-1]).any():
        raise ValueError(f"{where}: cdr_time has two records within a second")
    return times, read


def _feeding(
    points: list[str] | None, *fluxes: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Return the release points with a rate other than 0, and their names."""
    on = np.any([flux != 0 for flux in fluxes], axis=(0, 1))
    feeding = np.flatnonzero(on)
    names = list(dict.fromkeys(points[i] for i in feeding)) if points else []
    return feeding, names


def _release_place(read: cdr_forcing.Forcing, feeding: np.ndarray) -> dict[str, float]:
    """Return ``lon``, ``lat`` and ``depth`` of a release of one point, else NaN."""
    one = feeding[0] if feeding.size == 1 else None
    return {
        key: float(read.at[at][one]) if one is not None else float("nan")
        for key, at in (("lon", "lon"), ("lat", "lat"), ("depth", "dep"))
    }


def _read_forcing(
    forcing: str | Path, scanned: list[_File]
) -> tuple[np.ndarray, list[_Release]]:
    """Return the forcing's record times and its CDR-Lite releases, OAE then DOR.

    ``scanned`` are the output files, whose times give the run's reference date.
    """
    times, read = _read_release_file(forcing, scanned)
    tracers, flux, points = read.tracers, read.flux, read.names
    row = {name: i for i, name in enumerate(tracers) if _TRACER.match(name)}
    # the DIC tracers name the releases: every one has exactly one
    numbered = [(name, *_TRACER.match(name).groups()) for name in row]
    releases = []
    for dic, family, number in sorted(
        (t for t in numbered if t[1] != "CDR_OAE_ALK"),
        key=lambda t: (t[1] == "CDR_DOR_DIC", int(t[2])),
    ):
        alk = f"CDR_OAE_ALK{number}" if family == "CDR_OAE_DIC" else None
        dic_flux = flux[:, row[dic], :]
        alk_flux = flux[:, row[alk], :] if alk else np.zeros_like(dic_flux)
        feeding, names = _feeding(points, dic_flux, alk_flux)
        carried_by = f"{alk}+{dic}" if alk else dic
        problem, cause = "", None
        if points is None and feeding.size > 1:
            problem = (
                f"{feeding.size} release points feed its tracers, and the forcing has no "
                "release_name to say whether they are one release"
            )
        elif len(names) > 1:
            problem = (
                f"{len(names)} releases share its tracers ({', '.join(names[:3])}"
                f"{', ...' if len(names) > 3 else ''}), so none has an efficiency of its "
                "own"
            )
        elif not feeding.size:
            problem = "the forcing releases nothing into its tracers"
        elif not (np.isfinite(dic_flux).all() and np.isfinite(alk_flux).all()):
            problem, cause = "its release rate is not finite at some time", FAULT
        has_dic = bool((dic_flux != 0).any())
        releases.append(
            _Release(
                name=" + ".join(names) or carried_by,
                kind="dor" if alk is None else "mixed" if has_dic else "oae",
                alk=alk,
                dic=dic,
                alk_rate=alk_flux.sum(axis=1),
                dic_rate=dic_flux.sum(axis=1),
                problem=problem,
                cause=cause,
                fed=bool(feeding.size),
                **_release_place(read, feeding),
            )
        )
    return times, releases


# -- the efficiency table -----------------------------------------------------------------


def _domain_total(
    ds: xr.Dataset, name: str, record: int, area: np.ndarray, inside: np.ndarray
) -> float:
    """Return a 2-D field's integral over the ocean inside the outer ring, in mol(/s).

    NaN when the field is not finite, or a fill, in any of those cells.
    """
    values = np.asarray(ds[name].isel(time=record).values)[inside].astype("float64")
    if unusable(values).any():
        return float("nan")
    return float(values @ area) * 1e-3  # mmol to mol


def _read_totals(
    scanned: list[_File], releases: list[_Release], grid: _Grid
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each record's CO2 flux (mol/s), alkalinity and DIC (mol) of each release.

    Each is ``(release, record)``. NaN where the output does not have the field.
    """
    area = grid.area[grid.inside]
    shape = (len(releases), sum(len(f.begin) for f in scanned))
    flux, alk, dic = (np.full(shape, np.nan) for _ in range(3))
    record = 0
    for file in scanned:
        here = set(file.variables)
        with _open(file.path, "output file") as ds:
            for i in range(len(file.begin)):
                for j, release in enumerate(releases):
                    for into, name in (
                        (flux, f"FG_{release.dic}"),
                        (alk, f"int_z_{release.alk}"),
                        (dic, f"int_z_{release.dic}"),
                    ):
                        if name in here:
                            into[j, record] = _domain_total(
                                ds, name, i, area, grid.inside
                            )
                record += 1
    return flux, alk, dic


def _window_times(
    scanned: list[_File], needs: str = "averaged output (wrt_cdr_lite_avg = .true.)"
) -> tuple[np.ndarray, np.ndarray]:
    """Return the files' averaging windows, raising if they are not windows in order.

    ``needs`` says what to write instead of instantaneous records.
    """
    snapshots = [f.path.name for f in scanned if not f.averaged]
    if snapshots:
        raise ValueError(
            f"{snapshots[0]} holds instantaneous records: the cumulative uptake needs "
            f"{needs}"
        )
    begin = np.concatenate([f.begin for f in scanned])
    end = np.concatenate([f.end for f in scanned])
    if (end <= begin).any():
        raise ValueError("a record's averaging window has no length")
    late = np.flatnonzero(begin[1:] < end[:-1] - _JOIN)
    if late.size:
        k = int(late[0])
        raise ValueError(
            f"records overlap: one ends at {end[k]} and the next starts at "
            f"{begin[k + 1]}. Are these the files of one run?"
        )
    return begin, end


#: What a flux before the release begins says, for :func:`_uptake`.
_EARLY_FLUX = (
    "its CO2 flux is not 0 in the window that starts at {begin}, before the forcing "
    "starts the release at {start}: the forcing (or its time interpolation) is not what "
    "this run used"
)


def _uptake(
    flux: np.ndarray,
    begin: np.ndarray,
    end: np.ndarray,
    start: np.datetime64,
    marks: Sequence[tuple[np.ndarray, str]],
    traced: bool,
    *,
    early: np.ndarray | None = None,
    early_text: str = _EARLY_FLUX,
) -> tuple[np.ndarray, str, str | None]:
    """Return the cumulative uptake (mol) since ``start`` at each window's end.

    It is NaN from where it cannot be known, and the text says why (``""``: known
    throughout), with the record's cause. ``flux`` is each window's mean, in mol/s.
    ``marks`` are the caller's faults: the windows each marks, and what is then wrong,
    with ``{begin}`` for the window's start; of two on one window the later is reported,
    and a flux that is not finite or a gap before either. ``traced`` is whether a depth
    integral of the release is ever other than 0. ``early`` marks the windows that show a
    release (by default a flux other than 0): one that ends by ``start`` is a fault,
    ``early_text``.
    """
    n = len(flux)
    first = int(np.searchsorted(end, start, side="right"))  # the first ending after it
    gained = flux * ((end - begin) / np.timedelta64(1, "s"))
    total = np.zeros(n)
    total[first:] = np.cumsum(gained[first:])
    unread = np.flatnonzero(np.isnan(flux))
    not_finite = (
        "its CO2 flux is not finite, or is a fill, in an ocean cell of the window that "
        f"starts at {begin[unread[0]]}"
        if unread.size
        else ""
    )
    before = np.flatnonzero(flux[:first] != 0 if early is None else early[:first])
    if before.size:
        k = int(before[0])
        total[:] = np.nan
        if np.isnan(flux[k]):
            return total, not_finite, FAULT
        return total, early_text.format(begin=begin[k], start=start), FAULT
    if first == n:
        return total, "", None
    if begin[first] > start + _JOIN:
        total[first:] = np.nan
        why = "the output starts" if first == 0 else "the output resumes after a gap"
        return (
            total,
            (
                f"it began at {start}, before {why} at {begin[first]}, so the uptake until "
                "then is not known"
            ),
            FAULT,
        )
    gaps = np.flatnonzero(begin[1:] > end[:-1] + _JOIN) + 1
    gaps = gaps[gaps > first]
    faults = {}  # by the window it starts at; the first is what ends the series
    for mask, text in marks:
        if mask[first:].any():
            k = first + int(np.argmax(mask[first:]))
            faults[k] = text.format(begin=begin[k])
    if unread.size:
        faults[int(unread[0])] = not_finite
    if gaps.size:
        k = int(gaps[0])
        faults[k] = (
            f"the output has a gap from {end[k - 1]} to {begin[k]}, so the uptake after "
            "it is not known"
        )
    if faults:
        k = min(faults)
        total[k:] = np.nan
        return total, faults[k], FAULT
    if n - first > 1 and not flux[first:].any():
        return (
            total,
            (
                "its CO2 flux is exactly 0 everywhere in every window since it began: the "
                "tracer exchanged no gas at all"
            ),
            None if traced else FAULT,
        )
    return total, "", None


#: What :func:`_uptake` says of a release's windows that a mask marks.
_BLANK = (
    "every total of its tracers is exactly 0 in the window that starts at {begin}, though "
    "the forcing has added to them by then: the record was not written, or the release "
    "does not reach the ocean inside the outer ring"
)
_ORPHANED = (
    "DIC is in the domain in the window that starts at {begin}, and its CO2 flux has been "
    "exactly 0 in every window so far: the flux was not written"
)
_UNWRITTEN = (
    "the record of the window that starts at {begin} was not written whole: its CO2 flux "
    "there is exactly 0 everywhere, and so is a field that was not 0 before"
)


def _unwritten(fields: np.ndarray) -> np.ndarray:
    """Return which totals are not in the file, for each field (row) and record.

    A job killed between a record's time and its fields, or between two fields, leaves
    zeros. A tracer that has begun is never exactly 0 everywhere again, so one total that
    returns to 0 gives the record away. In that record every total of 0 is then unknown,
    also that of a release that begins in it; the others were written, and stand.
    """
    begun = np.cumsum(np.isfinite(fields) & (fields != 0), axis=1) > 0
    return (fields == 0) & ((fields == 0) & begun).any(axis=0)


def _blank(
    flux: np.ndarray,
    alk_in: np.ndarray,
    dic_in: np.ndarray,
    fed_alk: np.ndarray,
    fed_dic: np.ndarray,
) -> np.ndarray:
    """Return the windows in which one release has been added to and left no trace.

    All are by record, of one release. ``fed_alk`` and ``fed_dic`` mark the windows in
    which the forcing adds to that tracer early enough for the model to have taken it.
    Its depth integral is then not 0, also below the surface, where the flux still is. A
    total that is not in the file (NaN) neither convicts nor clears.
    """
    trace = (np.abs(flux) > 0) | (np.abs(alk_in) > 0) | (np.abs(dic_in) > 0)
    missed = (fed_alk & (alk_in == 0)) | (fed_dic & (dic_in == 0))
    return (flux == 0) & missed & ~trace


def _unread_integral(
    totals: dict[str, np.ndarray], scanned: list[_File], start: np.datetime64
) -> str:
    """Return which depth integral is in the output but unknown after ``start``, or ``""``."""
    begin = np.concatenate([f.begin for f in scanned])
    end = np.concatenate([f.end for f in scanned])
    for tracer, values in totals.items():
        name = f"int_z_{tracer}"
        there = np.concatenate(
            [np.full(len(f.begin), name in f.variables) for f in scanned]
        )
        bad = there & (end > start) & np.isnan(values)
        if bad.any():
            return (
                f"{name} is not finite, is a fill, or was not written, in the window that "
                f"starts at {begin[np.argmax(bad)]}, so what is in the domain is not "
                "known there"
            )
    return ""


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``a / b``, NaN where ``b`` is 0."""
    return np.divide(a, b, out=np.full(len(a), np.nan), where=b != 0)


def release_efficiency(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    *,
    time_interpolation: bool = False,
    time_step: float = _TIME_STEP,
) -> xr.Dataset:
    """Return the CDR efficiency of every release of a CDR-Lite run, against time.

    Parameters
    ----------
    files
        The run's ``_cdrtrc`` output: a file, a folder, a glob pattern, or a list of
        them (the segments of a chain). It must be averaged output with the gas-exchange
        fields (``FG_CDR_*``); with the depth integrals (``int_z_CDR_*``) the table also
        says what is still in the domain.
    grid
        The run's ROMS grid file (``pm``, ``pn``, ``mask_rho``).
    forcing
        The run's CDR forcing file, which gives the amount added.
    time_interpolation
        Whether the run interpolated the forcing in time (the namelist's
        ``cdr_time_interpolation``). By default each record holds until the next.
    time_step
        The model's time step in seconds, or more. A record in which every total of a
        release is exactly 0 was not written if the forcing had added to it by this long
        before the window's end (by its start, for a shorter window); what is added
        later than the middle of the last step is not yet in the model. With windows
        no longer than this, a release's first record is not judged so: give the
        model's own step.

    Returns
    -------
    xarray.Dataset
        One row per ``release`` and output window (``time``, its end). ``problem`` says
        why a release could not be evaluated, or from when on it could not, and is empty
        for the others; the numbers that could not be had are NaN.

    Raises
    ------
    ValueError
        If nothing can be evaluated: a file is missing, empty or not readable, the output
        is instantaneous or not on the grid, its records overlap, or the forcing does not
        cover it.
    """
    return _evaluate(
        files, grid, forcing, time_interpolation=time_interpolation, time_step=time_step
    )[0]


def _positive(name: str, value: Any) -> float:
    """Return ``value`` as a float, raising unless it is a finite number above 0."""
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not (np.isfinite(value) and value > 0)
    ):
        raise ValueError(f"{name}: give a finite number above 0, not {value!r}")
    return float(value)


def _seconds(time_step: Any) -> float:
    """Return ``time_step`` as a float of 0 or more, raising if it is none."""
    try:
        step = float(time_step)
    except (TypeError, ValueError):
        step = np.nan
    if not (np.isfinite(step) and step >= 0):
        raise ValueError(f"time_step: give seconds, not {time_step!r}")
    return step


def _evaluate(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    *,
    time_interpolation: bool,
    time_step: float,
) -> tuple[xr.Dataset, list[str | None]]:
    """Return :func:`release_efficiency`'s table, and the cause of each release's problem."""
    step = _seconds(time_step)
    cells = _read_grid(grid)
    scanned = _scan_all(_find(files, "cdrtrc"), cells.wet.shape)
    begin, end = _window_times(scanned)
    times, releases = _read_forcing(forcing, scanned)
    _check_covers(forcing, times, begin, end)
    written = {v for f in scanned for v in f.variables}
    unknown = sorted(v for v in written if v.startswith("FG_") and _TRACER.match(v[3:]))
    unknown = [v for v in unknown if v[3:] not in {r.dic for r in releases}]
    if unknown:
        raise ValueError(
            f"the output has {', '.join(unknown)}, whose tracer is not in the forcing "
            f"{str(forcing)!r}: this is not the forcing the run used"
        )
    flux, alk_in, dic_in = _read_totals(scanned, releases, cells)
    lost = _unwritten(np.concatenate([flux, alk_in, dic_in]))
    unwritten, no_alk, no_dic = np.split(lost, 3)
    alk_in[no_alk] = dic_in[no_dic] = np.nan

    seconds, window_begin, window_end = (
        (t - times[0]) / np.timedelta64(1, "s") for t in (times, begin, end)
    )
    n = len(begin)
    data = {name: np.full((len(releases), n), np.nan) for name in _VARIABLES}
    starts = np.full(len(releases), np.datetime64("NaT", "s"))
    ends = starts.copy()
    problems, causes = [], []
    # the last moment of each window at which an addition is surely in the model
    taken = np.maximum(window_end - step, window_begin)
    for j, release in enumerate(releases):
        problem, cause = release.problem, release.cause
        totals = np.stack([flux[j], alk_in[j], dic_in[j]])
        if not release.fed and (np.abs(totals) > 0).any():
            problem = (
                "the forcing releases nothing into its tracers, and the output's are not "
                "0: this is not the forcing the run used"
            )
            cause = FAULT
        lacking = [
            f.path.name for f in scanned if f"FG_{release.dic}" not in f.variables
        ]
        if not problem and lacking:
            problem = (
                f"{lacking[0]} has no FG_{release.dic} (wrt_gas_exchange = .true. "
                "writes it)"
            )
            cause = FAULT
        if problem:
            problems.append(problem)
            causes.append(cause)
            continue
        starts[j], ends[j], alk, dic = _timing(
            release, times, seconds, time_interpolation
        )
        fed_alk, fed_dic = (s.total(taken) != 0 for s in (alk, dic))
        blank = _blank(flux[j], alk_in[j], dic_in[j], fed_alk, fed_dic)
        # alkalinity alone brings DIC into the domain only by gas exchange
        only_alk = release.alk is not None and not release.dic_rate.any()
        carried_in = np.abs(dic_in[j]) > _CARRIED * np.abs(alk.total(window_end))
        orphaned = only_alk & (np.cumsum(flux[j] != 0) == 0) & carried_in
        traced = bool((np.abs(totals[1:]) > 0).any())
        marks = ((blank, _BLANK), (orphaned, _ORPHANED), (unwritten[j], _UNWRITTEN))
        uptake, problem, cause = _uptake(flux[j], begin, end, starts[j], marks, traced)
        alk_in[j, blank] = dic_in[j, blank] = np.nan
        carried = {release.dic: dic_in[j]}
        if release.alk is not None:
            carried[release.alk] = alk_in[j]
        if not problem and (problem := _unread_integral(carried, scanned, starts[j])):
            cause = FAULT
        problems.append(problem)
        causes.append(cause)
        out = {name: values[j] for name, values in data.items()}
        out["days_since_start"][:] = (end - starts[j]) / _DAY
        _fill_efficiency(out, uptake, alk.total(window_end), 0 - dic.total(window_end))
        # the integrals in the files are window means, so the budget is one of means
        mean_added = alk.mean_total(window_begin, window_end)
        mean_removed = 0 - dic.mean_total(window_begin, window_end)
        gained = flux[j] * (window_end - window_begin)
        out["dic_in_domain"][:] = dic_in[j]
        out["dic_left"][:] = uptake - gained / 2 - mean_removed - dic_in[j]
        if release.alk is None:
            out["share_left"][:] = _divide(0 - out["dic_left"], mean_removed)
        else:
            out["alkalinity_in_domain"][:] = alk_in[j]
            out["alkalinity_left"][:] = mean_added - alk_in[j]
            out["share_left"][:] = _divide(out["alkalinity_left"], mean_added)
    table = _dataset(
        data,
        releases,
        problems,
        starts,
        ends,
        begin,
        end,
        _TITLE,
        forcing,
        grid,
        time_interpolation,
    )
    table.attrs["left_is_a_residual"] = (
        "alkalinity_left, dic_left and share_left are what the budget lacks, "
        "not a measured boundary flux: they hold every error of the other terms"
    )
    return table, causes


def _check_covers(
    forcing: str | Path, times: np.ndarray, begin: np.ndarray, end: np.ndarray
) -> None:
    """Raise unless the forcing's records cover the output's windows."""
    if times[0] > begin[0] + _JOIN or times[-1] < end[-1] - _JOIN:
        raise ValueError(
            f"forcing {str(forcing)!r} covers {times[0]} to {times[-1]}, not all of the "
            f"output, {begin[0]} to {end[-1]}"
        )


def _timing(
    release: _Release, times: np.ndarray, seconds: np.ndarray, interpolate: bool
) -> tuple[np.datetime64, np.datetime64, _Schedule, _Schedule]:
    """Return when a release starts and ends, and its alkalinity and DIC in mol.

    ``seconds`` are ``times`` counted from the first.
    """
    on = np.flatnonzero((release.alk_rate != 0) | (release.dic_rate != 0))
    # interpolated, a rate starts to rise from the record before its first value
    start = times[max(on[0] - 1, 0) if interpolate else on[0]]
    end = times[on[-1] + 1] if on[-1] + 1 < len(times) else np.datetime64("NaT", "s")
    alk, dic = (
        _Schedule.make(seconds, rate * 1e-3, interpolate=interpolate)
        for rate in (release.alk_rate, release.dic_rate)
    )
    return start, end, alk, dic


def _fill_efficiency(
    out: dict[str, np.ndarray],
    uptake: np.ndarray,
    added: np.ndarray,
    removed: np.ndarray,
) -> None:
    """Set a release's uptake, amounts and efficiency (mol) in a table's row arrays."""
    out["co2_uptake"][:] = uptake
    out["alkalinity_added"][:] = added
    out["dic_removed"][:] = removed
    out["amount_added"][:] = added + removed
    out["efficiency"][:] = _divide(uptake, added + removed)


def _dataset(
    data: dict[str, np.ndarray],
    releases: list[_Release],
    problems: list[str],
    starts: np.ndarray,
    ends: np.ndarray,
    begin: np.ndarray,
    end: np.ndarray,
    title: str,
    forcing: str | Path,
    grid: str | Path,
    time_interpolation: bool,
) -> xr.Dataset:
    """Return the efficiency table of ``data``, ``(release, time)`` by variable."""
    return xr.Dataset(
        {
            name: (
                ("release", "time"),
                data[name],
                {"units": units, "long_name": label},
            )
            for name, (units, label) in _VARIABLES.items()
        }
        | {"problem": ("release", np.array(problems, dtype=str))},
        coords={
            "release": [r.name for r in releases],
            "time": ("time", end.astype("datetime64[ns]"), {"long_name": "window end"}),
            "window_begin": ("time", begin.astype("datetime64[ns]")),
            "kind": ("release", [r.kind for r in releases]),
            "tracers": (
                "release",
                [" ".join(filter(None, (r.alk, r.dic))) for r in releases],
            ),
            "release_start": ("release", starts.astype("datetime64[ns]")),
            "release_end": ("release", ends.astype("datetime64[ns]")),
            "lon": ("release", [r.lon for r in releases], {"units": "degrees_east"}),
            "lat": ("release", [r.lat for r in releases], {"units": "degrees_north"}),
            "depth": ("release", [r.depth for r in releases], {"units": "m"}),
        },
        attrs={
            "title": title,
            "forcing": str(forcing),
            "grid": str(grid),
            "forcing_time_interpolation": str(time_interpolation),
        },
    )


# -- writing the table --------------------------------------------------------------------


def _table_paths(output: str | Path) -> tuple[Path, Path]:
    """Return the table's netCDF and CSV paths; ``output`` may end in either suffix."""
    path = Path(output).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f"output {str(output)!r} is relative, and where a check runs is not certain: "
            "give an absolute path"
        )
    if path.suffix in (".nc", ".csv"):
        path = path.with_suffix("")
    return path.with_name(f"{path.name}.nc"), path.with_name(f"{path.name}.csv")


def _remove_table(netcdf: Path, csv: Path, title: str = _TITLE) -> None:
    """Remove an earlier table of ``title``, raising if either file is something else.

    Done before the evaluation, so that one that fails leaves no table to be mistaken for
    its result.
    """
    if netcdf.exists():
        with _open(netcdf, "the file at output,") as ds:
            found = ds.attrs.get("title")
        if found != title:
            raise ValueError(
                f"{str(netcdf)!r} exists and is not an efficiency table: give another "
                "output"
            )
    if csv.exists():
        with open(csv, encoding="utf-8", errors="replace") as f:
            header = f.readline().strip()
        if header != ",".join(_CSV_COLUMNS):
            raise ValueError(
                f"{str(csv)!r} exists and is not an efficiency table: give another output"
            )
    netcdf.unlink(missing_ok=True)
    csv.unlink(missing_ok=True)


#: The CSV's columns: one row per release and window.
_CSV_COLUMNS = (
    "release",
    "kind",
    "tracers",
    "lon",
    "lat",
    "depth",
    "release_start",
    "release_end",
    "window_begin",
    "time",
    *_VARIABLES,
    "problem",
)


def _write_table(
    ds: xr.Dataset,
    netcdf: Path,
    csv: Path,
    columns: Sequence[str] = _CSV_COLUMNS,
    *,
    stored: xr.Dataset | None = None,
) -> None:
    """Write the table as netCDF and CSV (of ``columns``): both, whole, or neither.

    The netCDF file is ``stored``, where that is given: ``ds`` with its values not
    decoded, so that a table read from a file is written back as it was.
    """
    netcdf.parent.mkdir(parents=True, exist_ok=True)
    # by position: two releases may have one name
    frame = ds.drop_vars("release").to_dataframe().reset_index()
    frame["release"] = ds["release"].values[frame["release"].to_numpy()]
    frame = frame[list(columns)]
    parts = {p: p.with_name(f".{p.name}.{os.getpid()}.part") for p in (netcdf, csv)}
    done: list[Path] = []
    try:
        try:
            (ds if stored is None else stored).to_netcdf(
                parts[netcdf], engine="netcdf4"
            )
        except RuntimeError as exc:  # how netCDF4 reports a full disk
            raise OSError(f"{str(netcdf)!r} cannot be written: {exc}") from exc
        frame.to_csv(parts[csv], index=False)
        for path, part in parts.items():
            os.replace(part, path)
            done.append(path)
    except BaseException:
        for path in done:  # half a table is none
            path.unlink(missing_ok=True)
        raise
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)


# -- the check pages ----------------------------------------------------------------------


def _name_files(files: str | Path | Sequence[str | Path]) -> str:
    items = [files] if isinstance(files, (str, Path)) else list(files)
    return ", ".join(str(f) for f in items)


def efficiency(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    output: str | Path,
    *,
    time_interpolation: bool = False,
    time_step: float = _TIME_STEP,
) -> list[CheckRecord]:
    """Write a CDR-Lite run's efficiency table, and report each release's efficiency.

    For a suite's ``check:`` page. ``files``, ``grid``, ``forcing``,
    ``time_interpolation`` and ``time_step`` are those of :func:`release_efficiency`.

    Parameters
    ----------
    output
        Absolute path of the table, without a suffix: it is written as ``<output>.nc``
        and ``<output>.csv``. An earlier table there is removed first, also when this
        evaluation then fails; any other file there is left alone, and nothing is written.

    Returns
    -------
    list of CheckRecord
        One ``cdr.efficiency`` per release. Its value is the efficiency at the end of the
        output, at level ``info`` unless a limits file has an entry for it. A release that
        has not begun by then has an ``info`` record with no value. One that could not be
        evaluated, all the way or from some time on, is ``unevaluated``; so is the single
        record returned when nothing could be. Its ``cause`` is ``fault``, except where
        the files are sound and there is still no number: releases that share a tracer,
        nothing released into a release's tracers and nothing of them in the output,
        amounts that add up to 0, and a flux that is 0 in every window beside a depth
        integral that is not. A flux or an integral with one cell that is not finite is
        a ``fault``, since the sum over the domain is then not to be had (other checks,
        by :func:`~ocean_metrics.run_reading.unusable_cause`, give no cause for one
        cell).
    """
    source = _name_files(files)

    def record(quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id="cdr.efficiency",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    try:
        paths = _table_paths(output)
        _remove_table(*paths)
        table, causes = _evaluate(
            files,
            grid,
            forcing,
            time_interpolation=time_interpolation,
            time_step=time_step,
        )
        _write_table(table, *paths)
    except (OSError, ValueError) as exc:
        message = f"could not evaluate: {exc}"
        return [record("(all)", message, level=UNEVALUATED, cause=FAULT)]
    return _release_records(table, causes, record)


def _release_records(
    table: xr.Dataset, causes: list[str | None], record: Callable[..., CheckRecord]
) -> list[CheckRecord]:
    """Return one record per release of an efficiency table: its value at the end.

    ``record(quantity, message, **fields)`` makes each.
    """
    records = []
    until = pd.Timestamp(table["time"].values[-1]).isoformat()
    for j in range(table.sizes["release"]):
        row = table.isel(release=j)
        name = str(row["release"].values)
        last = row.isel(time=-1)
        value = float(last["efficiency"])
        if problem := str(row["problem"].values):
            found = {
                "message": f"could not evaluate: {problem}",
                "level": UNEVALUATED,
                "cause": causes[j],
            }
        elif float(last["days_since_start"]) <= 0:
            began = pd.Timestamp(row["release_start"].values).isoformat()
            found = {
                "message": f"not applicable: the release begins at {began}, after the "
                "output ends",
                "level": "info",
            }
        elif not np.isfinite(value):
            found = {
                "message": "could not evaluate: what was added adds up to 0",
                "level": UNEVALUATED,
            }
        else:
            found = {
                "message": f"{value:.4g} after {float(last['days_since_start']):.4g} "
                f"days: {float(last['co2_uptake']):.6g} mol CO2 for "
                f"{float(last['amount_added']):.6g} mol added",
                "value": value,
                "level": "info",
            }
        records.append(record(name, when=until, **found))
    return records


def _gaps(scanned: list[_File]) -> tuple[list[str], str]:
    """Return what is wrong between records in time order, or why it cannot be told.

    Averaged records must join. An instantaneous series must go forward in steps no
    longer than its usual (median) one, which takes three records to know; the last
    record of one file may be the first of the next, where a run was continued.
    """
    begin = np.concatenate([f.begin for f in scanned])
    end = np.concatenate([f.end for f in scanned])
    if scanned[0].averaged:
        reach = np.maximum.accumulate(end)[:-1]
        late, early = begin[1:] > reach + _JOIN, begin[1:] < reach - _JOIN
        return [
            f"{'a gap' if late[k] else 'an overlap'} between {reach[k]} and {begin[k + 1]}"
            for k in np.flatnonzero(late | early)
        ], ""
    step = np.diff(begin).astype("int64")
    new_file = np.zeros(len(step), bool)
    new_file[np.cumsum([len(f.begin) for f in scanned])[:-1] - 1] = True
    forward = step[step > 0]
    if len(forward) < 2:
        return [], "fewer than three instantaneous records do not show their spacing"
    late = step > 1.5 * np.median(forward)
    early = (step < 0) | ((step == 0) & ~new_file)
    return [
        f"{'a gap' if late[k] else 'an overlap'} between {begin[k]} and {begin[k + 1]}"
        for k in np.flatnonzero(late | early)
    ], ""


def output_files(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    stream: str,
    *,
    start: Any = None,
    end: Any = None,
) -> list[CheckRecord]:
    """Check a run's ``_cdrtrc`` or ``_cdrgas`` files: present, finite, complete in time.

    For a suite's ``check:`` page. Every record of every variable on the grid is read.

    Parameters
    ----------
    files
        A file, a folder, a glob pattern, or a list of them (the segments of a chain).
    grid
        The run's ROMS grid file, for the land mask.
    stream
        ``"cdrtrc"`` or ``"cdrgas"``.
    start, end
        The dates the output must cover, any form pandas reads. Without both, whether the
        output is complete cannot be told, and ``cdr_files.coverage`` is ``unevaluated``.

    Returns
    -------
    list of CheckRecord
        ``cdr_files.missing``, ``cdr_files.nonfinite``, ``cdr_files.unwritten``,
        ``cdr_files.gaps`` and ``cdr_files.coverage``, and for ``cdrgas`` ``cdr_files.failed_solve``: each a
        number for the limits file to judge, or ``unevaluated``. When the files cannot be
        read at all, a single ``unevaluated`` ``cdr_files.missing``.
    """
    if stream not in _STREAMS:
        raise ValueError(f"stream must be one of {sorted(_STREAMS)}, not {stream!r}")
    period = None
    if start is not None and end is not None:
        period = tuple(np.datetime64(pd.Timestamp(t), "s") for t in (start, end))
        if not period[1] > period[0]:
            raise ValueError(f"end ({end}) is not after start ({start})")
    source = _name_files(files)

    def record(check: str, quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr_files.{check}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    try:
        cells = _read_grid(grid)
        scanned = _scan_all(_find(files, stream), cells.wet.shape)
        wanted = {v for f in scanned for v in f.variables} | set(_STREAMS[stream])
        if stream == "cdrtrc" and not any(_CDR_FIELD.search(v) for v in wanted):
            raise ValueError(
                f"{scanned[0].path.name} has no CDR-Lite variable on the grid"
            )
        if len({f.averaged for f in scanned}) > 1:
            raise ValueError(
                "some files hold averages and others instantaneous records"
            )
        bad, unwritten, failed = _worst_cells(scanned, cells, stream)
    except (OSError, ValueError) as exc:
        message = f"could not evaluate: {exc}"
        return [
            record("missing", f"_{stream}", message, level=UNEVALUATED, cause=FAULT)
        ]
    records = []
    absent = [
        f"{v} in {f.path.name}"
        for f in scanned
        for v in sorted(wanted - set(f.variables))
    ]
    records.append(
        record(
            "missing",
            f"_{stream}",
            f"{len(absent)} variable(s) missing"
            + (f", first {absent[0]}" if absent else "")
            + f", of {len(wanted)} in {len(scanned)} file(s)",
            value=len(absent),
        )
    )
    records.append(
        record(
            "nonfinite",
            bad.quantity,
            f"at most {bad.value:.0f} ocean cell(s) of a record are not finite, or hold "
            "a fill",
            value=bad.value,
            when=bad.when,
        )
    )
    records.append(
        record(
            "unwritten",
            "(all)",
            f"{len(unwritten)} field(s) of a record are exactly 0 everywhere and were "
            "not before" + (f", first {unwritten[0]}" if unwritten else ""),
            value=len(unwritten),
        )
    )
    wrong, unknown = _gaps(scanned)
    records.append(
        record("gaps", "time", f"could not evaluate: {unknown}", level=UNEVALUATED)
        if unknown
        else record(
            "gaps",
            "time",
            f"{len(wrong)} gap(s) or overlap(s) between "
            f"{sum(len(f.begin) for f in scanned)} records"
            + (f", first {wrong[0]}" if wrong else ""),
            value=len(wrong),
        )
    )
    records.append(_coverage(record, scanned, stream, period))
    if failed is not None:  # without ddic_dco2, "missing" has said so
        records.append(
            record(
                "failed_solve",
                failed.quantity,
                f"at most {failed.value:.3g}% of the ocean cells inside the outer ring "
                "have no sensitivity (0 or less) in a record: no CDR-Lite gas exchange "
                "there",
                value=failed.value,
                when=failed.when,
            )
        )
    return records


@dataclass(frozen=True)
class _Worst:
    """The largest number found so far, and the variable and record it is from."""

    value: float
    quantity: str
    when: str


def _worst_cells(
    scanned: list[_File], cells: _Grid, stream: str
) -> tuple[_Worst, list[str], _Worst | None]:
    """Read every record: the worst one, the fields left unwritten, the failed solves.

    The first is the most unusable ocean cells in a record of a field. The second names
    each field and record that is exactly 0 everywhere after the field was not (a release
    ends, so a source may be). The third is the largest percentage of
    cells inside the outer ring with no sensitivity, where ``ddic_dco2`` is there.
    """
    bad = _Worst(-1.0, "", "")
    failed = _Worst(-1.0, "ddic_dco2", "")
    unwritten: list[str] = []
    begun: set[str] = set()
    for file in scanned:
        with _open(file.path, "output file") as ds:
            for i, at in enumerate(file.end):
                for name in file.variables:
                    values = np.asarray(ds[name].isel(time=i).values)
                    ocean = values[..., cells.wet]
                    count = float(np.count_nonzero(unusable(ocean)))
                    if count > bad.value:
                        bad = _Worst(count, name, str(at))
                    if ocean.any():
                        begun.add(name)
                    elif name in begun and not name.endswith("_source"):
                        unwritten.append(f"{name} at {at}")
                    if name == "ddic_dco2":
                        none = 100.0 * float(np.mean(values[cells.inside] <= 0))
                        if none > failed.value:
                            failed = _Worst(none, name, str(at))
    return bad, unwritten, failed if failed.when else None


def _coverage(
    record: Any,
    scanned: list[_File],
    stream: str,
    period: tuple[np.datetime64, np.datetime64] | None,
) -> CheckRecord:
    """Return ``cdr_files.coverage``: how many days of ``period`` are missing."""
    first, last = scanned[0].begin[0], max(f.end[-1] for f in scanned)
    if period is None:
        return record(
            "coverage",
            "time",
            f"could not evaluate: the output runs from {first} to {last}, and without "
            "start and end nothing says whether that is all of it",
            level=UNEVALUATED,
        )
    # the first snapshot is one step into the run; _cdrgas has one at the start as well
    late = _JOIN
    if not scanned[0].averaged and stream != "cdrgas":
        times = np.concatenate([f.begin for f in scanned])
        steps = np.diff(times).astype("int64")
        if not (steps > 0).any():
            return record(
                "coverage",
                "time",
                f"could not evaluate: one snapshot, at {first}, does not show how far "
                "into the run the first one is due",
                level=UNEVALUATED,
            )
        late = np.timedelta64(int(np.median(steps[steps > 0])), "s")
    start, end = period
    short = [first - start] if first - start > late else []
    short += [end - last] if end - last > _JOIN else []
    days = float(sum(s / _DAY for s in short))
    return record(
        "coverage",
        "time",
        f"{days:.6g} day(s) of {start} to {end} are missing at the ends: the output runs "
        f"from {first} to {last}",
        value=days,
        when=f"{first}/{last}",
    )


# -- the sensitivities a run will read ----------------------------------------------------


def _sensitivity(
    ds: xr.Dataset, name: str, record: int, inside: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return a record's field in the ``inside`` cells, and which values are unusable."""
    values = np.asarray(ds[name].isel(time=record).values)[inside]
    return values, unusable(values) | ~(values > 0)


def _range(name: str, given: Any) -> tuple[float, float]:
    try:
        low, high = (float(v) for v in given)
    except (TypeError, ValueError):
        low = high = np.nan
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"{name}: give [low, high], not {given!r}")
    return low, high


def _place(grid: str | Path, row: int, col: int) -> dict[str, float]:
    with _open(grid, "grid file") as ds:
        if "lon_rho" in ds.variables and "lat_rho" in ds.variables:
            return {
                "lon": float(ds["lon_rho"].values[row, col]),
                "lat": float(ds["lat_rho"].values[row, col]),
            }
    return {"eta_rho": row, "xi_rho": col}


#: The most cells of a kind (silent, outside) the table of :func:`sensitivities` lists.
_MOST_CELLS = 1000
#: And the most the message about them names.
_NAMED_CELLS = 5


def _middle(begin: np.datetime64, end: np.datetime64) -> np.datetime64:
    """Return the middle of an averaging window: the instant itself for a snapshot."""
    return begin + (end - begin) // 2


@dataclass
class _Tally:
    """How many records each cell was of one kind in, and in which first and last."""

    count: np.ndarray
    first: np.ndarray  # NaT for none
    last: np.ndarray

    @classmethod
    def of(cls, size: int) -> _Tally:
        never = np.full(size, np.datetime64("NaT"), "datetime64[s]")
        return cls(np.zeros(size, "int64"), never, never.copy())

    def add(self, cells: np.ndarray, date: np.datetime64) -> None:
        self.count[cells] += 1
        self.first[cells] = np.fmin(self.first[cells], date)
        self.last[cells] = np.fmax(self.last[cells], date)

    def cells(self) -> np.ndarray:
        """Return the counted cells: most records first, then the earlier, then by row."""
        cells = np.flatnonzero(self.count)
        order = np.lexsort((self.first[cells].astype("int64"), -self.count[cells]))
        return cells[order]


@dataclass
class _Exchange:
    """What ``slow_above`` adds to :class:`_Kinds`.

    The place of each field's smallest and largest value, the cells outside their range,
    and by month and site the cell-records that exchange slowly.
    """

    above: float  # a ddic_dco2 above this is slow
    members: list[np.ndarray]  # the cells near each site
    outside: _Tally
    windows: dict[str, int] = field(default_factory=dict)  # different ones, by month
    slow: dict[str, np.ndarray] = field(default_factory=dict)  # by month, a site each
    largest: dict[str, np.ndarray] = field(default_factory=dict)  # -inf for none
    # by (check, field): (value, date, cell, begin, end) of the extreme so far. The
    # least tuple wins, so for "max" the value is stored negated.
    extremes: dict[tuple[str, str], tuple[Any, ...]] = field(default_factory=dict)

    @staticmethod
    def checks(sites: _Sites, both: str) -> list[tuple[str, str]]:
        """Return ``(check, quantity)`` of what ``slow_above`` adds, in order."""
        near = ((f"slow_near.{s.name}", "ddic_dco2") for s in sites.at)
        return [("outside_cells", both), *near]

    def slow_cells(self, read: dict[str, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        values, none = read["ddic_dco2"]
        return ~none & (values > self.above)

    def add(
        self,
        begin: np.datetime64,
        end: np.datetime64,
        read: dict[str, tuple[np.ndarray, np.ndarray]],
        new_outside: np.ndarray,
        new_slow: np.ndarray,
        new_window: bool,
    ) -> None:
        """Take one record: its values, and what its window does not have yet.

        ``read`` holds each field's values and which of them are unusable.
        """
        date = _middle(begin, end)
        for name, (values, none) in read.items():
            if none.all():
                continue
            for check, sign, hidden in (("min", 1, np.inf), ("max", -1, -np.inf)):
                usable = np.where(none, hidden, values)
                cell = int(np.argmin(usable) if sign > 0 else np.argmax(usable))
                found = (sign * float(values[cell]), date, cell, begin, end)
                had = self.extremes.get((check, name))
                if had is None or found < had:
                    self.extremes[check, name] = found
        self.outside.add(np.flatnonzero(new_outside), date)
        month = str(date.astype("datetime64[M]"))
        self.windows[month] = self.windows.get(month, 0) + new_window
        sites = len(self.members)
        slow = self.slow.setdefault(month, np.zeros(sites, "int64"))
        largest = self.largest.setdefault(month, np.full(sites, -np.inf))
        values, none = read["ddic_dco2"]
        usable = np.where(none, -np.inf, values)
        for k, cells in enumerate(self.members):
            if cells.size:
                slow[k] += np.count_nonzero(new_slow[cells])
                largest[k] = max(largest[k], usable[cells].max())


def _salinity_paths(files: str | Path | Sequence[str | Path]) -> list[Path]:
    """Return the average and restart files of ``files``: paths, folders and globs."""
    items = [files] if isinstance(files, (str, Path)) else list(files)
    found: dict[Path, None] = {}
    for item in items:
        path = Path(item).expanduser()
        streams = ["avg", "rst"]
        if path.is_dir():
            streams = [s for s in streams if any(path.glob(f"*_{s}.*.nc"))]
            if not streams:
                raise ValueError(
                    f"no *_avg.*.nc or *_rst.*.nc file in the folder {str(path)!r}"
                )
        else:
            streams = streams[:1]  # a path or a pattern is taken as it is
        for stream in streams:
            found.update(dict.fromkeys(_find(item, stream)))
    if not found:
        raise ValueError("no salinity files were given")
    return list(found)


_Window = tuple[np.datetime64, np.datetime64]

#: The surface salinity of a window's cells from a mean that covers it: the values, and
#: for each the begin and end of its mean.
_Cover = tuple[np.ndarray, np.ndarray, np.ndarray]

#: The dimensions of ``salt``; the last level of ``s_rho`` is the surface.
_SALT_DIMS = ("time", "s_rho", "eta_rho", "xi_rho")


def _finite(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name}: give a finite number, not {value!r}")
    return float(value)


def _surface(
    salt: xr.DataArray, record: int, r: np.ndarray, c: np.ndarray, covering: bool
) -> np.ndarray | None:
    """Return the surface salinity of the cells, NaN for an unusable value.

    Only the box round the cells is read. ``None`` for a record that was never written:
    its whole surface level is 0 or unusable, as a job killed after a record's time
    leaves it. Of a record of the cells' own window whose cells hold some 0 and some
    unusable values the 0 are taken as they are; a ``covering`` mean is held to the rule.
    """
    box = salt.isel(
        time=record,
        s_rho=-1,
        eta_rho=slice(r.min(), r.max() + 1),
        xi_rho=slice(c.min(), c.max() + 1),
    )
    values = np.asarray(box.values)[r - r.min(), c - c.min()]
    zero, none = values == 0, unusable(values)
    if (zero | none).all() if covering else (zero.all() or none.all()):
        level = np.asarray(salt.isel(time=record, s_rho=-1).values)
        if ((level == 0) | unusable(level)).all():
            return None
    return np.where(none, np.nan, values)


def _read_surface(
    files: list[_File],
    wanted: dict[_Window, np.ndarray],
    rows: np.ndarray,
    cols: np.ndarray,
    covering: bool = False,
) -> dict[_Window, np.ndarray]:
    """Return the surface salinity of the ``wanted`` cells of each record window.

    A file is opened once, and only if it has a record of a wanted window. No entry for
    a window that no written record has as its own. Of several, a cell takes the highest.
    """
    found: dict[_Window, np.ndarray] = {}
    for file in files:
        records = [
            (i, window)
            for i, window in enumerate(zip(file.begin, file.end, strict=True))
            if window in wanted
        ]
        if not records:
            continue
        with _open(file.path, "salinity file") as ds:
            if ds["salt"].dims != _SALT_DIMS:
                raise ValueError(
                    f"salinity file {str(file.path)!r}: salt has the dimensions "
                    f"{ds['salt'].dims}, not {_SALT_DIMS}"
                )
            for i, window in records:
                cells = wanted[window]
                values = _surface(ds["salt"], i, rows[cells], cols[cells], covering)
                if values is None:
                    continue
                if window in found:
                    values = np.fmax(found[window], values)
                found[window] = values
    return found


def _read_covering(
    files: list[_File],
    wanted: dict[_Window, np.ndarray],
    rows: np.ndarray,
    cols: np.ndarray,
) -> dict[_Window, _Cover]:
    """Return the surface salinity of each window's cells in a mean that covers it.

    A window takes the shortest written means whose begin and end contain it; of several
    as short, each cell takes the highest usable value. No entry for a window that no
    written mean covers. The files are read once for each length that must be tried.
    """
    # an instant among them cannot contain an averaged window, as the wanted ones are
    means = sorted(
        {m for file in files for m in zip(file.begin, file.end, strict=True)}
    )
    # by window, the means that cover it and have not been read
    left = {w: [m for m in means if m[0] <= w[0] and w[1] <= m[1]] for w in wanted}
    covered: dict[_Window, _Cover] = {}
    while left := {w: m for w, m in left.items() if m and w not in covered}:
        shortest = {}
        asked: dict[_Window, np.ndarray] = {}
        for window, covering in left.items():
            length = min(end - begin for begin, end in covering)
            shortest[window] = [m for m in covering if m[1] - m[0] == length]
            left[window] = [m for m in covering if m[1] - m[0] != length]
            for mean in shortest[window]:
                asked[mean] = np.union1d(
                    asked.get(mean, wanted[window]), wanted[window]
                )
        read = _read_surface(files, asked, rows, cols, covering=True)
        for window, these in shortest.items():
            for mean in these:
                if mean not in read:
                    continue
                values = read[mean][np.searchsorted(asked[mean], wanted[window])]
                begins, ends = (np.full(values.shape, t) for t in mean)
                if window in covered:
                    had, had_begins, had_ends = covered[window]
                    take = (values > had) | (np.isnan(had) & ~np.isnan(values))
                    values = np.where(take, values, had)
                    begins = np.where(take, begins, had_begins)
                    ends = np.where(take, ends, had_ends)
                covered[window] = (values, begins, ends)
    return covered


def _window_said(begin: np.datetime64, end: np.datetime64) -> str:
    return f"the instant {begin}" if begin == end else f"{begin} to {end}"


@dataclass
class _Rivers:
    """What the salinity arguments add to :class:`_Kinds`: what was asked for."""

    salty_from: float
    points: list[_Point]  # the river places, the largest reach first
    reaches: np.ndarray  # km, a point each
    paths: list[Path]
    unfound: str  # why there are no paths, or ""
    covering_from: float | None  # the line of the salinity from a covering mean

    @classmethod
    def asked(
        cls,
        listed: _PlaceList,
        salinity_files: str | Path | Sequence[str | Path],
        salty_from: float,
        points_left_out: Sequence[str],
        covering_salty_from: float | None,
    ) -> _Rivers:
        """Check the arguments and find the files; open none."""
        salty_from = _finite("salty_from", salty_from)
        if covering_salty_from is not None:
            covering_salty_from = _finite("covering_salty_from", covering_salty_from)
        if isinstance(points_left_out, str) or not all(
            isinstance(p, str) for p in points_left_out
        ):
            raise ValueError(
                f"points_left_out: give a list of name patterns, not {points_left_out!r}"
            )
        if not listed.points:
            raise ValueError("points_left_out: the list of places has no points")
        names = [p.name for p in listed.points]
        out: set[str] = set()
        for pattern in points_left_out:
            matched = [n for n in names if fnmatch.fnmatchcase(n, pattern)]
            if not matched:
                raise ValueError(f"points_left_out: no point matches {pattern!r}")
            out.update(matched)
        # the larger reach first: of two points as near a cell, argmin takes it
        points = sorted(
            (p for p in listed.points if p.name not in out),
            key=listed.reach,
            reverse=True,
        )
        if not points:
            raise ValueError("points_left_out: it leaves no point")
        paths, unfound = [], ""
        try:
            paths = _salinity_paths(salinity_files)
        except (OSError, ValueError) as exc:  # the other records need no salinity
            unfound = str(exc)
        reaches = np.array([listed.reach(p) for p in points])
        return cls(salty_from, points, reaches, paths, unfound, covering_salty_from)

    def checks(self, both: str) -> list[tuple[str, str]]:
        """Return ``(check, quantity)`` of what these arguments add, in order."""
        checks = ["silent_outside_places", "silent_salty"]
        if self.covering_from is not None:
            checks.append("silent_salty_covering")
        return [(check, both) for check in checks]

    @property
    def columns(self) -> dict[str, str]:
        """The columns the table's silent cells gain, and their types."""
        if self.covering_from is None:
            return _PLACED_COLUMNS
        return _PLACED_COLUMNS | _COVERING_COLUMNS

    def places_of(
        self, lon: np.ndarray, lat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return each cell's river place, the distance to it, and if it is in it.

        The place is the nearest of those the cell is in, else the nearest of all.
        """
        km = np.stack([_haversine_km(lon, lat, p.lon, p.lat) for p in self.points])
        within = km <= self.reaches[:, None]
        inside = within.any(axis=0)
        place = np.where(
            inside, np.where(within, km, np.inf).argmin(axis=0), km.argmin(axis=0)
        )
        return place, km[place, np.arange(lon.size)], inside

    def salinity(
        self,
        wanted: dict[_Window, np.ndarray],
        rows: np.ndarray,
        cols: np.ndarray,
        shape: tuple[int, int],
    ) -> tuple[dict[_Window, np.ndarray], dict[_Window, _Cover]]:
        """Return the surface salinity of the ``wanted`` cells of each window.

        ``wanted`` gives each window's cells, as places in ``rows`` and ``cols``. The
        first result is from the records with the window as their own (see
        :func:`_read_surface`). With ``covering_from`` the second is from a covering mean
        (:func:`_read_covering`), for the averaged windows that are not in the first.
        Raises :class:`ValueError` if the files cannot be found or read.
        """
        if self.unfound:
            raise ValueError(self.unfound)
        if not wanted:
            return {}, {}
        files = [_scan(p, shape) for p in self.paths]
        # other averages (BGC) lie beside the physics ones and have no salt
        if not (files := [f for f in files if "salt" in f.variables]):
            raise ValueError("no salinity file has salt on the grid's cells")
        found = _read_surface(files, wanted, rows, cols)
        if self.covering_from is None:
            return found, {}
        others = {
            (begin, end): cells
            for (begin, end), cells in wanted.items()
            if begin < end and (begin, end) not in found
        }
        return found, _read_covering(files, others, rows, cols)


#: The columns the table's silent cells gain with the salinity arguments, and their types.
_PLACED_COLUMNS = {
    "place": "object",
    "place_km": "float64",
    "in_place": "boolean",
    "mean_records": "Int64",
    "instant_records": "Int64",
    "highest_salinity": "float64",
    "no_salinity_records": "Int64",
}
#: And those that follow them with ``covering_salty_from``.
_COVERING_COLUMNS = {
    "covering_records": "Int64",
    "highest_covering_salinity": "float64",
}


@dataclass
class _Silent:
    """The silent cell-records of :class:`_Kinds`, by river place and by salinity.

    The arrays are by cell, and set only for the cells that were silent in any record.
    """

    place: np.ndarray
    km: np.ndarray
    inside: np.ndarray
    mean_records: np.ndarray
    instant_records: np.ndarray
    highest: np.ndarray  # NaN for none
    missing: np.ndarray  # cell-records with no salinity
    covering_records: np.ndarray  # cell-records judged from a covering mean
    highest_covering: np.ndarray  # NaN for none
    unread: str = ""  # why no salinity could be read
    # the salty cell-records: [averaged, instants]
    salty_records: list[int] = field(default_factory=lambda: [0, 0])
    # (-salinity, date, cell, begin, end): the least is the saltiest, then the earliest
    highest_of: list[tuple[Any, ...] | None] = field(
        default_factory=lambda: [None, None]
    )
    saltiest: list[tuple[Any, ...]] = field(default_factory=list)
    missing_windows: list[_Window] = field(default_factory=list)
    # of the cell-records judged from a covering mean
    salty_covering: int = 0
    covering_windows: int = 0
    lengths: set[np.timedelta64] = field(default_factory=set)  # of their means
    # (-salinity, date, cell, begin, end, mean's begin, mean's end)
    highest_covering_of: tuple[Any, ...] | None = None

    @property
    def records(self) -> list[int]:
        """The silent cell-records: [averaged, instants]."""
        return [int(self.mean_records.sum()), int(self.instant_records.sum())]

    @property
    def salty(self) -> int:
        return sum(self.salty_records)

    @classmethod
    def of(
        cls,
        rivers: _Rivers,
        kinds: _Kinds,
    ) -> _Silent:
        size = kinds.lon.size
        windows = {}
        for window, bits in kinds.had.items():
            cells = np.flatnonzero(np.unpackbits(bits["silent"], count=size))
            if cells.size:
                windows[window] = cells
        ever = np.flatnonzero(kinds.silent.count)
        place = np.zeros(size, "int64")
        km = np.zeros(size)
        inside = np.zeros(size, bool)
        place[ever], km[ever], inside[ever] = rivers.places_of(
            kinds.lon[ever], kinds.lat[ever]
        )
        means, instants, none, judged = (np.zeros(size, "int64") for _ in range(4))
        highest, highest_covering = (np.full(size, np.nan) for _ in range(2))
        silent = cls(
            place, km, inside, means, instants, highest, none, judged, highest_covering
        )
        try:
            own, covering = rivers.salinity(
                windows, kinds.rows, kinds.cols, kinds.shape
            )
        except (OSError, ValueError) as exc:
            own, covering, silent.unread = {}, {}, str(exc)
        for window in sorted(windows, key=lambda w: (_middle(*w), *w)):
            cells = windows[window]
            values = own.get(window, np.full(cells.size, np.nan))
            none = np.isnan(values)
            if window in covering:
                none &= np.isnan(covering[window][0])
                silent._add_covering(window, cells, covering[window], rivers)
            if none.any():
                silent.missing[cells[none]] += 1
                silent.missing_windows.append(window)
            silent._add(window, cells, values, rivers.salty_from)
        return silent

    def _add(
        self,
        window: _Window,
        cells: np.ndarray,
        values: np.ndarray,
        salty_from: float,
    ) -> None:
        """Take the silent cells of one window and their salinity."""
        begin, end = window
        instant = int(begin == end)
        (self.mean_records, self.instant_records)[instant][cells] += 1
        self.highest[cells] = np.fmax(self.highest[cells], values)
        if np.isnan(values).all():
            return
        date = _middle(begin, end)

        def entry(k: int) -> tuple[Any, ...]:
            return (-float(values[k]), date, int(cells[k]), begin, end)

        best = entry(int(np.nanargmax(values)))
        had = self.highest_of[instant]
        self.highest_of[instant] = best if had is None else min(had, best)
        # compared as stored: a float32 limit value must count as itself
        salty = np.flatnonzero(values >= salty_from)
        self.salty_records[instant] += salty.size
        first = salty[np.lexsort((cells[salty], -values[salty]))][:_NAMED_CELLS]
        self.saltiest = sorted([*self.saltiest, *map(entry, first)])[:_NAMED_CELLS]

    def _add_covering(
        self, window: _Window, cells: np.ndarray, cover: _Cover, rivers: _Rivers
    ) -> None:
        """Take the silent cells of one window that a covering mean gives a salinity."""
        values, begins, ends = cover
        usable = np.flatnonzero(~np.isnan(values))
        if not usable.size:
            return
        self.covering_windows += 1
        self.covering_records[cells[usable]] += 1
        self.highest_covering[cells] = np.fmax(self.highest_covering[cells], values)
        # compared as stored, as in _add
        self.salty_covering += np.count_nonzero(values >= rivers.covering_from)
        k = int(np.nanargmax(values))
        # the means of one window are as long as each other
        self.lengths.add(ends[k] - begins[k])
        best = (-float(values[k]), _middle(*window), int(cells[k]), *window)
        best += (begins[k], ends[k])
        had = self.highest_covering_of
        self.highest_covering_of = best if had is None else min(had, best)

    def columns(self, rivers: _Rivers, k: int) -> dict[str, Any]:
        """Return what a row of the table's silent cell ``k`` gains."""
        values = (
            rivers.points[self.place[k]].name,
            self.km[k],
            bool(self.inside[k]),
            self.mean_records[k],
            self.instant_records[k],
            self.highest[k],
            self.missing[k],
        )
        if rivers.covering_from is not None:
            values += (self.covering_records[k], self.highest_covering[k])
        return dict(zip(rivers.columns, values, strict=True))


@dataclass
class _Kinds:
    """The cells of the records read, placed and counted by site.

    Silent and faulty cells, and with ``slow_above`` what :class:`_Exchange` holds.

    A cell is one of those read: ``rows``, ``cols``, ``lon`` and ``lat`` are theirs, and
    ``near`` says which are within the sites' distance, ``(site, cell)``. A record's date
    here is the middle of its averaging window: the instant itself for a snapshot. Records
    with the same window are copies of one: a cell is silent, or faulty, in the window if
    it is so in any copy, and counts once in it. The same holds for the cells outside
    their range and the slow ones.
    """

    sites: _Sites
    rows: np.ndarray
    cols: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    near: np.ndarray
    nearest_km: list[float]
    silent: _Tally
    exchange: _Exchange | None  # with slow_above
    rivers: _Rivers | None  # with the salinity arguments
    shape: tuple[int, int]  # the grid's (eta_rho, xi_rho)
    # by window (begin, end): its silent and its faulty cells so far, a bit a cell, and
    # with slow_above those outside their range and the slow ones
    had: dict[tuple[np.datetime64, np.datetime64], dict[str, np.ndarray]] = field(
        default_factory=dict
    )
    repeats: int = 0  # records whose window another has had
    worst: int = 0
    worst_at: tuple[np.datetime64, int] | None = None  # date and cell
    faulty: int = 0
    faulty_at: tuple[np.datetime64, int] | None = None  # the first: date and cell
    months: dict[str, np.ndarray] = field(default_factory=dict)  # silent, by site

    @classmethod
    def on(
        cls,
        grid: str | Path,
        cells: _Grid,
        sites: _Sites,
        slow_above: float | None = None,
        rivers: _Rivers | None = None,
    ) -> _Kinds:
        """Start counting, raising :class:`ValueError` if the cells cannot be placed."""
        names = ("lon_rho", "lat_rho")
        with _open(grid, "grid file") as ds:
            if missing := [n for n in names if n not in ds.variables]:
                raise ValueError(f"grid file {str(grid)!r} has no {', '.join(missing)}")
            lon, lat = (np.asarray(ds[n].values, dtype="float64") for n in names)
        if not lon.shape == lat.shape == cells.wet.shape:
            raise ValueError(
                f"grid file {str(grid)!r}: lon_rho or lat_rho is not on the cells of "
                "its mask_rho"
            )
        lon, lat = lon[cells.inside], lat[cells.inside]
        if unusable(lon).any() or unusable(lat).any():
            raise ValueError(
                f"grid file {str(grid)!r}: lon_rho or lat_rho is not usable everywhere"
            )
        near = np.zeros((len(sites.at), lon.size), bool)
        nearest = []
        for k, site in enumerate(sites.at):
            km = _haversine_km(lon, lat, site.lon, site.lat)
            near[k] = km <= sites.within_km
            nearest.append(float(km.min()))
        rows, cols = np.nonzero(cells.inside)
        exchange = None
        if slow_above is not None:
            members = [np.flatnonzero(k) for k in near]
            exchange = _Exchange(slow_above, members, _Tally.of(lon.size))
        return cls(
            sites=sites,
            rows=rows,
            cols=cols,
            lon=lon,
            lat=lat,
            near=near,
            nearest_km=nearest,
            silent=_Tally.of(lon.size),
            exchange=exchange,
            rivers=rivers,
            shape=cells.wet.shape,
        )

    @staticmethod
    def checks(sites: _Sites, both: str) -> list[tuple[str, str]]:
        """Return ``(check, quantity)`` of the silent and faulty records, in order.

        :meth:`_Exchange.checks` lists those that follow with ``slow_above``.
        """
        near = (f"silent_near.{s.name}" for s in sites.at)
        return [(check, both) for check in ("silent", "faulty", *near)]

    def add(
        self,
        begin: np.datetime64,
        end: np.datetime64,
        silent: np.ndarray,
        faulty: np.ndarray,
        outside: np.ndarray,
        read: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """Count the cells of one record that its window does not have yet."""
        masks = {"silent": silent, "faulty": faulty}
        if self.exchange:
            masks |= {"outside": outside, "slow": self.exchange.slow_cells(read)}
        new = masks
        new_window = (begin, end) not in self.had
        if not new_window:
            self.repeats += 1
            had = {
                kind: np.unpackbits(bits, count=len(silent)).view(bool)
                for kind, bits in self.had[begin, end].items()
            }
            new = {kind: now & ~had[kind] for kind, now in masks.items()}
            masks = {kind: now | had[kind] for kind, now in masks.items()}
        self.had[begin, end] = {kind: np.packbits(now) for kind, now in masks.items()}
        if self.exchange:
            self.exchange.add(begin, end, read, new["outside"], new["slow"], new_window)
        silent, new_silent, new_faulty = masks["silent"], new["silent"], new["faulty"]
        date = _middle(begin, end)
        cells = np.flatnonzero(new_silent)
        self.silent.add(cells, date)
        # of records with as many, and of faulty cells, the earliest date, then cell
        if total := int(np.count_nonzero(silent)):
            at = (date, int(np.argmax(silent)))
            if total > self.worst or (total == self.worst and at < self.worst_at):
                self.worst, self.worst_at = total, at
        if new_faulty.any():
            self.faulty += int(np.count_nonzero(new_faulty))
            at = (date, int(np.argmax(new_faulty)))
            if self.faulty_at is None or at < self.faulty_at:
                self.faulty_at = at
        month = str(date.astype("datetime64[M]"))
        in_month = self.months.setdefault(month, np.zeros(len(self.near), "int64"))
        in_month += self.near[:, cells].sum(axis=1)

    def _where(self, cell: int) -> dict[str, float]:
        return {"lon": float(self.lon[cell]), "lat": float(self.lat[cell])}

    def _said(self, cell: int) -> str:
        return (
            f"row {self.rows[cell]}, column {self.cols[cell]} (counted from 0), "
            f"lon {self.lon[cell]:g}, lat {self.lat[cell]:g}"
        )

    def extreme(self, check: str, name: str) -> tuple[str, dict[str, Any]]:
        """Return what ``slow_above`` adds to a ``min`` or ``max`` record."""
        if self.exchange is None:
            return "", {}
        _, date, cell, begin, end = self.exchange.extremes[check, name]
        said = (
            f", at {self._said(cell)} in the record of {date} (its window: {begin} to "
            f"{end})"
        )
        return said, {"where": self._where(cell), "when": str(date)}

    def _tallied(self, tally: _Tally) -> str:
        """Say how many cells and cell-records a tally holds, and name the first."""
        cells = tally.cells()
        named = "; ".join(
            f"{self._said(k)}, first {tally.first[k]}, last {tally.last[k]}"
            for k in cells[:_NAMED_CELLS]
        )
        said = (
            f"{cells.size} different cell(s), {tally.count.sum()} cell-record(s). "
            f"Those with the most records: {named}"
        )
        if cells.size > _MOST_CELLS:
            said += (
                f". The table lists {_MOST_CELLS} of the {cells.size} cells, those "
                "with the most records"
            )
        return said

    def _shared(self) -> str:
        if not self.repeats:
            return ""
        return (
            f". {self.repeats} record(s) share their window with one already "
            "counted: a cell of such a window counts once"
        )

    def _silent(
        self, record: Callable[..., CheckRecord], check: str, quantity: str
    ) -> CheckRecord:
        fields: dict[str, Any] = {"value": self.worst}
        if self.worst_at:
            date, cell = self.worst_at
            fields |= {"where": self._where(cell), "when": str(date)}
            message = (
                f"at most {self.worst} ocean cell(s) of a record hold 0 in both fields "
                "(no sensitivity was computed there): "
                f"{self._tallied(self.silent)}"
            )
        else:
            message = "no ocean cell of any record holds 0 in both fields"
        message += self._shared()
        return record(check, quantity, message, **fields)

    def _faulty(
        self, record: Callable[..., CheckRecord], check: str, quantity: str
    ) -> CheckRecord:
        message = (
            f"{self.faulty} cell-record(s) are unusable in another way (not finite, a "
            "fill, below 0, or 0 in one field only)"
        )
        fields: dict[str, Any] = {"value": self.faulty}
        if self.faulty_at:
            date, cell = self.faulty_at
            fields |= {"where": self._where(cell), "when": str(date)}
            message += f"; the first is at {self._said(cell)} in the record of {date}"
        return record(check, quantity, message, **fields)

    def _none_near(
        self, record: Callable[..., CheckRecord], check: str, quantity: str, k: int
    ) -> CheckRecord:
        site, reach = self.sites.at[k], self.sites.within_km
        return record(
            check,
            quantity,
            f"no ocean cell inside the outer ring is within {reach:g} km of "
            f"{site.name}; the nearest is {self.nearest_km[k]:.1f} km away",
            where={"lon": site.lon, "lat": site.lat},
            level=UNEVALUATED,
            cause=FAULT,
        )

    def _near_site(
        self, record: Callable[..., CheckRecord], check: str, quantity: str, k: int
    ) -> CheckRecord:
        site, reach = self.sites.at[k], self.sites.within_km
        where = {"lon": site.lon, "lat": site.lat}
        if not self.near[k].any():
            return self._none_near(record, check, quantity, k)
        months = sorted(self.months)
        counts = {m: int(self.months[m][k]) for m in months}
        total = sum(counts.values())
        within = f"within {reach:g} km of {site.name}"
        if total:
            listed = ", ".join(f"{m}: {n}" for m, n in counts.items() if n)
            message = f"{total} silent cell-record(s) {within}, by month: {listed}"
        else:
            message = f"no silent cell-record {within} from {months[0]} to {months[-1]}"
        return record(check, quantity, message, value=total, where=where, level="info")

    def _outside_cells(
        self,
        record: Callable[..., CheckRecord],
        check: str,
        quantity: str,
        ranges: str,
    ) -> CheckRecord:
        tally = self.exchange.outside
        number = int(np.count_nonzero(tally.count))
        where: dict[str, float] = {}
        if number:
            lon, lat = self.lon[tally.count > 0], self.lat[tally.count > 0]
            where = {
                "lon_min": float(lon.min()),
                "lon_max": float(lon.max()),
                "lat_min": float(lat.min()),
                "lat_max": float(lat.max()),
            }
            message = (
                f"ocean cell(s) outside {ranges} in any record, all of them at lon "
                f"{where['lon_min']:g} to {where['lon_max']:g}, lat "
                f"{where['lat_min']:g} to {where['lat_max']:g}: {self._tallied(tally)}"
            )
        else:
            message = f"no ocean cell of any record is outside {ranges}"
        message += self._shared()
        return record(check, quantity, message, value=number, where=where, level="info")

    def _slow_site(
        self, record: Callable[..., CheckRecord], check: str, quantity: str, k: int
    ) -> CheckRecord:
        site, reach = self.sites.at[k], self.sites.within_km
        if not self.exchange.members[k].size:
            return self._none_near(record, check, quantity, k)
        months = sorted(self.exchange.windows)
        columns = {m: self._slow_columns(k, m) for m in months}
        total = sum(int(c["slow_records"]) for c in columns.values())
        within = f"within {reach:g} km of {site.name}"
        above = f"ddic_dco2 above {self.exchange.above:g}"
        if total:
            listed = "; ".join(
                f"{m}: {c['slow_records']} of {c['cell_records']} "
                f"({c['slow_pct']:.3g} %), largest {c['largest']:.6g}"
                for m, c in columns.items()
                if c["slow_records"]
            )
            message = (
                f"{total} cell-record(s) {within} have {above}. By month, of all the "
                f"cell-records read there: {listed}"
            )
        else:
            message = (
                f"no cell-record {within} has {above} from {months[0]} to {months[-1]}"
            )
        where = {"lon": site.lon, "lat": site.lat}
        return record(check, quantity, message, value=total, where=where, level="info")

    @cached_property
    def placed(self) -> _Silent:
        """The silent cells by place and salinity; read once, after the last record."""
        return _Silent.of(self.rivers, self)

    def _outside_places(
        self, record: Callable[..., CheckRecord], check: str, quantity: str
    ) -> CheckRecord:
        placed, points = self.placed, self.rivers.points
        count = np.where(placed.inside, 0, self.silent.count)
        outside = _Tally(count, self.silent.first, self.silent.last)
        cells = np.flatnonzero(count)
        number = int(count.sum())
        fields: dict[str, Any] = {"value": number}
        if number:
            named = "; ".join(
                f"{self._said(k)}, nearest river place {points[placed.place[k]].name} "
                f"at {placed.km[k]:.1f} km"
                for k in outside.cells()[:_NAMED_CELLS]
            )
            message = (
                f"{number} silent cell-record(s), of {cells.size} different cell(s), "
                f"are outside every river place. Those with the most records: {named}"
            )
            first = cells[np.lexsort((cells, self.silent.first[cells].astype("int64")))]
            fields |= {
                "where": self._where(first[0]),
                "when": str(self.silent.first[first[0]]),
            }
        else:
            message = "no silent cell-record is outside the river places"
            ever = self.silent.count > 0
            by_place = [
                f"{p.name}: {cells.size} cell(s), {self.silent.count[cells].sum()} "
                "cell-record(s)"
                for k, p in enumerate(points)
                if (cells := np.flatnonzero(ever & (placed.place == k))).size
            ]
            if by_place:
                message += f". Silent in each place: {'; '.join(by_place)}"
        return record(check, quantity, message + self._shared(), **fields)

    def _salt_said(self, entry: tuple[Any, ...]) -> str:
        value, _, cell, begin, end = entry
        return f"{-value:.6g} at {self._said(cell)}, {_window_said(begin, end)}"

    def _salty(
        self, record: Callable[..., CheckRecord], check: str, quantity: str
    ) -> CheckRecord:
        placed, limit = self.placed, self.rivers.salty_from
        unevaluated = {"level": UNEVALUATED, "cause": FAULT}
        if placed.unread:
            return record(
                check, quantity, f"could not evaluate: {placed.unread}", **unevaluated
            )
        if not self.silent.count.any():
            message = "no ocean cell of any record is silent, so no salinity was read"
            return record(check, quantity, message, value=0)
        (means, instants), (salty_means, salty_instants) = (
            placed.records,
            placed.salty_records,
        )
        covered = int(placed.covering_records.sum())
        message = (
            f"{placed.salty} silent cell-record(s) have a surface salinity of {limit:g} "
            f"or more over their own window: {salty_means} of {means - covered} "
            f"averaged and {salty_instants} of {instants} instantaneous one(s)"
        )
        if covered:
            message += (
                f". {covered} more, with no record of their own window, are left to "
                "silent_salty_covering"
            )
        for what, entry in zip(
            ("an averaged window", "an instant"), placed.highest_of, strict=True
        ):
            if entry:
                message += f". Highest in {what}: {self._salt_said(entry)}"
        if placed.saltiest:
            named = "; ".join(map(self._salt_said, placed.saltiest))
            message += f". The saltiest of the salty ones: {named}"
        if missing := int(placed.missing.sum()):
            windows = "; ".join(
                _window_said(*w) for w in placed.missing_windows[:_NAMED_CELLS]
            )
            nor = ""
            if self.rivers.covering_from is not None:
                nor = (
                    ", nor, for an averaged one without a record of its own, of a mean "
                    "that covers it; an instant is never judged from a mean"
                )
            message += (
                f". {missing} silent cell-record(s) have no salinity (no file holds a "
                f"usable value of their window{nor}), in {len(placed.missing_windows)} "
                f"window(s), among them: {windows}"
            )
        message += self._shared()
        if missing:
            return record(
                check, quantity, f"could not evaluate: {message}", **unevaluated
            )
        fields: dict[str, Any] = {"value": placed.salty}
        if placed.saltiest:
            _, date, cell, *_ = placed.saltiest[0]
            fields |= {"where": self._where(cell), "when": str(date)}
        return record(check, quantity, message, **fields)

    def _salty_covering(
        self, record: Callable[..., CheckRecord], check: str, quantity: str
    ) -> CheckRecord:
        placed, limit = self.placed, self.rivers.covering_from
        unevaluated = {"level": UNEVALUATED, "cause": FAULT}
        if placed.unread:
            return record(
                check, quantity, f"could not evaluate: {placed.unread}", **unevaluated
            )
        if not self.silent.count.any():
            message = "no ocean cell of any record is silent, so no salinity was read"
            return record(check, quantity, message, value=0)
        covered = int(placed.covering_records.sum())
        message = (
            f"{placed.salty_covering} silent cell-record(s) have a surface salinity of "
            f"{limit:g} or more in a mean that covers their window. {covered} "
            f"cell-record(s), in {placed.covering_windows} window(s), were judged so"
        )
        fields: dict[str, Any] = {"value": placed.salty_covering}
        if best := placed.highest_covering_of:
            day = np.timedelta64(1, "D")
            days = dict.fromkeys(
                f"{n / day:.3g}" for n in (min(placed.lengths), max(placed.lengths))
            )
            *entry, begin, end = best
            message += (
                f", from means of {' to '.join(days)} day(s). The highest: "
                f"{self._salt_said(entry)}, in the mean of {begin} to {end}"
            )
            if placed.salty_covering:
                fields |= {"where": self._where(best[2]), "when": str(best[1])}
        if missing := int(placed.missing.sum()):
            message += (
                f". {missing} silent cell-record(s) have no salinity, of their own "
                "window or of a covering mean: see silent_salty"
            )
        message += self._shared()
        if missing:
            return record(
                check, quantity, f"could not evaluate: {message}", **unevaluated
            )
        return record(check, quantity, message, **fields)

    def records(
        self, record: Callable[..., CheckRecord], both: str, ranges: str
    ) -> list[CheckRecord]:
        silent, faulty, *near = self.checks(self.sites, both)
        records = [
            self._silent(record, *silent),
            self._faulty(record, *faulty),
            *(self._near_site(record, *c, k) for k, c in enumerate(near)),
        ]
        if self.rivers:
            outside_places, salty, *covering = self.rivers.checks(both)
            records.append(self._outside_places(record, *outside_places))
            records.append(self._salty(record, *salty))
            records += [self._salty_covering(record, *c) for c in covering]
        if self.exchange:
            outside, *slow = _Exchange.checks(self.sites, both)
            records.append(self._outside_cells(record, *outside, ranges))
            records += [self._slow_site(record, *c, k) for k, c in enumerate(slow)]
        return records

    def _cell_rows(self, tally: _Tally, kind: str) -> list[dict[str, Any]]:
        return [
            {
                "name": f"{kind}_{self.rows[k]}_{self.cols[k]}",
                "kind": kind,
                "row": self.rows[k],
                "column": self.cols[k],
                **self._where(k),
                "records": tally.count[k],
                "first": str(tally.first[k]),
                "last": str(tally.last[k]),
            }
            for k in tally.cells()[:_MOST_CELLS]
        ]

    def _slow_columns(self, k: int, month: str) -> dict[str, Any]:
        exchange = self.exchange
        cells = exchange.members[k].size
        records = cells * exchange.windows[month]
        number = exchange.slow[month][k]
        largest = exchange.largest[month][k]
        return {
            "cells": cells,
            "cell_records": records,
            "slow_records": number,
            "slow_pct": 100 * number / records,
            "largest": largest if np.isfinite(largest) else np.nan,
        }

    def table(self) -> pd.DataFrame:
        """Return a row for each cell listed, and for each site and month."""
        rows = self._cell_rows(self.silent, "cell")
        if self.rivers:
            for row, k in zip(rows, self.silent.cells()[:_MOST_CELLS], strict=True):
                row |= self.placed.columns(self.rivers, k)
        if self.exchange:
            rows += self._cell_rows(self.exchange.outside, "outside")
        for k, site in enumerate(self.sites.at):
            for month in sorted(self.months):
                row = {
                    "name": site.name,
                    "kind": "site",
                    "month": month,
                    "lat": site.lat,
                    "lon": site.lon,
                    "within_km": self.sites.within_km,
                }
                if self.near[k].any():  # else the count is not known, and not 0
                    row["silent_records"] = self.months[month][k]
                    if self.exchange:
                        row |= self._slow_columns(k, month)
                rows.append(row)
        columns = (
            "name kind row column lat lon records first last month within_km "
            "silent_records"
        ).split()
        types = dict.fromkeys(("row", "column", "records", "silent_records"), "Int64")
        if self.exchange:
            counts = ("cells", "cell_records", "slow_records")
            shares = ("slow_pct", "largest")
            columns += [*counts, *shares]
            types |= dict.fromkeys(counts, "Int64") | dict.fromkeys(shares, "float64")
        if self.rivers:
            columns += self.rivers.columns
            types |= self.rivers.columns
        return pd.DataFrame(rows, columns=columns).astype(types).set_index("name")


def sensitivities(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    *,
    dco2_range: Sequence[float],
    dalk_range: Sequence[float],
    places: str | Path | None = None,
    slow_above: float | None = None,
    salinity_files: str | Path | Sequence[str | Path] | None = None,
    salty_from: float | None = None,
    points_left_out: Sequence[str] | None = None,
    covering_salty_from: float | None = None,
) -> CheckResult:
    """Check the values of the carbonate sensitivities that a CDR-Lite run will read.

    For a suite's ``check:`` page. ``ddic_dco2`` and ``ddic_dalk`` of every record of
    the ``_cdrgas`` files are read at the ocean cells inside the grid's outermost ring.
    A value is *unusable* when it is not finite, is a fill, or is not above 0: the model
    exchanges no gas there, or a wrong amount, without a message.

    Parameters
    ----------
    files
        The ``_cdrgas`` files: a file, a folder, a glob pattern, or a list of them.
    grid
        The run's ROMS grid file.
    dco2_range, dalk_range
        ``(low, high)``: the values of ``ddic_dco2`` and ``ddic_dalk`` that are expected.
    places
        A list of places (YAML), as :func:`~ocean_metrics.salinity_checks.low_salinity`
        reads it; its ``sites`` (``within_km`` and ``at``) are used, and with the
        salinity arguments its ``points``. With it, the cells
        where both fields are exactly 0 (*silent*: the model computed no sensitivity)
        are told apart from the other unusable ones (*faulty*) and counted by site.
        The grid then needs ``lon_rho`` and ``lat_rho``. A list that is wrong or has no
        ``sites`` raises :class:`ValueError`.
    slow_above
        A value of ``ddic_dco2`` above which a cell counts as slow to exchange gas
        (the gas transfer velocity is divided by it); a finite number above 0. It needs
        ``places``. With it, ``.min`` and ``.max`` say where and when, and there are the
        records ``outside_cells`` and ``slow_near.<site>`` described below.
    salinity_files
        Files of the run that wrote the sensitivities, for the surface salinity of the
        silent cells: a file, a folder (its ``*_avg.*.nc`` and ``*_rst.*.nc`` files), a
        glob pattern, or a list of them. They are opened only if a cell is silent. Give
        it, ``salty_from`` and ``points_left_out`` together, with ``places``.
    salty_from
        A surface salinity of this or more counts as salty; a finite number.
    points_left_out
        Name patterns (:func:`fnmatch.fnmatchcase`) of the ``points`` of ``places``
        that are not river places; ``[]`` to take all. Each must match a point, and at
        least one point must be left. A cell is in a river place if it is within the
        point's reach; of several, it belongs to the nearest.
    covering_salty_from
        With the three arguments above: judge a silent cell-record of an averaged window
        that no record of ``salinity_files`` has as its own from the shortest mean that
        contains the window (of several as short, the highest usable value in each cell),
        and count it as salty from this surface salinity or more; a finite number. An
        instant is never judged from a mean.

    Returns
    -------
    CheckResult
        ``cdr_sensitivity.unusable``, the largest count of cells in a record where
        either field is unusable, with the date and place of one of them;
        ``cdr_sensitivity.outside``, the largest count of cells in a record with a
        usable value outside its range; and ``cdr_sensitivity.min`` and ``.max`` of
        each field's usable values, at level ``info``. The first two are for a limits
        file to judge. Files that cannot be read, or lack a field, give ``unevaluated``
        records with the cause ``fault``.

        With ``places``, also ``cdr_sensitivity.silent``, the largest count of silent
        cells in a record; ``cdr_sensitivity.faulty``, the faulty cell-records of all
        records; and ``cdr_sensitivity.silent_near.<site>``, the silent cell-records
        near each site, at level ``info``, or ``unevaluated`` if no cell that is read
        is that near. The table then has a row for each silent cell (at most 1,000)
        and for each site and month.

        Records with the same averaging window (begin and end equal to the second), as
        files that overlap have, count as one in these: a cell is silent, or faulty, in
        it if it is so in any of them, also where they differ, and counts once. So a
        cell that is silent in one copy and faulty in another counts as both.

        The dates of these records and of the table are the middle of a record's
        averaging window (the instant itself for an instantaneous record), and the
        month is that of this date. ``.unusable`` gives the end of the window.

        With ``slow_above`` too:

        * ``.min`` and ``.max`` have the ``where`` and ``when`` of the value (of equal
          values the earliest record, then the first cell), and their message gives the
          cell and the record's window. If the grid's cells cannot be placed they are
          as without ``slow_above``. ``when`` is the middle of the record's window
          (``.unusable`` gives the end), and an extreme is taken over all copies of a
          window.
        * ``cdr_sensitivity.outside_cells`` (``info``): the number of different cells
          that were outside their range in any record. The message counts the
          cell-records, names five cells and gives the smallest and largest longitude
          and latitude of all of them, which ``where`` holds too (``lon_min``,
          ``lon_max``, ``lat_min``, ``lat_max``). The table has a row of kind
          ``outside`` for each (at most 1,000).
        * ``cdr_sensitivity.slow_near.<site>`` (``info``): the cell-records near the
          site with a usable ``ddic_dco2`` above ``slow_above``, whatever
          ``ddic_dalk`` holds. The message gives each month that has any: their number,
          the number of all cell-records read there (silent and faulty ones too), the
          share in percent and the largest usable ``ddic_dco2``. The table's ``site``
          rows gain ``cells``, ``cell_records``, ``slow_records``, ``slow_pct`` and
          ``largest``. A site with no cell that near is ``unevaluated``.

        Outside and slow cells, too, count once in a window that files share: a cell
        is outside, or slow, in it if it is so in any copy. The share is of the cells
        near the site in every *window* of the month, not in every record.

        With ``salinity_files``, ``salty_from`` and ``points_left_out`` too, after
        ``silent_near.<site>``, both without a level, for a limits file to name:

        * ``cdr_sensitivity.silent_outside_places``: the silent cell-records in cells
          outside every river place.
        * ``cdr_sensitivity.silent_salty``: the silent cell-records whose surface
          salinity (the last ``s_rho`` level of ``salt``, over the record's own
          begin and end) is ``salty_from`` or more. It is ``unevaluated``, with the
          cause ``fault``, if any silent cell-record has no salinity, or if the files
          cannot be found or read.

        With ``covering_salty_from`` too, a third follows them, without a level:

        * ``cdr_sensitivity.silent_salty_covering``: the silent cell-records judged from
          a covering mean whose salinity in it is ``covering_salty_from`` or more.
          ``silent_salty`` then counts only those with a record of their own window.
          Both are ``unevaluated``, with the cause ``fault``, if a silent cell-record
          has neither salinity, or if the files cannot be found or read.

        The guide says which record gives the salinity, and what columns the table
        gains.
    """
    ranges = {
        "ddic_dco2": _range("dco2_range", dco2_range),
        "ddic_dalk": _range("dalk_range", dalk_range),
    }
    if slow_above is not None:
        slow_above = _positive("slow_above", slow_above)
        if places is None:
            raise ValueError("slow_above: give places too: its records are by site")
    own = {
        "salinity_files": salinity_files,
        "salty_from": salty_from,
        "points_left_out": points_left_out,
    }
    asked = own | {"covering_salty_from": covering_salty_from}
    if given := [k for k, v in asked.items() if v is not None]:
        if missing := [k for k, v in (own | {"places": places}).items() if v is None]:
            raise ValueError(f"{', '.join(given)}: give {', '.join(missing)} too")
    sites = rivers = None
    if places is not None:
        listed = _read_places(places)
        sites = listed.sites
        if sites is None:
            raise ValueError(f"list of places {str(places)!r} has no sites")
        if given:
            rivers = _Rivers.asked(listed, **asked)
    source = _name_files(files)
    both = ", ".join(ranges)

    def record(check: str, quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr_sensitivity.{check}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    def unread(checks: Sequence[tuple[str, str]], why: Exception) -> list[CheckRecord]:
        return [
            record(
                check,
                quantity,
                f"could not evaluate: {why}",
                level=UNEVALUATED,
                cause=FAULT,
            )
            for check, quantity in checks
        ]

    new = _Kinds.checks(sites, both) if sites else []  # what places adds
    if rivers:
        new += rivers.checks(both)
    if slow_above is not None:
        new += _Exchange.checks(sites, both)
    kinds: _Kinds | None = None
    unplaced: Exception | None = None  # why there are no kinds, though asked for
    worst: dict[str, int] = {"unusable": -1, "outside": -1}
    found: tuple[str, int, int] | None = None  # date and cell of an unusable value
    low = dict.fromkeys(ranges, np.inf)
    high = dict.fromkeys(ranges, -np.inf)
    try:
        cells = _read_grid(grid)
        rows, cols = np.nonzero(cells.inside)
        if sites:
            try:
                kinds = _Kinds.on(grid, cells, sites, slow_above, rivers)
            except (OSError, ValueError) as exc:  # the other records need no places
                unplaced = exc
        for file in _scan_all(_find(files, "cdrgas"), cells.wet.shape):
            if missing := [n for n in ranges if n not in file.variables]:
                raise ValueError(f"{file.path.name} has no {', '.join(missing)}")
            with _open(file.path, "output file") as ds:
                for i, at in enumerate(file.end):
                    bad = np.zeros(len(rows), bool)
                    outside = np.zeros(len(rows), bool)
                    silent = np.ones(len(rows), bool)
                    read = {}
                    for name, (lowest, highest) in ranges.items():
                        values, none = _sensitivity(ds, name, i, cells.inside)
                        read[name] = (values, none)
                        bad |= none
                        silent &= values == 0
                        outside |= ~none & ((values < lowest) | (values > highest))
                        if not none.all():
                            low[name] = min(low[name], float(values[~none].min()))
                            high[name] = max(high[name], float(values[~none].max()))
                    if bad.sum() > max(worst["unusable"], 0):
                        k = int(np.argmax(bad))
                        found = (str(at), int(rows[k]), int(cols[k]))
                    worst["unusable"] = max(worst["unusable"], int(bad.sum()))
                    worst["outside"] = max(worst["outside"], int(outside.sum()))
                    if kinds:
                        kinds.add(
                            file.begin[i], at, silent, bad & ~silent, outside, read
                        )
        where = _place(grid, *found[1:]) if found else {}
    except (OSError, ValueError) as exc:
        return CheckResult(unread([*((check, both) for check in worst), *new], exc))
    example = ""
    if found:
        place = ", ".join(f"{k} {v:g}" for k, v in where.items())
        example = f", for one at {place} in the record of {found[0]}"
    outside_of = " or ".join(f"{a:g} to {b:g} ({n})" for n, (a, b) in ranges.items())
    records = [
        record(
            "unusable",
            both,
            f"at most {worst['unusable']} ocean cell(s) of a record have no usable "
            f"sensitivity (not finite, a fill, or not above 0){example}",
            value=worst["unusable"],
            where=where,
            when=found[0] if found else None,
        ),
        record(
            "outside",
            both,
            f"at most {worst['outside']} ocean cell(s) of a record are outside "
            + outside_of,
            value=worst["outside"],
        ),
    ]
    for name in ranges:
        for check, value in (("min", low[name]), ("max", high[name])):
            if np.isfinite(value):
                said, at_cell = kinds.extreme(check, name) if kinds else ("", {})
                records.append(
                    record(
                        check,
                        name,
                        f"the {check} of its usable values is {value:.6g}{said}",
                        value=value,
                        level="info",
                        **at_cell,
                    )
                )
    if unplaced:
        records += unread(new, unplaced)
    if kinds:
        records += kinds.records(record, both, outside_of)
    return CheckResult(records, kinds.table() if kinds else None)


# -- a year of sensitivities repeated -----------------------------------------------------

#: The two fields of a ``_cdrgas`` record that a run reads, and their time variables.
_REPEATED = ("ddic_dco2", "ddic_dalk")
_REPEATED_TIMES = tuple(f"{name}_time" for name in _REPEATED)


class _Held:
    """One netCDF file held open, read as stored, until another is asked for.

    :func:`_open` masks fills to NaN, which would make a fill and a NaN alike. A file
    that cannot be opened or read raises a :class:`ValueError` that names it.
    """

    def __init__(self, what: str) -> None:
        self.what = what
        self.path: Path | None = None
        self.ds: Any = None

    def close(self) -> None:
        if self.ds is not None:
            self.ds.close()
        self.path = self.ds = None

    @contextlib.contextmanager
    def reading(self, path: Path) -> Iterator[Any]:
        import netCDF4

        try:
            if path != self.path:
                self.close()
                self.ds = netCDF4.Dataset(path)
                self.ds.set_auto_maskandscale(False)
                self.path = path
            yield self.ds
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                f"{self.what} {str(path)!r} cannot be read: {exc}"
            ) from exc


def _record_dates(
    held: _Held, path: Path, shape: tuple[int, int]
) -> tuple[list[str], str]:
    """Return each record's date in a ``_cdrgas`` file, and the file's reference date.

    Dates are ``YYYY-MM-DDTHH:MM:SS``.
    """
    what = held.what
    with held.reading(path) as ds:
        needed = ("ocean_time", *_REPEATED, *_REPEATED_TIMES)
        if missing := [n for n in needed if n not in ds.variables]:
            raise ValueError(f"{what} {str(path)!r} has no {', '.join(missing)}")
        for name in _REPEATED:
            dims = ds[name].dimensions
            if dims != ("time", "eta_rho", "xi_rho") or ds[name].shape[1:] != shape:
                raise ValueError(
                    f"{what} {str(path)!r}: {name} {dims} {ds[name].shape} is not on "
                    f"the grid {shape}"
                )
        for name in _REPEATED_TIMES:
            units = str(getattr(ds[name], "units", ""))
            if not units.startswith("day"):
                raise ValueError(
                    f"{what} {str(path)!r}: {name} is not in days (units {units!r})"
                )
        attrs = {k: ds["ocean_time"].getncattr(k) for k in ds["ocean_time"].ncattrs()}
        epoch = roms.time_epoch(attrs, {})
        if epoch is None:
            raise ValueError(
                f"{what} {str(path)!r}: ocean_time's long_name "
                f"({attrs.get('long_name')!r}) gives no date to count from"
            )
        days, alk_days = (np.asarray(ds[n][:], "float64") for n in _REPEATED_TIMES)
    if not len(days):
        raise ValueError(f"{what} {str(path)!r} has no records")
    if not (np.isfinite(days).all() and np.isfinite(alk_days).all()):
        raise ValueError(f"{what} {str(path)!r} has a record time that is not finite")
    if not np.array_equal(days, alk_days):
        raise ValueError(
            f"{what} {str(path)!r}: {' and '.join(_REPEATED_TIMES)} are not the same "
            "times in every record"
        )
    return [str(d) for d in roms.decode_relative_time(days, 86400, epoch)], epoch


def _record_values(
    held: _Held, path: Path, index: int, cells: np.ndarray
) -> list[np.ndarray]:
    """Return both fields of one record at ``cells``, in the machine's byte order."""
    with held.reading(path) as ds:
        found = [np.asarray(ds[name][index])[cells] for name in _REPEATED]
    return [v.astype(v.dtype.newbyteorder("="), copy=False) for v in found]


def _unlike(mine: list[np.ndarray], theirs: list[np.ndarray]) -> np.ndarray:
    """Return the cells at which either field differs in any bit, or in its type."""
    differ = np.zeros(len(mine[0]), bool)
    for a, b in zip(mine, theirs):
        if a.dtype != b.dtype:
            differ[:] = True
            continue
        bits = f"u{a.dtype.itemsize}"
        differ |= a.view(bits) != b.view(bits)
    return differ


def _source_date(date: str, source_year: int, leap: bool) -> str:
    """Return the date in the source year that a record of ``date`` repeats.

    The instant that ends a year repeats the instant that ends the source year; the one
    that starts the source year is not a part of it.
    """
    after = date[5:]
    if after == "01-01T00:00:00":
        return f"{source_year + 1:04d}-{after}"
    if after.startswith("02-29") and not leap:
        after = "02-28" + after[5:]
    return f"{source_year:04d}-{after}"


def _asked_dates(source_dates: Iterable[str], source_year: int, year: int) -> set[str]:
    """Return the dates that a copy of the source year for ``year`` must hold."""
    after_source = f"{source_year + 1:04d}-01-01T00:00:00"
    leap_day = calendar.isleap(year)
    asked = set()
    for at in source_dates:
        if at == after_source:
            asked.add(f"{year + 1:04d}{at[4:]}")
            continue
        day, time = at[4:10], at[10:]
        if day != "-02-29" or leap_day:
            asked.add(f"{year:04d}{day}{time}")
        if day == "-02-28" and leap_day and not calendar.isleap(source_year):
            asked.add(f"{year:04d}-02-29{time}")
    return asked


def repeated_year(
    files: str | Path | Sequence[str | Path],
    source_files: str | Path | Sequence[str | Path],
    grid: str | Path,
    *,
    source_year: int,
    years: Sequence[int],
) -> CheckResult:
    """Check that ``_cdrgas`` files repeat one year of other ``_cdrgas`` files.

    For a suite's ``check:`` page. A CDR-Lite run longer than the run that wrote its
    sensitivities reads copies of that run's last year, with new dates. Every record of
    ``files`` is compared with the record of ``source_files`` that has its month, day
    and time of day in ``source_year`` (29 February: 28 February's when the source year
    has none). ``ddic_dco2`` and ``ddic_dalk`` must be the same bit for bit in every
    ocean cell inside the grid's outermost ring.

    The source year is every record after ``source_year``-01-01 00:00 up to and
    including 00:00 on the next 1 January, so a record of ``files`` at 00:00 on any
    1 January repeats the latter. Of source records at the same time the first is used,
    as the model reads them. A record's time is its ``ddic_dco2_time``, rounded to the
    second.

    Parameters
    ----------
    files
        The files to check: a file, a folder, a glob pattern, or a list of them.
    source_files
        The files that hold the source year, given likewise, in the order the model
        reads them.
    grid
        The run's ROMS grid file.
    source_year
        The year that ``files`` repeat.
    years
        The later years that ``files`` must hold.

    Returns
    -------
    CheckResult
        For a limits file to judge: ``cdr_repeat.different``, the number of records of
        ``files`` with a cell that differs, with the place and date of the first;
        ``cdr_repeat.missing``, the number of records that ``years`` ask for and
        ``files`` lack, going by the dates of the source year;
        ``cdr_repeat.unmatched``, the number of records of ``files`` at the time of an
        earlier one, of a year not in ``years``, or without a source record of their
        date. ``cdr_repeat.read``, the number of records compared and the years they
        cover, is at level ``info``. Where no record is compared, ``.different`` and
        ``.read`` are ``unevaluated``; where the source year holds no record,
        ``.missing`` is too; where files cannot be read, all four are. Their cause is
        ``fault``. Files count as unreadable if ``ddic_dco2_time`` and
        ``ddic_dalk_time`` are not the same times in days, or if the files do not all
        count from one reference date.

    Raises
    ------
    ValueError
        If ``years`` is not a list of different years after ``source_year``.
    """
    if (
        not isinstance(years, (list, tuple))
        or not years
        or not all(isinstance(y, numbers.Integral) for y in years)
        or len(set(years)) != len(years)
        or min(years) <= source_year
    ):
        raise ValueError(
            f"years must be a list of different years after {source_year}: {years!r}"
        )
    name = _name_files(files)

    def record(check: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr_repeat.{check}",
            source=name,
            quantity=", ".join(_REPEATED),
            message=message,
            **fields,
        )

    def unread(check: str, why: str) -> CheckRecord:
        return record(
            check, f"could not evaluate: {why}", level=UNEVALUATED, cause=FAULT
        )

    leap = calendar.isleap(source_year)
    first = f"{source_year:04d}-01-01T00:00:00"
    last = f"{source_year + 1:04d}-01-01T00:00:00"
    total = compared = different = left_out = differing = 0
    doubled = stray = unsourced = 0
    covered: set[int] = set()
    seen: set[str] = set()  # the dates of ``files``
    example: tuple[str, int, int] | None = None  # date and cell of the first
    where: dict[str, float] = {}
    reference: tuple[str, Path] | None = None
    # ``earlier`` reads the kept one of two source records at one time
    held = source_in, earlier, output_in = (
        _Held("source file"),
        _Held("source file"),
        _Held("output file"),
    )

    def dated(reader: _Held, path: Path) -> list[str]:
        nonlocal reference
        dates, epoch = _record_dates(reader, path, shape)
        reference = reference or (epoch, path)
        if epoch != reference[0]:
            raise ValueError(
                f"{str(path)!r} counts from {epoch} and {str(reference[1])!r} from "
                f"{reference[0]}"
            )
        return dates

    try:
        cells = _read_grid(grid)
        shape, inside = cells.wet.shape, cells.inside
        rows, cols = np.nonzero(inside)
        source: dict[str, tuple[Path, int]] = {}
        for path in _find(source_files, "cdrgas"):
            for i, at in enumerate(dated(source_in, path)):
                if not first < at <= last:
                    continue
                if at not in source:
                    source[at] = (path, i)
                    continue
                left_out += 1
                kept = _record_values(earlier, *source[at], inside)
                other = _record_values(source_in, path, i, inside)
                differing += bool(_unlike(kept, other).any())
        for path in _find(files, "cdrgas"):
            for i, now in enumerate(dated(output_in, path)):
                total += 1
                year = int(now[:4])
                # 00:00 on 1 January ends the year before and starts its own
                of = {year, year - 1} if now[4:] == "-01-01T00:00:00" else {year}
                then = source.get(_source_date(now, source_year, leap))
                if now in seen:
                    doubled += 1
                elif not of & set(years):
                    stray += 1
                elif then is None:
                    unsourced += 1
                seen.add(now)
                if then is None:
                    continue
                compared += 1
                # the instant that ends a year belongs to it
                covered.add(year - 1 if len(of) > 1 else year)
                unlike = _unlike(
                    _record_values(output_in, path, i, inside),
                    _record_values(source_in, *then, inside),
                )
                if unlike.any():
                    different += 1
                    if example is None:
                        k = int(np.argmax(unlike))
                        example = (now, int(rows[k]), int(cols[k]))
        if example:
            where = _place(grid, *example[1:])
    except (OSError, ValueError) as exc:
        return CheckResult(
            [unread(c, str(exc)) for c in ("different", "missing", "unmatched", "read")]
        )
    finally:
        for reader in held:
            reader.close()

    lacking = {y: sorted(_asked_dates(source, source_year, y) - seen) for y in years}
    count = sum(map(len, lacking.values()))
    detail = ""
    if count:
        by_year = ", ".join(f"{len(d)} of {y}" for y, d in sorted(lacking.items()) if d)
        detail = (
            f" ({by_year}); the first is {min(d[0] for d in lacking.values() if d)}"
        )
    if source:
        missing = record(
            "missing", f"{count} record(s) are missing{detail}", value=count
        )
    else:
        missing = unread("missing", f"the source files hold no record of {source_year}")
    doubles = (
        f"{left_out} source record(s) at the time of an earlier one were left out, "
        f"{differing} of which differ from it"
    )
    unmatched = doubled + stray + unsourced
    extra = record(
        "unmatched",
        f"{unmatched} of {total} record(s) are unmatched: {doubled} at the time of an "
        f"earlier one, {stray} of a year not asked for, {unsourced} without a source "
        f"record of their date in {source_year}",
        value=unmatched,
    )
    if not compared:
        why = (
            f"none of {total} record(s) has a source record to compare with; {doubles}"
        )
        return CheckResult(
            [unread("different", why), missing, extra, unread("read", why)]
        )

    found = ""
    if example:
        place = ", ".join(f"{k} {v:g}" for k, v in where.items())
        found = f"; the first is that of {example[0]}, at {place}"
    spanned = ", ".join(str(y) for y in sorted(covered))
    return CheckResult(
        [
            record(
                "different",
                f"{different} of {compared} record(s) compared differ from those of "
                f"{source_year}{found}",
                value=different,
                where=where,
                when=example[0] if example else None,
            ),
            missing,
            extra,
            record(
                "read",
                f"{compared} record(s) of {spanned} were compared with {source_year}; "
                f"{doubles}",
                value=compared,
                level="info",
            ),
        ]
    )


# -- the command line ---------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Write the efficiency table, print a line per release, and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m ocean_metrics.cdr_lite",
        description="Write a table of the CDR efficiency of every release of a CDR-Lite "
        "run, against time since it began.",
        epilog="Exit status: 0 every release was evaluated, or has not begun; 3 one or "
        "more could not be (the lines say why).",
    )
    parser.add_argument(
        "files", nargs="+", help="the run's _cdrtrc files, or folders that hold them"
    )
    parser.add_argument("--grid", required=True, help="the run's ROMS grid file")
    parser.add_argument("--forcing", required=True, help="the run's CDR forcing file")
    parser.add_argument(
        "--output",
        required=True,
        help="the table to write, as OUTPUT.nc and OUTPUT.csv",
    )
    parser.add_argument(
        "--time-interpolation",
        action="store_true",
        help="the run interpolated the forcing in time (cdr_time_interpolation)",
    )
    parser.add_argument(
        "--time-step",
        type=float,
        default=_TIME_STEP,
        help="the model's time step in s, or more (default: %(default)g)",
    )
    args = parser.parse_args(argv)
    records = efficiency(
        args.files,
        args.grid,
        args.forcing,
        Path(args.output).expanduser().absolute(),
        time_interpolation=args.time_interpolation,
        time_step=args.time_step,
    )
    for record in records:
        print(describe(record))
    return 3 if any(r.level == UNEVALUATED for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
