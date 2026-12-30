r"""Whether the tracer budget of a CDR-Lite run closes, for ``check:`` pages.

For each tracer of a CDR-Lite run, in mol, from ``start`` to the time of a restart::

    miss = added + from the air - (in the domain - in the domain at start) - exported

* added: from the release forcing file, by the record that each model step takes;
* from the air: ``FG_<DIC tracer>`` of the ``_cdrtrc`` window means (DIC tracers only);
* in the domain: tracer times layer thickness (with the restart's own ``zeta``) times
  area, over the ocean cells inside the grid's outermost ring;
* exported: the ``<tracer>_add_<side>`` window means of the ``_uscl`` files.

What the ``_uscl`` files hold is set by roms-marbl-gpu's ``src/host/upscale_out.F90``:
the flux through each face between the outer ring and the first interior cells, positive
**out** of the domain on all four sides, in mmol/s (meq/s for alkalinity) per face and
layer, as the mean over every model step of the window; and beside the fluxes of each
open side ``h_<side>``, the last variable written for it, the mean thickness of the ring's
cells, corners included (0 on land of no depth). A record whose thickness has a value
that is not finite, or none above 0, was not written. The model defines every open side
as it creates a file, so the files of one run have the same sides.

Only a release forcing that holds each record until the next is supported
(``cdr_time_interpolation = .false.``).

The files are read directly, one tracer of one record at a time. See "Does the budget
close" in ``docs/guide/cdr-lite.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ocean_metrics import cdr_forcing, cdr_lite, roms
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
)
from ocean_metrics.run_reading import column_thickness, unusable

__all__ = ["closure"]

_STREAMS = ("rst", "cdrtrc", "uscl")
_SIDES = ("north", "south", "east", "west")
_JOIN = np.timedelta64(1, "s")
#: The records on the wrong-signed part of a release: in the whole domain and on top.
_WRONG_SIGN = ("wrong_sign", "wrong_sign_surface")
_COLUMNS = (
    "time",
    "tracer",
    "release",
    "added",
    "from_air",
    "in_domain",
    "in_domain_at_start",
    "exported",
    "miss",
    "problem",
)


# -- the arguments and the files ----------------------------------------------------------


def _step_seconds(time_step: Any) -> float:
    """Return ``time_step`` in seconds, NaN unless it is a number of 1 ms or more."""
    try:
        dt = float(time_step)
    except (TypeError, ValueError):
        return np.nan
    return dt if np.isfinite(dt) and round(dt * 1000) >= 1 else np.nan


def _moment(value: Any, what: str) -> np.datetime64:
    try:
        moment = pd.Timestamp(value)
        if pd.isna(moment) or moment.tzinfo is not None:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{what}: give a date or a time without a time zone, not {value!r}"
        ) from exc
    return np.datetime64(moment, "s")


def _streams(
    files: str | Path | Sequence[str | Path], streams: tuple[str, ...] = _STREAMS
) -> dict[str, list[Path]]:
    """Return the files of each of ``streams`` among ``files``.

    A file is of the stream that its name states, so that one restart can be given
    beside the folders.
    """
    items = [files] if isinstance(files, (str, Path)) else list(files)
    found: dict[str, dict[Path, None]] = {stream: {} for stream in streams}
    for item in items:
        any_of_it = False
        for stream in streams:
            try:
                paths = cdr_lite._find(item, stream)
            except ValueError:
                continue
            paths = [p for p in paths if f"_{stream}." in p.name]
            found[stream].update(dict.fromkeys(paths))
            any_of_it = any_of_it or bool(paths)
        if not any_of_it:
            *rest, last = (f"_{stream}" for stream in streams)
            named = f"{', '.join(rest)} or {last}" if rest else last
            raise OSError(f"{str(item)!r} has no {named} file, or is not there")
    return {stream: list(paths) for stream, paths in found.items()}


def _scan_usable(
    streams: dict[str, list[Path]], shape: tuple[int, int]
) -> tuple[dict[str, list], dict[str, list[str]]]:
    """Return each stream's usable files in time order, and why the others are not.

    One file that cannot be used must not take away what the others cover.
    """
    scanned: dict[str, list] = {stream: [] for stream in streams}
    left_out: dict[str, list[str]] = {stream: [] for stream in streams}
    for stream, paths in streams.items():
        for path in paths:
            try:
                file = cdr_lite._scan(path, shape, lines=stream == "uscl")
            except (OSError, ValueError) as exc:
                left_out[stream].append(f"{path.name} was left out: {exc}")
                continue
            scanned[stream].append(file)
        scanned[stream].sort(key=lambda f: (f.begin[0], f.end[-1]))
    return scanned, left_out


@dataclass(frozen=True)
class _Column:
    """What the layer thicknesses of the interior ocean cells need, and their areas."""

    sigma_w: np.ndarray
    cs_w: np.ndarray
    h: np.ndarray
    hc: float
    area: np.ndarray


def _read_column(grid: str | Path, cells: cdr_lite._Grid) -> _Column:
    with cdr_lite._open(grid, "grid file") as ds:
        if missing := [n for n in ("h", "sigma_w", "Cs_w") if n not in ds.variables]:
            raise ValueError(f"grid file {str(grid)!r} has no {', '.join(missing)}")
        attrs = {k: ds.attrs[k] for k in ("hc", "Vtransform") if k in ds.attrs}
        hc, vtransform = roms._vertical_params(ds, {"vertical": attrs})
        if vtransform != 2:
            raise ValueError(f"grid file {str(grid)!r}: Vtransform is not 2")
        h = np.asarray(ds["h"].values, dtype="float64")[cells.inside]
        sigma_w, cs_w = (np.asarray(ds[n].values) for n in ("sigma_w", "Cs_w"))
    if unusable(h).any():
        raise ValueError(f"grid file {str(grid)!r}: h is not finite in an ocean cell")
    return _Column(sigma_w, cs_w, h, hc, cells.area[cells.inside])


# -- the release forcing ------------------------------------------------------------------


@dataclass(frozen=True)
class _Tracer:
    """One tracer of the forcing: what is added to it, and to its release.

    ``own`` is the rate into the tracer, ``amount`` the rate that the miss is divided
    by: the alkalinity for the DIC tracer of a pair, else ``own``. Both in mmol/s.
    """

    release: str
    own: np.ndarray
    amount: np.ndarray
    pair: str | None  # the alkalinity tracer, for the DIC tracer of a pair


def _tracers(releases: list) -> dict[str, _Tracer]:
    out = {}
    for r in releases:
        if r.alk is None:
            out[r.dic] = _Tracer(r.name, r.dic_rate, r.dic_rate, None)
        else:
            out[r.alk] = _Tracer(r.name, r.alk_rate, r.alk_rate, None)
            out[r.dic] = _Tracer(r.name, r.dic_rate, r.alk_rate, r.alk)
    return out


@dataclass(frozen=True)
class _Clock:
    """The forcing on the model's steps: seconds from one restart time.

    ``switch`` is when each record takes over: at the first step whose middle is after
    its time.
    """

    anchor: np.datetime64
    switch: np.ndarray

    @classmethod
    def make(cls, times: np.ndarray, anchor: np.datetime64, dt: float) -> _Clock:
        steps = cdr_forcing.first_step_after(times, anchor, dt)
        return cls(anchor, steps * (round(dt * 1000) / 1000))

    def seconds(self, t: np.datetime64) -> float:
        return float((t - self.anchor) / np.timedelta64(1, "s"))

    def total(self, rate: np.ndarray, seconds: float) -> float:
        """Return the mol added from the file's beginning to ``seconds``."""
        schedule = cdr_lite._Schedule.make(self.switch, rate * 1e-3, interpolate=False)
        return float(schedule.total(np.maximum(seconds, self.switch[0])))


# -- the window means ---------------------------------------------------------------------


@dataclass
class _Side:
    """What left of one tracer through one side, in each window.

    ``outward`` holds, first for the fluxes above 0 and then for those below 0 (of a
    tracer that is negative, these leave), their size and that size times the latitude,
    the longitude and the depth of where it crosses: ``(2, 4, window)``.
    """

    total: np.ndarray  # mol/s, NaN where it is not to be had
    outward: np.ndarray

    @classmethod
    def empty(cls, windows: int) -> _Side:
        return cls(np.full(windows, np.nan), np.full((2, 4, windows), np.nan))


@dataclass
class _Windows:
    """The averaging windows of a stream's records, and each tracer's total in each.

    A total is NaN where it is not to be had.
    """

    stream: str
    begin: np.ndarray
    end: np.ndarray
    totals: dict[str, np.ndarray]
    why: dict[int, str]  # more to say of a record that is lost
    by_side: dict[tuple[str, str], _Side] = field(default_factory=dict)

    @property
    def seconds(self) -> np.ndarray:
        return (self.end - self.begin) / np.timedelta64(1, "s")

    def between(self, start: np.datetime64, t: np.datetime64) -> tuple[np.ndarray, str]:
        """Return the records from ``start`` to ``t``, or why they do not cover it."""
        picked = np.flatnonzero((self.end > start + _JOIN) & (self.begin < t - _JOIN))
        picked = picked[np.argsort(self.begin[picked], kind="stable")]
        if picked.size:
            begin, end = self.begin[picked], self.end[picked]
            edges = np.append(begin, t) - np.insert(end, 0, start)
            off = np.flatnonzero(np.abs(edges) > _JOIN)
            if not off.size:
                return picked, ""
            k = int(off[0])
            at = start if k == 0 else end[k - 1]
            what = f"there is a gap or an overlap at {at}"
        else:
            what = "there are none"
        return picked, (
            f"the {self.stream} windows do not run from {start} to {t} without a gap "
            f"or an overlap: {what}"
        )


def _empty(files: list) -> tuple[np.ndarray, np.ndarray]:
    none = np.array([], dtype="datetime64[s]")
    return (
        np.concatenate([none, *(f.begin for f in files)]),
        np.concatenate([none, *(f.end for f in files)]),
    )


def _read_flux(files: list, cells: cdr_lite._Grid, tracers: list[str]) -> _Windows:
    """Return the ``_cdrtrc`` CO2 flux of every DIC tracer, mol/s in each window."""
    begin, end = _empty(files)
    area = cells.area[cells.inside]
    names = sorted(
        {f"FG_{t}" for t in tracers if "_DIC" in t}
        | {v for f in files for v in f.variables if v.startswith(("FG_", "int_z_"))}
    )
    totals = np.full((len(names), len(begin)), np.nan)
    record = 0
    for file in files:
        with cdr_lite._open(file.path, "output file") as ds:
            for i in range(len(file.begin)):
                for j, name in enumerate(names):
                    if name not in file.variables:
                        continue
                    try:
                        totals[j, record] = cdr_lite._domain_total(
                            ds, name, i, area, cells.inside
                        )
                    except (OSError, RuntimeError):  # one damaged field
                        pass
                record += 1
    if names:  # the files are in time order
        totals[cdr_lite._unwritten(totals)] = np.nan
    return _Windows(
        "_cdrtrc",
        begin,
        end,
        {n[3:]: totals[j] for j, n in enumerate(names) if n.startswith("FG_")},
        {},
    )


def _places(ds: Any, side: str, thickness: np.ndarray) -> np.ndarray:
    """Return the latitude, longitude and depth of a side's cells: ``(3, window, cell)``.

    ``thickness`` is ``(window, layer, point)``, from the bottom layer up. A
    ``lat_<side>`` or ``lon_<side>`` that cannot be used is NaN: it takes no flux away.
    """
    out = np.full((3, *thickness.shape), np.nan)
    for into, name in zip(out, (f"lat_{side}", f"lon_{side}"), strict=False):
        try:
            place = np.asarray(ds[name].values, dtype="float64")
        except (KeyError, OSError, RuntimeError, ValueError):
            continue
        if place.shape == thickness.shape[2:] and not unusable(place).any():
            into[:] = np.unwrap(place, period=360)  # a side may cross the date line
    above = np.cumsum(thickness[:, ::-1], axis=1)[:, ::-1]
    out[2] = above - thickness / 2
    return out.reshape(3, len(thickness), -1)


def _outward(values: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Return :class:`_Side`'s ``outward`` of one file, from its fluxes in mmol/s.

    ``values`` is ``(window, cell)``, and ``places`` three of that shape.
    """
    out = np.empty((2, 4, len(values)))
    for k, sign in enumerate((1, -1)):
        leaves = np.maximum(sign * values, 0) * 1e-3
        out[k, 0] = leaves.sum(axis=1)
        out[k, 1:] = np.einsum("wc,pwc->pw", leaves, places)
    return out


def _read_export(
    files: list,
    wanted: Callable[[str], bool] = lambda name: name.startswith("CDR_"),
    *,
    by_side: bool = False,
) -> tuple[_Windows, list[tuple[Any, set[str]]]]:
    """Return what left through the open boundaries, mol/s in each ``_uscl`` window.

    ``wanted`` says of which tracers, by name; with ``by_side``, also what left through
    each side by itself, and where.

    Also each file with its open sides: those it has ``h_<side>`` for. The model writes
    a side's ``h`` after its fluxes, each variable in one call: a record in which it has
    a value that is not finite, or none above 0, was not (wholly) written, and is lost
    for every tracer. It is 0 on land of no depth. The corners' fluxes are never
    captured (0), so the whole line is summed.
    """
    begin, end = _empty(files)
    totals: dict[str, np.ndarray] = {}
    why: dict[int, str] = {}
    sided: dict[tuple[str, str], _Side] = {}
    opened = []
    at = 0
    for file in files:
        n = len(file.begin)
        with cdr_lite._open(file.path, "output file") as ds:
            names = [str(v) for v in ds.variables]
            fluxes = [v.rsplit("_add_", 1) for v in names if "_add_" in v]
            fluxes = [(tracer, side) for tracer, side in fluxes if wanted(tracer)]
            sides = [s for s in _SIDES if f"h_{s}" in names]
            opened.append((file, set(sides)))
            whole = np.ones(n, bool)
            places = {}
            for side in sides:
                try:
                    thickness = np.asarray(ds[f"h_{side}"].values)
                    h = thickness.reshape(n, -1)
                    if by_side:
                        places[side] = _places(ds, side, thickness)
                except (OSError, RuntimeError, ValueError):
                    whole[:] = False
                    continue
                whole &= ~unusable(h).any(axis=1) & (h > 0).any(axis=1)
            if stray := sorted({f"h_{s}" for _, s in fluxes if s not in sides}):
                whole[:] = False
                text = f"{file.path.name} has fluxes without {', '.join(stray)}"
                why.update(dict.fromkeys(range(at, at + n), text))
            written = {tracer for tracer, _ in fluxes}
            for tracer in sorted(written):
                if tracer not in totals:
                    totals[tracer] = np.full(len(begin), np.nan)
                total = np.zeros(n)
                for side in sides:
                    try:
                        values = np.asarray(
                            ds[f"{tracer}_add_{side}"].values, dtype="float64"
                        ).reshape(n, -1)
                    except (KeyError, OSError, RuntimeError, ValueError):
                        total[:] = np.nan
                        continue
                    bad = unusable(values).any(axis=1)
                    left = np.where(bad, np.nan, values.sum(axis=1) * 1e-3)
                    total += left
                    if side not in places:
                        continue
                    values[bad | ~whole] = np.nan
                    part = sided.setdefault((tracer, side), _Side.empty(len(begin)))
                    part.total[at : at + n] = np.where(whole, left, np.nan)
                    part.outward[..., at : at + n] = _outward(values, places[side])
                totals[tracer][at : at + n] = np.where(whole, total, np.nan)
        at += n
    return _Windows("_uscl", begin, end, totals, why, sided), opened


def _uneven_sides(
    opened: list[tuple[Any, set[str]]], start: np.datetime64, final: np.datetime64
) -> list[str]:
    """Return which ``_uscl`` files from ``start`` to ``final`` lack a side of others."""
    used = [
        (file, sides)
        for file, sides in opened
        if ((file.end > start + _JOIN) & (file.begin < final - _JOIN)).any()
    ]
    every = set().union(*(sides for _, sides in used))
    return [
        f"{file.path.name} has no "
        f"{', '.join(f'h_{s}' for s in _SIDES if s in every - sides)}, which other "
        "_uscl files of the run have: the files of one run do not differ in their open "
        "sides"
        for file, sides in used
        if every - sides
    ]


# -- the restarts -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Held:
    """What the domain holds of a tracer in one restart record, in mol."""

    value: float = np.nan
    zero: bool = False  # exactly 0 in every ocean cell inside the ring
    absent: bool = False  # the file has no such variable
    problem: str = ""
    #: ``(s_rho, 2)``: each layer's part below 0 and part above 0, where asked for
    signs: np.ndarray | None = None


def _volumes(
    ds: Any, file: Any, record: int, cells: cdr_lite._Grid, column: _Column
) -> np.ndarray:
    """Return each layer's volume (m3) in each interior ocean cell in a restart record."""
    at = f"the restart {file.path.name} at {file.end[record]}"
    if "zeta" not in file.variables:
        raise ValueError(f"{at} has no zeta")
    zeta = np.asarray(ds["zeta"].isel(time=record).values)[cells.inside]
    if unusable(zeta).any():
        raise ValueError(f"{at}: zeta is not finite in an ocean cell")
    volume = column_thickness(
        column.sigma_w, column.cs_w, column.h, zeta.astype("float64"), column.hc
    )
    volume *= column.area
    return volume


def _layers(
    ds: Any, name: str, record: int, cells: cdr_lite._Grid, layers: int
) -> np.ndarray:
    """Return a tracer's ``(s_rho, cell)`` values in the interior ocean cells."""
    field = ds[name].isel(time=record)
    if field.dims != ("s_rho", "eta_rho", "xi_rho") or len(field) != layers:
        raise ValueError("it is not on the grid's layers")
    return field.values[:, cells.inside]


def _read_held(
    file: Any,
    record: int,
    cells: cdr_lite._Grid,
    column: _Column,
    tracers: list[str],
    signed: Collection[str] = (),
) -> dict[str, _Held]:
    """Return each tracer's inventory in one restart record, by sign for ``signed``."""
    out = {}
    at = f"the restart {file.path.name} at {file.end[record]}"
    with cdr_lite._open(file.path, "restart file") as ds:
        volume = _volumes(ds, file, record, cells, column)
        for name in tracers:
            if name not in ds.variables:
                out[name] = _Held(problem=f"{at} has no {name}", absent=True)
                continue
            try:
                values = _layers(ds, name, record, cells, len(volume))
            except (OSError, RuntimeError, ValueError) as exc:
                out[name] = _Held(problem=f"{at}: {name} cannot be read: {exc}")
                continue
            total, finite, parts = 0.0, True, []
            for layer, size in zip(values, volume, strict=True):
                finite = finite and not unusable(layer).any()
                layer = layer.astype("float64")
                total += float(np.dot(layer, size))
                if name in signed:
                    parts.append(
                        [np.dot(f(layer, 0), size) for f in (np.minimum, np.maximum)]
                    )
            if finite:
                signs = np.array(parts) * 1e-3 if parts else None
                out[name] = _Held(total * 1e-3, not values.any(), signs=signs)
            else:
                out[name] = _Held(
                    problem=f"{at}: {name} is not finite in an ocean cell"
                )
    return out


def _keep(
    table: dict[np.datetime64, tuple[Any, int, str]],
    t: np.datetime64,
    entry: tuple[Any, int, str],
) -> None:
    """Of the records of a time, keep the first from a whole file, else the first."""
    if t not in table or (table[t][2] and not entry[2]):
        table[t] = entry


def _restart_times(scanned: list, start: np.datetime64, dt: float) -> tuple[dict, dict]:
    """Return the restart times after ``start``, and every restart record by its time.

    Each is ``(file, record, what is wrong with the file)``. A file's time is that of its
    last record, the end of a run or of a restart period: the one before it is a step
    earlier (roms-marbl-gpu, ``src/host/his_io.F90``, ``maybe_wrt_output``).
    """
    ends: dict[np.datetime64, tuple[Any, int, str]] = {}
    records: dict[np.datetime64, tuple[Any, int, str]] = {}
    for file in scanned:
        last = len(file.end) - 1
        problem = ""
        if not last:
            problem = f"the restart {file.path.name} has one record of two"
        elif (
            abs((file.end[last] - file.end[last - 1]) / np.timedelta64(1, "s") - dt) > 1
        ):
            problem = (
                f"the two records of the restart {file.path.name} are not one time_step "
                f"({dt:g} s) apart: it is damaged, or the model's step is another"
            )
        for i, t in enumerate(file.end):
            _keep(records, t, (file, i, problem))
        t = file.end.max()
        if t > start + _JOIN:
            _keep(ends, t, (file, last, problem))
    return dict(sorted(ends.items())), records


# -- the check ----------------------------------------------------------------------------


def closure(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    start: Any,
    time_step: float,
    *,
    reference_date: str | date | None = None,
    end: Any = None,
    wrong_sign: bool = False,
) -> CheckResult:
    """Check that the tracer budget of a CDR-Lite run closes, tracer by tracer.

    For a suite's ``check:`` page.

    Parameters
    ----------
    files
        The output of one or more segments: folders, files or glob patterns, holding
        the restarts (``_rst``), the ``_cdrtrc`` window means with the gas exchange, and
        the boundary fluxes (``_uscl``, from ``do_upscale``).
    grid
        The run's ROMS grid file (``pm``, ``pn``, ``mask_rho``, ``h``, ``sigma_w``,
        ``Cs_w`` and ``hc``).
    forcing
        The run's CDR forcing file. The model must hold each of its records until the
        next (``cdr_time_interpolation = .false.``); a forcing that repeats in a cycle
        is refused.
    start
        When the budget begins. A restart record at exactly this time gives what the
        domain held then. Without one, a release that the forcing has added nothing to
        before ``start`` is taken to have held nothing, and the message says so; one it
        has added to cannot be judged.
    time_step
        The model's time step in seconds.
    reference_date
        The run's reference date. It is read from the output; a date given here must
        agree with it.
    end
        The time the run must have reached: give it wherever the check gates a step.
        A last restart that is not at ``end`` is then a fault, and nothing of the
        budget is ``not_due``.
    wrong_sign
        Also report how much of each release's own tracer (the alkalinity tracer of a
        pair, else the DIC tracer) has the sign opposite to that of the amount added,
        which an advection scheme without a limiter leaves beside sharp fronts.

    Returns
    -------
    CheckResult
        For every tracer and every restart time after ``start``:
        ``cdr_lite.closure``, ``|miss|`` over the amount added to the release from the
        forcing's beginning to then (for the DIC tracer of an alkalinity pair, by its
        alkalinity; before anything is added, by all the file will give), and
        ``cdr_lite.exported_share``, what left over the same amount. Neither has a
        level: the limits file decides. What cannot be judged is ``unevaluated`` with
        the cause ``fault``; without ``end``, a ``start`` at or after the last restart
        is ``not_due``. A file that cannot be used is left out, and a record of the
        quantity ``(all)`` names it, as it does windows past the last restart and a run
        short of ``end``. The table has every term in mol.

        With ``wrong_sign``, two more for every release and restart time, without a level
        either, their quantity the release's own tracer. ``cdr_lite.wrong_sign.<release>``
        is the content of the cells of the opposite sign over the amount added from the
        forcing's beginning to then. ``cdr_lite.wrong_sign_surface.<release>`` is the
        content of such cells in the top layer over that of the top layer's other cells.
        Both take the cells and volumes of the term in the domain, and neither needs
        the window means. Both are ``not_due`` for a release that nothing is added to
        yet, and ``unevaluated`` without a cause for one that the forcing never adds to;
        so is the second where the top layer has nothing of the amount's sign.

    Raises
    ------
    ValueError
        If an argument is wrong. A file that cannot be used does not raise.
    """
    dt = _step_seconds(time_step)
    if np.isnan(dt):
        raise ValueError(f"time_step: give seconds above 0, not {time_step!r}")
    begins = _moment(start, "start")
    given = None
    if reference_date is not None:
        moment = _moment(reference_date, "reference_date")
        if moment != moment.astype("datetime64[D]"):
            raise ValueError(f"reference_date: give a date, not {reference_date!r}")
        given = str(moment.astype("datetime64[D]"))
    reached = None
    if end is not None:
        reached = _moment(end, "end")
        if reached <= begins:
            raise ValueError(f"end ({reached}) is not after start ({begins})")
    if not isinstance(wrong_sign, bool):
        raise ValueError(f"wrong_sign: give true or false, not {wrong_sign!r}")
    if not isinstance(files, (str, Path)) and not list(files):
        raise ValueError("no files were given")
    source = cdr_lite._name_files(files)

    def both(quantity: str, message: str, **fields: Any) -> list[CheckRecord]:
        return [
            CheckRecord(
                id=f"cdr_lite.{check}",
                source=source,
                quantity=quantity,
                message=message,
                **fields,
            )
            for check in ("closure", "exported_share")
        ]

    notes: list[str] = []  # what is wrong with the run as a whole: each is a fault

    def whole(message: str = "", cause: str = FAULT) -> CheckResult:
        said = [message, *notes] if message else notes
        return CheckResult(
            both(
                "(all)",
                f"could not evaluate: {'; '.join(said)}",
                level=UNEVALUATED,
                cause=cause,
            )
        )

    try:
        cells = cdr_lite._read_grid(grid)
        column = _read_column(grid, cells)
        scanned, left_out = _scan_usable(_streams(files), cells.wet.shape)
    except (OSError, ValueError) as exc:
        return whole(str(exc))
    everything = [f for found in scanned.values() for f in found]
    lost = {stream: "; ".join(said) for stream, said in left_out.items()}
    notes += [text for said in left_out.values() for text in said]
    if not everything:
        return whole("no file can be used")
    epochs = sorted({f.epoch for f in everything})
    if given is not None and epochs != [given]:
        raise ValueError(
            f"reference_date is {given}, and the output counts its time from "
            f"{', '.join(epochs)}"
        )
    try:
        _, releases = cdr_lite._read_forcing(forcing, everything)
        times = cdr_forcing.read(forcing, date.fromisoformat(epochs[0])).times
    except (OSError, ValueError) as exc:
        return whole(str(exc))
    if not scanned["rst"]:
        usable = "usable " if lost["rst"] else ""
        must = "" if reached is None else f"; the run must have reached {reached}"
        return whole(f"there is no {usable}restart file (_rst){must}")
    ends, records = _restart_times(scanned["rst"], begins, dt)
    # windows that run past the last restart show that the one after them is missing
    last = max(f.end.max() for f in scanned["rst"])
    until = max(
        (f.end.max() for s in ("cdrtrc", "uscl") for f in scanned[s]), default=last
    )
    if reached is not None and abs(last - reached) > _JOIN:
        notes.append(
            f"the last restart is at {last}, and the run must have reached {reached}"
        )
    if until > last + _JOIN:
        notes.append(
            f"the _cdrtrc or _uscl windows run to {until}, past the last restart, at "
            f"{last}: a restart is missing, or the run is still going on or ended "
            "between two restarts"
        )
    if not ends:
        if notes:
            return whole()
        return whole(
            f"start ({begins}) is not before the last restart, at {last}: nothing to "
            "close yet",
            NOT_DUE if reached is None else FAULT,
        )
    final = max(ends)
    if times[0] > begins + _JOIN or times[-1] < final - _JOIN:
        return whole(
            f"the forcing covers {times[0]} to {times[-1]}, not all of {begins} to "
            f"{final}: it is not what the run used"
        )

    tracers = _tracers(releases)
    clock = _Clock.make(times, min(ends), dt)
    began = clock.seconds(begins)
    try:
        flux = _read_flux(scanned["cdrtrc"], cells, list(tracers))
        export, opened = _read_export(scanned["uscl"])
    except (OSError, ValueError) as exc:
        return whole(str(exc))
    notes += _uneven_sides(opened, begins, final)

    # every tracer of the forcing and of the output
    in_output = set(flux.totals) | set(export.totals)
    in_output |= {
        v for f in scanned["rst"] for v in f.variables if cdr_lite._TRACER.match(v)
    }
    names = [*tracers, *sorted(in_output - set(tracers))]

    #: each release's own tracer, whose two signs are told apart
    signed = [n for n, tracer in tracers.items() if wrong_sign and tracer.pair is None]

    def held(found: tuple[Any, int], by_sign: bool = False) -> dict[str, _Held]:
        try:
            parted = signed if by_sign else ()
            return _read_held(*found[:2], cells, column, list(tracers), parted)
        except (OSError, ValueError) as exc:
            return dict.fromkeys(tracers, _Held(problem=str(exc)))

    at_start = next(
        (found for t, found in records.items() if abs(t - begins) <= _JOIN), None
    )
    first = held(at_start) if at_start else None

    def never_written(name: str, now: dict[str, _Held], t: np.datetime64) -> str:
        """Say why a tracer that is 0 everywhere at ``t`` cannot be, if so."""
        tracer, seconds = tracers[name], clock.seconds(t)
        if not now[name].zero:
            return ""
        gas = flux.totals.get(name)
        if tracer.pair and gas is not None:
            if (np.abs(gas[flux.end <= t + _JOIN]) > 0).any():
                return (
                    f"{name} is 0 everywhere in a restart, though its gas exchange up "
                    "to then was not 0: it was not written"
                )
        fed = clock.total(np.abs(tracer.own), seconds - dt) != 0
        if not fed and tracer.pair and now[tracer.pair].zero:
            fed = clock.total(np.abs(tracer.amount), seconds - dt) != 0
        if not fed:
            return ""
        return (
            f"{name} is 0 everywhere in a restart, though its release has been added "
            "to for longer than a time step: it was not written"
        )

    def wrong_signed(
        name: str, now: dict[str, _Held], t: np.datetime64, broken: str
    ) -> list[CheckRecord]:
        """Return the two records on the wrong-signed part of a release's own tracer."""
        tracer = tracers[name]
        amount = clock.total(tracer.own, clock.seconds(t))
        problems = [broken, now[name].problem, never_written(name, now, t)]
        if not np.isfinite(tracer.own).all():
            problems.append("its release rate is not finite at some time")
        problem, cause = "; ".join(p for p in problems if p), FAULT
        if not problem and not amount:
            if clock.total(tracer.own, clock.switch[-1]):
                problem, cause = f"nothing is added to {name} yet", NOT_DUE
            else:
                problem, cause = f"the forcing adds nothing to {name}", None

        def one(check: str, message: str, **fields: Any) -> CheckRecord:
            return CheckRecord(
                id=f"cdr_lite.{check}.{tracer.release}",
                source=source,
                quantity=name,
                message=message,
                when=pd.Timestamp(t).isoformat(),
                **fields,
            )

        def unknown(check: str, why: str, cause: str | None) -> CheckRecord:
            message = f"could not evaluate: {why}"
            return one(check, message, level=UNEVALUATED, cause=cause)

        if problem:
            return [unknown(check, problem, cause) for check in _WRONG_SIGN]
        # the part of the sign opposite to the amount's, then the part of its sign
        parts = np.abs(now[name].signs[:, :: 1 if amount > 0 else -1])
        wrong, (top, rest) = float(parts[:, 0].sum()), map(float, parts[-1])
        amount = abs(amount)
        message = (
            f"cells of the sign opposite to that of the amount added hold {wrong:.6g} "
            f"mol, {wrong / amount:.3g} of the {amount:.6g} mol that the forcing adds "
            "from its beginning to then"
        )
        out = [one(_WRONG_SIGN[0], message, value=wrong / amount)]
        if rest:
            message = (
                f"in the top layer, cells of the sign opposite to that of the amount "
                f"added hold {top:.6g} mol, {top / rest:.3g} of the {rest:.6g} mol of "
                "the others"
            )
            out.append(one(_WRONG_SIGN[1], message, value=top / rest))
        else:
            why = "the top layer holds nothing of the sign of the amount added"
            out.append(unknown(_WRONG_SIGN[1], why, None))
        return out

    rows, out, wrong = [], [], []
    for t, (file, record, broken) in ends.items():
        now = held((file, record), by_sign=True)
        for name in signed:
            wrong += wrong_signed(name, now, t, broken)
        seconds = clock.seconds(t)
        for name in names:
            row = dict.fromkeys(_COLUMNS, np.nan) | {"time": t, "tracer": name}
            tracer = tracers.get(name)
            row["release"] = tracer.release if tracer else ""
            problems = [broken]
            assumed, cause, sound = "", FAULT, False
            if tracer is None:
                problems.append(
                    "the output has it and the forcing has not: this is not the "
                    "forcing the run used"
                )
            elif not (
                np.isfinite(tracer.own).all() and np.isfinite(tracer.amount).all()
            ):
                problems.append("its release rate is not finite at some time")
            else:
                row["added"] = clock.total(tracer.own, seconds) - clock.total(
                    tracer.own, began
                )
                problems.append(now[name].problem)
                problems.append(never_written(name, now, t))
                row["in_domain"] = now[name].value

                fed = clock.total(np.abs(tracer.own) + np.abs(tracer.amount), began)
                if first is not None and (fed or not first[name].absent):
                    problems.append(first[name].problem)
                    problems.append(never_written(name, first, begins))
                    row["in_domain_at_start"] = first[name].value
                elif fed:
                    problems.append(
                        f"its release was added to before start ({begins}), and no "
                        "restart at that time says what the domain held"
                    )
                    problems.append(lost["rst"])
                else:
                    row["in_domain_at_start"] = 0.0
                    none = (
                        f"with no restart at {begins}"
                        if first is None
                        else f"the restart at {begins} has no {name}, and with nothing "
                        "added to its release by then"
                    )
                    assumed = f"; {none}, the domain is taken to have held nothing then"

                row["from_air"] = 0.0
                if "_DIC" in name:
                    picked, gap = flux.between(begins, t)
                    problems += [gap, lost["cdrtrc"] if gap else ""]
                    values = flux.totals.get(name, np.full(len(flux.begin), np.nan))
                    bad = picked[np.isnan(values[picked])]
                    if bad.size:
                        problems.append(
                            f"FG_{name} is missing, not finite or was not written in "
                            f"the window that starts at {flux.begin[bad[0]]}"
                        )
                    row["from_air"] = float(values[picked] @ flux.seconds[picked])

                if name not in export.totals:
                    sound = not any(problems)  # the other terms
                    problems.append(
                        f"no _uscl file has {name}_add_<side>: what left the domain is "
                        "then only a residual, and no closure is claimed"
                    )
                    problems.append(lost["uscl"])
                else:
                    picked, gap = export.between(begins, t)
                    problems += [gap, lost["uscl"] if gap else ""]
                    values = export.totals[name]
                    bad = picked[np.isnan(values[picked])]
                    if bad.size:
                        problems.append(
                            f"its _uscl record of the window that starts at "
                            f"{export.begin[bad[0]]} lacks a side, is not finite or "
                            "was not written (h_<side> not finite, or nowhere above 0)"
                        )
                        problems.append(export.why.get(int(bad[0]), ""))
                    row["exported"] = float(values[picked] @ export.seconds[picked])

            problem = "; ".join(dict.fromkeys(p for p in problems if p))
            amount = 0.0
            if tracer is not None:
                amount = clock.total(tracer.amount, seconds) or clock.total(
                    tracer.amount, clock.switch[-1]
                )
            if name not in export.totals and sound and amount:
                residual = (
                    row["added"]
                    + row["from_air"]
                    - (row["in_domain"] - row["in_domain_at_start"])
                )
                problem += (
                    "; the residual, added + from the air - change in the domain, is "
                    f"{residual:.6g} mol, {residual / amount:.3g} of the amount"
                )
            if tracer is not None and not problem:
                if not amount:
                    problem = "the forcing adds nothing to its release"
                    nothing = not any(
                        row[k] for k in ("from_air", "in_domain", "exported")
                    )
                    cause = None if nothing else FAULT
            row["miss"] = (
                row["added"]
                + row["from_air"]
                - (row["in_domain"] - row["in_domain_at_start"])
                - row["exported"]
            )
            row["problem"] = problem
            rows.append(row)
            when = pd.Timestamp(t).isoformat()
            if problem:
                out += both(
                    name,
                    f"could not evaluate: {problem}",
                    when=when,
                    level=UNEVALUATED,
                    cause=cause,
                )
                continue
            miss = abs(row["miss"]) / abs(amount)
            share = row["exported"] / amount
            for check, value, message in (
                (
                    "closure",
                    miss,
                    f"{row['miss']:.6g} mol are not accounted for, {miss:.3g} of "
                    f"{abs(amount):.6g} mol",
                ),
                (
                    "exported_share",
                    share,
                    f"{row['exported']:.6g} mol left through the open boundaries, "
                    f"{share:.3g} of {abs(amount):.6g} mol",
                ),
            ):
                out.append(
                    CheckRecord(
                        id=f"cdr_lite.{check}",
                        source=source,
                        quantity=name,
                        message=message + assumed,
                        value=value,
                        when=when,
                    )
                )
    out += wrong
    if notes:
        out += whole().records
    return CheckResult(out, table=pd.DataFrame(rows, columns=list(_COLUMNS)))
