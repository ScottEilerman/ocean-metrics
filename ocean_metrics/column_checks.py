r"""Checks of a single column of a ROMS run, for ``check:`` pages.

A suite's ``check:`` page calls ``ocean_metrics.column_checks:free_convection`` by name.
See "A mixed layer under steady cooling" in ``docs/guide/checks.md``.

The run is a box that is the same everywhere across it, so each day is read as one
column: the mean over the wet cells.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ocean_metrics import roms
from ocean_metrics.build import _open_whole
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    _joint_cause,
)
from ocean_metrics.run_reading import (
    Run,
    _decode_time_axis,
    check_record,
    layer_thickness,
    model_days,
    open_run,
    require_dims,
    require_vertical_grid,
    unusable,
    unusable_cause,
    vtransform2_hc,
    windows_if_any,
)

__all__ = ["free_convection"]

#: The single records of free_convection, ``id: quantity``, in the order returned; the two
#: of the layer thickness follow.
_QUANTITIES = {
    "convection.c": "c from the depth where the temperature has fallen",
    "convection.c_hbls": "c from the model's boundary layer depth",
    "convection.c_heat": "c from the heat gained below",
    "convection.apart": "largest less smallest c",
    "convection.spread": "largest temperature difference across the box",
    "convection.heat": "heat lost over flux times time",
}
_THICKNESS = "convection.layer_thickness"

#: The fields read on each day, with their dimensions above the horizontal ones.
_FIELDS = {"temp": ("s_rho",), "hbls": (), "zeta": ()}


@dataclass(frozen=True)
class _Why:
    """Why something could not be had, and the ``cause`` of a record that needs it."""

    text: str
    cause: str | None = None


@dataclass(frozen=True)
class _NoDepth:
    """Why a day's temperature gives no layer depth."""

    text: str
    of_layer: bool = True  # it says something of the layer, not of the arguments


@dataclass(frozen=True)
class _Start:
    """The start of the run, from its initial file."""

    time: pd.Timestamp
    temp: np.ndarray  # (levels, wet cells), bottom up
    note: str


@dataclass(frozen=True)
class _Column:
    """One day's box mean, from the surface down."""

    depth: np.ndarray  # of the level centers below that day's surface, m
    thickness: np.ndarray  # m
    temp: np.ndarray
    start: np.ndarray  # the start's temperature on the same levels


def _number(name: str, value: object, *, above_zero: bool = True) -> float:
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or (value <= 0 if above_zero else value < 0)
    ):
        what = "above 0" if above_zero else "of at least 0"
        raise ValueError(f"{name} must be a finite number {what}, not {value!r}")
    return float(value)


def _pair(name: str, value: object) -> tuple:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise ValueError(f"{name} must be a list of two numbers, not {value!r}")
    return tuple(value)


def _day_numbers(days: object) -> range:
    first, last = _pair("days", days)
    for day in (first, last):
        if not isinstance(day, numbers.Integral) or isinstance(day, bool) or day < 1:
            raise ValueError(f"days must be two whole numbers from 1 up, not {days!r}")
    if first > last:
        raise ValueError(f"days must be [first, last] in order, not {days!r}")
    return range(int(first), int(last) + 1)


def _absent(run: Run, name: str) -> _Why | None:
    try:
        run.variable(name)
    except ValueError as err:
        return _Why(str(err), FAULT)
    return None


def _read_start(run: Run, initial: str | Path, levels: int) -> _Start | _Why:
    """Return the start's time and temperature on the run's cells, or why there is none.

    Raises for a file that does not fit the run.
    """
    what = f"initial file {str(initial)!r}"
    try:
        f = _open_whole(initial, "initial", decode_times=False)
    except (OSError, ValueError) as err:
        return _Why(f"{what} cannot be read: {err}", FAULT)
    with f:
        missing = [n for n in ("temp", "ocean_time") if n not in f.variables]
        if missing:
            return _Why(f"{what} has no {missing}", FAULT)
        temp = f["temp"]
        dims = ("ocean_time", "s_rho", "eta_rho", "xi_rho")
        if temp.dims != dims or temp.sizes["ocean_time"] != 1:
            raise ValueError(
                f"{what}: temp has dimensions {dict(temp.sizes)}, not one record of {dims}"
            )
        if temp.sizes["s_rho"] != levels:
            raise ValueError(
                f"{what}: temp has {temp.sizes['s_rho']} levels, the run {levels}"
            )
        ny, nx = run.wet.shape
        shape = temp.shape[-2:]
        values = temp.values[0].astype("float64")
        note = ""
        if shape == (ny + 2, nx + 2):
            values = values[:, 1:-1, 1:-1]
            note = (
                f"; the initial file is {shape[0]} x {shape[1]} cells and the output "
                f"{ny} x {nx}, so its outer ring of cells is left out"
            )
        elif shape != (ny, nx):
            raise ValueError(
                f"{what}: temp is {shape[0]} x {shape[1]} cells, which is neither the "
                f"output's {ny} x {nx} nor that with one more cell on every side"
            )
        times = _decode_time_axis(
            f["ocean_time"].values, f["ocean_time"].attrs, f"{what}: ocean_time"
        )
    time = pd.Timestamp(times[0])
    if time != time.floor("D"):
        raise ValueError(
            f"{what}: the run starts at {time.isoformat()}, not at midnight, so its "
            "daily means are not days from the start"
        )
    values = values[:, run.wet]
    if unusable(values).any():
        return _Why(
            f"{what}: temp is not finite, or is a fill, in a wet cell",
            unusable_cause(values),
        )
    return _Start(time, values, note)


def _short_days(
    windows: tuple[np.ndarray, np.ndarray], days: dict[pd.Timestamp, int], wanted: list
) -> str:
    """Return which wanted records are not means over their whole day, else ``""``."""
    begin, end = windows
    second = np.timedelta64(1, "s")
    short = []
    for day in wanted:
        i = days[day]
        off_begin = abs(begin[i] - day.to_datetime64())
        off_end = abs(end[i] - (day + pd.Timedelta(days=1)).to_datetime64())
        if max(off_begin, off_end) > second:
            short.append(str(day.date()))
    if not short:
        return ""
    return f"the records of {', '.join(short)} are not means over the whole day"


def _lost(
    run: Run, days: dict[pd.Timestamp, int], wanted: list, numbered: range
) -> _Why | None:
    missing = [(n, day) for n, day in zip(numbered, wanted) if day not in days]
    if not missing:
        return None
    last = max(days)
    later = all(day > last for _, day in missing)
    said = ", ".join(f"day {n} ({day.date()})" for n, day in missing)
    return _Why(
        f"source {run.name!r}, whose days run from {min(days).date()} to "
        f"{last.date()}, is missing {said}",
        NOT_DUE if later else FAULT,
    )


def _layer_depth(
    column: _Column, reference_depth: float, drop: float
) -> float | _NoDepth:
    """Return the depth where T is ``drop`` below T at ``reference_depth``, or why not."""
    depth, temp = column.depth, column.temp
    if not depth[0] <= reference_depth <= depth[-1]:
        return _NoDepth(
            f"{reference_depth:g} m is not between the level centers, "
            f"{depth[0]:.4g} to {depth[-1]:.4g} m",
            of_layer=False,
        )
    here = np.interp(reference_depth, depth, temp)
    fallen = np.interp(reference_depth, depth, column.start) - here
    if not fallen > drop:
        return _NoDepth(
            f"no layer has formed: the temperature at {reference_depth:g} m has fallen "
            f"by {fallen:.3g} C since the start, not by more than {drop:g} C"
        )
    target = here - drop
    below = np.flatnonzero((depth > reference_depth) & (temp < target))
    if not below.size:
        return _NoDepth("the layer reaches the bottom")
    k = int(below[0])
    part = (temp[k - 1] - target) / (temp[k - 1] - temp[k])
    return float(depth[k - 1] + part * (depth[k] - depth[k - 1]))


def free_convection(
    source: str,
    initial: str,
    heat_loss: float,
    temperature_fall: float,
    rho0: float,
    cp: float,
    between,
    days=(4, 8),
    reference_depth: float = 10.0,
    drop: float = 0.02,
    warmed_above: float | None = None,
) -> list[CheckRecord]:
    r"""Report how fast a mixed layer deepens in a uniform box under steady cooling.

    A layer of depth :math:`h` at time :math:`t` since the start gives
    :math:`c = h^2 G \rho_0 c_p / (B t)`, with :math:`G` the start's fall of temperature
    with depth and :math:`B` the heat loss. Each day is read from the box's mean over its
    wet cells of that day's mean, with :math:`t` the time from the start to the middle of
    the day, and each ``c`` returned is the mean over the days.

    Parameters
    ----------
    source
        Catalog source of the run's daily means of ``temp``, ``hbls`` and ``zeta``, with
        the grid (Vtransform 2 only).
    initial
        Path of the run's initial file, for the start's time and temperature. It has the
        output's cells, or those and one more on every side, which are left out.
    heat_loss
        :math:`B`, W/m2, positive.
    temperature_fall
        :math:`G`, the fall of temperature with depth at the start, C/m, positive.
    rho0, cp
        The model's own reference density (kg/m3) and heat capacity (J/kg/K).
    between
        ``[top, bottom]``, depths in m: the levels whose centers lie between them, with
        the surface at rest, are those whose thickness is reported.
    days
        ``[first, last]`` day averaged, counted from 1, the day that begins at the start.
    reference_depth
        The depth, m, whose temperature the layer's depth is measured against.
    drop
        How far below that temperature, C, the layer's depth is.
    warmed_above
        A depth, m: ``convection.c_heat`` counts only the levels whose centers lie above
        it, below that day's surface. ``None`` counts every level. It leaves out a slow
        warming far below the layer, such as background mixing makes where the start's
        gradient ends or at a closed bottom. It must lie below each day's layer depth.

    Returns
    -------
    list of CheckRecord
        With no level, so the limits file decides it:
        ``convection.c``, from the depth where the temperature is ``drop`` below that at
        ``reference_depth``, between levels by a straight line;
        ``convection.c_hbls``, from the daily-mean ``hbls``;
        ``convection.c_heat``, :math:`2 (\sqrt{g} + \sqrt{1 + g})^2` with :math:`g` the
        heat gained by the levels warmer than at the start over the heat lost at the
        surface, its message giving each day that sum of temperature times thickness, G,
        and the part of it from levels deeper than twice the layer's depth;
        ``convection.apart``, the largest of the three less the smallest;
        ``convection.spread``, the largest temperature difference across the box on one
        level on any of the days (C); ``convection.heat``, the heat lost by the column
        since the start over ``heat_loss`` times the time; and two
        ``convection.layer_thickness`` records, ``quantity`` ``thinnest`` and
        ``thickest`` (m). A record that cannot be had is ``unevaluated`` with the reason:
        a day or a field is missing or unusable, the source does not say over which time
        its records are means, the layer has not formed or reaches the bottom, or
        ``warmed_above`` does not lie below the layer. Raises on malformed input.
    """
    flux = _number("heat_loss", heat_loss)
    fall = _number("temperature_fall", temperature_fall)
    capacity = _number("rho0", rho0) * _number("cp", cp)
    top, bottom = (
        _number("between", x, above_zero=False) for x in _pair("between", between)
    )
    if not top < bottom:
        raise ValueError(f"between must be [top, bottom] in order, not {between!r}")
    numbered = _day_numbers(days)
    reference_depth = _number("reference_depth", reference_depth)
    drop = _number("drop", drop)
    if warmed_above is not None:
        warmed_above = _number("warmed_above", warmed_above)

    run = open_run(source)
    found = model_days(run)
    require_vertical_grid(run, "the level depths")
    for name in ("sigma_r", "Cs_r", "h"):
        if name not in run.ds.variables:
            raise ValueError(f"source {source!r}: the check needs {name!r} of the grid")
    hc = vtransform2_hc(run, "the level depths are only built for Vtransform 2")
    h = np.asarray(run.ds["h"].values, dtype="float64")[run.wet]
    if not h.size or unusable(h).any() or not (h > 0).all():
        raise ValueError(f"source {source!r}: the grid's h is not above 0 in wet cells")
    sigma_r, cs_r = (
        np.asarray(run.ds[n].values, dtype="float64") for n in ("sigma_r", "Cs_r")
    )

    def centers(zeta: np.ndarray | float) -> np.ndarray:
        """Return the depths of the level centers below the surface, bottom up."""
        return zeta - roms._s_to_z(
            sigma_r[:, None], cs_r[:, None], h[None, :], zeta, hc, 2
        )

    at_rest = centers(0.0)
    levels = len(at_rest)
    if warmed_above is not None and not (at_rest < warmed_above).any():
        raise ValueError(
            f"warmed_above: no level center lies above {warmed_above:g} m, the "
            f"shallowest being at {at_rest.min():.4g} m"
        )

    # why each record is unevaluated; a record with no reason has a value
    why: dict[str, list[_Why]] = {check_id: [] for check_id in _QUANTITIES}

    def lacks(reason: _Why, *ids: str) -> None:
        for check_id in ids or _QUANTITIES:
            why[check_id].append(reason)

    start = _read_start(run, initial, levels)
    wanted: list[pd.Timestamp] = []
    if isinstance(start, _Why):
        lacks(start)
    else:
        begins = start.time
        if min(found) < begins:
            raise ValueError(
                f"source {source!r} has a record of {min(found).date()}, before the "
                f"start of {str(initial)!r}: it is not this run's initial file"
            )
        wanted = [begins + pd.Timedelta(days=n - 1) for n in numbered]
        windows = windows_if_any(
            run, "a day's record cannot be told to be a mean over it"
        )
        if windows is None:
            names = " and ".join(roms.AVG_WINDOW_VARIABLES)
            problem = _Why(
                f"source {source!r} does not say over which time its records are means "
                f"(it has no {names}, or only fills in them)",
                FAULT,
            )
        else:
            problem = _lost(run, found, wanted, numbered)
            if not problem and (short := _short_days(windows, found, wanted)):
                problem = _Why(short)
        if problem:
            lacks(problem)
            wanted = []

    absent = {}
    for name, extra in _FIELDS.items():
        reason = _absent(run, name)
        if reason is None:
            dims = (run.tdim, *extra, "eta_rho", "xi_rho")
            require_dims(source, name, run.variable(name), dims)
        else:
            absent[name] = reason
    if "temp" not in absent and run.variable("temp").sizes["s_rho"] != levels:
        raise ValueError(
            f"source {source!r}: temp has {run.variable('temp').sizes['s_rho']} levels, "
            f"the grid {levels}"
        )

    # The records that cannot be had without each field. c_hbls is also declined where
    # the temperature, which needs temp and zeta, shows no layer or one to the bottom;
    # with either of them unusable, or reference_depth outside the level centers, it is
    # judged on hbls alone, against the grid's depths with the surface at rest.
    needed_by = {
        "temp": (
            "convection.c",
            "convection.c_heat",
            "convection.spread",
            "convection.heat",
        ),
        "hbls": ("convection.c_hbls",),
        "zeta": ("convection.c", "convection.c_heat", "convection.heat"),
    }
    for name, reason in absent.items():
        lacks(reason, *needed_by[name])

    values: dict[str, list[float]] = {check_id: [] for check_id in _QUANTITIES}
    said: dict[str, list[str]] = {check_id: [] for check_id in _QUANTITIES}

    def take(check_id: str, value: float, words: str) -> None:
        values[check_id].append(value)
        said[check_id].append(words)

    for n, day in zip(numbered, wanted):
        fields = {}
        for name in _FIELDS:
            if name in absent:
                continue
            x = run.read(name, found[day]).astype("float64")
            if unusable(x).any():
                lacks(
                    _Why(
                        f"source {source!r}: {name} is not finite, or is a fill, in a "
                        f"wet cell on day {n} ({day.date()})",
                        unusable_cause(x),
                    ),
                    *needed_by[name],
                )
            else:
                fields[name] = x
        t = (day + pd.Timedelta(hours=12) - start.time).total_seconds()
        at = f"day {n} (t {t / 86400:g} d)"

        def c_of(depth: float, t: float = t) -> float:
            return depth**2 * fall * capacity / (flux * t)

        if "temp" in fields:
            spread = float(np.ptp(fields["temp"], axis=-1).max())
            take("convection.spread", spread, f"{at}: {spread:.3g} C")

        unformed = None  # why the temperature shows no layer to read
        if "temp" in fields and "zeta" in fields:
            zeta = fields["zeta"]
            dz = layer_thickness(run, h, zeta, hc)
            column = _Column(
                depth=centers(zeta).mean(axis=1)[::-1],
                thickness=dz.mean(axis=1)[::-1],
                temp=fields["temp"].mean(axis=1)[::-1],
                start=start.temp.mean(axis=1)[::-1],
            )
            surface = flux * t  # J/m2
            cooled = capacity * ((start.temp - fields["temp"]) * dz).sum(axis=0).mean()
            ratio = float(cooled / surface)
            take("convection.heat", ratio, f"{at}: {ratio:.6f}")
            depth = _layer_depth(column, reference_depth, drop)
            if isinstance(depth, _NoDepth):
                if depth.of_layer:
                    unformed = depth.text
                lacks(_Why(f"{at}: {depth.text}"), "convection.c", "convection.c_heat")
            else:
                c = c_of(depth)
                take("convection.c", c, f"{at}: h {depth:.2f} m, c {c:.4f}")
                if warmed_above is not None and not warmed_above > depth:
                    words = (
                        f"{at}: warmed_above, {warmed_above:g} m, does not lie below "
                        f"the measured layer depth h, {depth:.2f} m"
                    )
                    lacks(_Why(words), "convection.c_heat")
                else:
                    warmer = np.maximum(column.temp - column.start, 0.0)
                    heat = warmer * column.thickness  # C m, level by level
                    counted = np.ones(levels, dtype=bool)
                    if warmed_above is not None:
                        counted = column.depth < warmed_above
                    gained = float(heat[counted].sum())
                    deep = float(heat[counted & (column.depth > 2 * depth)].sum())
                    lost = surface / capacity
                    g = gained / lost
                    c = 2.0 * (math.sqrt(g) + math.sqrt(1.0 + g)) ** 2
                    words = (
                        f"{at}: G {gained:.4g} C m, of which {deep:.4g} below 2 h "
                        f"({2 * depth:.1f} m), H {lost:.4g} C m, g {g:.4f}, c {c:.4f}"
                    )
                    if warmed_above is not None:
                        words += (
                            f" (levels above {warmed_above:g} m; G of every level "
                            f"{heat.sum():.4g})"
                        )
                    take("convection.c_heat", c, words)

        if "hbls" in fields:
            lowest, highest = (float(f(fields["hbls"])) for f in (np.min, np.max))
            depth = float(fields["hbls"].mean())
            deepest = float(at_rest.max(axis=0).min())
            problem = unformed
            said_as = f"{lowest:.4g} m"
            if highest != lowest:
                said_as = f"from {lowest:.4g} to {highest:.4g} m across the box"
            if not lowest > 0:
                problem = f"no layer has formed: hbls is {said_as}"
            elif highest >= deepest:
                problem = f"the layer reaches the bottom: hbls is {said_as}"
            if problem:
                lacks(_Why(f"{at}: {problem}"), "convection.c_hbls")
            else:
                c = c_of(depth)
                words = f"{at}: hbls {depth:.2f} m, c {c:.4f}"
                if highest != lowest:
                    words += f" (from {lowest:.4g} to {highest:.4g} m across the box)"
                take("convection.c_hbls", c, words)

    note = "" if isinstance(start, _Why) else start.note
    when = f"{wanted[0].date()}/{wanted[-1].date()}" if wanted else None

    def record(
        check_id: str, quantity: str, message: str, value: float | None, cause=None
    ) -> CheckRecord:
        fields = {"value": value}
        if value is None:
            fields = {"level": UNEVALUATED, "cause": cause}
        return check_record(run, check_id, quantity, message, when=when, **fields)

    def combined(check_id: str, reasons: list[_Why]) -> CheckRecord:
        cause = _joint_cause(r.cause for r in reasons)
        text = "; ".join(dict.fromkeys(r.text for r in reasons))
        return record(check_id, _QUANTITIES[check_id], text + note, None, cause)

    three = ("convection.c", "convection.c_hbls", "convection.c_heat")
    results: dict[str, float] = {}
    out = []
    for check_id, quantity in _QUANTITIES.items():
        if check_id == "convection.apart":
            reasons = [r for i in three for r in why[i]]
            if not reasons:
                c = [results[i] for i in three]
                value = max(c) - min(c)
                message = "of " + ", ".join(f"{x:.4f}" for x in c) + note
                out.append(record(check_id, quantity, message, value))
                continue
        else:
            reasons = why[check_id]
        if reasons:
            out.append(combined(check_id, reasons))
            continue
        x = values[check_id]
        value = max(x) if check_id == "convection.spread" else float(np.mean(x))
        results[check_id] = value
        kind = "largest" if check_id == "convection.spread" else "mean"
        message = f"{value:.4g}, the {kind} of: {'; '.join(said[check_id])}{note}"
        out.append(record(check_id, quantity, message, value))

    thickness = layer_thickness(run, h, 0.0, hc)[(at_rest >= top) & (at_rest <= bottom)]
    for quantity, pick in (("thinnest", np.min), ("thickest", np.max)):
        if thickness.size:
            value = float(pick(thickness))
            message = (
                f"{value:.4g} m, of the levels with centers {top:g} to {bottom:g} m "
                "below a surface at rest"
            )
        else:
            value = None
            message = f"no level center lies from {top:g} to {bottom:g} m"
        out.append(record(_THICKNESS, quantity, message, value))
    return out
