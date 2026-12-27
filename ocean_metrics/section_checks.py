r"""Transport through a strait for a ROMS run, for ``check:`` pages.

A suite's ``check:`` page calls ``ocean_metrics.section_checks:section_transport`` or
``ocean_metrics.section_checks:net_transport`` by name. See "Transport through a strait"
and "Net transport by month" in ``docs/guide/checks.md``.

The section is one line of velocity faces of the model grid. Each day's records are read
on their own, and only the cells on either side of the section are kept.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ocean_metrics import roms
from ocean_metrics.align import _haversine_km
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, CheckRecord
from ocean_metrics.run_reading import (
    COORD_TOLERANCE,
    Run,
    check_record,
    layer_thickness,
    model_days,
    open_run,
    require_dims,
    require_vertical_grid,
    unusable,
    unusable_cause,
    valid_times,
    values_of,
    vtransform2_hc,
)

__all__ = ["net_transport", "section_transport"]

#: The records of section_transport, in the order they are returned.
_RECORDS = (
    ("section.deep_outflow", "deep outflow"),
    ("section.outflow_salinity", "outflow salinity"),
    ("section.outflow_minus_inflow_salinity", "outflow minus inflow salinity"),
    ("section.inflow_salinity", "inflow salinity"),
)

#: The ids of the records of net_transport.
_NET = "section.net_transport"
_NET_MEAN = f"{_NET}_mean"
_NET_SEASON = f"{_NET}_season"


@dataclass(frozen=True)
class _Line:
    """The dimensions of one kind of grid line: a column of ``u`` or a row of ``v``."""

    velocity: str
    face_dim: str
    along: str  # the dimension the section runs along
    across: str  # the dimension that separates a face's two rho cells
    axis: str
    outflow: int  # sign of the velocity to the right, walking toward increasing index
    metrics: tuple[str, str]  # inverse grid spacing across the line and along it

    def orient(self, field: np.ndarray) -> np.ndarray:
        """Return a rho field as ``(along, across)``."""
        return field if self.across == "xi_rho" else field.T


_U = _Line("u", "xi_u", "eta_rho", "xi_rho", "xi", 1, ("pm", "pn"))
_V = _Line("v", "eta_v", "xi_rho", "eta_rho", "eta", -1, ("pn", "pm"))


def _point(name: str, value: object) -> tuple[float, float]:
    point = np.asarray(value, dtype=object)
    if point.shape != (2,) or not all(
        isinstance(x, numbers.Real) and math.isfinite(x) for x in point
    ):
        raise ValueError(
            f"{name} must be [lon, lat], two finite numbers, not {value!r}"
        )
    return float(point[0]), float(point[1])


def _wrapped(degrees: np.ndarray) -> np.ndarray:
    """Return longitude differences the shorter way round."""
    return (degrees + 180.0) % 360.0 - 180.0


def _nearest_line(
    lon: np.ndarray, lat: np.ndarray, points: tuple
) -> tuple[_Line, int, np.ndarray, np.ndarray]:
    """Return the grid line whose larger distance from the two end points is smallest.

    The result is ``(line, index, nearest, miss)``: for each end point the position
    along the line of its nearest face and its distance from it in km.
    """
    best = None
    for line in (_U, _V):
        x, y = line.orient(lon), line.orient(lat)
        face_lon = x[:, :-1] + _wrapped(x[:, 1:] - x[:, :-1]) / 2
        face_lat = (y[:, :-1] + y[:, 1:]) / 2
        km = np.stack([_haversine_km(face_lon, face_lat, *p) for p in points])
        km = np.where(np.isfinite(km), km, np.inf)
        worst = km.min(axis=1).max(axis=0)
        index = int(worst.argmin())
        if best is None or worst[index] < best[0]:
            ends = km[:, :, index]
            best = worst[index], line, index, ends.argmin(axis=1), ends.min(axis=1)
    return best[1:]


def _across_and_along(
    lon: np.ndarray, lat: np.ndarray, points: tuple, miss: np.ndarray
) -> np.ndarray:
    """Split each end point's distance from its nearest face, ``(2, ends)``.

    ``lon`` and ``lat`` are those of the face's two rho cells, ``(2, ends)``: across is the
    way from one cell to the other, along is at a right angle to it.
    """
    step = _wrapped(lon[1] - lon[0])
    scale = np.cos(np.radians(lat.mean(axis=0)))
    to_lon, to_lat = np.transpose(points)
    to_point = np.arctan2(
        to_lat - lat.mean(axis=0), _wrapped(to_lon - lon[0] - step / 2) * scale
    )
    angle = to_point - np.arctan2(lat[1] - lat[0], step * scale)
    return miss * np.abs([np.cos(angle), np.sin(angle)])


@dataclass(frozen=True)
class _Sources:
    """The two sources of a section, opened and checked."""

    velocity: str
    surface: str
    vel: Run
    sur: Run  # daily means of zeta, with the grid
    hc: float
    metrics: Mapping[str, np.ndarray]  # pm and pn
    lon: np.ndarray
    lat: np.ndarray
    vel_days: dict[pd.Timestamp, int]
    sur_days: dict[pd.Timestamp, int]


def _open_sources(
    velocity: str, surface: str, rho_fields: tuple[tuple[str, tuple[str, ...]], ...]
) -> _Sources:
    """Open a section's sources and check their variables and grids.

    ``rho_fields`` is what ``surface`` must hold, as ``(name, level dimensions)``.
    """
    vel, sur = open_run(velocity), open_run(surface)
    for run, name, levels, rows, cols in (
        (vel, "u", ("s_rho",), "eta_rho", "xi_u"),
        (vel, "v", ("s_rho",), "eta_v", "xi_rho"),
        *((sur, name, levels, "eta_rho", "xi_rho") for name, levels in rho_fields),
    ):
        dims = (run.tdim, *levels, rows, cols)
        require_dims(run.name, name, run.variable(name), dims)
    ny, nx = sur.wet.shape
    u_shape, v_shape = vel.variable("u").shape[-2:], vel.variable("v").shape[-2:]
    if (vel.wet.shape, u_shape, v_shape) != ((ny, nx), (ny, nx - 1), (ny - 1, nx)):
        raise ValueError(
            f"sources {velocity!r} and {surface!r} are on different grids: rho "
            f"{vel.wet.shape} and {(ny, nx)}, u {u_shape}, v {v_shape}"
        )
    require_vertical_grid(sur, "the layer thicknesses")
    hc = vtransform2_hc(sur, "the layer thicknesses are only built for Vtransform 2")
    metrics = roms.grid_fields(surface, sur.ds, sur.meta, ("pm", "pn"))
    lon, lat = (np.asarray(sur.ds[n].values, dtype="float64") for n in ("lon", "lat"))
    days = model_days(vel), model_days(sur)
    return _Sources(velocity, surface, vel, sur, hc, metrics, lon, lat, *days)


@dataclass(frozen=True)
class _Section:
    """The wet faces between the two end points, and the words that describe them."""

    line: _Line
    index: int  # of the line, across it
    along: np.ndarray  # positions of the wet faces along it
    sign: int  # of the velocity that is positive
    h: np.ndarray  # (2, faces): the two rho cells of each face
    length: np.ndarray  # (faces,), m
    place: str  # the line, its range, the misses and the wet faces
    direction: str


def _find_section(sources: _Sources, points: tuple) -> _Section | str:
    """Return the section between ``points``, or why they do not make one.

    Raises for a grid that cannot be used on the section.
    """
    velocity, surface = sources.velocity, sources.surface
    vel, sur, lon, lat = sources.vel, sources.sur, sources.lon, sources.lat
    line, index, nearest, miss = _nearest_line(lon, lat, points)
    at = f"{line.velocity} line {line.face_dim}={index}"
    misses = f"{miss[0]:.2f} km from start and {miss[1]:.2f} km from end"
    first, final = int(nearest[0]), int(nearest[1])
    lo, hi = sorted((first, final))
    wet = line.orient(sur.wet)[lo : hi + 1, index : index + 2].all(axis=1)
    along = np.flatnonzero(wet) + lo
    if not along.size:
        return (
            f"no wet face on {at} between {line.along} {lo} and {hi}; the line is "
            f"{misses}. Check that start and end are [lon, lat], on either side of water"
        )

    # the two rho cells of each face: (2, faces)
    def cells(field: np.ndarray, faces: np.ndarray = along) -> np.ndarray:
        return line.orient(field)[faces][:, [index, index + 1]].T

    h = cells(np.asarray(sur.ds["h"].values, dtype="float64"))
    inverse = {name: cells(sources.metrics[name]) for name in line.metrics}
    for name, x in (("h", h), *inverse.items()):
        if unusable(x).any() or not (x > 0).all():
            raise ValueError(
                f"source {surface!r}: the grid's {name} is not above 0 in a wet cell "
                "of the section"
            )
    # the grid spacing across the line and along it, m; a face is as long as the second
    spacing = np.stack([(0.5 / x).sum(axis=0) for x in inverse.values()])
    length = spacing[1]

    # at each end, the spacing of the closest wet face: pm and pn may be NaN on land
    cell = spacing[:, np.abs(along[:, None] - nearest).argmin(axis=0)] / 1000.0
    offset = _across_and_along(cells(lon, nearest), cells(lat, nearest), points, miss)
    if not (offset <= cell).all():
        sizes = [f"{across:.3g} x {along_:.3g} km" for across, along_ in cell.T]
        return (
            f"the end points are not on one grid line: the best one, {at}, is {misses}, "
            "and one grid cell is allowed (across x along the line: "
            f"{sizes[0]} at start, {sizes[1]} at end). Check that start and end are "
            "[lon, lat], or move them onto one grid line"
        )
    if first == final:
        return (
            "start and end are nearest the same face, so the section has no direction: "
            "move them further apart"
        )
    sign = line.outflow * (1 if final > first else -1)

    for name, field in (("lon", lon), ("lat", lat)):
        other = np.asarray(vel.ds[name].values, dtype="float64")
        off = cells(other) - cells(field)
        if name == "lon":
            off = _wrapped(off)
        if not (np.abs(off) <= COORD_TOLERANCE).all():
            raise ValueError(
                f"sources {velocity!r} and {surface!r} are on different grids: their "
                f"{name} differ on the section"
            )

    positive = "increasing" if sign > 0 else "decreasing"
    place = (
        f"{at}, {line.along} {lo} to {hi}, "
        f"{misses}; {along.size} wet faces, {length.sum() / 1000:.4g} km"
    )
    direction = (
        f"positive (outflow) is {'+' if sign > 0 else '-'}{line.velocity}, toward "
        f"{positive} {line.axis}"
    )
    return _Section(line, index, along, sign, h, length, place, direction)


def _face_velocity(sources: _Sources, section: _Section, record: int) -> np.ndarray:
    """Return a record's velocity on the faces, ``(levels, faces)``, signed."""
    line, vel = section.line, sources.vel
    pick = {vel.tdim: record, line.face_dim: section.index, line.along: section.along}
    u = vel.variable(line.velocity).variable.isel(pick)
    return section.sign * values_of(u).astype("float64")


def _face_cells(
    sources: _Sources, section: _Section, name: str, record: int
) -> np.ndarray:
    """Return a record of a rho field of ``surface`` in the cells ``(..., 2, faces)``."""
    line, sur = section.line, sources.sur
    pick = {
        sur.tdim: record,
        line.along: section.along,
        line.across: [section.index, section.index + 1],
    }
    da = sur.variable(name).variable.isel(pick)
    return values_of(da.transpose(..., line.across, line.along)).astype("float64")


def _face_thickness(
    sources: _Sources, section: _Section, zeta: np.ndarray
) -> np.ndarray:
    """Return the layer thicknesses in the cells on both sides, ``(levels, 2, faces)``."""
    dz = layer_thickness(sources.sur, section.h.ravel(), zeta.ravel(), sources.hc)
    return dz.reshape(-1, *section.h.shape)


def _unusable_on(source: str, name: str, day: pd.Timestamp) -> str:
    return (
        f"source {source!r}: {name} is not finite, or is a fill, on a wet face of the "
        f"section on {day.date()}"
    )


def section_transport(
    velocity: str,
    salinity: str,
    start,
    end,
    split_depth: float,
    days: int = 30,
    restart: str | None = None,
) -> list[CheckRecord]:
    """Check how much water leaves through a strait below a depth, and how salty it is.

    The section is the run of velocity faces between the two end points, on the one ``u``
    line or ``v`` line of the grid whose larger distance from them is smallest. Positive
    (outflow) is to the right of a line walked from ``start`` to ``end``. Each face and
    layer is judged on its mean over the last ``days`` model days, and its volume
    transport is the *mean velocity times the mean layer thickness* (not the mean of
    their product) times the face length (from ``pm``/``pn``). The salinity of a
    transport is the salt it carries, the mean of salinity times velocity times
    thickness, divided by that transport.

    Parameters
    ----------
    velocity
        Catalog source of daily means of ``u`` and ``v``.
    salinity
        Catalog source of daily means of ``salt`` and ``zeta``, the layer thicknesses'
        free surface (Vtransform 2 only). It may be the same source. Both need the
        grid.
    start, end
        The end points of the section, ``[lon, lat]`` in degrees, each within one grid
        cell of the line, across it and along it.
    split_depth
        Depth, m (positive), below which outflow counts as deep: a layer is deep when
        the center of its mean thickness is below it.
    days
        The number of consecutive model days averaged, a whole number. Every one of
        them must be in both sources.
    restart
        Catalog source of the run's ``_rst`` restart files, with the grid; only their
        times are used. The days then end on the last full day before the last restart,
        and both sources must end on that day. The last restart must be the run's end:
        one written earlier moves the days back. Without ``restart`` the days end on the
        latest day of either source, so a run that stopped early is judged on earlier
        days.

    Returns
    -------
    list of CheckRecord
        With no level, so the limits file decides it:
        ``section.deep_outflow`` (Sv), the outflow below ``split_depth``, 0.0 when
        nothing flows out there; ``section.outflow_salinity``, the salinity of that
        water; ``section.outflow_minus_inflow_salinity``; and
        ``section.inflow_salinity``, the salinity of all inflow at any depth. A record
        that cannot be computed is ``unevaluated`` with the reason, all four when the
        section or the days cannot be had, or a source does not end at ``restart``.
        Its cause is ``fault`` when a file may be missing (a day is missing after the
        sources' first, a source does not end at ``restart``, or a restart is no later
        than the first day) or a field has no usable value on a day. It has none
        otherwise, also when the days before the first are too few: a run younger than
        ``days`` days looks like one whose first files are lost. Raises on malformed
        input.
    """
    points = (_point("start", start), _point("end", end))
    if (
        not isinstance(split_depth, numbers.Real)
        or isinstance(split_depth, bool)
        or not split_depth > 0
    ):
        raise ValueError(
            f"split_depth must be a number above 0 (meters), not {split_depth!r}"
        )
    if not isinstance(days, numbers.Integral) or isinstance(days, bool) or days < 1:
        raise ValueError(f"days must be a whole number of at least 1, not {days!r}")

    if restart in (velocity, salinity):
        raise ValueError(
            f"restart is {restart!r}, the source of an averaged stream; it must be the "
            "run's restart files"
        )

    sources = _open_sources(velocity, salinity, (("salt", ("s_rho",)), ("zeta", ())))
    sal, vel_days, sal_days = sources.sur, sources.vel_days, sources.sur_days

    last = max(*vel_days, *sal_days)
    if restart is not None:
        restarts = valid_times(open_run(restart))
        stop = restarts.max()
        # a time may be a second short of midnight, as in model_days
        last = (stop + pd.Timedelta(seconds=1)).floor("D") - pd.Timedelta(days=1)
    wanted = pd.date_range(end=last, periods=days, freq="D")
    when = f"{wanted[0].date()}/{last.date()}"

    def record(
        k: int, message: str, value: float | None = None, cause: str | None = None
    ) -> CheckRecord:
        check_id, quantity = _RECORDS[k]
        fields = {"value": value}
        if value is None:
            fields = {"level": UNEVALUATED, "cause": cause}
        return check_record(sal, check_id, quantity, message, when=when, **fields)

    def unevaluated(reason: str, cause: str | None = None) -> list[CheckRecord]:
        return [record(k, reason, cause=cause) for k in range(len(_RECORDS))]

    faults = []
    begin = min(*vel_days, *sal_days)
    cause = None  # of days missing only before the first of either source
    for name, found in ((velocity, vel_days), (salinity, sal_days)):
        missing = [day for day in wanted if day not in found]
        final_day = max(found)
        if restart is not None and final_day != last:
            why = "the run may have stopped early, or a file may be missing"
            if final_day > last:
                why = (
                    "a restart file may be missing, or the run has written output since "
                    "its last restart"
                )
            faults.append(
                f"source {name!r} ends on {final_day.date()}, not on {last.date()}, the "
                f"last full day before the last restart, {stop.isoformat()}: {why}"
            )
            cause = FAULT
        elif missing:
            faults.append(
                f"source {name!r} is missing {len(missing)} of the {days} days "
                f"{wanted[0].date()} to {last.date()}, the first {missing[0].date()}"
            )
            if missing[-1] >= begin:  # a day the run did make output for
                cause = FAULT
    if faults and cause is None:
        if restart is not None and restarts.min() <= begin:
            # a run writes no restart when it starts, so it had output before this one
            cause = FAULT
            faults.append(
                f"the run has a restart at {restarts.min().isoformat()}, no later than "
                f"its first day of output, {begin.date()}: a file may be missing"
            )
        else:
            faults.append(
                f"the output begins on {begin.date()}: the run is younger than {days} "
                "days, or its first files are missing"
            )

    def misplaced(reason: str) -> list[CheckRecord]:
        """Return the records of a section that is not one, and of any day lost."""
        lost = faults if cause == FAULT else []
        return unevaluated("; ".join([reason, *lost]), FAULT if lost else None)

    section = _find_section(sources, points)
    if isinstance(section, str):
        return misplaced(section)
    line, along, h, length = section.line, section.along, section.h, section.length

    if faults:
        return unevaluated("; ".join(faults), cause)

    su = shz = ss = 0.0
    bad: dict[str | None, str] = {}  # the first unusable field of each cause
    for day in wanted:
        i, j = vel_days[day], sal_days[day]
        u = _face_velocity(sources, section, i)
        salt, zeta = (
            _face_cells(sources, section, name, j) for name in ("salt", "zeta")
        )
        for name, source, x in (
            (line.velocity, velocity, u),
            ("salt", salinity, salt),
            ("zeta", salinity, zeta),
        ):
            if unusable(x).any():
                bad.setdefault(unusable_cause(x), _unusable_on(source, name, day))
        dz = _face_thickness(sources, section, zeta)
        if not len(u) == len(salt) == len(dz):
            raise ValueError(
                f"sources {velocity!r} and {salinity!r}: {line.velocity} has {len(u)} "
                f"levels and salt {len(salt)}, the grid {len(dz)} layers"
            )
        if FAULT in bad:
            break
        if bad:
            continue
        hzu = dz.mean(axis=1)
        su += u
        shz += hzu
        ss += salt.mean(axis=1) * u * hzu

    if bad:
        cause = FAULT if FAULT in bad else None
        return unevaluated(bad[cause], cause)

    um, hm = su / days, shz / days
    q = um * hm * length
    # salinity times q, without dividing by a velocity that may be zero
    salt_q = ss / days * length
    zw = np.concatenate([np.zeros((1, along.size)), np.cumsum(hm, axis=0)])
    zw -= h.mean(axis=0)
    centers = (zw[1:] + zw[:-1]) / 2
    below = centers < -split_depth
    if not below.any():
        return unevaluated(
            f"split_depth {split_depth:g} m is deeper than the deepest layer center on "
            f"the section, {-centers.min():.4g} m"
        )
    deep, inflow = below & (q > 0), q < 0
    where = f"{section.place}; {wanted[0].date()} to {last.date()}; {section.direction}"
    flow = float(q[deep].sum()) / 1e6
    out = [
        record(0, f"{flow:.4g} Sv out below {split_depth:g} m; {where}", flow),
    ]
    s_out = salt_q[deep].sum() / q[deep].sum() if deep.any() else None
    s_in = salt_q[inflow].sum() / q[inflow].sum() if inflow.any() else None
    if s_out is None:
        none_out = f"no outflow below {split_depth:g} m, so it has no salinity"
        out += [record(1, none_out), record(2, none_out)]
    else:
        out.append(
            record(1, f"salinity of the deep outflow: {s_out:.4f}", float(s_out))
        )
        if s_in is None:
            out.append(record(2, "no inflow on the section to compare with"))
        else:
            diff = float(s_out - s_in)
            message = f"deep outflow minus inflow salinity: {diff:.4f}"
            out.append(record(2, message, diff))
    if s_in is None:
        out.append(record(3, "no inflow on the section"))
    else:
        out.append(record(3, f"salinity of all inflow: {s_in:.4f}", float(s_in)))
    return out


def _months(first_month: object, last_month: object) -> pd.PeriodIndex:
    for name, value in (("first_month", first_month), ("last_month", last_month)):
        if not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}-(0[1-9]|1[0-2])", value
        ):
            raise ValueError(f"{name} must be a month as 'YYYY-MM', not {value!r}")
    if first_month > last_month:
        raise ValueError(
            f"first_month {first_month} is after last_month {last_month}: give them "
            "in order"
        )
    return pd.period_range(first_month, last_month, freq="M")


def _season(season: object, months: pd.PeriodIndex) -> dict[str, list[int]]:
    keys = ("higher", "lower")
    if not isinstance(season, Mapping) or set(season) != set(keys):
        raise ValueError(
            f"season must have the keys 'higher' and 'lower' and no others, not "
            f"{season!r}"
        )
    out = {}
    for key in keys:
        value = season[key]
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(
                f"season[{key!r}] must be a list of calendar months, not {value!r}"
            )
        for month in value:
            if (
                not isinstance(month, numbers.Integral)
                or isinstance(month, bool)
                or not 1 <= month <= 12
            ):
                raise ValueError(
                    f"season[{key!r}] has {month!r}: calendar months are 1 to 12"
                )
        out[key] = sorted({int(month) for month in value})
    both = sorted(set(out["higher"]) & set(out["lower"]))
    if both:
        raise ValueError(f"season has the months {both} in both higher and lower")
    absent = sorted(set(out["higher"] + out["lower"]) - set(months.month))
    if absent:
        raise ValueError(
            f"season names the calendar months {absent}, which the months "
            f"{months[0]} to {months[-1]} do not hold"
        )
    return out


def _lost_days(
    sources: _Sources, month: pd.Period, wanted: pd.DatetimeIndex
) -> tuple[str, str | None]:
    """Return which of a month's days a source lacks, ``""`` for none, and the cause.

    It is ``fault`` for a day between the first and the last day of either source, for
    which the run did make output, and ``not_due`` when every lost day is after them.
    """
    found = {sources.velocity: sources.vel_days, sources.surface: sources.sur_days}
    first = min(min(days) for days in found.values())
    last = max(max(days) for days in found.values())
    said, lost = [], []
    for name, days in found.items():
        missing = [day for day in wanted if day not in days]
        if missing:
            lost += missing
            named = next((day for day in missing if first <= day <= last), missing[0])
            said.append(
                f"source {name!r}, whose days run from {min(days).date()} to "
                f"{max(days).date()}, is missing {len(missing)} of the {len(wanted)} "
                f"days of {month}, such as {named.date()}"
            )
    if any(first <= day <= last for day in lost):
        cause = FAULT
    else:
        cause = NOT_DUE if lost and min(lost) > last else None
    return "; ".join(said), cause


def _joint_cause(causes: list[str | None]) -> str | None:
    """Return the cause of a record that lacks months of these causes."""
    if FAULT in causes:
        return FAULT
    return NOT_DUE if set(causes) == {NOT_DUE} else None


def _month_transport(
    sources: _Sources, section: _Section, days: pd.DatetimeIndex, above_depth: float
) -> tuple[float, float] | tuple[str, str | None]:
    """Return a month's transport each way, m3/s, or why there is none and its cause.

    The first of the two transports is positive and the second is the size of the
    negative one; both are means over the days, which must all be in both sources.
    """
    line = section.line
    mean_depth = section.h.mean(axis=0)
    one = other = 0.0
    bad: dict[str | None, str] = {}  # the first unusable field of each cause
    for day in days:
        u = _face_velocity(sources, section, sources.vel_days[day])
        zeta = _face_cells(sources, section, "zeta", sources.sur_days[day])
        for name, source, x in (
            (line.velocity, sources.velocity, u),
            ("zeta", sources.surface, zeta),
        ):
            if unusable(x).any():
                bad.setdefault(unusable_cause(x), _unusable_on(source, name, day))
        dz = _face_thickness(sources, section, zeta)
        if len(u) != len(dz):
            raise ValueError(
                f"sources {sources.velocity!r} and {sources.surface!r}: "
                f"{line.velocity} has {len(u)} levels, the grid {len(dz)} layers"
            )
        if FAULT in bad:
            break
        if bad:
            continue
        # the face's own interfaces, clipped at the depth below z = 0
        zw = np.concatenate([np.zeros((1, section.along.size)), dz.mean(axis=1)])
        zw = np.cumsum(zw, axis=0) - mean_depth
        above = np.diff(np.maximum(zw, -above_depth), axis=0)
        q = u * above * section.length
        one += q[q > 0].sum()
        other += np.abs(q[q < 0]).sum()
    if bad:
        cause = FAULT if FAULT in bad else None
        return bad[cause], cause
    return float(one / len(days)), float(other / len(days))


def net_transport(
    velocity: str,
    surface: str,
    start,
    end,
    above_depth: float,
    first_month: str,
    last_month: str,
    season: Mapping | None = None,
) -> list[CheckRecord]:
    """Report the net volume transport above a depth through a line, month by month.

    The section, its faces and the positive direction (to the right of a line walked from
    ``start`` to ``end``) are as for :func:`section_transport`. A day's transport is that
    day's velocity times that day's layer thickness times the face length, summed over
    faces and layers; a month's is the mean over its days. The depth is measured from
    z = 0, not from the moving surface: a layer that it cuts counts with the share of its
    thickness above it, the face's layer interfaces being the means of those of its two
    rho cells. Where the bottom is shallower than the depth, everything counts.

    Parameters
    ----------
    velocity
        Catalog source of daily means of ``u`` and ``v``.
    surface
        Catalog source of daily means of ``zeta`` (Vtransform 2 only). It may be the same
        source. Both need the grid.
    start, end
        The end points of the section, ``[lon, lat]`` in degrees, each within one grid
        cell of the line, across it and along it.
    above_depth
        Depth, m (positive), above which the transport is counted.
    first_month, last_month
        The months to report, ``"YYYY-MM"``; both are included.
    season
        ``{"higher": [...], "lower": [...]}``, calendar months 1 to 12, none in both and
        each held by the months asked for. Adds ``section.net_transport_season``.

    Returns
    -------
    list of CheckRecord
        With no level, so a limits file decides them, all in Sv:
        ``section.net_transport``, one a month, its ``quantity`` the month as
        ``YYYY-MM``; its message also gives the transport each way (every face and layer
        of every day counted by its own sign, then averaged over the days), whose
        difference is the value. ``section.net_transport_mean``, the mean of the months'
        values, each month weighing the same. With ``season``,
        ``section.net_transport_season``, the mean of the values of the months in
        ``higher`` less that of those in ``lower``.

        A month with a day missing from either source, or with a value that is not
        finite, or is a fill, on a wet face, is ``unevaluated``; so are the mean and the
        season when a month they need is. All records are when the end points do not make
        a section. The cause is ``not_due`` when the only days missing are after the
        sources' last, as in a month the run has not reached, and ``fault`` when one
        between their first and last is, or a field has no usable value on a day. The
        mean and the season are a ``fault`` if a month they need is, and ``not_due`` if
        every month they lack is. Each record is taken as the mean over its whole day:
        the length of its average is not checked. Raises on malformed input.
    """
    points = (_point("start", start), _point("end", end))
    if (
        not isinstance(above_depth, numbers.Real)
        or isinstance(above_depth, bool)
        or not above_depth > 0
    ):
        raise ValueError(
            f"above_depth must be a number above 0 (meters), not {above_depth!r}"
        )
    months = _months(first_month, last_month)
    seasons = None if season is None else _season(season, months)

    sources = _open_sources(velocity, surface, (("zeta", ()),))
    days, lost, causes = [], [], []
    for month in months:
        days.append(
            pd.date_range(month.start_time, month.end_time.floor("D"), freq="D")
        )
        why, cause = _lost_days(sources, month, days[-1])
        lost.append(why)
        causes.append(cause)
    span = f"{days[0][0].date()}/{days[-1][-1].date()}"

    def record(
        check_id: str,
        quantity: str,
        when: str,
        message: str,
        value: float | None = None,
        cause: str | None = None,
    ) -> CheckRecord:
        fields = {"value": value}
        if value is None:
            fields = {"level": UNEVALUATED, "cause": cause}
        return check_record(
            sources.sur, check_id, quantity, message, when=when, **fields
        )

    def month_record(k: int, message: str, **fields) -> CheckRecord:
        when = f"{days[k][0].date()}/{days[k][-1].date()}"
        return record(_NET, str(months[k]), when, message, **fields)

    whole = f"{months[0]}/{months[-1]}"
    # id, quantity and the months (by position) of each record made from the months
    summaries = [(_NET_MEAN, whole, range(len(months)))]
    if seasons is not None:
        higher, lower = (
            [k for k, month in enumerate(months) if month.month in seasons[key]]
            for key in ("higher", "lower")
        )
        named = " less ".join(
            f"{key} {','.join(map(str, seasons[key]))}" for key in ("higher", "lower")
        )
        summaries.append((_NET_SEASON, named, higher + lower))

    section = _find_section(sources, points)
    if isinstance(section, str):
        faulty = [why for why, cause in zip(lost, causes) if cause == FAULT]
        reason = "; ".join([section, *faulty])
        cause = FAULT if faulty else None
        return [month_record(k, reason, cause=cause) for k in range(len(months))] + [
            record(check_id, quantity, span, reason, cause=cause)
            for check_id, quantity, _ in summaries
        ]

    out, values = [], []
    for k, month in enumerate(months):
        value, why, cause, parts = None, lost[k], causes[k], ""
        if not why:
            found = _month_transport(sources, section, days[k], above_depth)
            if isinstance(found[0], str):
                why, cause = found
                causes[k] = cause
            else:
                one, other = (x / 1e6 for x in found)
                value = one - other
                parts = (
                    f"{value:.4g} Sv net above {above_depth:g} m: {one:.4g} Sv "
                    f"positive less {other:.4g} Sv negative, {len(days[k])} days"
                )
        values.append(value)
        message = why or parts
        if k == 0:
            message = f"{message}; {section.place}; {section.direction}"
        out.append(month_record(k, message, value=value, cause=cause))

    for check_id, quantity, needed in summaries:
        unmet = [k for k in needed if values[k] is None]
        if unmet:
            message = "no value for " + ", ".join(str(months[k]) for k in sorted(unmet))
            cause = _joint_cause([causes[k] for k in unmet])
            out.append(record(check_id, quantity, span, message, cause=cause))
        elif check_id == _NET_MEAN:
            value = float(np.mean(values))
            message = (
                f"{value:.4g} Sv, the mean of the {len(months)} months {months[0]} to "
                f"{months[-1]}"
            )
            out.append(record(check_id, quantity, span, message, value=value))
        else:
            high, low = (
                float(np.mean([values[k] for k in ks])) for ks in (higher, lower)
            )
            message = (
                f"{high - low:.4g} Sv: {high:.4g} Sv in the {len(higher)} months of "
                f"higher less {low:.4g} Sv in the {len(lower)} of lower"
            )
            out.append(record(check_id, quantity, span, message, value=high - low))
    return out
