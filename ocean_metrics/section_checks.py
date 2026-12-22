r"""Transport through a strait for a ROMS run, for ``check:`` pages.

A suite's ``check:`` page calls ``ocean_metrics.section_checks:section_transport`` by name.
See "Transport through a strait" in ``docs/guide/checks.md``.

The section is one line of velocity faces of the model grid. Each day's records are read
on their own, and only the cells on either side of the section are kept.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ocean_metrics import roms
from ocean_metrics.align import _haversine_km
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, CheckRecord
from ocean_metrics.run_reading import (
    COORD_TOLERANCE,
    check_record,
    layer_thickness,
    model_days,
    open_run,
    require_dims,
    require_vertical_grid,
    unusable,
    unusable_cause,
    valid_times,
    vtransform2_hc,
)

__all__ = ["section_transport"]

#: The records, in the order they are returned.
_RECORDS = (
    ("section.deep_outflow", "deep outflow"),
    ("section.outflow_salinity", "outflow salinity"),
    ("section.outflow_minus_inflow_salinity", "outflow minus inflow salinity"),
    ("section.inflow_salinity", "inflow salinity"),
)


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
        than the first day) or a field has no usable value on a day; ``not_due`` when
        the run, by its restarts, has not lasted ``days`` days; and none otherwise,
        such as for a short run without ``restart``. Raises on malformed input.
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

    vel, sal = open_run(velocity), open_run(salinity)
    for run, name, levels, rows, cols in (
        (vel, "u", ("s_rho",), "eta_rho", "xi_u"),
        (vel, "v", ("s_rho",), "eta_v", "xi_rho"),
        (sal, "salt", ("s_rho",), "eta_rho", "xi_rho"),
        (sal, "zeta", (), "eta_rho", "xi_rho"),
    ):
        dims = (run.tdim, *levels, rows, cols)
        require_dims(run.name, name, run.variable(name), dims)
    ny, nx = sal.wet.shape
    u_shape, v_shape = vel.variable("u").shape[-2:], vel.variable("v").shape[-2:]
    if (vel.wet.shape, u_shape, v_shape) != ((ny, nx), (ny, nx - 1), (ny - 1, nx)):
        raise ValueError(
            f"sources {velocity!r} and {salinity!r} are on different grids: rho "
            f"{vel.wet.shape} and {(ny, nx)}, u {u_shape}, v {v_shape}"
        )
    require_vertical_grid(sal, "the layer thicknesses")
    hc = vtransform2_hc(sal, "the layer thicknesses are only built for Vtransform 2")
    metrics = roms.grid_fields(salinity, sal.ds, sal.meta, ("pm", "pn"))
    lon, lat = (np.asarray(sal.ds[n].values, dtype="float64") for n in ("lon", "lat"))
    vel_days, sal_days = model_days(vel), model_days(sal)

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
    if faults and cause is None and restart is not None:
        # a run writes no restart before its first output: an earlier one is of a part
        # of the run whose output is not here
        first_restart = restarts.min()
        if first_restart > begin:
            cause = NOT_DUE
            faults.append(
                f"the run's output begins on {begin.date()}, before its first restart, "
                f"so it has not lasted {days} days yet"
            )
        else:
            cause = FAULT
            faults.append(
                f"the run has a restart at {first_restart.isoformat()}, no later than "
                f"its first day of output, {begin.date()}: a file may be missing"
            )

    def misplaced(reason: str) -> list[CheckRecord]:
        """Return the records of a section that is not one, and of any day lost."""
        lost = faults if cause == FAULT else []
        return unevaluated("; ".join([reason, *lost]), FAULT if lost else None)

    line, index, nearest, miss = _nearest_line(lon, lat, points)
    at = f"{line.velocity} line {line.face_dim}={index}"
    misses = f"{miss[0]:.2f} km from start and {miss[1]:.2f} km from end"
    first, final = int(nearest[0]), int(nearest[1])
    lo, hi = sorted((first, final))
    wet = line.orient(sal.wet)[lo : hi + 1, index : index + 2].all(axis=1)
    along = np.flatnonzero(wet) + lo
    if not along.size:
        return misplaced(
            f"no wet face on {at} between {line.along} {lo} and {hi}; the line is "
            f"{misses}. Check that start and end are [lon, lat], on either side of water"
        )

    # the two rho cells of each face: (2, faces)
    def cells(field: np.ndarray, faces: np.ndarray = along) -> np.ndarray:
        return line.orient(field)[faces][:, [index, index + 1]].T

    h = cells(np.asarray(sal.ds["h"].values, dtype="float64"))
    inverse = {name: cells(metrics[name]) for name in line.metrics}
    for name, x in (("h", h), *inverse.items()):
        if unusable(x).any() or not (x > 0).all():
            raise ValueError(
                f"source {salinity!r}: the grid's {name} is not above 0 in a wet cell "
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
        return misplaced(
            f"the end points are not on one grid line: the best one, {at}, is {misses}, "
            "and one grid cell is allowed (across x along the line: "
            f"{sizes[0]} at start, {sizes[1]} at end). Check that start and end are "
            "[lon, lat], or move them onto one grid line"
        )
    if first == final:
        return misplaced(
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
                f"sources {velocity!r} and {salinity!r} are on different grids: their "
                f"{name} differ on the section"
            )

    if faults:
        return unevaluated("; ".join(faults), cause)

    su = shz = ss = 0.0
    bad: dict[str | None, str] = {}  # the first unusable field of each cause
    across = {line.across: [index, index + 1]}
    for day in wanted:
        i, j = vel_days[day], sal_days[day]
        pick = {vel.tdim: i, line.face_dim: index, line.along: along}
        u = vel.variable(line.velocity).variable.isel(pick)
        u = sign * u.values.astype("float64")
        salt, zeta = (
            sal.variable(name)
            .variable.isel({sal.tdim: j, line.along: along, **across})
            .transpose(..., line.across, line.along)
            .values.astype("float64")
            for name in ("salt", "zeta")
        )
        for name, source, x in (
            (line.velocity, velocity, u),
            ("salt", salinity, salt),
            ("zeta", salinity, zeta),
        ):
            if unusable(x).any():
                bad.setdefault(
                    unusable_cause(x),
                    f"source {source!r}: {name} is not finite, or is a fill, on a wet "
                    f"face of the section on {day.date()}",
                )
        dz = layer_thickness(sal, h.ravel(), zeta.ravel(), hc)
        dz = dz.reshape(-1, *h.shape)
        if not len(u) == len(salt) == len(dz):
            raise ValueError(
                f"sources {velocity!r} and {salinity!r}: {line.velocity} has {len(u)} "
                f"levels and salt {len(salt)}, the grid {len(dz)} layers"
            )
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
    positive = "increasing" if sign > 0 else "decreasing"
    where = (
        f"{at}, {line.along} {lo} to {hi}, "
        f"{misses}; {along.size} wet faces, {length.sum() / 1000:.4g} km; "
        f"{wanted[0].date()} to {last.date()}; positive (outflow) is "
        f"{'+' if sign > 0 else '-'}{line.velocity}, toward {positive} {line.axis}"
    )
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
