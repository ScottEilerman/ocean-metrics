r"""The model's tides at gauges against their published constants, for ``check:`` pages.

A suite's ``check:`` page calls ``ocean_metrics.tide_checks:tides_at_gauges`` by name. See
"Tides at gauges" in ``docs/guide/checks.md``. :func:`gauge_list` shows, from the grid
alone, which gauges that check will use.

The gauges, their constants, the distances and the record it needs are all given by the
suite; only the method is here. Constants are complex numbers ``A exp(-iG)`` throughout,
``A`` the amplitude in meters and ``G`` the Greenwich phase lag.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ocean_metrics import roms, tides
from ocean_metrics.align import STAMP_ATTR, _haversine_km
from ocean_metrics.build import KEEP_ATTR
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.run_reading import (
    Run,
    check_record,
    open_run,
    require_dims,
    unusable,
    unusable_cause,
)

__all__ = ["gauge_list", "tides_at_gauges"]

#: Constituents a record shorter than :data:`_INFER_BELOW_DAYS` cannot tell from their
#: neighbor, and that neighbor. They are tied to it by the gauge's own constants.
_INFERRED = {"K2": "S2", "P1": "K1"}
_INFER_BELOW_DAYS = 183.0

_HOUR = np.timedelta64(1, "h")
_NAME = r"^[A-Za-z0-9_-]+$"


class _CouldNotEvaluate(Exception):
    """The tide could not be had, at one gauge or at all: the reason and its ``cause``."""

    def __init__(self, cause: str | None, reason: str):
        super().__init__(reason)
        self.cause = cause


# -- the gauge file -----------------------------------------------------------------------


class _Gauge(BaseModel):
    """One gauge of the gauge file; see "Tides at gauges" in the checks guide."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    name: str = Field(pattern=_NAME)
    lon: float = Field(ge=-360, le=360)
    lat: float = Field(ge=-90, le=90)
    region: str = Field(pattern=_NAME)
    use: Literal["judge", "report", "amplitude"]
    type: str | None = None
    despite_type: str | None = Field(default=None, min_length=1)
    observations: int | None = Field(default=None, ge=0)
    note: str | None = None
    constants: dict[str, float | tuple[float, float]] = Field(min_length=1)

    @field_validator("constants")
    @classmethod
    def _upper_case_and_not_negative(cls, constants):
        out = {name.strip().upper(): value for name, value in constants.items()}
        if len(out) < len(constants):
            raise ValueError("a constituent is given twice")
        for name, value in out.items():
            if (value if isinstance(value, float) else value[0]) < 0:
                raise ValueError(f"{name}: the amplitude is negative")
        return out

    @model_validator(mode="after")
    def _phases_go_with_use(self):
        alone = [n for n, value in self.constants.items() if isinstance(value, float)]
        if self.use == "amplitude" and len(alone) < len(self.constants):
            raise ValueError(
                "use: amplitude takes amplitudes alone (M2: 80), and a phase is given"
            )
        if self.use != "amplitude" and alone:
            raise ValueError(
                f"{', '.join(alone)}: give [amplitude, phase]; a point with amplitudes "
                "alone needs use: amplitude"
            )
        return self


class _GaugeFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    units: str
    source: str = Field(min_length=1)
    gauges: list[_Gauge] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_once(self):
        names = [g.name for g in self.gauges]
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"gauge name(s) given more than once: {twice}")
        return self


def _load_yaml(text: str) -> Any:
    """Load YAML, raising for a key given twice, of which YAML would keep the last."""
    import yaml

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            keys = [key.value for key, _ in node.value]
            for key, _ in node.value:
                if keys.count(key.value) > 1:
                    raise ValueError(
                        f"{key.value!r} is given twice (line {key.start_mark.line + 1})"
                    )
            return super().construct_mapping(node, deep)

    return yaml.load(text, Loader)


def _read_gauges(path: str | Path, leave_out: Collection[str]) -> _GaugeFile:
    """Read a gauge file, raising if it lacks a gauge that ``leave_out`` names."""
    text = Path(path).expanduser().read_text(encoding="utf-8")
    try:
        raw = _load_yaml(text)
    except ValueError as exc:
        raise ValueError(f"gauge file {str(path)!r}: {exc}") from exc
    if raw is None:
        raise ValueError(f"gauge file {str(path)!r} is empty")
    try:
        listed = _GaugeFile.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"gauge file {str(path)!r}: {exc}") from exc
    known = {g.name for g in listed.gauges}
    if unknown := [name for name in leave_out if name not in known]:
        raise ValueError(
            f"gauge file {str(path)!r} has no gauge(s) {unknown}, named in leave_out"
        )
    return listed


# -- where the gauges are on the grid ------------------------------------------------------


@dataclass(frozen=True)
class _Site:
    """A gauge and its nearest wet cell. ``use`` is what the check makes of it."""

    gauge: _Gauge
    row: int
    col: int
    km: float
    depth: float
    use: Literal["judged", "reported", "amplitude", "left out"]
    why: str = ""

    @property
    def cell(self) -> str:
        return (
            f"cell eta_rho={self.row}, xi_rho={self.col}, {self.km:.1f} km away, "
            f"{self.depth:.4g} m deep"
        )


def _inside(lon: float, lat: float, edge_lon: np.ndarray, edge_lat: np.ndarray) -> bool:
    """Return whether a point is inside the closed line of the grid's edge.

    The edge winds once around a point inside and not at all around one outside. Its
    longitudes run on past 180 degrees, so the point is tried at each turn they cover.
    """
    x = np.unwrap(edge_lon, period=360.0)
    for turn in range(-2, 3):
        angle = np.unwrap(np.arctan2(edge_lat - lat, x - (lon + 360.0 * turn)))
        if abs(angle[-1] - angle[0]) > math.pi:
            return True
    return False


def _edge(field_: np.ndarray) -> np.ndarray:
    """Return a 2-D field along the grid's edge, once around and back to the start."""
    return np.concatenate(
        [field_[0], field_[1:, -1], field_[-1, -2::-1], field_[-2::-1, 0]]
    )


def _place(
    gauges: Sequence[_Gauge],
    lon: np.ndarray,
    lat: np.ndarray,
    wet: np.ndarray,
    h: np.ndarray,
    *,
    judge_within_km: float,
    report_within_km: float,
    apart_km: float,
    types: Collection[str] | None,
    leave_out: Collection[str],
) -> list[_Site]:
    """Find each gauge's nearest wet cell and decide what the check does with it."""
    rows, cols = np.nonzero(wet)
    if not rows.size:
        raise ValueError("the grid has no wet cell")
    wet_lon, wet_lat = lon[rows, cols], lat[rows, cols]
    edge = _edge(lon), _edge(lat)
    wanted = None if types is None else {t.casefold() for t in types}
    sites = []
    for gauge in gauges:
        km = _haversine_km(wet_lon, wet_lat, gauge.lon, gauge.lat)
        k = int(np.nanargmin(km))
        row, col = int(rows[k]), int(cols[k])
        site = _Site(gauge, row, col, float(km[k]), float(h[row, col]), "left out")
        point = gauge.use == "amplitude"
        of_type = (
            wanted is None
            or gauge.despite_type is not None
            or (gauge.type or "").casefold() in wanted
        )
        if not point and not of_type:
            why = f"its type is {gauge.type!r}"
        elif not _inside(gauge.lon, gauge.lat, *edge):
            why = "outside the grid"
        elif site.km > report_within_km:
            why = f"its nearest wet cell is {site.km:.1f} km away"
        elif point:
            sites.append(replace(site, use="amplitude"))
            continue
        elif gauge.use == "report":
            why = gauge.note or "the gauge file says so"
            sites.append(replace(site, use="reported", why=why))
            continue
        elif site.km > judge_within_km:
            why = f"its nearest wet cell is {site.km:.1f} km away"
            sites.append(replace(site, use="reported", why=why))
            continue
        else:
            sites.append(replace(site, use="judged"))
            continue
        sites.append(replace(site, why=why))
    return _thinned(_not_judged(sites, leave_out, apart_km), apart_km)


def _not_judged(
    sites: list[_Site], names: Collection[str], apart_km: float
) -> list[_Site]:
    """Report at most each gauge of ``names`` and every one within ``apart_km`` of it.

    Before the thinning, so that no neighbor is judged in the place of one of them.
    """
    named = [s.gauge for s in sites if s.gauge.name in names]
    out = []
    for site in sites:
        g = site.gauge
        near = min(
            ((float(_haversine_km(o.lon, o.lat, g.lon, g.lat)), o.name) for o in named),
            default=(math.inf, ""),
        )
        if site.use == "judged" and near[0] <= apart_km:
            why = f"{near[1]}, {near[0]:.1f} km away, is named in leave_out"
            if g.name in names:
                why = "named in leave_out"
            site = replace(site, use="reported", why=why)
        out.append(site)
    return out


def _thinned(sites: list[_Site], apart_km: float) -> list[_Site]:
    """Leave out each gauge that has one with more observations within ``apart_km``."""
    here = [s for s in sites if s.use in ("judged", "reported")]
    kept: list[_Site] = []
    dropped: dict[str, str] = {}
    # None sorts last; the order of the file decides a tie
    for site in sorted(here, key=lambda s: -(s.gauge.observations or 0)):
        g = site.gauge
        for other in kept:
            o = other.gauge
            km = float(_haversine_km(o.lon, o.lat, g.lon, g.lat))
            if km > apart_km:
                continue
            if o.observations is None or g.observations is None:
                raise ValueError(
                    f"gauges {o.name!r} and {g.name!r} are {km:.1f} km apart, so the one "
                    "with more observations is used: give both their observations"
                )
            dropped[g.name] = f"{o.name}, {km:.1f} km away, has more observations"
            break
        else:
            kept.append(site)
    return [
        replace(s, use="left out", why=dropped[s.gauge.name])
        if s.gauge.name in dropped
        else s
        for s in sites
    ]


def _site_rule(
    judge_within_km, report_within_km, apart_km, types, leave_out
) -> dict[str, float | Collection[str] | None]:
    """Return the arguments that choose the gauges, checked."""
    for name, value in (
        ("judge_within_km", judge_within_km),
        ("report_within_km", report_within_km),
        ("apart_km", apart_km),
    ):
        _number(name, value, least=0.0)
    if judge_within_km > report_within_km:
        raise ValueError(
            f"judge_within_km ({judge_within_km:g}) must not be more than "
            f"report_within_km ({report_within_km:g})"
        )
    if types is not None and (isinstance(types, str) or not types):
        raise ValueError(f"types must be a list of gauge types, not {types!r}")
    if (
        isinstance(leave_out, str)
        or not isinstance(leave_out, Sequence)
        or not all(isinstance(name, str) for name in leave_out)
    ):
        raise ValueError(f"leave_out must be a list of gauge names, not {leave_out!r}")
    if twice := sorted({n for n in leave_out if leave_out.count(n) > 1}):
        raise ValueError(f"leave_out names gauge(s) more than once: {twice}")
    return {
        "judge_within_km": float(judge_within_km),
        "report_within_km": float(report_within_km),
        "apart_km": float(apart_km),
        "types": types,
        "leave_out": leave_out,
    }


def _number(name: str, value: object, *, least: float, most: float = math.inf) -> None:
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not least <= value <= most
    ):
        upper = "" if most == math.inf else f" and at most {most:g}"
        raise ValueError(
            f"{name} must be a number of at least {least:g}{upper}, not {value!r}"
        )


def gauge_list(
    grid: str | Path,
    gauges: str | Path,
    *,
    judge_within_km: float,
    report_within_km: float,
    apart_km: float,
    types: Collection[str] | None = None,
    leave_out: Sequence[str] = (),
) -> pd.DataFrame:
    """List the gauges :func:`tides_at_gauges` would use on a grid, and how.

    One row per gauge of the file: ``use`` is ``judged``, ``reported``, ``amplitude`` or
    ``left out``, and ``why`` says why it is not judged, with its nearest wet cell, that
    cell's distance and its depth. ``grid`` is a ROMS grid file (``lon_rho``, ``lat_rho``,
    ``mask_rho``, ``h``); the other arguments are those of the check. Save it with
    ``.to_csv(...)``, or count it with ``.groupby(["region", "use"]).size()``.
    """
    rule = _site_rule(judge_within_km, report_within_km, apart_km, types, leave_out)
    listed = _read_gauges(gauges, leave_out)
    with xr.open_dataset(grid) as ds:
        missing = [n for n in ("lon_rho", "lat_rho", "mask_rho", "h") if n not in ds]
        if missing:
            raise ValueError(f"grid {str(grid)!r} has no {missing}")
        lon, lat, mask, h = (
            np.asarray(ds[n].values, dtype=float)
            for n in ("lon_rho", "lat_rho", "mask_rho", "h")
        )
    sites = _place(listed.gauges, lon, lat, mask == 1, h, **rule)
    return pd.DataFrame([_site_columns(s) for s in sites])


def _site_columns(site: _Site) -> dict[str, Any]:
    g = site.gauge
    return {
        "gauge": g.name,
        "region": g.region,
        "use": site.use,
        "why": site.why or g.despite_type or g.note or "",
        "type": g.type,
        "observations": g.observations,
        "lon": g.lon,
        "lat": g.lat,
        "eta_rho": site.row,
        "xi_rho": site.col,
        "distance_km": site.km,
        "depth_m": site.depth,
    }


# -- the record ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Window:
    """The records the tide is fitted to: those at ``times``, in time order."""

    records: np.ndarray  # their positions in the source
    times: np.ndarray  # datetime64[s]; a record two segments wrote is there twice
    hours: int  # how many hours have a record
    wanted: int  # and how many there should be

    @property
    def once(self) -> np.ndarray:
        """Where each time is there for the first time."""
        return np.r_[True, np.diff(self.times) > np.timedelta64(0, "s")]

    @property
    def days(self) -> float:
        """The length of the record: its hours from the first to the last, both in."""
        return (int(_hour(self.times[-1], self.times[0])) + 1) / 24


def _day(time: np.datetime64) -> str:
    return str(time.astype("datetime64[D]"))


def _hour(times, start: np.datetime64) -> np.ndarray:
    """Return which hour from ``start`` on a time is in.

    A time up to a quarter of an hour early counts as on the hour: a model's records
    wander about it when its time step does not divide it.
    """
    return np.floor((times - start) / _HOUR + 0.25)


def _window(
    steps: pd.DatetimeIndex,
    name: str,
    start: np.datetime64,
    end: np.datetime64 | None,
    min_days: float,
    min_share: float,
) -> _Window:
    """Choose the source's records from ``start`` on, raising if they are too few.

    Without ``end`` they run to the last one, and a record that is only too short is not
    yet due. With it the run should have reached ``end``, so too short is a fault.
    """
    if steps.hasnans:
        raise ValueError(f"source {name!r} has a record with no valid time")
    times = steps.to_numpy().astype("datetime64[s]")
    order = np.argsort(times, kind="stable")
    times = times[order]
    have = f"source {name!r} has records from {times[0]} to {times[-1]}"
    needs = f"{min_days:g} days of hourly sea level from {start} on are needed"
    short = NOT_DUE if end is None else FAULT
    inside = times >= start
    if end is not None:
        inside &= times < end
    if not inside.any():
        raise _CouldNotEvaluate(short, f"{have}; {needs}")
    order, times = order[inside], times[inside]
    # counted from the first record, wherever in the hour the records fall
    hours = np.unique(_hour(times, times[0])).size
    reached = int(_hour(times[-1], start)) + 1
    wanted = reached if end is None else math.ceil((end - start) / _HOUR)
    window = _Window(order, times, hours, wanted)
    if hours < min_share * reached:
        raise _CouldNotEvaluate(
            FAULT,
            f"{have}: {hours} of the {reached} hours from {start} to the last one "
            f"({hours / reached:.1%}, and {min_share:.0%} are needed). A file may be "
            "missing, or the output begins later than start",
        )
    if hours < min_share * wanted:
        raise _CouldNotEvaluate(
            FAULT,
            f"{have}: {hours} of the {wanted} hours from {start} to {end} "
            f"({hours / wanted:.1%}, and {min_share:.0%} are needed). The run may have "
            "stopped early, or a file may be missing",
        )
    if window.days < min_days:
        raise _CouldNotEvaluate(
            short, f"{have}, {window.days:.4g} days from {start} on; {needs}"
        )
    return window


def _averaging(
    run: Run, zeta: xr.DataArray, window: _Window, epoch: str | None
) -> tuple[Any, str]:
    """Return how many hours each value of ``zeta`` is a mean over, and that in words."""
    means = "means over {:g} h, each amplitude corrected for the averaging"
    per = roms.time_unit_seconds(run.meta.get("time_units", "seconds"))
    windows = roms.record_windows(run.ds, per, epoch) if per and epoch else None
    if windows is not None:
        begin, end = (w[window.records] for w in windows)
        length = (end - begin) / _HOUR
        if length.max() > 0:
            return length, means.format(np.median(length))
        return 0.0, "snapshots"
    methods = str(zeta.attrs.get("cell_methods", ""))
    if "mean" in methods:
        if STAMP_ATTR not in run.ds[run.tdim].attrs:
            raise ValueError(
                f"source {run.name!r}: zeta is averaged over time, and nothing says where "
                "in its averaging window a record's time falls, so its phase is not "
                "known. Declare time_stamp on the catalog entry"
            )
        length = float(np.median(np.diff(np.unique(window.times))) / _HOUR)
        return length, means.format(length)
    if "point" in methods:
        return 0.0, "snapshots"
    return (
        0.0,
        "taken as snapshots (the source does not say, and means would need a correction)",
    )


def _meters(zeta: xr.DataArray, name: str, given: str | None) -> tuple[float, str]:
    """Return meters per unit of ``zeta``, and in words where the unit comes from."""
    own = zeta.attrs.get("units")
    if own is None and given is None:
        raise ValueError(
            f"source {name!r}: zeta names no units. Say which it is in with the check's "
            "units argument (units: m)"
        )
    what = f"source {name!r}: zeta"
    if own is None:
        return tides.meters_per_unit(given, "units"), f"sea level in {given!r} as given"
    scale = tides.meters_per_unit(own, what)
    if given is not None and not math.isclose(
        scale, tides.meters_per_unit(given, "units")
    ):
        raise ValueError(f"{what} is in {own!r}, and the units argument says {given!r}")
    return scale, f"sea level in {own!r}"


def _series(window: _Window, values: np.ndarray, name: str) -> np.ndarray:
    """Return one cell's sea level with each time once, raising if it cannot be used.

    A record that two segments of a run both wrote must be the same in both.
    """
    if (bad := np.flatnonzero(unusable(values))).size:
        raise _CouldNotEvaluate(
            unusable_cause(values),
            f"zeta is not finite, or is a fill, in {bad.size} of {values.size} records, "
            f"the first at {window.times[bad[0]]}",
        )
    series = values[window.once]
    copy_of = series[np.cumsum(window.once) - 1]
    if (differ := np.flatnonzero(values != copy_of)).size:
        k = int(differ[0])
        raise _CouldNotEvaluate(
            FAULT,
            f"source {name!r} has two records at {window.times[k]} that differ, "
            f"{copy_of[k]:.6g} and {values[k]:.6g}: a segment did not go on from where "
            "the one before it ended, or the files of two runs are mixed",
        )
    return series


# -- the comparison -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Tide:
    """One gauge's constants: observed, and the model's by two sets of nodal factors."""

    site: _Site
    observed: dict[str, complex]
    model: dict[str, complex] = field(default_factory=dict)
    true: dict[str, complex] = field(default_factory=dict)
    fault: str = ""  # why it could not be had, and that reason's cause
    cause: str | None = None


def _fit_site(
    site: _Site,
    observed: dict[str, complex],
    values: np.ndarray,
    window: _Window,
    source: str,
    bases: tuple[dict[str, np.ndarray], dict[str, np.ndarray]],
    pairs: dict[str, str],
    judged: Sequence[str],
) -> _Tide:
    """Fit the sea level of one gauge's cell with each of ``bases``, or say why not."""
    tide = _Tide(site, observed)
    # a point with amplitudes alone has nothing to infer K2 and P1 from, so its S2 and K1
    # hold them; its message says so
    alone = site.use == "amplitude"
    try:
        series = _series(window, values, source)
        needed = [] if alone else [*judged, *pairs]
        if missing := [k for k in needed if k not in observed]:
            raise _CouldNotEvaluate(
                FAULT, f"the gauge file gives it no {' and no '.join(missing)}"
            )
        ties = []
        for name, parent in {} if alone else pairs.items():
            if not abs(observed.get(parent, 0.0)):
                raise _CouldNotEvaluate(
                    FAULT, f"{name} is inferred from {parent}, which it does not have"
                )
            ties.append((name, parent, observed[name] / observed[parent]))
    except _CouldNotEvaluate as exc:
        return replace(tide, fault=str(exc), cause=exc.cause)
    if alone:
        bases = tuple({k: b for k, b in x.items() if k not in pairs} for x in bases)
    model, true = (
        tides.fit_constants(window.times[window.once], series, basis, inferred=ties)
        for basis in bases
    )
    return replace(tide, model=model, true=true)


def _relative_error(
    found: Iterable[_Tide], constituents: Sequence[str], which: str = "model"
) -> float:
    """Return ``E`` of a set of gauges over ``constituents``."""
    pairs = [(getattr(t, which)[k], t.observed[k]) for t in found for k in constituents]
    model, observed = np.array(pairs).T
    return float(np.linalg.norm(model - observed) / np.linalg.norm(observed))


def _error_shares(
    found: Iterable[_Tide], constituents: Sequence[str]
) -> dict[str, float]:
    """Return each gauge's share, 0 to 1, of the sum of squared differences in ``E``.

    Empty where that sum is 0: then no gauge has a share.
    """
    squares = {
        t.site.gauge.name: sum(
            abs(t.model[k] - t.observed[k]) ** 2 for k in constituents
        )
        for t in found
    }
    total = sum(squares.values())
    return {name: x / total for name, x in squares.items()} if total else {}


def _is_observed(found: Iterable[_Tide], constituents: Sequence[str]) -> bool:
    """Return whether a tide is observed, so that ``E`` or a ratio can be had."""
    return any(t.observed[k] for t in found for k in constituents)


def _ratio_and_lag(
    found: Iterable[_Tide], constituent: str, which: str = "model"
) -> tuple[float | None, float]:
    """Return the amplitude ratio of a set of gauges, and the model's phase lag, degrees.

    The lag is weighted by the amplitudes, so that of a small tide counts for little. The
    ratio is ``None`` where nothing is observed.
    """
    pairs = [(getattr(t, which)[constituent], t.observed[constituent]) for t in found]
    model, observed = np.array(pairs).T
    size = float(np.linalg.norm(observed))
    ratio = float(np.linalg.norm(model)) / size if size else None
    lag = -float(np.degrees(np.angle(np.vdot(observed, model))))
    return ratio, round(lag, 1) + 0.0  # never -0.0


def _said(ratio: float | None) -> str:
    return "none (nothing is observed)" if ratio is None else f"{ratio:.4f}"


def _lag(z: complex) -> float:
    """Return the Greenwich phase lag of a constant, degrees in [0, 360)."""
    return float(-np.degrees(np.angle(z)) % 360)


def _separable(names: Sequence[str], min_days: float) -> None:
    """Raise unless a record of ``min_days`` can tell all of ``names`` apart."""
    pyfes = tides._require_pyfes()
    table = pyfes.wave_table_factory(pyfes.DARWIN, list(names))
    per_day = {n: table[n].frequency() * 24 / (2 * math.pi) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            need = 1 / abs(per_day[a] - per_day[b])
            if min_days < need:
                raise ValueError(
                    f"min_days is {min_days:g}, and {a} and {b} cannot be told apart in "
                    f"less than {need:.1f} days"
                )


def _constituents(what: str, names: object) -> tuple[str, ...]:
    if isinstance(names, str) or not isinstance(names, Collection):
        raise ValueError(f"{what} must be a list of constituents, not {names!r}")
    out = tuple(tides._pyfes_names(tides._require_pyfes(), names))
    if len(set(out)) < len(out):
        raise ValueError(f"{what} names a constituent twice: {list(out)}")
    return out


def _time(name: str, value: object) -> np.datetime64:
    try:
        if isinstance(value, numbers.Number):
            raise TypeError
        # a word that merely sounds like a date is not one
        iso = isinstance(value, str)
        stamp = pd.to_datetime(value, format="ISO8601") if iso else pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not an ISO time: {value!r}") from exc
    if stamp is pd.NaT or stamp.tzinfo is not None:
        raise ValueError(f"{name} must be a time in UTC with no zone, not {value!r}")
    return stamp.to_datetime64().astype("datetime64[s]")


def tides_at_gauges(
    source: str,
    gauges: str | Path,
    *,
    tides_from: str,
    spin_up_hours: float,
    min_days: float,
    min_share: float,
    judge_within_km: float,
    report_within_km: float,
    apart_km: float,
    judged: Sequence[str],
    judged_ratios: Sequence[str],
    reported: Sequence[str] = (),
    types: Collection[str] | None = None,
    leave_out: Sequence[str] = (),
    start: str | None = None,
    end: str | None = None,
    units: str | None = None,
    nodal_date: str | None = None,
) -> CheckResult:
    """Compare the model's tides with the published constants of a list of gauges.

    The model's hourly sea level at each gauge's nearest wet cell is fitted with pyFES, and
    each constituent is compared as a complex number, amplitude and Greenwich phase
    together. The one number of a set of gauges is ``E``: the root of the summed squared
    differences over the root of the summed squared observed amplitudes, over the
    ``judged`` constituents. It is 0 for a perfect tide and 1 for no tide at all. A single
    constituent can be far too weak and ``E`` still small, so the amplitude ratio of a
    constituent can be judged beside it: the root of the summed squared model amplitudes
    over that of the observed ones.

    ``E`` weighs a gauge by the square of its amplitude, so one gauge with a large tide can
    decide it. Both numbers are therefore given a second time without the judged gauge that
    has the largest share of the summed squared differences.

    Parameters
    ----------
    source
        Catalog source of the model's hourly ``zeta``, with the grid. It must be built
        with ``keep: all``: any other setting drops one copy of a record that two
        segments wrote before the check can compare the two.
    gauges
        The gauge file (YAML): the ``units`` of its amplitudes, their ``source``, and the
        ``gauges`` with their constants.
    tides_from
        When the run's tidal forcing begins.
    spin_up_hours
        How many hours after ``tides_from`` are left out.
    min_days, min_share
        The shortest record judged, in days, and the share of its hours, 0 to 1, that must
        be there.
    judge_within_km, report_within_km
        How far a gauge's nearest wet cell may be for the gauge to be judged, and to be
        reported. One farther away is left out, as is one outside the grid.
    apart_km
        Of two gauges no farther apart than this, the one with more ``observations`` is
        used.
    judged, reported
        The constituents that count in ``E``, and others that are fitted and reported.
    judged_ratios
        Those of ``judged`` whose amplitude ratio is judged too; ``[]`` for none. The
        ratios of the others are reported.
    types
        The gauge types used. One of another type is left out unless the gauge file gives
        it a ``despite_type``. ``None`` uses every type.
    leave_out
        Names of gauges that are reported at most and never judged, and with each of them
        every gauge within ``apart_km`` of it. Give several runs one list to read them on
        the same gauges.
    start, end
        The window, ``end`` not included. Without ``start`` it begins ``spin_up_hours``
        after ``tides_from``, and without ``end`` it runs to the last record. In a gated
        step give the date the run should have reached as ``end``: the hours up to it
        then count as missing when a run stopped early.
    units
        The unit of ``zeta``, for a source that names none.
    nodal_date
        The date of the nodal factors in the run's tidal forcing. Without it, the reference
        date of the source's time axis, for which roms-tools computes them.

    Returns
    -------
    CheckResult
        The records, a table of every gauge and constituent, and a figure. These records
        have a value and no level, so the limits file decides them:

        * ``tide.pooled_error``, ``E`` over all judged gauges, and
          ``tide.region_error.<region>``, over those of a region;
        * ``tide.pooled_amplitude_ratio.<constituent>`` and
          ``tide.region_amplitude_ratio.<region>.<constituent>``, for ``judged_ratios``;
        * ``tide.judged_gauges``, how many gauges are judged, so that a gauge that drops
          out of the list does not go unseen.

        All but the last are ``unevaluated``, with the reason, when the record is too short or has
        gaps, or no judged gauge is left. A judged gauge with a fault of its own has an
        ``unevaluated`` ``tide.gauge.<gauge>``, and the others are judged without it.

        The second reading is ``tide.without_largest_error`` and
        ``tide.without_largest_amplitude_ratio.<constituent>``. It is ``info``, so it stops
        nothing without a limit of its own, and ``unevaluated`` only where the pooled number
        is. With a single judged gauge it has no value, and a limit then judges nothing.
        Everything else is ``info``. Raises on malformed input.
    """
    rule = _site_rule(judge_within_km, report_within_km, apart_km, types, leave_out)
    _number("spin_up_hours", spin_up_hours, least=0.0)
    _number("min_days", min_days, least=0.0)
    _number("min_share", min_share, least=0.0, most=1.0)
    judged = _constituents("judged", judged)
    names = judged + _constituents("reported", reported)
    if not judged:
        raise ValueError("judged names no constituent")
    if len(set(names)) < len(names):
        raise ValueError("a constituent is in both judged and reported")
    ratios = _constituents("judged_ratios", judged_ratios)
    if not set(ratios) <= set(judged):
        raise ValueError(f"judged_ratios {list(ratios)} must be among judged")
    _separable(names, min_days)
    first = _time("tides_from", tides_from)
    first += np.timedelta64(round(spin_up_hours * 3600), "s")
    begin = first if start is None else _time("start", start)
    if begin < first:
        raise ValueError(
            f"start is {begin}, and the hours before {first} are left out "
            "(tides_from and spin_up_hours)"
        )
    stop = None if end is None else _time("end", end)
    if stop is not None and (stop - begin) / _HOUR < 24 * min_days:
        raise ValueError(
            f"from {begin} to {stop} is less than min_days, {min_days:g} days"
        )

    listed = _read_gauges(gauges, leave_out)
    observed = _observed(listed, gauges, names)
    run = open_run(source)
    if run.ds.attrs.get(KEEP_ATTR) != "all":
        raise ValueError(
            f"source {source!r} was not built with keep: all, so a record that two "
            "segments of the run wrote differently would go unseen: set keep: all on the "
            "refresh: source (or in make_kerchunk) and build it again"
        )
    zeta = run.variable("zeta")
    require_dims(source, "zeta", zeta, (run.tdim, "eta_rho", "xi_rho"))
    scale, unit_note = _meters(zeta, source, units)
    lon, lat, h = (
        np.asarray(run.variable(n).values, dtype="float64") for n in ("lon", "lat", "h")
    )
    sites = _place(listed.gauges, lon, lat, run.wet, h, **rule)
    tcoord = run.meta.get("time_coord", "ocean_time")
    attrs = run.ds[tcoord].attrs if tcoord in run.ds.variables else {}
    epoch = roms.time_epoch(attrs, run.meta)
    if nodal_date is None and epoch is None:
        raise ValueError(
            f"source {source!r}: its time axis states no reference date to take the "
            "forcing's nodal factors from; give nodal_date"
        )
    held = _time("nodal_date", epoch if nodal_date is None else nodal_date)

    report = _Report(run, sites, judged, ratios, names, listed.source)
    try:
        used = [s for s in sites if s.use != "left out"]
        if not used:
            raise _CouldNotEvaluate(
                FAULT, "every gauge is left out: tide.judged_gauges says why"
            )
        window = _window(run.steps, source, begin, stop, min_days, min_share)
    except _CouldNotEvaluate as exc:
        return CheckResult(report.nothing(str(exc), exc.cause))

    hours, stamp_note = _averaging(run, zeta, window, epoch)
    pairs = {}
    if window.days < _INFER_BELOW_DAYS:
        pairs = {k: p for k, p in _INFERRED.items() if p in names and k not in names}
    fitted = [
        *names,
        *(k for k, p in _INFERRED.items() if p in names and k not in names),
    ]
    hours = hours[window.once] if np.ndim(hours) else hours
    times = window.times[window.once]
    bases = tuple(
        tides.tidal_basis(fitted, times, nodal_date=date, mean_hours=hours)
        for date in (held, None)
    )
    values = (
        zeta.isel({run.tdim: window.records})
        .isel(
            eta_rho=xr.DataArray([s.row for s in used], dims="site"),
            xi_rho=xr.DataArray([s.col for s in used], dims="site"),
        )
        .transpose("site", run.tdim)
        .values.astype("float64")
    )
    found = [
        _fit_site(
            site,
            observed[site.gauge.name],
            x * scale,
            window,
            source,
            bases,
            pairs,
            judged,
        )
        for site, x in zip(used, values, strict=True)
    ]
    twice = int(window.times.size - times.size)
    notes = [
        f"{window.hours} of {window.wanted} hours, {times[0]} to {times[-1]}",
        f"{twice} record(s) written twice, the copies compared" if twice else "",
        f"{unit_note}, {stamp_note}",
        ", ".join(f"{k} inferred from {p}" for k, p in pairs.items()),
        f"nodal factors of {_day(held)}",
    ]
    note = "; ".join(n for n in notes if n)
    records = report.records(found, bases, pairs, held, f"{times[0]}/{times[-1]}", note)
    table = report.table(found)
    title = report.headline(records)
    return CheckResult(records, table, {"gauges": lambda: _figure(table, names, title)})


def _observed(
    listed: _GaugeFile, path: str | Path, names: Sequence[str]
) -> dict[str, dict[str, complex]]:
    """Return each gauge's constants in meters, by pyFES's names for the constituents."""
    scale = tides.meters_per_unit(
        listed.units, f"gauge file {str(path)!r}: its amplitude"
    )
    known = {n.upper(): n for n in (*names, *_INFERRED)}
    out = {}
    for gauge in listed.gauges:
        out[gauge.name] = {}
        for name, value in gauge.constants.items():
            amplitude, lag = (value, 0.0) if isinstance(value, float) else value
            if name in known:
                z = amplitude * scale * np.exp(-1j * np.radians(lag))
                out[gauge.name][known[name]] = complex(z)
            elif gauge.use == "amplitude":
                raise ValueError(
                    f"gauge file {str(path)!r}: {gauge.name!r} gives {name}, which is "
                    "neither judged nor reported, so it would be compared with nothing"
                )
    return out


# -- what is reported ---------------------------------------------------------------------


@dataclass(frozen=True)
class _Report:
    """Turns the gauges' tides into records and a table."""

    run: Run
    sites: list[_Site]
    judged: tuple[str, ...]
    ratios: tuple[str, ...]  # those of judged whose amplitude ratio is judged
    names: tuple[str, ...]  # all that are fitted and compared, judged first
    basis: str  # where the gauges' constants come from

    @property
    def regions(self) -> list[str]:
        """The regions that have a judged gauge, in the order of the file."""
        found = (s.gauge.region for s in self.sites if s.use == "judged")
        return list(dict.fromkeys(found))

    def nothing(self, reason: str, cause: str | None) -> list[CheckRecord]:
        """Return the records of a tide that could not be judged at all."""
        return [
            *self._not_evaluated("tide.pooled_{}", reason, cause=cause),
            *self._not_evaluated("tide.without_largest_{}", reason, cause=cause),
            *(
                record
                for region in self.regions
                for record in self._not_evaluated(
                    f"tide.region_{{}}.{region}", reason, cause=cause
                )
            ),
            self._gauges(),
        ]

    def _not_evaluated(self, check_id: str, reason: str, **fields) -> list[CheckRecord]:
        """Return the records of a set of gauges that the limits would have judged."""
        fields["level"] = UNEVALUATED
        return [
            check_record(
                self.run, check_id.format("error"), "relative error", reason, **fields
            ),
            *(
                check_record(
                    self.run,
                    f"{check_id.format('amplitude_ratio')}.{k}",
                    f"{k} amplitude ratio",
                    reason,
                    **fields,
                )
                for k in self.ratios
            ),
        ]

    def _gauges(self) -> CheckRecord:
        """Return how many gauges are judged, by region, and which are left out."""
        count: dict[str, dict[str, int]] = {}
        for s in self.sites:
            uses = count.setdefault(s.gauge.region, {})
            uses[s.use] = uses.get(s.use, 0) + 1
        by_region = "; ".join(
            f"{region}: " + ", ".join(f"{n} {use}" for use, n in uses.items())
            for region, uses in count.items()
        )
        why = {
            use: "; ".join(
                f"{s.gauge.name} ({s.why})" for s in self.sites if s.use == use
            )
            for use in ("reported", "left out")
        }
        return check_record(
            self.run,
            "tide.judged_gauges",
            "gauges",
            by_region
            + "".join(f". {u.capitalize()}: {w}" for u, w in why.items() if w),
            value=sum(s.use == "judged" for s in self.sites),
        )

    def records(
        self,
        found: list[_Tide],
        bases: tuple[dict[str, np.ndarray], dict[str, np.ndarray]],
        pairs: dict[str, str],
        held: np.datetime64,
        when: str,
        note: str,
    ) -> list[CheckRecord]:
        def record(check_id: str, quantity: str, message: str, **fields) -> CheckRecord:
            return check_record(
                self.run, check_id, quantity, message, when=when, **fields
            )

        judged = [t for t in found if t.site.use == "judged"]
        about = f"; {note}; constants: {self.basis}"
        out = self._set("tide.pooled_{}", judged, when, about)
        if good := [t for t in judged if not t.fault]:
            out.append(self._true_dates(record, good, bases, held))
        out += self._without_largest(judged, when)
        for region in self.regions:
            here = [t for t in judged if t.site.gauge.region == region]
            out += self._set(f"tide.region_{{}}.{region}", here, when)
        out.append(self._gauges())
        for tide in found:
            out += self._gauge(record, tide, pairs)
        return out

    def headline(self, records: list[CheckRecord]) -> str:
        """Return the pooled numbers the limits judge, in a line for the figure."""
        found = {r.id: r.value for r in records if r.value is not None}
        parts = [("E", found.get("tide.pooled_error"))]
        parts += [
            (f"{k} amplitude ratio", found.get(f"tide.pooled_amplitude_ratio.{k}"))
            for k in self.ratios
        ]
        said = ", ".join(f"{n} {value:.2f}" for n, value in parts if value is not None)
        return f"All judged gauges: {said}" if said else "No judged gauge"

    def _set(
        self, check_id: str, all_: list[_Tide], when: str, about: str = ""
    ) -> list[CheckRecord]:
        """Return ``E`` and the amplitude ratios of the judged gauges ``all_``.

        Over those without a fault: the others are named, and have a record of their own.
        """
        good = [t for t in all_ if not t.fault]
        bad = ", ".join(t.site.gauge.name for t in all_ if t.fault)
        lost = f"; not in it: {bad}" if bad else ""
        if not good:
            reason = f"none of its judged gauges could be evaluated{lost}"
            cause = FAULT if FAULT in {t.cause for t in all_} else None
            if not all_:
                reason = "no gauge is judged: tide.judged_gauges says why"
                cause = FAULT
            return self._not_evaluated(check_id, reason, when=when, cause=cause)
        error = _relative_error(good, self.judged)
        out = [
            check_record(
                self.run,
                check_id.format("error"),
                "relative error",
                f"E = {error:.4f} over {len(good)} of {len(all_)} judged gauge(s) and "
                f"{', '.join(self.judged)}{lost}{about}",
                value=error,
                when=when,
            )
        ]
        for k in self.names:
            have = [t for t in good if k in t.observed]
            if not have:
                continue
            ratio, lag = _ratio_and_lag(have, k)
            out.append(
                check_record(
                    self.run,
                    f"{check_id.format('amplitude_ratio')}.{k}",
                    f"{k} amplitude ratio",
                    f"{k} amplitude, model over observed: {_said(ratio)}, over {len(have)} of "
                    f"{len(all_)} judged gauge(s){lost}; phase lag, model minus observed: "
                    f"{lag:+.1f} deg",
                    value=ratio,
                    when=when,
                    level=None if k in self.ratios else "info",
                )
            )
        return out

    def _without_largest(self, all_: list[_Tide], when: str) -> list[CheckRecord]:
        """Return the pooled numbers again without the gauge with most of the error.

        Each is ``unevaluated`` where its pooled number is. Where only this one cannot be
        had, because no gauge is left or none that observes the tide, it is ``info`` with
        no value, so that it stops nothing.
        """
        check_id = "tide.without_largest_{}"
        good = [t for t in all_ if not t.fault]
        if not good:
            return self._set(check_id, all_, when)
        shares = _error_shares(good, self.judged)
        most = max(shares.values(), default=0.0)
        # a tie, to rounding, goes to the first in the order of the file
        largest = next(
            t
            for t in good
            if math.isclose(shares.get(t.site.gauge.name, 0.0), most, rel_tol=1e-9)
        )
        left = [t for t in good if t is not largest]
        name = largest.site.gauge.name
        bad = ", ".join(t.site.gauge.name for t in all_ if t.fault)
        lost = f"; not in it: {bad}" if bad else ""
        why = (
            f"without {name}, which has {most:.1%} of the pooled sum of squared "
            "differences, the largest share"
            if shares
            else f"without {name}, the first: the pooled sum of squared differences is 0, "
            "so no gauge has a share of it"
        ) + lost

        out = []
        for what, quantity, constituents in (
            ("error", "relative error", self.judged),
            *(
                (f"amplitude_ratio.{k}", f"{k} amplitude ratio", (k,))
                for k in self.ratios
            ),
        ):
            value, level = None, "info"
            if not _is_observed(good, constituents):
                message = "nothing is observed at any judged gauge"
                level = UNEVALUATED
            elif not left:
                message = f"no second reading: {name} is the only judged gauge"
                message += f" without a fault{lost}" if lost else ""
            elif not _is_observed(left, constituents):
                message = f"no second reading: nothing is observed {why}"
            else:
                if what == "error":
                    value = _relative_error(left, constituents)
                    message = f"E = {value:.4f}"
                else:
                    (k,) = constituents
                    value, _ = _ratio_and_lag(left, k)
                    message = f"{k} amplitude, model over observed: {_said(value)},"
                message += f" over the {len(left)} judged gauge(s) left {why}"
            out.append(
                check_record(
                    self.run,
                    check_id.format(what),
                    quantity,
                    message,
                    value=value,
                    when=when,
                    level=level,
                )
            )
        return out

    def _true_dates(self, record, good: list[_Tide], bases, held) -> CheckRecord:
        """Return ``E`` by the nodal factors of the record's own dates, and theirs."""
        value = _relative_error(good, self.judged, "true")
        ratios = "".join(
            f", and {k}'s amplitude ratio {_said(_ratio_and_lag(good, k, 'true')[0])}"
            for k in self.ratios
        )
        parts = []
        for name in bases[0]:
            ratio = bases[1][name] / bases[0][name]
            # rounded here, + 0.0 so that none reads -0.0
            f = round(100 * (float(np.abs(ratio).mean()) - 1), 1) + 0.0
            u = round(float(np.degrees(np.angle(ratio.mean()))), 1) + 0.0
            parts.append(f"{name} {u:+.1f} deg and {f:+.1f} %")
        return record(
            "tide.pooled_error_true_dates",
            "relative error",
            f"E would be {value:.4f}{ratios}, with the nodal factors of the record's own "
            f"dates in the fit. From those of {_day(held)} they differ by "
            + ", ".join(parts),
            value=value,
            level="info",
        )

    def _gauge(self, record, tide: _Tide, pairs: dict[str, str]) -> list[CheckRecord]:
        """Return the records of one gauge: one per constituent, or its fault."""
        site, name = tide.site, tide.site.gauge.name
        where = {
            "lon": float(self.run.ds["lon"].values[site.row, site.col]),
            "lat": float(self.run.ds["lat"].values[site.row, site.col]),
            "depth": site.depth,
        }
        if tide.fault:
            mine = site.use == "judged"
            return [
                record(
                    f"tide.gauge.{name}",
                    "(all)",
                    f"{tide.fault}; {site.cell}"
                    + ("" if mine else ". It is only reported, so it judges nothing"),
                    where=where,
                    level=UNEVALUATED if mine else "report",
                    cause=tide.cause if mine else None,
                )
            ]
        out = []
        for k in self.names:
            if k not in tide.observed:
                continue
            row = _compared(tide, k)
            counts = site.use == "judged" and k in self.judged
            message = f"model {row['model_cm']:.1f} cm"
            if site.use == "amplitude":
                message += f", observed {row['observed_cm']:.1f} cm"
                if tied := [name for name, parent in pairs.items() if parent == k]:
                    message += f", the model's with {tied[0]} in it"
            else:
                message += (
                    f" at {row['model_deg']:.1f} deg, observed {row['observed_cm']:.1f} "
                    f"cm at {row['observed_deg']:.1f} deg: "
                    f"{row['difference_cm']:.1f} cm apart"
                )
                message += "; judged" if counts else "; only reported"
                out.append(
                    record(
                        f"tide.gauge_error.{name}.{k}",
                        k,
                        f"{message}; {site.cell}",
                        value=row["relative_difference"],
                        where=where,
                        level="info",
                    )
                )
            if site.use == "amplitude" or k in self.ratios:
                out.append(
                    record(
                        f"tide.gauge_amplitude_ratio.{name}.{k}",
                        f"{k} amplitude ratio",
                        f"{message}; {site.cell}",
                        value=row["amplitude_ratio"],
                        where=where,
                        level="info",
                    )
                )
        return out

    def table(self, found: list[_Tide]) -> pd.DataFrame:
        """Return one row per gauge and constituent, the gauges left out included.

        ``error_share``, the same in each row of a judged gauge, is the gauge's own.
        """
        tide_of = {t.site.gauge.name: t for t in found}
        rows = []
        for site in self.sites:
            tide = tide_of.get(site.gauge.name)
            columns = _site_columns(site)
            if tide is None or tide.fault:
                rows.append({**columns, "fault": tide.fault if tide else ""})
                continue
            rows += [
                {**columns, "constituent": k, "in_E": False, **_compared(tide, k)}
                | ({"in_E": True} if site.use == "judged" and k in self.judged else {})
                for k in self.names
            ]
        table = pd.DataFrame(rows).set_index("gauge")
        good = [t for t in found if t.site.use == "judged" and not t.fault]
        table["error_share"] = table.index.map(_error_shares(good, self.judged))
        # a column of which every row lacks a number is still a column of numbers
        amounts = [
            c
            for c in table
            if c.endswith(("_cm", "_deg", "ratio", "difference", "share"))
        ]
        return table.astype(dict.fromkeys(amounts, float))


def _compared(tide: _Tide, k: str) -> dict[str, float | None]:
    """Return one constituent at one gauge, model against observed, in cm and degrees."""
    model, true, observed = tide.model[k], tide.true[k], tide.observed.get(k)
    out = {
        "model_cm": 100 * abs(model),
        "model_deg": _lag(model),
        "observed_cm": None,
        "observed_deg": None,
        "amplitude_ratio": None,
        "phase_difference_deg": None,
        "difference_cm": None,
        "relative_difference": None,
        "model_true_dates_cm": 100 * abs(true),
        "model_true_dates_deg": _lag(true),
    }
    if observed is None:
        return out
    size = abs(observed)
    out["observed_cm"] = 100 * size
    if size:
        out["amplitude_ratio"] = abs(model) / size
    if tide.site.use != "amplitude":
        out["observed_deg"] = _lag(observed)
        lag = _lag(model) - _lag(observed)
        out["phase_difference_deg"] = (lag + 180.0) % 360.0 - 180.0
        out["difference_cm"] = 100 * abs(model - observed)
        if size:
            out["relative_difference"] = abs(model - observed) / size
    return out


#: The figure's two marks, and its gray for lines that are not data.
_JUDGED, _GRAY = "#2a78d6", "#8a8985"


def _figure(table: pd.DataFrame, names: Sequence[str], title: str):
    """Draw the model's tide against the observed one, a column per constituent.

    Above, amplitude against amplitude with the line of equality; below, the model's
    phase lag minus the observed one. Judged gauges are filled, reported ones open.
    """
    from matplotlib.figure import Figure

    from ocean_metrics.plot.typography import PAGE_W

    fig = Figure(figsize=(PAGE_W, 4.8), layout="constrained")
    fig.suptitle(title, size=9)
    axes = fig.subplots(2, len(names), squeeze=False)
    drawn = table[table["observed_cm"].notna()] if "observed_cm" in table else table[:0]
    # one phase scale for all, so that the panels compare; at least 10 degrees each way
    off = drawn.get("phase_difference_deg", pd.Series(dtype=float)).abs().max()
    span = 1.1 * max(10.0, 0.0 if pd.isna(off) else off)
    for (above, below), name in zip(axes.T, names, strict=True):
        rows = drawn[drawn["constituent"] == name] if len(drawn) else drawn
        top = 1.1 * max([1.0, *rows.get("observed_cm", ()), *rows.get("model_cm", ())])
        above.plot([0, top], [0, top], color=_GRAY, lw=0.8, zorder=1)
        below.axhline(0, color=_GRAY, lw=0.8, zorder=1)
        for use, fill in (
            ("judged", _JUDGED),
            ("reported", "none"),
            ("amplitude", "none"),
        ):
            group = rows[rows["use"] == use]
            if not len(group):
                continue
            marks = {
                "s": 22,
                "marker": "^" if use == "amplitude" else "o",
                "facecolor": fill,
                "edgecolor": "white" if use == "judged" else _JUDGED,
                "linewidth": 0.6 if use == "judged" else 1.0,
                "zorder": 2,
            }
            label = "amplitude only" if use == "amplitude" else use
            above.scatter(group["observed_cm"], group["model_cm"], label=label, **marks)
            below.scatter(group["observed_cm"], group["phase_difference_deg"], **marks)
        above.set(xlim=(0, top), ylim=(0, top), aspect="equal")
        above.set_title(name, size=9)
        below.set(xlim=(0, top), ylim=(-span, span), xlabel="Observed amplitude (cm)")
        for ax in (above, below):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
            ax.xaxis.label.set_size(7)
    axes[0, 0].set_ylabel("Model amplitude (cm)", size=7)
    axes[1, 0].set_ylabel("Phase lag, model minus observed (deg)", size=7)
    entries: dict[str, Any] = {}
    for ax in axes[0]:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles, strict=True))
    if len(entries) > 1:
        fig.legend(
            entries.values(),
            entries.keys(),
            loc="outside lower center",
            ncols=len(entries),
            fontsize=7,
            frameon=False,
        )
    return fig
