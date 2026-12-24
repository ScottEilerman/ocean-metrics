"""The efficiency of an explicit release, and the difference between two efficiencies.

A run with MARBL can carry one *explicit* release: it adds to the model's own ``ALK`` or
``DIC``, and the twins ``ALK_ALT_CO2`` and ``DIC_ALT_CO2`` go on without it.
``FG_CO2 - FG_ALT_CO2`` is then the CO2 flux that the release caused, as ``FG_CDR_*`` is
for a CDR-Lite tracer, so the two efficiencies can be laid side by side.

* :func:`explicit_efficiency` writes the table of
  :func:`ocean_metrics.cdr_lite.release_efficiency` for the explicit release, for a
  suite's ``check:`` page.
* :func:`difference` compares two such tables at the ends of the months.

Both fluxes are in mmol/m^2/s and positive into the ocean: roms-marbl-gpu writes them to
``_cdr`` files itself (``src/host/cdr_out.F90``) and to ``_bgc_dia_avg`` files with
MARBL's unit of a concentration flux (``src/host/bgc_out.F90``; MARBL runs in mks), and
the flux is the piston velocity times CO2* of the air less CO2* of the sea
(``src/device/marbl_sflux.F90``). See "Against an explicit release" in
``docs/guide/cdr-lite.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import cdr_lite
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.run_reading import unusable

__all__ = ["difference", "explicit_efficiency"]

_STREAMS = ("bgc_dia_avg", "cdr")
_FLUXES = ("FG_CO2", "FG_ALT_CO2")
_UNITS = "mmol/m^2/s"

#: What an explicit release adds to, and the twins it must leave alone.
_CARRIERS = ("ALK", "DIC")
_TWINS = ("ALK_ALT_CO2", "DIC_ALT_CO2")

_TITLE = "Explicit release efficiency"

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
    return table, [cause]


def explicit_efficiency(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    output: str | Path,
    *,
    way: str = "flux",
    stream: str = "bgc_dia_avg",
    time_interpolation: bool = False,
) -> list[CheckRecord]:
    """Write the efficiency table of a run's explicit release, and report its value.

    For a suite's ``check:`` page.

    Parameters
    ----------
    files
        The run's output: a file, a folder, a glob pattern, or a list of them (the
        segments of a chain). Averaged output with ``FG_CO2`` and ``FG_ALT_CO2``.
    grid
        The run's ROMS grid file (``pm``, ``pn``, ``mask_rho``).
    forcing
        The run's CDR forcing file. The release is what it adds to ``ALK`` and ``DIC``;
        the release points of CDR-Lite tracers in it are left alone.
    output
        Absolute path of the table, without a suffix, as for
        :func:`ocean_metrics.cdr_lite.efficiency`: ``<output>.nc`` and ``<output>.csv``.
    way
        ``"flux"``: the uptake is the sum of ``(FG_CO2 - FG_ALT_CO2)`` over the ocean
        inside the outer ring and over the windows.
    stream
        Which files hold the two fluxes: ``"bgc_dia_avg"`` or ``"cdr"``.
    time_interpolation
        Whether the run interpolated the forcing in time
        (``cdr_time_interpolation``).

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
        If ``way`` or ``stream`` is not one of the above. A file that cannot be used does
        not raise.
    """
    if way != "flux":
        raise ValueError(f"way must be 'flux', not {way!r}")
    if stream not in _STREAMS:
        raise ValueError(f"stream must be one of {list(_STREAMS)}, not {stream!r}")
    source = cdr_lite._name_files(files)
    how = f" (way: flux, from the _{stream} files)"

    def record(quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id="cdr.explicit_efficiency",
            source=source,
            quantity=quantity,
            message=message + how,
            **fields,
        )

    try:
        paths = cdr_lite._table_paths(output)
        cdr_lite._remove_table(*paths, _TITLE)
        table, causes = _flux_table(
            files, grid, forcing, stream, time_interpolation=time_interpolation
        )
        cdr_lite._write_table(table, *paths)
    except (OSError, ValueError) as exc:
        message = f"could not evaluate: {exc}"
        return [record("(all)", message, level=UNEVALUATED, cause=FAULT)]
    return cdr_lite._release_records(table, causes, record)


# -- the difference -----------------------------------------------------------------------


def _month(t: np.datetime64) -> np.datetime64:
    """Return the month of ``t``, taking a second before a month's start as in it."""
    return (t + _SECOND).astype("datetime64[M]")


class _Curve:
    """One release of an efficiency table: what it is, and its values at month ends."""

    def __init__(self, path: str | Path, release: str | None, what: str):
        where = f"the {what} table {str(path)!r}"
        with cdr_lite._open(path, f"the {what} table") as raw:
            if raw.attrs.get("title") not in (cdr_lite._TITLE, _TITLE):
                raise ValueError(f"{where} is not an efficiency table")
            ds = xr.decode_cf(raw, decode_timedelta=False).load()
        needed = (
            *("release", "time", "kind", "release_start", "lon", "lat", "depth"),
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
        not of the same release (kind, start, place to 0.01 degree, depth to 0.01 m;
        the amounts may differ); and with no cause when the last month compared is below
        ``min_months``. The table has a row per month compared.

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

    def result(
        quantity: str, message: str, rows: list | None = None, **fields: Any
    ) -> CheckResult:
        record = CheckRecord(
            id=f"cdr.efficiency_difference.{name}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )
        frame = None if rows is None else pd.DataFrame(rows)
        return CheckResult([record], table=frame)

    def not_judged(quantity: str, message: str, cause: str | None = FAULT, **kw):
        message = f"could not evaluate: {message}"
        return result(quantity, message, level=UNEVALUATED, cause=cause, **kw)

    try:
        one = _Curve(table, release, "first")
        two = _Curve(reference, reference_release, "reference")
    except (OSError, ValueError) as exc:
        return not_judged("(all)", str(exc))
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
    reached = rows[-1]["month"] if rows else 0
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
