r"""A ROMS file's field beside bottle samples, by region and depth, for ``check:`` pages.

:func:`beside_bottles` reads one record of a ROMS file (an initial-conditions file, a
restart or other output), interpolates a concentration to the place and depth of each
bottle sample, and returns the mean and root-mean-square of file minus bottle in each
region of a region table (:mod:`ocean_metrics.regions`) and each depth band. The records
have a number and no level: the limits file decides it
(:func:`ocean_metrics.checks.judge`). See "A file beside bottle samples" in
``docs/guide/checks.md``.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import roms
from ocean_metrics.align import _haversine_km, _unit_xyz
from ocean_metrics.build import _forcing_grid, _open_whole
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.regions import read_region_table, region_cells
from ocean_metrics.run_reading import unusable
from ocean_metrics.tide_checks import _NAME

__all__ = ["beside_bottles"]

_UNITS = "umol/kg"
_EARTH_KM = 6371.0088  # the radius of _haversine_km
# mmol/m3 or meq/m3; ucla-roms writes "mMol m-3" and also names the element ("mMol C m-3")
_PER_VOLUME = re.compile(
    r"(mmol|millimoles?|meq|milliequivalents?)\s*(c|n|n2|n2o|o2|p|si|fe)?"
    r"(\s*/\s*m(\^|\*\*)?(3|³)|[\s.*]+m(\^|\*\*)?(-3|⁻³))",
    re.IGNORECASE,
)
_COLUMNS = (
    "band",
    "region",
    "samples",
    "cruises",
    "first_year",
    "last_year",
    "mean",
    "rms",
    "too_far",
    "too_deep",
    "largest",
    "largest_lon",
    "largest_lat",
    "largest_depth",
)


def _check_arguments(
    name: str,
    bands: Mapping[str, Sequence[float]],
    within_km: float,
    min_samples: int,
    flags: Collection[int],
    within_years: int | None,
) -> None:
    if not (isinstance(name, str) and re.match(_NAME, name)):
        raise ValueError(f"name {name!r} is not text of letters, digits, _ and -")
    if not bands:
        raise ValueError("bands: give at least one")
    for band, ends in bands.items():
        if not (isinstance(band, str) and re.match(_NAME, band)):
            raise ValueError(
                f"bands: the name {band!r} is not text of letters, digits, _ and - "
                "(in YAML, quote it: 0_50 without quotes is read as a number)"
            )
        if not (
            isinstance(ends, Sequence)
            and len(ends) == 2
            and all(isinstance(x, numbers.Real) and math.isfinite(x) for x in ends)
            and ends[0] < ends[1]
        ):
            raise ValueError(
                f"bands: {band!r} must be two finite rising numbers, not {ends!r}"
            )
    if not (isinstance(min_samples, numbers.Integral) and min_samples >= 1):
        raise ValueError(f"min_samples must be a whole number from 1: {min_samples!r}")
    if not (isinstance(within_km, numbers.Real) and within_km > 0):
        raise ValueError(f"within_km must be above 0, not {within_km!r}")
    if not isinstance(flags, Collection) or isinstance(flags, str) or not len(flags):
        raise ValueError(f"flags must be a list of at least one number, not {flags!r}")
    if within_years is not None and not (
        isinstance(within_years, numbers.Integral) and within_years >= 0
    ):
        raise ValueError(
            f"within_years must be a whole number from 0: {within_years!r}"
        )


def _require(ds: xr.Dataset, names: Sequence[str], what: str) -> None:
    if missing := [n for n in names if n not in ds.variables]:
        raise ValueError(f"{what} has no {missing}")


def _file_date(ds: xr.Dataset, record: int, what: str) -> tuple[str, np.datetime64]:
    """Return the time dimension and the date of record ``record`` of an open ROMS file."""
    t = ds["ocean_time"]
    if t.ndim != 1 or not -t.size <= record < t.size:
        raise ValueError(f"{what} has no time record {record} (it has {t.size})")
    units = str(t.attrs.get("units", ""))
    since = re.match(r"^\s*(\w+)\s+since\s+", units)
    per = roms.time_unit_seconds(since.group(1) if since else units)
    epoch = roms.time_epoch(
        {"long_name": ds.attrs.get("model_reference_date", "")}, {}
    ) or roms.time_epoch(t.attrs, {})
    value = t[record].values
    if per is None or epoch is None or unusable(np.asarray(value, "float64")):
        raise ValueError(
            f"{what}: the date of record {record} cannot be read from ocean_time "
            f"({value}, units {units!r}, epoch {epoch})"
        )
    date = roms.decode_relative_time(value, per, epoch)[()]
    # a roms-tools initial file also states its date
    if t.size == 1 and "ini_time" in ds.attrs:
        stated = str(ds.attrs["ini_time"]).strip()
        apart = abs(date - np.datetime64(stated.replace(" ", "T")))
        if apart > np.timedelta64(1, "s"):
            raise ValueError(f"{what}: ocean_time says {date}, ini_time {stated!r}")
    return t.dims[0], date


def _read_grid(path: str | Path) -> dict[str, np.ndarray]:
    what = f"grid file {str(path)!r}"
    names = ("lon_rho", "lat_rho", "mask_rho", "h")
    with _open_whole(path, "grid file", decode_times=False) as ds:
        _require(ds, names, what)
        grid = {n: np.asarray(ds[n].values, dtype="float64") for n in names}
    if len({v.shape for v in grid.values()}) > 1 or grid["h"].ndim != 2:
        raise ValueError(f"{what}: {list(names)} are not of one 2-D shape")
    # ocean cells without the outermost ring, which holds boundary values
    ocean = np.zeros(grid["h"].shape, dtype=bool)
    ocean[1:-1, 1:-1] = grid["mask_rho"][1:-1, 1:-1] == 1
    if not ocean.any():
        raise ValueError(f"{what} has no ocean cell inside its outermost ring")
    grid["ocean"] = ocean
    return grid


def _nearest_ocean(
    g: dict[str, np.ndarray], lon: np.ndarray, lat: np.ndarray, within_km: float
):
    """Return ``(row, col, km)`` of the ocean cell nearest each point.

    ``km`` is infinite, and the cell meaningless, where the search found none; it looks
    a little beyond ``within_km``, so the caller compares ``km`` with that.
    The search stops there: without that bound, the points of a world-wide file that
    are far from a regional grid make the tree look at most of its cells each.
    """
    from scipy.spatial import cKDTree

    rows, cols = np.nonzero(g["ocean"])
    tree = cKDTree(_unit_xyz(g["lon_rho"][rows, cols], g["lat_rho"][rows, cols]))
    # the chord of within_km on the unit sphere, a hair long: the distance decides
    chord = 2.0 * np.sin(min(within_km / _EARTH_KM, math.pi) / 2.0)
    _, found = tree.query(_unit_xyz(lon, lat), distance_upper_bound=chord * 1.001)
    near = found < rows.size
    found = np.where(near, found, 0)
    rows, cols = rows[found], cols[found]
    km = _haversine_km(g["lon_rho"][rows, cols], g["lat_rho"][rows, cols], lon, lat)
    return rows, cols, np.where(near, km, np.inf)


def _vertical(ds: xr.Dataset, grid: str | Path, what: str):
    """Return ``(sigma_r, Cs_r, hc, Vtransform)``: the file's own where it has them."""
    attrs = dict(ds.attrs)
    for key in ("hc", "Vtransform"):  # classic output holds them as 0-d variables
        if key not in attrs and key in ds.variables and ds[key].ndim == 0:
            attrs[key] = ds[key].values.item()
    has_cs = "Cs_r" in ds.variables or "Cs_r" in attrs
    _, meta = _forcing_grid(grid, None, file_attrs=attrs, file_has_cs=has_cs)
    hc, vtransform = roms._vertical_params(xr.Dataset(), {"vertical": meta})
    with _open_whole(grid, "grid file", decode_times=False) as g:
        found = {}
        # sigma_r of either file before an s_rho, which may hold level numbers
        for key, names in (("sigma", ("sigma_r", "s_rho")), ("Cs", ("Cs_r",))):
            values = [d[n].values for n in names for d in (ds, g) if n in d.variables]
            if key == "Cs" and "Cs_r" in attrs and "Cs_r" not in ds.variables:
                values = [attrs["Cs_r"]]  # where ucla-roms states it
            if not values:
                raise ValueError(f"neither {what} nor the grid file has {list(names)}")
            found[key] = np.atleast_1d(np.asarray(values[0], dtype="float64"))
    levels = ds.sizes.get("s_rho")
    for key, value in found.items():
        if value.shape != (levels,) or not ((value >= -1) & (value <= 0)).all():
            raise ValueError(
                f"{what} has {levels} s_rho levels, and {key} of the vertical grid "
                f"has shape {value.shape} or is not within -1 to 0"
            )
    return found["sigma"], found["Cs"], hc, vtransform


def _read_bottles(
    path: str | Path, value: str, flag: str
) -> dict[str, np.ndarray | None]:
    what = f"bottle file {str(path)!r}"
    names = ("latitude", "longitude", "depth", "year", "month", "day", value, flag)
    with _open_whole(path, "bottle file", decode_times=False) as ds:
        _require(ds, names, what)
        wanted = [*names, *(["cruise"] if "cruise" in ds.variables else [])]
        if len({ds[n].dims for n in wanted}) > 1 or ds[names[0]].ndim != 1:
            raise ValueError(f"{what}: {wanted} are not 1-D variables of one length")
        out = {n: ds[n].values for n in wanted}
    keys = {value: "value", flag: "flag"}
    cruise = out.pop("cruise", None)
    out = {keys.get(n, n): np.asarray(v, dtype="float64") for n, v in out.items()}
    return out | {"cruise": cruise}


def _sample_dates(year: np.ndarray, month: np.ndarray, day: np.ndarray):
    """Return each sample's date (NaT without a year and month); no day is the 15th."""
    known = np.isin(month, np.arange(1, 13)) & (year >= 1) & (year <= 9999)
    months = np.where(known, (year - 1970) * 12 + month - 1, 0)
    months = months.astype("int64").astype("datetime64[M]")
    first = months.astype("datetime64[D]")
    length = ((months + np.timedelta64(1, "M")).astype("datetime64[D]") - first).astype(
        "int64"
    )
    day = np.where((day >= 1) & (day <= length), day, 15).astype("int64")
    dates = first + (day - 1).astype("timedelta64[D]")
    dates[~known] = np.datetime64("NaT", "D")
    return dates


def _concentrations(
    ds: xr.Dataset,
    variable: str,
    record: int,
    cells: tuple[np.ndarray, np.ndarray],
    depth: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    when: str,
) -> np.ndarray:
    """Return ``variable`` of the columns ``cells`` in umol/kg, ``(level, column)``.

    ``depth`` is each level's depth below the surface in those columns. A block of
    levels is read at a time, as the file stores them.
    """
    import gsw

    chunks = ds[variable].encoding.get("chunksizes")
    block = chunks[1] if chunks else 1
    out = np.empty_like(depth)
    for k in range(0, len(depth), block):
        levels = slice(k, k + block)
        read = {}
        for name in (variable, "temp", "salt"):
            values = ds[name][record, levels].values[:, cells[0], cells[1]]
            values = values.astype("float64")
            if unusable(values).any():
                raise ValueError(
                    f"{name} is not finite, or is a fill, in an ocean cell that a "
                    f"sample needs, at {when}"
                )
            read[name] = values
        pressure = gsw.p_from_z(np.minimum(-depth[levels], 0.0), lat)
        sa = gsw.SA_from_SP(read["salt"], pressure, lon, lat)
        density = gsw.rho(sa, gsw.CT_from_pt(sa, read["temp"]), pressure)
        if not (np.isfinite(density) & (density > 0)).all():
            raise ValueError(
                f"temp and salt give no density in a needed cell at {when}"
            )
        out[levels] = read[variable] / density * 1000.0
    return out


def beside_bottles(
    file: str | Path,
    grid: str | Path,
    bottles: str | Path,
    *,
    variable: str,
    value: str,
    flag: str,
    name: str,
    bands: Mapping[str, Sequence[float]],
    regions: str | Path,
    within_km: float,
    min_samples: int,
    flags: Collection[int] = (2,),
    within_years: int | None = None,
    record: int = 0,
) -> CheckResult:
    """Compare one record of a ROMS file with bottle samples, by region and depth band.

    Each sample is compared with the nearest ocean cell of the grid (not of its
    outermost ring), linearly in depth between the two ``s_rho`` levels around the
    sample's depth below the file's sea surface; above the top level and below the
    lowest one, with that level's value. The file's mmol/m3 are converted to umol/kg
    with the in-situ density (TEOS-10) of its own ``temp`` and ``salt``.

    Parameters
    ----------
    file
        ROMS file with ``variable``, ``temp``, ``salt`` and ``ocean_time`` on
        ``s_rho`` levels of the grid; ``zeta`` is 0 where it has none.
    grid
        Its grid file (``lon_rho``, ``lat_rho``, ``mask_rho``, ``h``, and the vertical
        grid where the file does not state it).
    bottles
        netCDF file of 1-D variables of one length: ``latitude``, ``longitude``,
        ``depth`` (m, positive down), ``year``, ``month``, ``day``, ``value``,
        ``flag``, and ``cruise`` if it is to be counted.
    variable
        The field of ``file``, in mmol/m3 or meq/m3.
    value, flag
        Its column in ``bottles``, in umol/kg, and that column's quality flag.
    name
        Ends the record ids, before band and region.
    bands
        ``{"0_50": [0, 50]}``: depth in m, both ends included.
    regions
        Path of a region table (YAML). A sample's region is its cell's.
    within_km
        How far the nearest ocean cell may be.
    min_samples
        With fewer, a band and region could not be evaluated.
    flags
        The values of ``flag`` whose samples are used.
    within_years
        Use only samples at most this many calendar years from the record's date.
    record
        Index of the time record of ``file``; -1 is the last.

    Returns
    -------
    CheckResult
        ``bottles.mean.<name>.<band>.<region>`` and ``bottles.rms.<name>...``, the
        mean and root-mean-square of file minus bottle in umol/kg, without a level;
        ``unevaluated`` with fewer than ``min_samples``. ``bottles.read.<name>``
        (``info``) counts the samples read, used and passed over. The table has a row
        for each band and region. A file that cannot be read makes every record
        ``unevaluated`` with the cause ``fault``, with no table.
    """
    _check_arguments(name, bands, within_km, min_samples, flags, within_years)

    def made(
        check_id: str, message: str, when: str | None = None, **fields: Any
    ) -> CheckRecord:
        return CheckRecord(
            id=check_id,
            source=str(file),
            quantity=variable,
            when=when,
            message=message,
            **fields,
        )

    def fault(why: Exception, names: Sequence[str]) -> CheckResult:
        ids = [
            f"bottles.{kind}.{name}.{band}.{region}"
            for band in bands
            for region in names
            for kind in ("mean", "rms")
        ]
        message = f"could not evaluate: {why}"
        return CheckResult(
            [
                made(i, message, level=UNEVALUATED, cause=FAULT)
                for i in [*ids, f"bottles.read.{name}"]
            ]
        )

    try:
        table = read_region_table(regions)
    except (OSError, ValueError) as exc:
        return fault(exc, ())
    try:
        return _compare(
            file,
            grid,
            bottles,
            table,
            made,
            variable=variable,
            value=value,
            flag=flag,
            name=name,
            bands=bands,
            within_km=within_km,
            min_samples=min_samples,
            flags=flags,
            within_years=within_years,
            record=record,
        )
    except (OSError, RuntimeError, ValueError) as exc:  # RuntimeError: a damaged file
        return fault(exc, table.names)


def _compare(
    file,
    grid,
    bottles,
    table,
    made,
    *,
    variable,
    value,
    flag,
    name,
    bands,
    within_km,
    min_samples,
    flags,
    within_years,
    record,
) -> CheckResult:
    """Do the work of :func:`beside_bottles`, raising for what cannot be read."""
    g = _read_grid(grid)
    in_region = region_cells(table, g["lon_rho"], g["lat_rho"], g["ocean"])
    samples = _read_bottles(bottles, value, flag)
    lon, lat, depth = (samples[n] for n in ("longitude", "latitude", "depth"))
    count = len(lon)

    what = f"file {str(file)!r}"
    with _open_whole(file, "ROMS file", decode_times=False) as ds:
        _require(ds, (variable, "temp", "salt", "ocean_time"), what)
        units = ds[variable].attrs.get("units")
        if units is not None and not _PER_VOLUME.fullmatch(str(units).strip()):
            raise ValueError(
                f"{what}: {variable} is in {units!r}, not mmol/m3 or meq/m3"
            )
        tdim, date = _file_date(ds, record, what)
        when = pd.Timestamp(date).isoformat()
        shape = g["h"].shape
        for n in (variable, "temp", "salt"):
            dims, sizes = ds[n].dims, ds[n].shape
            if dims[:2] != (tdim, "s_rho") or sizes[2:] != shape:
                raise ValueError(
                    f"{what}: {n} has dimensions {dims} of shape {sizes}, not "
                    f"({tdim}, s_rho) over the grid's {shape}"
                )
        sigma, cs, hc, vtransform = _vertical(ds, grid, what)
        zeta = np.zeros(shape)
        if "zeta" in ds.variables:
            if ds["zeta"].dims[0] != tdim or ds["zeta"].shape[1:] != shape:
                raise ValueError(f"{what}: zeta is not ({tdim}) over the grid {shape}")
            zeta = np.asarray(ds["zeta"][record].values, dtype="float64")
        surface = "" if "zeta" in ds.variables else "; the file has no zeta: 0 is used"

        # which samples are used, each reason for passing one over taken in turn
        left = np.ones(count, dtype=bool)
        passed: dict[str, int] = {}

        def drop(reason: str, which: np.ndarray) -> np.ndarray:
            gone = left & which
            passed[reason] = int(gone.sum())
            left[gone] = False
            return gone

        with np.errstate(invalid="ignore"):
            placed = (np.abs(lat) <= 90) & (np.abs(lon) <= 360)
        rows, cols = np.zeros(count, "int64"), np.zeros(count, "int64")
        distance = np.full(count, np.inf)
        rows[placed], cols[placed], distance[placed] = _nearest_ocean(
            g, lon[placed], lat[placed], within_km
        )
        if not (distance <= within_km).any():
            raise ValueError(
                f"no sample of {str(bottles)!r} ({count} read) is within "
                f"{within_km:g} km of an ocean cell of the grid"
            )

        drop("by flag", ~np.isin(samples["flag"], list(flags)))
        drop(
            "without a place, depth or value",
            ~placed | unusable(depth) | unusable(samples["value"]),
        )
        dates = _sample_dates(samples["year"], samples["month"], samples["day"])
        if within_years is not None:
            drop("without a year and month", np.isnat(dates))
            day = pd.Timestamp(date).normalize()
            apart = pd.DateOffset(years=int(within_years))
            first, last = (np.datetime64(d, "D") for d in (day - apart, day + apart))
            drop("outside within_years", (dates < first) | (dates > last))
        too_far = drop("too far from an ocean cell", distance > within_km)

        inside = {r: cells[rows, cols] for r, cells in in_region.items()}
        with np.errstate(invalid="ignore"):
            banded = {b: (depth >= lo) & (depth <= hi) for b, (lo, hi) in bands.items()}
        drop("in no region", ~np.logical_or.reduce(list(inside.values())))
        drop("in no band", ~np.logical_or.reduce(list(banded.values())))

        bottom = (g["h"] + zeta)[rows, cols]
        if unusable(bottom[left]).any():
            raise ValueError(f"h or zeta is not finite in a needed cell at {when}")
        too_deep = drop("deeper than the cell's bottom", depth > bottom)

        used = np.flatnonzero(left)
        difference = np.full(count, np.nan)
        if used.size:
            flat, which = np.unique(
                np.ravel_multi_index((rows[used], cols[used]), shape),
                return_inverse=True,
            )
            cells = np.unravel_index(flat, shape)
            z = roms._s_to_z(
                sigma[:, None],
                cs[:, None],
                g["h"][cells][None],
                zeta[cells][None],
                hc,
                vtransform,
            )
            below = zeta[cells][None] - z  # (level, column), bottom level first
            if not (np.diff(below, axis=0) < 0).all():
                raise ValueError(f"the levels of a needed cell do not rise at {when}")
            conc = _concentrations(
                ds,
                variable,
                record,
                cells,
                below,
                g["lon_rho"][cells],
                g["lat_rho"][cells],
                when,
            )
            order = np.argsort(which, kind="stable")
            starts = np.searchsorted(which[order], np.arange(flat.size + 1))
            for j in range(flat.size):
                here = used[order[starts[j] : starts[j + 1]]]
                # np.interp holds the end values beyond the top and lowest levels
                at = np.interp(depth[here], below[::-1, j], conc[::-1, j])
                difference[here] = at - samples["value"][here]

    records, table_rows = [], []
    for band, (lo, hi) in bands.items():
        for region in inside:
            here = np.flatnonzero(left & banded[band] & inside[region])
            far = int((too_far & banded[band]).sum())
            deep = int((too_deep & banded[band] & inside[region]).sum())
            row: dict[str, Any] = {
                "band": band,
                "region": region,
                "samples": here.size,
                "too_far": far,
                "too_deep": deep,
            }
            cruises = ""
            if samples["cruise"] is not None:
                row["cruises"] = int(pd.Series(samples["cruise"][here]).nunique())
                cruises = f" of {row['cruises']} cruise(s)"
            years = samples["year"][here]
            years = years[(years >= 1) & (years <= 9999)]
            span = "years unknown"
            if years.size:
                row["first_year"] = int(years.min())
                row["last_year"] = int(years.max())
                span = f"{row['first_year']} to {row['last_year']}"
            said = (
                f"region {region}, {lo:g} to {hi:g} m: {{}}{here.size} sample(s)"
                f"{cruises}, {span}; left out: {far} too far from an ocean cell (this "
                f"band, any region), {deep} deeper than the cell's bottom{surface}"
            )
            judged: dict[str, dict[str, Any]] = {}
            if here.size < min_samples:
                said = said.format("") + f"; fewer than min_samples={min_samples}"
                judged = {kind: {"level": UNEVALUATED} for kind in ("mean", "rms")}
            else:
                d = difference[here]
                row["mean"] = float(d.mean())
                row["rms"] = float(np.sqrt((d**2).mean()))
                worst = here[np.argmax(np.abs(d))]
                row["largest"] = float(difference[worst])
                row["largest_lon"] = float(lon[worst])
                row["largest_lat"] = float(lat[worst])
                row["largest_depth"] = float(depth[worst])
                said = said.format(
                    f"file minus bottle, mean {row['mean']:+.4g} {_UNITS}, rms "
                    f"{row['rms']:.4g} {_UNITS}, from "
                )
                judged = {k: {"value": row[k]} for k in ("mean", "rms")}
            records += [
                made(f"bottles.{kind}.{name}.{band}.{region}", said, when, **fields)
                for kind, fields in judged.items()
            ]
            table_rows.append(row)

    reasons = ", ".join(f"{n} {reason}" for reason, n in passed.items())
    records.append(
        made(
            f"bottles.read.{name}",
            f"{count} sample(s) read, {used.size} used; passed over: {reasons}; the "
            f"file's date is {when}{surface}",
            when,
            value=used.size,
            level="info",
        )
    )
    frame = pd.DataFrame(table_rows, columns=list(_COLUMNS))
    whole = ["cruises", "first_year", "last_year"]
    frame[whole] = frame[whole].astype("Int64")
    numeric = ["mean", "rms", "largest", "largest_lon", "largest_lat", "largest_depth"]
    frame[numeric] = frame[numeric].astype("float64")
    return CheckResult(records, frame.set_index(["band", "region"]))
