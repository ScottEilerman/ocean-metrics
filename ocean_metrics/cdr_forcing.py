"""A CDR release forcing file given as tracer fluxes at points, read as the model reads it.

:mod:`ocean_metrics.release_table` compares such a file with its table, and
:mod:`ocean_metrics.cdr_lite` takes from it the amount each release added. Both read it
here, so that what the file must hold is said once; each may ask more of it. A release
given as volumes of water is another kind of file
(:func:`ocean_metrics.run_reading.read_release_forcing`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from ocean_metrics import roms
from ocean_metrics.build import _open_whole

#: What reading a damaged or unfit forcing file raises.
DAMAGED = (OSError, RuntimeError, ValueError, TypeError, IndexError)

# roms-marbl-gpu, src/host/cdr_io.F90, lines 191 and 192: cdr_time is read as numbers,
# without its attributes, and compared with the model's time in days since the run's
# reference date (line 388).
_DAY_SECONDS = 86400


@dataclass(frozen=True)
class Forcing:
    """What a release forcing file holds."""

    times: np.ndarray  # datetime64[ms], increasing
    flux: np.ndarray  # (time, ntracers, ncdr), mmol/s or meq/s
    tracers: list[str]
    at: dict[str, np.ndarray]  # lon, lat, dep, hsc, vsc of each release
    names: list[str] | None  # release_name, if the file has it
    cyclic: bool  # cdr_time has a cycle_length: ucla-roms repeats, roms-marbl-gpu not


def _text(values: np.ndarray) -> list[str]:
    return [
        (x.decode(errors="replace") if isinstance(x, bytes) else str(x)).strip("\x00 ")
        for x in values.ravel()
    ]


def _check_tracer_order(names: list[str], *, lite: bool) -> None:
    """Raise unless the CDR tracers stand where the model reads them.

    With ``lite``, also unless there is one.

    The model takes the columns of ``cdr_trcflx`` by position (temperature, salinity,
    passive tracers, the OAE pairs, the DOR tracers, then others) and reads no names.
    """
    count = {
        stem: sum(re.fullmatch(stem + r"\d+", n) is not None for n in names)
        for stem in ("passive_tracer", "CDR_OAE_ALK", "CDR_DOR_DIC")
    }
    if lite and not count["CDR_OAE_ALK"] + count["CDR_DOR_DIC"]:
        raise ValueError("tracer_name has no CDR_OAE_ALK<n> or CDR_DOR_DIC<n> tracer")
    order = ["temp", "salt"]
    order += [f"passive_tracer{i + 1}" for i in range(count["passive_tracer"])]
    for k in range(1, count["CDR_OAE_ALK"] + 1):
        order += [f"CDR_OAE_ALK{k}", f"CDR_OAE_DIC{k}"]
    order += [f"CDR_DOR_DIC{k + 1}" for k in range(count["CDR_DOR_DIC"])]
    rest = names[len(order) :]
    if names[: len(order)] != order or any(
        n.startswith(("CDR_", "passive_tracer")) for n in rest
    ):
        raise ValueError(f"tracer_name is not in the model's order, {order}")


def first_step_after(
    times: np.ndarray, start: np.datetime64, time_step: float
) -> np.ndarray:
    """Return, for each time, the first step of the model whose middle is after it.

    Step ``i`` runs from ``start + i * time_step`` (seconds, taken in whole ms), and may
    be negative. roms-marbl-gpu compares ``cdr_time`` with the middle of the step, and
    a record exactly there does not yet take over (``src/host/cdr_io.F90``, lines 388
    to 397): a step takes the last record before its middle.
    """
    dt = round(time_step * 1000)
    after = (times - np.datetime64(start, "ms")).astype("int64")
    return (2 * after + dt) // (2 * dt)  # the first i with (i + 0.5) dt > after


def read(path: str | Path, reference: date | None, *, lite: bool = True) -> Forcing:
    """Read a release forcing file, raising one of :data:`DAMAGED` if it cannot be used.

    ``reference`` is the run's reference date: a file whose ``cdr_time`` counts from
    another is refused, since the model would read it as counting from this one. With
    ``None``, the date in the file's attributes is taken to be the run's. The values of
    ``cdr_trcflx`` are not judged here: each caller judges them release by release.
    ``lite=False`` takes a file without CDR-Lite tracers too.
    """
    at_names = tuple(f"cdr_{n}" for n in ("lon", "lat", "dep", "hsc", "vsc"))
    needed = ("cdr_time", "cdr_trcflx", "tracer_name", *at_names)
    with _open_whole(
        path, "forcing file", decode_times=False, decode_timedelta=False
    ) as ds:
        if missing := [n for n in needed if n not in ds.variables]:
            raise ValueError(f"it has no {missing}")
        time, flux = ds["cdr_time"], ds["cdr_trcflx"]
        tracer_dim = ds["tracer_name"].dims[:1]
        release_dim = ds["cdr_lon"].dims
        if time.ndim != 1 or len(release_dim) != 1:
            raise ValueError("cdr_time and cdr_lon must each have one dimension")
        if flux.dims != (*time.dims, *tracer_dim, *release_dim):
            raise ValueError(
                f"cdr_trcflx has the dimensions {flux.dims}, not (time, tracers, "
                "releases)"
            )
        if any(ds[n].dims != release_dim for n in at_names):
            raise ValueError(f"{list(at_names)} are not all of the releases' dimension")
        units = str(time.attrs.get("units", "")).split()
        per = roms.time_unit_seconds(units[0]) if units else None
        epoch = roms.time_epoch(time.attrs, {})
        if per is None or epoch is None:
            raise ValueError(
                "cdr_time's units and long_name do not give a unit and a date to "
                "count from"
            )
        if per != _DAY_SECONDS:
            raise ValueError(
                f"cdr_time is in {units[0]!r}, and the model reads it as days"
            )
        if reference is not None and epoch != reference.isoformat():
            raise ValueError(
                f"cdr_time counts from {epoch}, and reference_date is "
                f"{reference.isoformat()}"
            )
        values = np.asarray(time.values, dtype=float)
        if len(values) < 1 or not np.isfinite(values).all():
            raise ValueError("cdr_time is empty, or has a value that is not finite")
        ms = np.round(values * _DAY_SECONDS * 1000).astype("int64")
        if (np.diff(ms) <= 0).any():
            raise ValueError("cdr_time does not increase")
        tracers = _text(ds["tracer_name"].values)
        _check_tracer_order(tracers, lite=lite)
        names = None
        if "release_name" in ds.variables:
            names = _text(ds["release_name"].values)
            if len(names) != ds.sizes[release_dim[0]]:
                raise ValueError("release_name has not one name for each release")
        return Forcing(
            times=np.datetime64(epoch, "ms") + ms.astype("timedelta64[ms]"),
            flux=np.asarray(flux.values, dtype=float),
            tracers=tracers,
            at={n[4:]: np.asarray(ds[n].values, dtype=float) for n in at_names},
            names=names,
            cyclic="cycle_length" in time.attrs,
        )
