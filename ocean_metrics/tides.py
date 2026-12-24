"""Tidal harmonic constants: amplitude and Greenwich phase lag per constituent.

Two calculators, ``tidal_amplitude`` and ``tidal_phase``, used as variable specs::

    {"calculate": "tidal_amplitude", "constituent": "K1"}
    {"calculate": "tidal_phase", "constituent": "K1"}

and each returns a 2-D map (m, or degrees in [0, 360)). They answer the same question
from whichever form the source takes:

- **Re/Im pair** (a roms-tools tidal forcing file's ``ssh_Re``/``ssh_Im`` or a TPXO
  atlas's ``hRe``/``hIm``, named :data:`TIDAL_RE`/:data:`TIDAL_IM` once standardized):
  amplitude is ``hypot(Re, Im)`` in metres and phase ``atan2(-Im, Re)`` in degrees --
  the TPXO/OTIS Greenwich-lag convention, ``h = f A cos(vu - G)``. Exact zeros are the
  files' land fill and come back NaN. Forcing-file amplitudes include the *nodal
  factor of the forcing start date* (``f`` is folded in); that is warned once.
- **SSH time series** (``sea_surface_height_above_geoid``; ROMS ``zeta``): harmonic
  analysis with pyFES (:func:`harmonic_constants`), cell by cell, in meters whatever
  length unit the source is in. The fit is a joint
  least-squares over several constituents at once, so K1 is not contaminated by O1 the
  way a spectral-band amplitude is. Nodal modulations and the equilibrium argument
  ``vu`` are applied, so amplitudes are the *mean* constants, comparable to an atlas.

:func:`tidal_basis` and :func:`fit_constants` are the same analysis for one series at a
time, with what a comparison of a short record with published constants needs: nodal
factors held at one date, and constituents inferred from a neighbor. The tide-gauge check
(:mod:`ocean_metrics.tide_checks`) uses them.

``pyfes`` is optional (see ``environment.yml``) and imported lazily, like ``oceans``
in :mod:`ocean_metrics.detide`.
"""

from __future__ import annotations

import warnings

import numpy as np
import xarray as xr

__all__ = [
    "fit_constants",
    "harmonic_constants",
    "tidal_amplitude",
    "tidal_basis",
    "tidal_phase",
]

TIDAL_AMPLITUDE = "sea_surface_height_tidal_amplitude"  # m
TIDAL_PHASE = "sea_surface_height_tidal_phase"  # degree, Greenwich lag 0-360
TIDAL_RE = "sea_surface_height_tidal_harmonic_real_part"  # m
TIDAL_IM = "sea_surface_height_tidal_harmonic_imaginary_part"  # m
_SSH = "sea_surface_height_above_geoid"

#: Analysed by default: the four semidiurnal and four diurnal principal constituents,
#: cut down to what the record can separate (Rayleigh criterion).
MAJOR8 = ("M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1")
_CONSTITUENT_DIMS = ("ntides", "con", "nc", "constituent")
_CHUNK_BYTES = 100e6

#: Shortest record :func:`harmonic_constants` analyses by default, days. The largest
#: constituents have neighbors that need this long to be told apart (M2 and S2 14.8 days,
#: K1 and O1 13.7): in less, the amplitude of either is that of the two together.
MIN_DAYS = 15.0


# pyFES 2026.2 is the first release with the API used here (known_constituents,
# wave_table_factory, DARWIN); older ones import fine and then fail mid-fit.
_PYFES_MIN = "2026.2"


def _require_pyfes():
    """Import :mod:`pyfes`, or raise a clear install hint (missing or too old)."""
    hint = f"`conda install -c conda-forge 'pyfes>={_PYFES_MIN}'`"
    try:
        import pyfes
    except ImportError as exc:
        raise ImportError(
            f"tidal harmonic analysis needs the 'pyfes' package -- install it with {hint}."
        ) from exc
    if not all(
        hasattr(pyfes, n)
        for n in ("known_constituents", "wave_table_factory", "DARWIN")
    ):
        raise ImportError(
            f"tidal harmonic analysis needs pyfes {_PYFES_MIN} or newer; this environment "
            f"has pyfes {getattr(pyfes, '__version__', '(unknown version)')}. Update it "
            f"with {hint}."
        )
    return pyfes


def _pyfes_names(pyfes, names) -> list[str]:
    """Normalize ``names`` to pyFES's capitalization, or raise listing known ones."""
    known = {k.upper(): k for k in pyfes.known_constituents()}
    bad = [n for n in names if str(n).strip().upper() not in known]
    if bad:
        raise ValueError(
            f"unknown tidal constituent(s) {bad}; pyFES knows {sorted(known.values())}."
        )
    return [known[str(n).strip().upper()] for n in names]


def meters_per_unit(unit, what: str) -> float:
    """Return how many meters one ``unit`` of sea level is, raising if it is no length."""
    from ocean_metrics.units import compatible, to_units

    # "Meter" and "METERS" are in real files; a symbol's case matters (Mm is no mm)
    if compatible(unit, "m") is None and len(str(unit)) > 2:
        unit = str(unit).lower()
    if compatible(unit, "m") is not True:
        raise ValueError(f"{what} is in {unit!r}, which is not a unit of length.")
    return float(to_units(xr.DataArray(1.0, attrs={"units": unit}), "m"))


def tidal_basis(
    constituents, times, *, nodal_date=None, mean_hours=0.0
) -> dict[str, np.ndarray]:
    """Return ``f exp(i(V + u))`` of each constituent at ``times`` (UTC), complex.

    A constituent of amplitude ``A`` and Greenwich phase lag ``G`` is the real part of its
    basis times ``A exp(-iG)``. ``V`` is pyFES's astronomical argument at each time, and
    ``f`` and ``u`` the nodal factor and phase: at each time too, or with ``nodal_date``
    (a ``datetime64``) those of that date throughout, for a model whose tidal forcing
    holds them fixed. ``mean_hours`` is how long each value was averaged, one number or
    one per time: the basis is then that of the mean, so a fit gives the constants of the
    tide itself.
    """
    pyfes = _require_pyfes()
    names = _pyfes_names(pyfes, constituents)
    table = pyfes.wave_table_factory(pyfes.DARWIN, names)
    angles = pyfes.AstronomicAngle()

    def at(time) -> dict[str, tuple[float, float, float]]:
        angles.update(np.datetime64(time, "us").item())
        table.compute_nodal_corrections(angles)
        return {n: (table[n].f, table[n].u, table[n].v) for n in names}

    fixed = None if nodal_date is None else at(nodal_date)
    steps = [at(time) for time in np.asarray(times)]
    out = {}
    for name in names:
        f, u, v = np.array([step[name] for step in steps], dtype=float).reshape(-1, 3).T
        if fixed is not None:
            f, u = np.full_like(f, fixed[name][0]), np.full_like(u, fixed[name][1])
        # np.sinc(x) is sin(pi x) / (pi x), and frequency() is in radians per hour
        damping = np.sinc(
            table[name].frequency() * np.asarray(mean_hours) / (2 * np.pi)
        )
        out[name] = damping * f * np.exp(1j * (v + u))
    return out


def fit_constants(
    times, h, basis: dict[str, np.ndarray], *, inferred=()
) -> dict[str, complex]:
    """Fit one series' tidal constants: ``{constituent: A exp(-iG)}``, in ``h``'s unit.

    A joint least-squares fit (pyFES) of a mean, a linear trend and the constituents of
    ``basis`` (:func:`tidal_basis` at the same ``times``). ``h`` must be finite. Nothing
    here asks whether the record can separate them.

    ``inferred`` is ``(name, parent, ratio)`` triples: ``name`` is not fitted but tied to
    ``parent``, its constant being ``ratio`` (complex) times the parent's. Both must be in
    ``basis``. It is how a record too short to separate the two, such as K2 and S2 or P1
    and K1 in less than half a year, is kept from giving the parent the sum of both. The
    result holds the inferred constants too.
    """
    pyfes = _require_pyfes()
    columns = dict(basis)
    for name, parent, ratio in inferred:
        columns[parent] = columns[parent] + ratio * columns[name]
    for name, _, _ in inferred:
        del columns[name]
    hours = (np.asarray(times) - np.asarray(times)[0]) / np.timedelta64(1, "h")
    # The fit has no mean or trend, so both are taken out of the series and out of every
    # column first: that gives the constants of the joint fit exactly.
    line, _ = np.linalg.qr(np.stack([np.ones_like(hours), hours], axis=1))

    def without_line(x):
        return x - line @ (line.T @ x)

    table = pyfes.wave_table_factory(pyfes.DARWIN, list(columns))
    names = list(table.constituents)  # pyFES's own order
    x = np.stack([without_line(columns[name]) for name in names])
    fitted = table.harmonic_analysis(
        without_line(np.asarray(h, dtype=float)), np.abs(x), np.angle(x)
    )
    # pyFES gives A exp(iG)
    out = {name: complex(np.conj(w)) for name, w in zip(names, fitted, strict=True)}
    for name, parent, ratio in inferred:
        out[name] = ratio * out[parent]
    return out


def _fit_cell(h, *, wt, f, vu):
    """Fit one cell: ``(complex constants, status)``; 0 land, 1 ok, 2 partial."""
    good = np.isfinite(h)
    if not good.any():
        return np.full(len(wt.constituents), np.nan + 0j), np.int8(0)
    if not good.all():
        return np.full(len(wt.constituents), np.nan + 0j), np.int8(2)
    # harmonic_analysis has no mean term; a nonzero mean would leak into the fit.
    return wt.harmonic_analysis(h - h.mean(), f, vu), np.int8(1)


def _spatial_chunks(sizes: dict[str, int], n_time: int) -> dict[str, int]:
    """Chunk non-time dims so a chunk of float64 series is ~:data:`_CHUNK_BYTES`."""
    budget = max(1, int(_CHUNK_BYTES // (8 * n_time)))
    chunks = {}
    for dim in reversed(list(sizes)):
        chunks[dim] = min(sizes[dim], budget)
        budget = max(1, budget // chunks[dim])
    return chunks


def harmonic_constants(
    ds,
    *,
    constituents=None,
    keep=(),
    stride: int = 1,
    time_stride: int = 1,
    min_days: float = MIN_DAYS,
) -> xr.Dataset:
    """Harmonic analysis of the SSH time series in ``ds``, per horizontal cell.

    Returns a Dataset with ``amplitude`` (m) and ``phase`` (degree, Greenwich lag,
    0-360) over a ``constituent`` dimension (pyFES's own order), plus the horizontal
    dims and coordinates. The result is computed (one pass over the record), then
    cached under ``kind="calculated"`` when ``ds`` carries its catalog source, so asking
    for K1 and then M2 analyses once.

    ``constituents`` defaults to :data:`MAJOR8`, cut to those the record length can
    separate by the Rayleigh criterion (the rest are dropped, with a warning -- keeping
    them would destabilize the fit). ``keep`` names constituents analysed regardless,
    warning if the record cannot resolve them. ``stride`` / ``time_stride`` subsample
    the horizontal dims / time. All-NaN (land) cells give NaN; a cell with only some
    NaN also gives NaN, counted in one summary warning.

    The sea level is converted to meters from its ``units``; a unit that is not a length
    raises, and a source that names none is taken to be in meters, with a warning. A
    record shorter than ``min_days`` raises: below about 15 days not even M2 and S2, or K1
    and O1, can be told apart.
    """
    from ocean_metrics import _stacklevel, cache, catalog, operators
    from ocean_metrics.cf import find_coord
    from ocean_metrics.units import find_variable

    pyfes = _require_pyfes()
    da = find_variable(ds, _SSH)
    tcoord = None if da is None else find_coord(da, "time")
    if tcoord is None or tcoord.name not in da.dims:
        raise ValueError(
            f"tidal harmonic analysis needs {_SSH!r} with a time dimension; "
            f"dataset has {list(ds.data_vars)}."
        )
    tdim = str(tcoord.name)
    unit = da.attrs.get("units")
    if unit is None:
        warnings.warn(
            f"tides: {da.name!r} names no units; it is taken to be in meters.",
            stacklevel=_stacklevel.find(),
        )
        unit = "m"
    scale = meters_per_unit(unit, f"tidal harmonic analysis: {da.name!r}")
    da = da.isel(
        {d: slice(None, None, time_stride if d == tdim else stride) for d in da.dims}
    )
    if scale != 1.0:
        da = da * scale
    times = np.asarray(da[tdim].values).astype("datetime64[us]")
    if times.size < 2:
        raise ValueError("tidal harmonic analysis needs at least two time steps.")
    duration = float((times[-1] - times[0]) / np.timedelta64(1, "s"))
    step_h = float(np.median(np.diff(times)) / np.timedelta64(1, "h"))
    days = duration / 86400 + step_h / 24
    if days < min_days:
        raise ValueError(
            f"tidal harmonic analysis: the record is {days:.3g} days long, and at least "
            f"{min_days:g} are needed (min_days). A shorter one gives each constituent "
            "the sum of itself and its neighbors."
        )
    if step_h > 4:
        warnings.warn(
            f"tides: sampling interval is {step_h:.1f} h; tidal aliasing is likely.",
            stacklevel=_stacklevel.find(),
        )

    wanted = _pyfes_names(pyfes, MAJOR8 if constituents is None else constituents)
    keep = _pyfes_names(pyfes, keep)
    union = [*wanted, *(k for k in keep if k not in wanted)]
    resolvable = set(
        pyfes.wave_table_factory(pyfes.DARWIN, union).select_waves_for_analysis(
            duration
        )
    )
    dropped = [n for n in wanted if n not in resolvable and n not in keep]
    if dropped:
        warnings.warn(
            f"tides: a {duration / 86400:.0f}-day record cannot separate {dropped} "
            "from their neighbours (Rayleigh criterion); dropped from the analysis.",
            stacklevel=_stacklevel.find(),
        )
    unresolved = [n for n in keep if n not in resolvable]
    if unresolved:
        warnings.warn(
            f"tides: a {duration / 86400:.0f}-day record cannot separate {unresolved} "
            "from neighbouring constituents; its constants are unreliable.",
            stacklevel=_stacklevel.find(),
        )
    names = [n for n in union if n in resolvable or n in keep]
    wt = pyfes.wave_table_factory(pyfes.DARWIN, names)

    source = operators.calculator_source(ds)
    horizontal = {d: da.sizes[d] for d in da.dims if d != tdim}
    key = None
    if source is not None:
        key = cache.key_for_calculated(
            source=source,
            name="harmonic_constants",
            params={
                "time": [str(times[0]), str(times[-1]), int(times.size)],
                "constituents": sorted(wt.constituents),
                "horizontal": horizontal,
                "stride": stride,
                "time_stride": time_stride,
                # an analysis cached before the unit was read is in the source's own
                # unit, labeled meters: this key misses it
                "unit": str(unit),
            },
            # A source redefined under the same name is a different record.
            definition=catalog.fingerprint(source),
        )
        hit = cache.load(key, kind="calculated")
        if hit is not None:
            return hit

    # Nodal modulations are latitude-independent: compute once, share across cells.
    f, vu = wt.compute_nodal_modulations(times)
    if da.chunks is not None:
        # The fit needs the whole record of a cell at once, so time must be a single
        # chunk (apply_ufunc's core-dim rule); spatial chunks are sized to ~100 MB.
        da = da.chunk({tdim: -1, **_spatial_chunks(horizontal, times.size)})
    w, status = xr.apply_ufunc(
        _fit_cell,
        da,
        input_core_dims=[[tdim]],
        output_core_dims=[["constituent"], []],
        vectorize=True,
        dask="parallelized",
        kwargs={"wt": wt, "f": f, "vu": vu},
        dask_gufunc_kwargs={"output_sizes": {"constituent": len(wt.constituents)}},
        output_dtypes=[complex, np.int8],
    )
    w, status = w.compute(), status.compute()
    partial, valid = int((status == 2).sum()), int((status > 0).sum())
    if partial:
        warnings.warn(
            f"tides: {partial} of {valid} non-land cells have some NaN in the record; "
            "their constants are NaN.",
            stacklevel=_stacklevel.find(),
        )
    amplitude = np.abs(w)
    # np.angle of NaN+0j is 0; keep the NaN.
    phase = (xr.apply_ufunc(np.angle, w, kwargs={"deg": True}) % 360).where(
        amplitude.notnull()
    )
    out = xr.Dataset(
        {
            "amplitude": amplitude.assign_attrs(units="m", long_name="tidal amplitude"),
            "phase": phase.assign_attrs(
                units="degree", long_name="tidal phase (Greenwich lag)"
            ),
        }
    ).assign_coords(constituent=list(wt.constituents))
    if key is not None:
        cache.save(key, out, kind="calculated")
    return out


def _label(v) -> str:
    return (v.decode() if isinstance(v, bytes) else str(v)).strip().upper()


def _forcing_field(ds, constituent: str, field: str) -> xr.DataArray:
    """Amplitude or phase of ``constituent`` from a Re/Im pair (forcing or atlas)."""
    from ocean_metrics import _stacklevel
    from ocean_metrics.units import find_variable, to_units

    re, im = find_variable(ds, TIDAL_RE), find_variable(ds, TIDAL_IM)
    # The constituent dim: the one whose labels are strings/bytes (a coordinate, or a
    # TPXO-style `con` label variable), else a conventional name.
    labelled = [
        (d, ds[v].values)
        for v in ds.variables
        for d in ds[v].dims
        if ds[v].dims == (d,) and d in re.dims and ds[v].dtype.kind in "SUO"
    ]
    dim = (
        labelled[0][0]
        if labelled
        else next((d for d in re.dims if d in _CONSTITUENT_DIMS), None)
    )
    if dim is None or not labelled:
        raise ValueError(
            f"cannot find constituent labels on {re.dims}; need a string coordinate."
        )
    labels = [_label(v) for v in labelled[0][1]]
    if constituent.upper() not in labels:
        raise ValueError(f"{constituent!r} not in this source's constituents {labels}.")
    i = labels.index(constituent.upper())
    re, im = (
        re.isel({dim: i}, drop=True).astype(float),
        im.isel({dim: i}, drop=True).astype(float),
    )
    land = (re == 0) & (im == 0)
    if (
        dim == "ntides"
    ):  # roms-tools forcing layout; a raw TPXO atlas has none folded in
        warnings.warn(
            "tides: amplitudes from a tidal forcing file include the nodal factor of "
            "the forcing start date, so they differ slightly from mean harmonic "
            "constants.",
            stacklevel=_stacklevel.find(),
        )
    if field == "amplitude":
        return to_units(
            np.hypot(re, im).assign_attrs(units=re.attrs.get("units", "m")), "m"
        ).where(~land)
    return (np.degrees(np.arctan2(-im, re)) % 360).where(~land)


def _calculate(ds, constituent: str, field: str, *, constituents, **analysis):
    from ocean_metrics.units import find_variable

    if (
        find_variable(ds, TIDAL_RE) is not None
        and find_variable(ds, TIDAL_IM) is not None
    ):
        da = _forcing_field(ds, constituent, field)
    else:
        (name,) = _pyfes_names(_require_pyfes(), [constituent])
        res = harmonic_constants(
            ds,
            constituents=constituents,
            keep=[name],
            **analysis,
        )
        da = res[field].sel(constituent=name, drop=True)
    constituent = constituent.strip().upper()
    std, units, word = (
        (TIDAL_AMPLITUDE, "m", "amplitude")
        if field == "amplitude"
        else (TIDAL_PHASE, "degree", "phase")
    )
    da.name = std
    da.attrs = {
        "standard_name": std,
        "units": units,
        "long_name": f"{constituent} tidal {word}",
        "constituent": constituent,
    }
    return da


def tidal_amplitude(
    ds,
    *,
    constituent: str,
    constituents=None,
    stride: int = 1,
    time_stride: int = 1,
    min_days: float = MIN_DAYS,
):
    """2-D map of one constituent's tidal amplitude (m); see the module docstring."""
    return _calculate(
        ds,
        constituent,
        "amplitude",
        constituents=constituents,
        stride=stride,
        time_stride=time_stride,
        min_days=min_days,
    )


def tidal_phase(
    ds,
    *,
    constituent: str,
    constituents=None,
    stride: int = 1,
    time_stride: int = 1,
    min_days: float = MIN_DAYS,
):
    """2-D map of one constituent's Greenwich phase lag (degrees, 0-360)."""
    return _calculate(
        ds,
        constituent,
        "phase",
        constituents=constituents,
        stride=stride,
        time_stride=time_stride,
        min_days=min_days,
    )


def _register() -> None:
    from ocean_metrics.operators import register_calculator

    inputs = lambda spec: [[TIDAL_RE, TIDAL_IM], [_SSH]]  # noqa: E731
    for name, fn in (
        ("tidal_amplitude", tidal_amplitude),
        ("tidal_phase", tidal_phase),
    ):
        # version 2: the sea level's own unit is converted; before, a map of a source in
        # cm was cached as meters
        register_calculator(name, inputs=inputs, fans=("constituent",), version=2)(fn)


_register()
