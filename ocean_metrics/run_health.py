"""Run-health diagnostic for ROMS model output: is this run still sane.

:func:`health` makes one streaming pass over a catalog source, a time step (a restart
file, for a run checked mid-way) at a time, over every 2-D and 3-D variable on rho, u or
v points. Per step and variable it records how many ocean cells are NaN/Inf, negative or
out of bounds, how many break each rule of the variable's limit, where the minimum and
maximum are, whether the field is zero
everywhere or an exact copy of another variable (``ALK_ALT_CO2`` identical to ``ALK``
means the CDR perturbation never entered), and the volume integral (inventory) of every
3-D rho tracer. A handful of derived series -- total kinetic energy, the volume of
low-oxygen water, the deep (> 1000 m) mean of temperature, salinity, oxygen and DIC, the
added-alkalinity or extra-carbon inventory ``X - X_ALT_CO2`` of a CDR run -- go in the
same table. :class:`RunHealth` then reads drift and sudden steps off those series and
draws four report pages (:data:`HEALTH_DRAWS`).

Everything is masked with ``mask_rho``: UCLA-ROMS writes land as 0, and a statistic over
the whole array would count it as ocean. u and v are ocean where both of their rho
neighbors are; kinetic energy averages them to rho points first. Layer thickness is the
distance between the cell's own two interfaces
(:func:`ocean_metrics.vertical._roms_thickness`), so an inventory follows the free
surface.

**Blocks of levels, reduced in numpy.** A step's 3-D field is a gigabyte-class array
and a run has ~45 of them. Read at its storage chunks (a subchunked reference: a level
by an eighth of the rows), a step was ~600,000 dask tasks and as many tiny reads, and
ordering and syncing them, not moving the data, took the time; a large run's step took
minutes and tens of GB. The scan instead reopens the source a block of levels per dask
chunk (:func:`_scan_dataset`, about :data:`_BLOCK_BYTES` each), reads each block with
one small compute and reduces it in numpy, a pool of threads working through the
variables in order (:func:`_scan_step`): memory is the step's cell volumes plus a block
per thread, and every value is read once. Only candidate pairs of copies are read a
second time.

**Per-step cache.** A restart never changes once written, so each step's table is kept
under :mod:`ocean_metrics.cache`'s ``health`` kind and a mid-run re-run reads only the
restarts that are new. The key is :data:`HEALTH_VERSION`, the source's catalog
fingerprint, the step's time stamp and a hash of its free surface and the surface level
of every scanned variable -- a cheap content sample that misses when a restart is
rewritten in place, which an identity key alone would not notice -- and a hash of the
limits' rules for the scanned variables, so a changed limit counts the step again.

**Limits.** What counts as out of bounds is read from the limits file
(:mod:`ocean_metrics.limits`: the shipped ``limits.yaml``, or a site file given as
``limits=``), never written here. A variable's ``ranges`` entry gives ``info``,
``report`` and ``stop`` rules; the scan counts, at every restart and for every rule, the
finite ocean cells the rule covers (all of them, or only those over the bottom depths
its ``where`` names, as in Halifax's D41) and how many are outside it. A rule applies
when, at its worst restart, more than its ``share_pct`` percent of the cells it covers
are outside; a variable's level is the most severe level with an applying rule. The
counts are kept in the ``rule_counts`` column, so the level is read off the table, and
the key of a cached step includes the rules it was counted against.

**Sudden steps.** A step is looked for in the inventories, kinetic energy and the
low-oxygen volumes, between adjacent restarts: a change over 0.1% of its value and at
least the ``health.step`` limit's smallest ``above`` (20 by default) times the series'
median rate. The *living pools* -- the carbon, chlorophyll,
phosphorus, iron, silicon and calcium carbonate of every phytoplankton group (``sp*``,
``diat*``, ``diaz*``) and ``zooC`` -- are left out: a cold start's first days are
spin-up biology (a small phytoplankton pool losing 15% a day), not a restart or
forcing discontinuity. Their series are still drawn, just without step marks.
Nutrients, carbon, oxygen, dissolved organic matter, iron, ligand, physics and kinetic
energy keep the rule.

**Test mode.** A source read under :func:`ocean_metrics.sources.truncate_time`
(``--smoke``) has a strided grid and thinned restarts, so its numbers are not physical.
Every figure says so, and a step is only looked for between restarts that are adjacent
in the full record, never across the gap the truncation leaves.

The module is called ``run_health`` rather than ``health`` so the package can expose
``om.health`` as the function: a submodule of the same name would be clobbered as a
package attribute (see ``_CallablePlotPackage`` in :mod:`ocean_metrics`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import warnings
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    NotDueError,
    judge,
)
from ocean_metrics.config import HEALTH_DRAWS, check_extremes
from ocean_metrics.limits import (
    Limits,
    Rule,
    computed_cells,
    count_cells,
    is_ph,
    resolve,
)
from ocean_metrics.plot._numbers import format_value
from ocean_metrics.units import display

__all__ = ["HEALTH_DRAWS", "HEALTH_VERSION", "RunHealth", "health", "log_pattern"]

#: Bumped when the statistics a step records, or how they are computed, change, so a
#: cached step from before is not served as one from after. Part of every step's key.
#: 3: sums taken a block of levels at a time, in numpy (the last bits of a total move).
#: 4: per-rule counts (``rule_counts``); the rules come from the limits file.
#: 5: netCDF-3 output read through a reference keeps its zeros, which read as NaN and
#: were counted as non-finite (:func:`ocean_metrics.build._netcdf3_fills`).
#: 6: a boundary-layer depth is bounded by the deepest water column around its cell.
#: 7: cells holding a ranges entry's ``missing_value`` are counted apart (``n_missing``).
#: 8: and those off the domain's edge ring (``n_missing_inside``, ``n_ocean_inside``).
HEALTH_VERSION = 8

#: How many lines of a log a record's message quotes.
_LOG_QUOTED = 5

#: About how many bytes of one variable a scan block holds: the unit a health step
#: reads and reduces at a time, one per thread (:func:`_workers`).
_BLOCK_BYTES = 64 * 2**20

#: Said on every figure of a run read under ``truncate_time``.
TEST_MODE_BANNER = (
    "Test mode: values are not physical (grid strided, restarts thinned)."
)

#: Variables never scanned: ROMS's barotropic work arrays, the implicit free surface's
#: solver state, river masks and the clock.
_SKIP = frozenset(
    {
        "fs_delta",
        "fs_gru",
        "fs_grv",
        "fs_mgcu",
        "fs_mgcv",
        "fs_mge0",
        "fs_qd",
        "fs_udu",
        "fs_udv",
        "DU_avg1",
        "DV_avg1",
        "DU_avg2",
        "DV_avg2",
        "DU_avg_bak",
        "DV_avg_bak",
        "u_slow",
        "v_slow",
        "p_slow",
        "riv_umask",
        "riv_vmask",
        "time_step",
        "ocean_time",
        "time",
    }
)

#: The boundary-layer depths (m), bounded below by 0 and above by the deepest water
#: column around their cell (:func:`_layer_bound`): a bound no ``ranges:`` rule can
#: state, so they are counted against it and their share outside is judged by the
#: ``checks:`` entry :data:`_LAYER_CHECK`.
_LAYER_DEPTHS = ("hbls", "hbbl")
#: The limits entry that judges a boundary-layer depth's share of cells outside its bound.
_LAYER_CHECK = "health.layer_depth"
#: How far past the deepest water column around it (as a fraction of that depth) a
#: boundary-layer depth may be: rounding, and the free surface moving between the step
#: KPP ran and the restart, no more.
_LAYER_SLACK = 0.01

#: Depth (m) below which a cell counts as deep water for the deep means.
_DEEP_M = 1000.0
#: The variables whose deep (volume-weighted) mean is kept.
_DEEP_MEANS = ("temp", "salt", "O2", "DIC")
#: Oxygen thresholds (mmol m-3) for the volume of low-oxygen water: hypoxic and suboxic.
_HYPOXIC = (60.0, 20.0)

#: A step is a jump when its rate of change passes the ``health.step`` limit (times the
#: median rate) and the change is at least this fraction of the value it started from.
_JUMP_MIN_FRACTION = 1e-3
#: The check whose limit says how many times the median rate a step is looked for at.
_STEP_CHECK = "health.step"
#: Adjacent steps a series needs before a jump can be told from its ordinary rate.
_JUMP_MIN_PAIRS = 3

#: The ``steps`` table's columns, in order: one row per (time, variable).
_COLUMNS = (
    "time",
    "variable",
    "kind",
    "n_ocean",
    "n_nan",
    "n_inf",
    "n_missing",
    "n_missing_inside",
    "n_ocean_inside",
    "n_neg",
    "n_bad",
    "pct_neg",
    "pct_bad",
    "min",
    "min_lon",
    "min_lat",
    "min_depth",
    "max",
    "max_lon",
    "max_lat",
    "max_depth",
    "all_zero",
    "copy_of",
    "total",
    "sumsq",
    "value",
    "rule_counts",
)

#: The vertical dimension's name where the catalog entry does not say.
_S_DIM = "s_rho"

#: Plankton groups and the quantities each carries, for the ``plankton`` page.
_GROUPS = (("sp", "small phytoplankton"), ("diat", "diatom"), ("diaz", "diazotroph"))
_PLANKTON_PARTS = ("C", "Chl", "P", "Fe")
_ZOO = "zooC"
#: g C per mmol C, to turn the C:Chl of two inventories (mmol C / mg Chl) into g/g.
_G_C_PER_MMOL = 12.011

#: Readable names for the variables a report shows; anything else is shown as named.
_NAMES = {
    "temp": "Temperature",
    "salt": "Salinity",
    "NO3": "Nitrate",
    "PO4": "Phosphate",
    "SiO3": "Silicate",
    "NH4": "Ammonium",
    "O2": "Oxygen",
    "Fe": "Iron",
    "Lig": "Ligand",
    "ALK": "Alkalinity",
    "DIC": "DIC",
    "DOCr": "Refractory DOC",
    "DONr": "Refractory DON",
    "DOPr": "Refractory DOP",
    "zooC": "Zooplankton C",
}
#: How a series that is not a scanned variable reads in a list of steps.
_DERIVED_NAMES = {"KE": "KE", "O2_lt60": "O2 < 60 volume", "O2_lt20": "O2 < 20 volume"}
#: The suffix MARBL puts on the twin tracers of a CDR run.
_ALT = "_ALT_CO2"
#: The living plankton pools: the quantities of a group (``spC``, ``diatChl``,
#: ``diazFe``, ...) and the zooplankton carbon. Not looked at for sudden steps.
_LIVING = re.compile(r"(sp|diat|diaz)(C|Chl|P|Fe|Si|CaCO3)|zooC")

#: Under a series figure whose job segments are shaded.
SEGMENT_NOTE = "Shaded bands alternate at each job of the run."

#: Said of a step whose two restarts a job starts between.
JOIN_NOTE = " (at a job join)"

#: The check record (:meth:`RunHealth.checks`) each kind of problem is: NaN and an
#: all-NaN field are both non-finite values, negative and out-of-bounds both a range.
_CHECK_OF_KIND = {
    "nonfinite": "health.nonfinite",
    "all_nan": "health.nonfinite",
    "negative": "health.range",
    "out_of_bounds": "health.range",
    "copy": "health.copy",
    "all_zero": "health.all_zero",
    "step": "health.step",
    "repeat": "health.repeat",
}

#: Severity order of :meth:`RunHealth.problems` kinds, most severe first.
_SEVERITY = (
    "nonfinite",
    "all_nan",
    "negative",
    "out_of_bounds",
    "copy",
    "all_zero",
    "step",
    "repeat",
)

#: Panels a series figure holds before it continues on the next (five rows of three),
#: and the height of one row (inches): together they keep the figure within
#: :data:`_FIG_MAX_H`.
_PANELS_PER_PAGE = 15
_SERIES_ROW_IN = 1.6
#: One font size for every panel title of the series figures (pt).
_PANEL_TITLE_PT = 8.0
#: A Letter page, in inches; the summary has to fit one.
_LETTER = (8.5, 11.0)
#: The tallest figure a report page holds at its natural size (inches): Letter less
#: the report's top and bottom margins and a two-line caption. Taller figures make
#: the report grow the page past Letter.
_FIG_MAX_H = 9.5
#: Font sizes (pt) of the summary table (never below 8) and the integrity table.
_SUMMARY_PT = 8.0
_INTEGRITY_PT = 6.5
#: A CDR difference this small next to its tracer's own inventory is zero.
_CDR_ZERO = 1e-9


# --------------------------------------------------------------------------------------
# Opening the run


@dataclass
class _Run:
    """What one pass over a source needs, found once: variables, masks and geometry."""

    ds: Any
    meta: dict
    tdim: str
    s_dim: str
    standard: dict  # native name -> the name in the standardized Dataset
    kinds: dict  # native name -> "rho3", "rho2", "u3", "u2", "v3" or "v2"
    mask: np.ndarray  # (eta_rho, xi_rho) bool, True = ocean
    lon: np.ndarray
    lat: np.ndarray
    h: np.ndarray
    area: np.ndarray
    hc: float
    vtransform: int
    sigma_r: np.ndarray
    cs_r: np.ndarray
    sigma_w: np.ndarray | None  # the interfaces, when the source has them
    cs_w: np.ndarray | None
    zeta_name: str | None
    #: native name -> ``[(level, Rule), ...]`` the scan counts against (set by
    #: :func:`health` from the limits; empty for a variable with none)
    rules: dict[str, list[tuple[str, Rule]]] = field(default_factory=dict)
    #: native name -> its ranges entry's ``missing_value`` (``None``: every value
    #: counts), set by :func:`health`
    missing: dict[str, float | None] = field(default_factory=dict)
    #: the bottom depth on each kind of point, made when a rule needs it
    _bottom: dict[str, np.ndarray] = field(default_factory=dict)

    def bottom(self, kind: str) -> np.ndarray:
        """Return the bottom depth ``h`` (m) on a variable's own points.

        u and v points sit between two rho points: the mean of their ``h``.
        """
        if kind[0] not in self._bottom:
            if kind[0] == "u":
                h = 0.5 * (self.h[:, :-1] + self.h[:, 1:])
            elif kind[0] == "v":
                h = 0.5 * (self.h[:-1] + self.h[1:])
            else:
                h = self.h
            self._bottom[kind[0]] = h
        return self._bottom[kind[0]]

    def dims(self, kind: str) -> tuple[str, ...]:
        """Return the dimensions a ``kind`` of variable is transposed to (no time)."""
        horizontal = {
            "r": ("eta_rho", "xi_rho"),
            "u": ("eta_rho", "xi_u"),
            "v": ("eta_v", "xi_rho"),
        }[kind[0]]
        return (self.s_dim, *horizontal) if kind.endswith("3") else horizontal

    def ocean(self, kind: str) -> np.ndarray:
        """Return the ocean mask on a variable's own points (u/v: both sides wet)."""
        if kind[0] == "u":
            return self.mask[:, :-1] & self.mask[:, 1:]
        if kind[0] == "v":
            return self.mask[:-1] & self.mask[1:]
        return self.mask


def _open_run(ds, meta: dict) -> _Run:
    """Read what a health pass needs off the standardized Dataset ``ds``."""
    from ocean_metrics import roms

    if ds.attrs.get("ocean_metrics_model") != "roms":
        raise ValueError(
            "health works on ROMS model output; this source is not a ROMS run "
            f"(ocean_metrics_model={ds.attrs.get('ocean_metrics_model')!r})."
        )
    tdim = meta.get("time_dim", "time")
    s_dim = meta.get("vertical", {}).get("s_dim", _S_DIM)
    if tdim not in ds.dims:
        raise ValueError(f"health needs a time axis ({tdim!r}); this source has none.")
    missing = [
        n
        for n in ("mask_rho", "h", "lon", "lat", "cell_area", "z_rho")
        if n not in ds.coords
    ]
    if missing:
        raise ValueError(
            f"health needs the grid fields {missing}, which the source's grid does not "
            "give (a grid file with pm/pn, h, mask_rho and lon/lat)."
        )
    reverse = {std: nat for nat, std in (meta.get("standard_names") or {}).items()}
    layouts = {
        (s_dim, "eta_rho", "xi_rho"): "rho3",
        ("eta_rho", "xi_rho"): "rho2",
        (s_dim, "eta_rho", "xi_u"): "u3",
        ("eta_rho", "xi_u"): "u2",
        (s_dim, "eta_v", "xi_rho"): "v3",
        ("eta_v", "xi_rho"): "v2",
    }
    standard: dict[str, str] = {}
    kinds: dict[str, str] = {}
    for name, da in ds.data_vars.items():
        native = reverse.get(str(name), str(name))
        if native in _SKIP or tdim not in da.dims:
            continue
        for dims, kind in layouts.items():
            if set(da.dims) == {tdim, *dims}:
                standard[native], kinds[native] = str(name), kind
    if not kinds:
        raise ValueError("health found no 2-D or 3-D variable on rho, u or v points.")
    hc, vtransform = roms._vertical_params(ds, meta)
    zeta_name = next((n for n in roms.FREE_SURFACE_NAMES if n in ds.variables), None)
    interfaces = all(n in ds.variables for n in ("sigma_w", "Cs_w"))
    return _Run(
        ds=ds,
        meta=meta,
        tdim=tdim,
        s_dim=s_dim,
        standard=dict(sorted(standard.items())),
        kinds=kinds,
        mask=np.asarray(ds["mask_rho"].values == 1),
        lon=np.asarray(ds["lon"].values, dtype=float),
        lat=np.asarray(ds["lat"].values, dtype=float),
        h=np.asarray(ds["h"].values, dtype=float),
        area=np.asarray(ds["cell_area"].values, dtype=float),
        hc=hc,
        vtransform=vtransform,
        sigma_r=np.asarray(ds["sigma_r"].values, dtype=float),
        cs_r=np.asarray(ds["Cs_r"].values, dtype=float),
        sigma_w=np.asarray(ds["sigma_w"].values, dtype=float) if interfaces else None,
        cs_w=np.asarray(ds["Cs_w"].values, dtype=float) if interfaces else None,
        zeta_name=zeta_name,
    )


def _window_end(end) -> tuple[pd.Timestamp, str]:
    """Return the time a window's ``max`` ends at, and its ``searchsorted`` side.

    A ``max`` without a time of day includes that whole day: it ends before the next
    midnight (``"left"``). Any other ``max`` is the last time kept (``"right"``).
    """
    if ":" in str(end):
        return pd.Timestamp(end), "right"
    return pd.Timestamp(end) + pd.Timedelta(days=1), "left"


def _positions(times: pd.DatetimeIndex, time) -> range:
    """Return the positions of ``times`` a ``time=`` selection keeps, in order.

    ``None`` keeps every step, ``"latest"`` the last one, a ``{"min": ..., "max": ...}``
    dict the steps from ``min`` to ``max`` inclusive (either key optional; a date-only
    ``max`` includes that whole day). Slices, never an integer list: that is a dask
    ``take`` over the whole record.
    """
    n = len(times)
    if time is None:
        lo, hi = 0, n
    elif isinstance(time, str) and time == "latest":
        lo, hi = n - 1, n
    elif isinstance(time, dict) and set(time) <= {"min", "max"}:
        lo, hi = 0, n
        if time.get("min") is not None:
            lo = int(times.searchsorted(pd.Timestamp(time["min"]), side="left"))
            # before max is read: a window past the record is not yet due however it
            # ends. Not by position: files read in path order can be out of time order
            if n and pd.Timestamp(time["min"]) > times.max():
                raise NotDueError(
                    f"health time={time!r} selects none of the {n} steps of the run: "
                    f"the last record is at {times.max().isoformat()}, and the window "
                    f"waits for one from {time['min']} on."
                )
        if time.get("max") is not None:
            top, side = _window_end(time["max"])
            hi = int(times.searchsorted(top, side=side))
    else:
        raise ValueError(
            'health time= is None (every step), "latest", or a dict with "min" and/or '
            f'"max" dates, e.g. {{"min": "2011-01-01"}}; got {time!r}.'
        )
    if hi <= lo:
        raise ValueError(
            f"health time={time!r} selects none of the {n} steps of the run."
        )
    return range(lo, hi)


def _takes_later_steps(times: pd.DatetimeIndex, time) -> bool:
    """Whether a ``time=`` selection may keep a step after the last of ``times``.

    ``"latest"`` keeps one step, however many follow, and a window that ends before the
    last step keeps no later one. A window that ends at the last step counts as open: a
    suite page gives a window without a ``max`` the last step for one.
    """
    if not isinstance(time, dict):
        return time is None
    if time.get("max") is None:
        return True
    top, side = _window_end(time["max"])
    return top >= times.max() if side == "right" else top > times.max()


def _native_adjacent(
    source: str, name: str, tdim: str, times: pd.DatetimeIndex
) -> np.ndarray:
    """Return, per pair of neighboring ``times``, whether they are adjacent restarts.

    Under ``truncate_time`` the record is thinned, so two neighbors of the cut one may
    be months apart in the run: a step between them is the truncation's, not the
    model's. Adjacency is read off the source's full record, read with its truncation
    lifted for the moment.
    """
    from ocean_metrics import sources

    saved = sources._TRUNCATE.pop(name)
    try:
        full = sources.read(source)
    finally:
        sources._TRUNCATE[name] = saved
    where = np.asarray(full.indexes[tdim].get_indexer(times))
    return (where[1:] - where[:-1] == 1) & (where[:-1] >= 0)


# --------------------------------------------------------------------------------------
# One step


def _block_bytes(run: _Run) -> int:
    """Return the bytes one scan block holds at most.

    :data:`_BLOCK_BYTES`, or less where a block per thread (:func:`_workers`) would
    add up to more than the largest 3-D variable of a step: what the threads hold at
    once is then about one variable, whatever the number of threads.
    """
    largest = max(
        (
            run.ds[std].nbytes // run.ds.sizes[run.tdim]
            for name, std in run.standard.items()
            if run.kinds[name].endswith("3")
        ),
        default=_BLOCK_BYTES,
    )
    return max(1, min(_BLOCK_BYTES, largest // _workers()))


def _block_levels(run: _Run) -> int | None:
    """Return the levels of one scan block, or ``None`` for a source not read by dask.

    As many levels as fit in :func:`_block_bytes` of the largest 3-D variable, rounded
    down to whole storage chunks along the vertical (a compressed chunk split in two is
    read twice) and never fewer than one of them.
    """
    levels, stored = [], []
    for name, std in run.standard.items():
        if not run.kinds[name].endswith("3"):
            continue
        da = run.ds[std]
        if da.chunks is None:
            return None
        nz = da.sizes[run.s_dim]
        levels.append(da.dtype.itemsize * da.size // (da.sizes[run.tdim] * nz))
        stored.append(max(da.chunks[da.dims.index(run.s_dim)]))
    if not levels:
        return None
    base = math.lcm(*stored)
    return min(max(base, _block_bytes(run) // max(levels) // base * base), nz)


def _scan_dataset(source: str, run: _Run):
    """Return ``source`` reopened for the scan: a block of levels per dask chunk.

    The storage chunks a subchunked reference is opened at (a level by an eighth of
    the rows, say) make one task, and one small read, per sliver of every variable:
    ~600,000 tasks a step, most of the time spent ordering the graph and syncing the
    reads. A chunk of :func:`_block_levels` levels and every row and column is one
    read of all the storage chunks under it. The time axis keeps its stored chunks.
    ``run.ds`` itself is returned for a source without dask chunks, one already
    chunked like that, or one whose reader takes no ``chunks`` (with a warning).
    """
    from ocean_metrics import sources

    k = _block_levels(run)
    if k is None:
        return run.ds
    chunks = {d: -1 for d in ("eta_rho", "xi_rho", "eta_v", "xi_u") if d in run.ds.dims}
    chunks[run.s_dim] = k
    blocked = all(
        len(c) == 1 or (dim == run.s_dim and max(c) == k)
        for std in run.standard.values()
        if run.ds[std].chunks is not None
        for dim, c in zip(run.ds[std].dims, run.ds[std].chunks, strict=True)
        if dim != run.tdim
    )
    if blocked:
        return run.ds
    try:
        scan = sources.read(source, chunks=chunks)
    except (TypeError, ValueError) as err:
        warnings.warn(
            f"health could not reopen {source!r} in blocks of {k} levels ({err}); "
            "it is read at its stored chunks instead, which is much slower.",
            stacklevel=3,
        )
        return run.ds
    if scan.sizes.get(run.tdim) != run.ds.sizes[run.tdim]:
        raise RuntimeError(  # the same source, opened twice: cannot happen
            f"health: {source!r} reopened with {scan.sizes.get(run.tdim)} steps, not "
            f"{run.ds.sizes[run.tdim]}."
        )
    return scan


def _workers() -> int:
    """Return how many threads scan a step's blocks: dask's ``num_workers``.

    One under a synchronous dask scheduler, else ``num_workers`` from dask's config,
    else every core. Each holds a block (:func:`_block_bytes`) and its temporaries.
    """
    import dask

    if dask.config.get("scheduler", None) in ("sync", "synchronous", "single-threaded"):
        return 1
    return int(dask.config.get("num_workers", None) or os.cpu_count() or 1)


def _geometry(run: _Run, zeta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the step's cell volumes (m3) and the same, zero above :data:`_DEEP_M`.

    Volumes come from the layer thickness between each cell's own interfaces (the
    transform of :func:`ocean_metrics.roms._s_to_z` on ``sigma_w``/``Cs_w``, with the
    step's free surface) times the cell area, zero where the cell is land; a source
    without interfaces estimates the thickness from the level centres
    (:func:`ocean_metrics.vertical._roms_thickness`, which warns). Depth is that of the
    cell centre, below the moving surface. Both are ``(s_rho, eta_rho, xi_rho)``
    numpy arrays.
    """
    import xarray as xr

    from ocean_metrics import roms, vertical

    def z(sigma, cs):
        return roms._s_to_z(sigma, cs, run.h, zeta, run.hc, run.vtransform)

    nz = len(run.sigma_r)
    if run.sigma_w is None or run.cs_w is None:
        depth = -z(run.sigma_r[:, None, None], run.cs_r[:, None, None])
        frame = xr.DataArray(depth, dims=run.dims("rho3"))
        volume = np.array(vertical._roms_thickness(xr.Dataset(), frame, run.s_dim))
    else:
        # a level at a time: a large grid's full 3-D temporary is over a gigabyte
        volume = np.empty((nz, *run.mask.shape))
        below = z(run.sigma_w[0], run.cs_w[0])
        for k in range(nz):
            above = z(run.sigma_w[k + 1], run.cs_w[k + 1])
            np.subtract(above, below, out=volume[k])
            below = above
    deep = np.empty_like(volume)
    for k in range(nz):
        level = volume[k]
        level *= run.area
        level[~(run.mask & np.isfinite(level))] = 0.0
        is_deep = -z(run.sigma_r[k], run.cs_r[k]) > _DEEP_M
        np.copyto(deep[k], np.where(is_deep, level, 0.0))
    return volume, deep


def _surface(da):
    """Return the top level of a 3-D variable (``s_rho`` is bottom-up), or a 2-D one."""
    return da.isel({da.dims[0]: -1}) if da.ndim == 3 else da


def _zeta(run: _Run, step) -> np.ndarray:
    """Return the step's free surface, zeros when the run has none."""
    if not run.zeta_name:
        return np.zeros(run.mask.shape, dtype="float32")
    return np.asarray(step[run.zeta_name].values)


def _load_sample(run: _Run, step) -> tuple[np.ndarray, dict]:
    """Read the step's free surface and every scanned variable's surface level.

    The cheap content sample the cache key hashes, read from the source at its stored
    chunks (a block of the scan would read many levels for the one). Returns
    ``(zeta, surfaces)``; ``zeta`` is zeros when the run has no free surface.
    """
    import dask

    zeta = (
        step[run.zeta_name].data
        if run.zeta_name
        else np.zeros(run.mask.shape, dtype="float32")
    )
    top = {
        name: _surface(step[std].transpose(*run.dims(run.kinds[name]))).data
        for name, std in run.standard.items()
    }
    zeta, top = dask.compute(zeta, top)
    return np.asarray(zeta), {k: np.asarray(v) for k, v in top.items()}


def _step_key(
    source: str, fingerprint: str, stamp: pd.Timestamp, sample, rules: str = ""
) -> str:
    """Return one step's cache key: version, definition, time, content and rules.

    ``rules`` is the limits' fingerprint of the scanned variables
    (:meth:`ocean_metrics.limits.Limits.fingerprint`): the counts a step holds depend
    on the rules they were counted against.
    """
    zeta, top = sample
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(zeta).tobytes())
    for name in sorted(top):
        h.update(name.encode())
        h.update(np.ascontiguousarray(top[name]).tobytes())
    payload = json.dumps(
        {
            "v": HEALTH_VERSION,
            "source": source,
            "definition": fingerprint,
            "time": stamp.isoformat(),
            "sample": h.hexdigest(),
            "rules": rules,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _layer_bound(run: _Run, zeta: np.ndarray) -> np.ndarray:
    """Return how deep a boundary layer may reach at each rho point, in m.

    KPP bounds a column's ``hbls`` and ``hbbl`` by its water depth ``h + zeta``, then
    smooths them with their eight neighbors (ucla-roms' ``lmd_kpp_smooth_hbl.h``, with
    no bound after), so a shallow cell beside deeper water may hold a layer deeper than
    itself. The bound is the deepest water column of the cell and its ocean neighbors,
    with :data:`_LAYER_SLACK`; ``zeta`` is the step's free surface. A cell of the
    domain's outer ring is given its inward neighbor's value (``lmd_kpp_tile.h``), so
    it takes that neighbor's bound too.
    """
    depth = np.where(run.mask, run.h + np.nan_to_num(zeta), -np.inf)
    padded = np.pad(depth, 1, constant_values=-np.inf)
    deepest = depth.copy()
    ny, nx = depth.shape
    for di in range(3):
        for dj in range(3):
            np.maximum(deepest, padded[di : di + ny, dj : dj + nx], out=deepest)
    if ny > 1:  # rows first, so a corner takes its diagonal neighbor's through both
        np.maximum(deepest[0], deepest[1], out=deepest[0])
        np.maximum(deepest[-1], deepest[-2], out=deepest[-1])
    if nx > 1:
        np.maximum(deepest[:, 0], deepest[:, 1], out=deepest[:, 0])
        np.maximum(deepest[:, -1], deepest[:, -2], out=deepest[:, -1])
    return deepest * (1.0 + _LAYER_SLACK)


def _layer_bad(x, bound):
    """Return the boolean of the boundary-layer depths ``x`` outside 0 to ``bound``.

    ``bound`` is :func:`_layer_bound`'s, broadcastable against ``x``. NaN is neither in
    nor out here: the caller counts it apart.
    """
    return (x < 0) | (x > bound)


def _rules_of(limits: Limits, name: str) -> list[tuple[str, Rule]]:
    """Return the ``(level, rule)`` pairs the scan counts for variable ``name``.

    The boundary-layer depths have a bound of their own (:func:`_layer_bad`) and no
    rules in the limits.
    """
    if name in _LAYER_DEPTHS:
        return []
    return limits.range_for(name)[1].rules()


def _mid_lon(a: float, b: float) -> float:
    """Return the longitude halfway between ``a`` and ``b``, whichever way round."""
    return a + 0.5 * ((b - a + 180.0) % 360.0 - 180.0)


def _locate(run: _Run, zeta: np.ndarray, kind: str, index: tuple) -> tuple:
    """Return ``(lon, lat, depth)`` of the cell at ``index`` of a ``kind`` variable.

    A u or v point sits between two rho points: its longitude, latitude and depth are
    theirs, averaged. Depth is metres below the surface, positive down, 0 for a 2-D one.
    """
    from ocean_metrics import roms

    e, x = index[-2:]
    pairs = {"r": [(e, x)], "u": [(e, x), (e, x + 1)], "v": [(e, x), (e + 1, x)]}[
        kind[0]
    ]
    lon = _mid_lon(run.lon[pairs[0]], run.lon[pairs[-1]])
    lat = 0.5 * (run.lat[pairs[0]] + run.lat[pairs[-1]])
    depth = 0.0
    if kind.endswith("3"):
        k = index[0]
        z = [
            float(
                roms._s_to_z(
                    run.sigma_r[k],
                    run.cs_r[k],
                    run.h[p],
                    np.nan_to_num(zeta[p]),
                    run.hc,
                    run.vtransform,
                )
            )
            for p in pairs
        ]
        depth = -float(np.mean(z))
    return float(lon), float(lat), depth


def _units(run: _Run) -> list[tuple[str, ...]]:
    """Return the scanned variables in groups whose blocks are read together.

    ``u`` with ``v`` (kinetic energy needs both), a tracer with its ``_ALT_CO2`` twin
    (the CDR difference; pH has a twin too, but a difference of pH is not an amount),
    every other variable alone.
    """
    units: list[tuple[str, ...]] = []
    taken: set[str] = set()
    ke = run.kinds.get("u") == "u3" and run.kinds.get("v") == "v3"
    for name in run.standard:
        if name in taken:
            continue
        alt = f"{name}_ALT_CO2"
        if ke and name in ("u", "v"):
            unit: tuple[str, ...] = ("u", "v")
        elif (
            run.kinds[name] == "rho3"
            and run.kinds.get(alt) == "rho3"
            and alt not in taken
            and not is_ph(name)
        ):
            unit = (name, alt)
        else:
            unit = (name,)
        units.append(unit)
        taken.update(unit)
    return units


def _level_blocks(run: _Run, step, name: str) -> list[slice | None]:
    """Return the blocks of levels ``name`` is read in; ``[None]`` for a 2-D variable.

    The dask chunks along the vertical (a block of :func:`_scan_dataset`), merged up to
    :func:`_block_bytes` where they are smaller (a source read at its stored chunks).
    """
    if not run.kinds[name].endswith("3"):
        return [None]
    da = step[run.standard[name]]
    nz = da.sizes[run.s_dim]
    level = da.dtype.itemsize * da.size // nz
    most = max(1, _block_bytes(run) // max(level, 1))
    chunks = da.chunks[da.dims.index(run.s_dim)] if da.chunks else (1,) * nz
    blocks, start, end = [], 0, 0
    for c in chunks:
        if end > start and end + c - start > most:
            blocks.append(slice(start, end))
            start = end
        end += c
    blocks.append(slice(start, end))
    return blocks


def _read(run: _Run, step, name: str, levels: slice | None) -> np.ndarray:
    """Read ``levels`` of the variable ``name`` at one step, as a numpy array.

    One small compute on the calling thread: a block of the scan is one dask chunk.
    """
    da = step[run.standard[name]].transpose(*run.dims(run.kinds[name]))
    if levels is not None:
        da = da.isel({run.s_dim: levels})
    data = da.data
    if hasattr(data, "compute"):
        data = data.compute(scheduler="sync")
    return np.asarray(data)


def _block_stats(
    name: str,
    x: np.ndarray,
    ok: np.ndarray,
    h: np.ndarray | None,
    offset: int,
    geometry: tuple[np.ndarray, np.ndarray] | None,
    rules: list[tuple[str, Rule]],
    missing: float | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Return one block's statistics of variable ``name``, and its finite-ocean mask.

    ``x`` is the block (levels ``offset`` on, for a 3-D one), ``ok`` the ocean mask of
    its points, ``h`` the bottom depth on them (``None`` where no rule needs it), or for
    a boundary-layer depth its bound (:func:`_layer_bound`);
    ``geometry`` is the block's ``(volume, deep volume)`` for a 3-D rho variable,
    whose volume integrals are then kept too. ``rules`` are the variable's
    ``(level, rule)`` pairs, counted into ``"rules"``
    (:func:`ocean_metrics.limits.count_cells`). A cell holding ``missing`` (the
    variable's ``missing_value``) is in ``n_missing`` (``n_missing_inside`` off the
    domain's edge ring, of ``n_ocean_inside`` ocean cells there) and in no other
    statistic. Minimum and maximum carry their index in the whole variable.
    """
    fin, unset = computed_cells(x, ok, missing)
    n_ok = int(ok.sum()) * (x.size // ok.size)
    n_fin = int(np.count_nonzero(fin))
    n_nan = int(np.count_nonzero(np.isnan(x) & ok)) if n_fin < n_ok else 0
    xs = np.where(fin, x, 0.0).astype(np.float64, copy=False).reshape(-1)
    if name in _LAYER_DEPTHS:
        counts, n_bad = (
            np.zeros((0, 2), dtype=np.int64),
            int(np.count_nonzero(fin & _layer_bad(x, h))),
        )
    else:
        counts, n_bad = count_cells(rules, x, fin, h)
    p: dict[str, Any] = {
        "n_fin": n_fin,
        "n_nan": n_nan,
        "n_inf": n_ok - n_fin - n_nan - unset.n,
        "n_missing": unset.n,
        "n_missing_inside": unset.n_inside,
        "n_ocean_inside": unset.n_ocean_inside,
        "n_neg": int(np.count_nonzero(xs < 0)),
        "n_bad": n_bad,
        "rules": counts,
        "n_nonzero": int(np.count_nonzero(xs)),
        "total": float(xs.sum()),
        "sumsq": float(xs @ xs),
    }
    for which, fill, pick in (("min", np.inf, np.argmin), ("max", -np.inf, np.argmax)):
        masked = np.where(fin, x, fill)
        flat = int(pick(masked))
        index = np.unravel_index(flat, x.shape)
        p[which] = float(masked.flat[flat])
        p[f"i{which}"] = (int(index[0]) + offset, *map(int, index[1:]))
        del masked
    if geometry is not None:
        volume, deep = (g.reshape(-1) for g in geometry)
        p["value"] = float(xs @ volume)
        if name in _DEEP_MEANS:
            p["deep"] = float(xs @ deep)
        if name == "O2":
            for limit in _HYPOXIC:
                low = (fin & (x < limit)).reshape(-1)
                p[f"o2_{limit:g}"] = float(volume[low].sum())
    return p, fin


def _to_rho(x: np.ndarray, axis: int) -> np.ndarray:
    """Average a staggered velocity onto rho points along ``axis``.

    The numpy twin of :func:`ocean_metrics.roms._average_to_rho`: an interior point is
    the mean of the two values either side, an edge point takes the nearest one.
    """
    x = np.moveaxis(x, axis, -1)
    out = np.empty((*x.shape[:-1], x.shape[-1] + 1), dtype=x.dtype)
    out[..., 1:-1] = 0.5 * (x[..., :-1] + x[..., 1:])
    out[..., 0], out[..., -1] = x[..., 0], x[..., -1]
    return np.moveaxis(out, -1, axis)


def _scan_block(
    run: _Run,
    step,
    unit: tuple[str, ...],
    levels: slice | None,
    geometry: tuple,
    layer: np.ndarray | None = None,
) -> tuple[dict[str, dict], dict[str, float]]:
    """Read and reduce one block of levels of the variables of ``unit``.

    ``layer`` is the step's :func:`_layer_bound`, for a boundary-layer depth.
    Returns ``(stats, extras)``: :func:`_block_stats` per variable, and the block's
    share of the kinetic energy (``u``, ``v``) or of the CDR difference (a tracer and
    its ``_ALT_CO2`` twin).
    """
    offset = levels.start if levels is not None else 0
    volume, deep = (g[levels] for g in geometry) if levels is not None else (None,) * 2
    stats, kept = {}, {}
    for name in unit:
        kind = run.kinds[name]
        x = _read(run, step, name, levels)
        geom = (volume, deep) if kind == "rho3" else None
        rules = run.rules.get(name, [])
        # a boundary-layer depth's bound; else the bottom depth, if a where: needs it
        if name in _LAYER_DEPTHS:
            h = layer
        elif any(r.where is not None for _, r in rules):
            h = run.bottom(kind)
        else:
            h = None
        stats[name], fin = _block_stats(
            name, x, run.ocean(kind), h, offset, geom, rules, run.missing.get(name)
        )
        if len(unit) > 1:
            kept[name] = (x, fin)
        del x, fin
    extras: dict[str, float] = {}
    if unit == ("u", "v"):
        # a wall carries no flow: land (and non-finite) points are zeroed before the
        # average to rho, so whatever a land point holds never reaches the cell beside
        u, v = (
            _to_rho(np.where(fin, x, 0.0), axis)
            for (x, fin), axis in ((kept["u"], -1), (kept["v"], -2))
        )
        speed2 = u * u + v * v
        del u, v
        wet = np.where(run.mask & np.isfinite(speed2), speed2, 0.0)
        extras["KE"] = 0.5 * float(wet.reshape(-1) @ volume.reshape(-1))
    elif len(unit) == 2:
        (x, fin), (x_alt, fin_alt) = kept[unit[0]], kept[unit[1]]
        both = fin & fin_alt
        diff = np.where(both, x - x_alt, 0.0).astype(np.float64, copy=False)
        extras[f"cdr_{unit[0]}"] = float(diff.reshape(-1) @ volume.reshape(-1))
    return stats, extras


def _combine(parts: list[dict]) -> dict:
    """Return one variable's statistics from its blocks', given in block order.

    Counts and sums add up (the per-rule counts element-wise); the minimum and maximum keep the first block's on a tie,
    so the location is the first in the whole variable, as one ``argmin`` would give.
    """
    out = dict(parts[0])
    for p in parts[1:]:
        for k, v in p.items():
            if k not in ("min", "max", "imin", "imax"):
                out[k] = out[k] + v  # a new array for the per-rule counts
        if p["min"] < out["min"]:
            out["min"], out["imin"] = p["min"], p["imin"]
        if p["max"] > out["max"]:
            out["max"], out["imax"] = p["max"], p["imax"]
    return out


def _scan_step(run: _Run, step, stamp: pd.Timestamp, zeta: np.ndarray) -> pd.DataFrame:
    """Return one step's statistics: a row per scanned variable, then derived rows.

    ``step`` is the step of :func:`_scan_dataset`'s source; each block of levels of
    each variable is read once and reduced in numpy, by :func:`_workers` threads in
    variable order, so what is in memory at a time is the geometry and about one
    variable. Only candidate pairs of copies are read a second time.
    """
    geometry = _geometry(run, zeta)
    layer = (
        _layer_bound(run, zeta)
        if any(name in _LAYER_DEPTHS for name in run.standard)
        else None
    )
    nz = run.ds.sizes[run.s_dim]
    jobs = [
        (unit, levels)
        for unit in _units(run)
        for levels in _level_blocks(run, step, unit[0])
    ]

    def scan(job):
        return _scan_block(run, step, *job, geometry, layer)

    # a store chunked a whole variable at a time cannot be read in smaller blocks:
    # fewer threads then, so that they still hold about one variable between them
    largest = max(
        step[run.standard[unit[0]]].isel({run.s_dim: levels}).nbytes
        if levels is not None
        else step[run.standard[unit[0]]].nbytes
        for unit, levels in jobs
    )
    room = max(_BLOCK_BYTES, _block_bytes(run) * _workers())
    workers = min(_workers(), len(jobs), max(1, room // max(largest, 1)))
    if workers > 1:
        with ThreadPoolExecutor(workers, thread_name_prefix="health") as pool:
            results = list(pool.map(scan, jobs))
    else:
        results = [scan(job) for job in jobs]
    parts: dict[str, list[dict]] = {}
    sums: dict[str, float] = {}
    for stats, extras in results:
        for name, p in stats.items():
            parts.setdefault(name, []).append(p)
        for k, v in extras.items():
            sums[k] = sums.get(k, 0.0) + v
    got = {name: _combine(parts[name]) for name in run.standard}
    more: dict[str, float] = {"deep_volume": float(geometry[1].sum())}
    if "KE" in sums:
        more["KE"] = sums["KE"]
    more.update((f"cdr_{n}", sums[f"cdr_{n}"]) for n in run.kinds if f"cdr_{n}" in sums)
    geometry = None  # the step's volumes are not needed past here

    copies = _find_copies(run, step, got)
    rows = []
    for name, r in got.items():
        kind = run.kinds[name]
        n_ocean = int(run.ocean(kind).sum()) * (nz if kind.endswith("3") else 1)
        n_fin = int(r["n_fin"])
        row = dict.fromkeys(_COLUMNS, np.nan)
        row.update(
            time=stamp,
            variable=name,
            kind="3d" if kind.endswith("3") else "2d",
            n_ocean=n_ocean,
            n_nan=int(r["n_nan"]),
            n_inf=int(r["n_inf"]),
            n_missing=int(r["n_missing"]),
            n_missing_inside=int(r["n_missing_inside"]),
            n_ocean_inside=int(r["n_ocean_inside"]),
            n_neg=int(r["n_neg"]),
            n_bad=int(r["n_bad"]),
            pct_neg=100.0 * int(r["n_neg"]) / max(n_ocean, 1),
            pct_bad=100.0 * int(r["n_bad"]) / max(n_ocean, 1),
            all_zero=bool(n_fin and not int(r["n_nonzero"])),
            copy_of=copies.get(name, ""),
            total=float(r["total"]),
            sumsq=float(r["sumsq"]),
            rule_counts=json.dumps(np.asarray(r["rules"]).tolist()),
        )
        if n_fin:
            for which in ("min", "max"):
                lon, lat, z = _locate(run, zeta, kind, r[f"i{which}"])
                row.update(
                    {
                        which: float(r[which]),
                        f"{which}_lon": lon,
                        f"{which}_lat": lat,
                        f"{which}_depth": z,
                    }
                )
        if "value" in r:
            row["value"] = float(r["value"])
        rows.append(row)
    rows += _derived_rows(stamp, got, more)
    return pd.DataFrame(rows, columns=list(_COLUMNS))


def _find_copies(run: _Run, step, got: dict) -> dict[str, str]:
    """Return ``{variable: the earlier-named variable it equals at every ocean cell}``.

    Cheap first: only variables of one layout whose finite count, minimum, maximum and
    sum all agree are candidates, and only candidates are read again, a block at a
    time, to compare cell by cell. A field that is zero everywhere is not a copy of
    another zero field.
    """
    groups: dict[tuple, list[str]] = {}
    for name, r in got.items():
        if not int(r["n_nonzero"]):
            continue
        key = (
            run.kinds[name],
            int(r["n_fin"]),
            float(r["min"]),
            float(r["max"]),
            float(r["total"]),
        )
        groups.setdefault(key, []).append(name)
    copies: dict[str, str] = {}
    for names in groups.values():
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if b not in copies and _same(run, step, a, b):
                    copies[b] = a
    return copies


def _same(run: _Run, step, a: str, b: str) -> bool:
    """Return whether ``a`` and ``b`` agree wherever either is a finite ocean value."""
    ok = run.ocean(run.kinds[a])
    for levels in _level_blocks(run, step, a):
        xa, xb = _read(run, step, a, levels), _read(run, step, b, levels)
        either = (np.isfinite(xa) | np.isfinite(xb)) & ok
        if not np.all((xa == xb) | ~either):
            return False
    return True


def _derived_rows(stamp: pd.Timestamp, got: dict, more: dict) -> list[dict]:
    """Return a step's derived series (``kind="derived"``, the number in ``value``)."""
    values: dict[str, float] = {}
    if "KE" in more:
        values["KE"] = float(more["KE"])
    if "O2" in got and "o2_60" in got["O2"]:
        for limit in _HYPOXIC:
            values[f"O2_lt{limit:g}"] = float(got["O2"][f"o2_{limit:g}"])
    deep_volume = float(more["deep_volume"])
    for name in _DEEP_MEANS:
        if name in got and "deep" in got[name] and deep_volume > 0:
            values[f"deep_{name}"] = float(got[name]["deep"]) / deep_volume
    values.update({k: float(v) for k, v in more.items() if k.startswith("cdr_")})
    rows = []
    for name, value in values.items():
        row = dict.fromkeys(_COLUMNS, np.nan)
        row.update(
            time=stamp,
            variable=name,
            kind="derived",
            all_zero=False,
            copy_of="",
            value=value,
            rule_counts="",
        )
        rows.append(row)
    return rows


def _to_dataset(frame: pd.DataFrame):
    """Return a step table as the Dataset :mod:`ocean_metrics.cache` stores."""
    return frame.reset_index(drop=True).to_xarray()


def _from_dataset(ds) -> pd.DataFrame:
    """Return the step table :func:`_to_dataset` made, read back."""
    frame = ds.to_dataframe().reset_index(drop=True)
    frame["copy_of"] = frame["copy_of"].fillna("").astype(str)
    frame["rule_counts"] = frame["rule_counts"].fillna("").astype(str)
    frame["variable"] = frame["variable"].astype(str)
    frame["kind"] = frame["kind"].astype(str)
    return frame[list(_COLUMNS)]


# --------------------------------------------------------------------------------------
# The public entry point


def health(
    source: str,
    *,
    time=None,
    joins=None,
    cache: bool = True,
    limits: Limits | None = None,
) -> RunHealth:
    """Check a ROMS run's health: bounds, copies, inventories, drift and sudden steps.

    One streaming pass over the catalog entry ``source`` (read with
    :func:`ocean_metrics.read`, so a smoke run's truncation applies), one time step at a
    time; see the module docstring for what is recorded and how. Returns a
    :class:`RunHealth` to read as tables, problems or report figures.

    Parameters
    ----------
    source
        Catalog nickname of a ROMS run, typically its restart files.
    time
        Which steps to scan: ``None`` (all), ``"latest"``, or a ``{"min": "2011-01-01",
        "max": "2011-06-30"}`` dict, either key optional.
    joins
        Start dates of the run's job segments, if known. Only used to shade the segments
        on the inventory figures and to say a step falls "at a segment join".
    cache
        Keep each step's table in the ``health`` cache and reuse it (default). ``False``
        recomputes every step and stores nothing; so does a disabled cache.
    limits
        The :class:`~ocean_metrics.limits.Limits` that judge the run (or a limits file's
        path): the ``ranges`` every variable is counted against, and the ``checks``
        levels of the records. ``None`` is the shipped defaults
        (:func:`ocean_metrics.limits.load`). A cached restart is reused only for the
        rules it was counted against (their bounds and ``where``, for every variable:
        a restart is cached whole), and for the bottom depth and mask when a rule has
        a ``where`` or a boundary-layer depth is scanned.
    """
    from ocean_metrics import cache as _cache
    from ocean_metrics import catalog, sources

    limits = resolve(limits)
    ref = sources.resolve(source)
    ds = sources.read(source)
    run = _open_run(ds, ref.metadata)
    run.rules = {name: _rules_of(limits, name) for name in run.standard}
    # a boundary-layer depth is judged by no ranges entry: looking one up would mark a
    # site's entry for it as used, and run.log would stop listing it as judging nothing
    run.missing = {
        name: None if name in _LAYER_DEPTHS else limits.range_for(name)[1].missing_value
        for name in run.standard
    }
    rules_key = limits.fingerprint("ranges", list(run.standard))
    if any(n in _LAYER_DEPTHS for n in run.standard) or any(
        r.where is not None for rules in run.rules.values() for _, r in rules
    ):
        # a where: rule's counts, and a boundary-layer depth's, depend on the bottom
        # depth and the mask too, which the catalog's fingerprint does not see (a grid
        # corrected in place)
        grid = hashlib.sha256(np.ascontiguousarray(run.h).tobytes())
        grid.update(np.ascontiguousarray(run.mask).tobytes())
        bottom = grid.hexdigest()
        rules_key = f"{rules_key}:{bottom[:16]}"
    scan = None  # reopened in blocks only once a step is not in the cache
    times = run.ds.indexes[run.tdim]
    chosen = _positions(times, time)
    use_cache = bool(cache) and _cache.enabled()
    fingerprint = catalog.fingerprint(source) if use_cache else ""
    frames = []
    for i in chosen:
        step = run.ds.isel({run.tdim: i})
        stamp = pd.Timestamp(times[i])
        sample = key = None
        if use_cache:
            sample = _load_sample(run, step)
            key = _step_key(source, fingerprint, stamp, sample, rules_key)
            hit = _cache.load(key, kind="health")
            if hit is not None:
                frames.append(_from_dataset(hit))
                continue
        zeta = sample[0] if sample else _zeta(run, step)
        if scan is None:
            scan = _scan_dataset(source, run)
        frame = _scan_step(run, scan.isel({run.tdim: i}), stamp, zeta)
        if key is not None:
            _cache.save(key, _to_dataset(frame), kind="health")
        frames.append(frame)
    steps = pd.concat(frames, ignore_index=True)
    steps["time"] = pd.to_datetime(steps["time"]).astype("datetime64[ns]")
    test_mode = ref.name in sources._TRUNCATE
    adjacent = None
    if test_mode:
        stamps = pd.DatetimeIndex(sorted(steps["time"].unique()))
        adjacent = _native_adjacent(source, ref.name, run.tdim, stamps)
    return RunHealth(
        source,
        steps,
        joins=joins,
        test_mode=test_mode,
        adjacent=adjacent,
        limits=limits,
        growing=_takes_later_steps(times, time) and not test_mode,
    )


def _log_lines(path: str) -> Iterator[str]:
    """Yield a log's lines one at a time, split on newlines only, as grep does.

    A missing file raises, and so does one that is empty or blank: no lines is not
    "nothing found".
    """
    written = False
    with open(path, "rb") as lines:
        for raw in lines:
            written = written or bool(raw.strip())
            yield raw.decode("utf-8", errors="replace")
    if not written:
        raise ValueError(f"log {path!r} is empty")


def log_pattern(
    log: str | os.PathLike, patterns: Sequence[str], exclude: Sequence[str] = ()
) -> list[CheckRecord]:
    """Count the lines of a run's log that match a pattern, for a ``check:`` page.

    One record, ``health.log_pattern``: its value is the number of lines of the text
    file ``log`` that match any of ``patterns`` and none of ``exclude``, and its message
    quotes up to the first 5 of them. The limits file's ``checks`` entry for the id
    decides the level; with none, the record is ``unevaluated``. It is what
    ``grep -i -E "<patterns joined by |>" LOG | grep -v -i -E "<exclude>" | wc -l``
    prints, except that the regular expressions are Python's. Lines end at a newline
    only (a bare carriage return does not end one), and the file is read as UTF-8.

    Parameters
    ----------
    log
        Path of the log, a text file; read line by line, in bounded memory. A file that
        is missing, empty or blank raises, so the page is ``unevaluated``: no lines is
        not "no matches".
    patterns
        Regular expressions, matched anywhere in a line, case-insensitively. At least
        one.
    exclude
        Regular expressions; a line matching any of them is not counted.

    Returns
    -------
    list of CheckRecord
        The ``health.log_pattern`` record.
    """
    for what, given in (("patterns", patterns), ("exclude", exclude)):
        if isinstance(given, str) or not all(isinstance(p, str) for p in given):
            raise TypeError(
                f"{what} must be a list of regular expressions, not {given!r}"
            )
    if not patterns:
        raise ValueError("log_pattern needs at least one pattern to look for")
    path = os.fspath(log)
    flags = re.IGNORECASE
    match = re.compile("|".join(f"(?:{p})" for p in patterns), flags).search
    drop = (
        re.compile("|".join(f"(?:{p})" for p in exclude), flags).search
        if exclude
        else None
    )
    count = 0
    quoted: list[str] = []
    for line in _log_lines(path):
        if match(line) and not (drop and drop(line)):
            count += 1
            if len(quoted) < _LOG_QUOTED:
                quoted.append(line.rstrip("\r\n"))
    message = f"{count} log lines match {list(patterns)}"
    if exclude:
        message += f" and none of {list(exclude)}"
    if quoted:
        shown = "; ".join(repr(q) for q in quoted)
        more = f", the first {len(quoted)}" if count > len(quoted) else ""
        message += f"{more}: {shown}"
    return [
        CheckRecord(
            id="health.log_pattern",
            source=path,
            quantity="log",
            value=float(count),
            message=message,
        )
    ]


# --------------------------------------------------------------------------------------
# The result


def _day(t) -> str:
    """Return a time as ``YYYY-MM-DD``."""
    return pd.Timestamp(t).strftime("%Y-%m-%d")


def _lonlat(lon: float, lat: float) -> str:
    """``147.0W 12.5N``: longitude wrapped to -180..180, hemispheres for signs."""
    lon = (lon + 180.0) % 360.0 - 180.0  # 290E reads as 70W
    east_west, north_south = "E" if lon >= 0 else "W", "N" if lat >= 0 else "S"
    return f"{abs(lon):.1f}{east_west} {abs(lat):.1f}{north_south}"


def _pct(x: float) -> str:
    """Return a percentage to the digits that matter: ``0.31``, ``12``, ``0.0042``."""
    return format_value(x, 2)


def _signed(x: float) -> str:
    """Return a signed number: ``+5``, ``−1.1`` (a true minus sign), ``+inf``."""
    text = format_value(abs(x), 2)
    return f"{'−' if x < 0 else '+'}{text}"


def _name(variable: str) -> str:
    """Return the readable name of a scanned or derived variable."""
    if variable in _NAMES:
        return _NAMES[variable]
    if variable.endswith(_ALT) and variable != _ALT:
        return f"{_name(variable[: -len(_ALT)])} (ALT_CO2)"
    return variable


def _all_nan_steps(g: pd.DataFrame) -> int:
    """Return in how many of a variable's steps no ocean cell holds a valid value."""
    return int(((g["n_ocean"] > 0) & (g["n_nan"] >= g["n_ocean"])).sum())


def _not_computed_steps(g: pd.DataFrame, ocean: str = "n_ocean") -> int:
    """Return in how many of a variable's steps every ocean cell holds its missing_value.

    ``ocean`` is the column of ocean cells. NaN or Inf is not "not computed": it is
    judged as non-finite.
    """
    missing = g["n_missing"].fillna(0)
    return int(((g[ocean] > 0) & (missing >= g[ocean])).sum())


def _missing_inside(g: pd.DataFrame) -> tuple[float, Any]:
    """Return the worst share (%) of a variable's ocean cells off the domain's edge ring
    holding its missing_value, and the step row it is at (``None`` when none does).
    """
    inside = g["n_ocean_inside"].fillna(0)
    pct = 100.0 * g["n_missing_inside"].fillna(0) / inside.where(inside > 0)
    if not (pct > 0).any():
        return 0.0, None
    at = pct.idxmax()
    return float(pct[at]), g.loc[at]


def _not_computed_flag(
    g: pd.DataFrame, ocean: str = "n_ocean", masked: bool = True
) -> str:
    """Return the integrity table's flag for a variable's cells not computed, or ``""``.

    The steps with no computed cell, else the cells off the domain's edge ring that
    hold its missing_value; the edge ring alone, where MARBL never computes, is no flag.
    Without a land mask (``masked`` false) the cells off the ring may be land: no flag.
    """
    n, none = len(g), _not_computed_steps(g, ocean)
    if none:
        return "not computed" if none == n else f"not computed in {none}/{n}"
    inside = int(g["n_missing_inside"].fillna(0).max()) if masked else 0
    return f"not computed in {inside} cells off the edge" if inside else ""


def _not_computed_finding(
    prefix: str, variable: str, row, missing: float, step: str, when: str
) -> tuple[str, str, float]:
    """Return ``(check, message, value)`` for a variable with a ``missing_value``.

    ``prefix`` is the scan's (``"health"``, ``"inputs"``), ``row`` the variable's
    table row (``not_computed_steps``, ``n_steps``, ``n_missing``,
    ``pct_missing_inside``), ``step`` what a step is called and ``when`` the worst
    step, as text. A variable holding the value in every ocean cell of every step is
    ``never_computed`` (its value: the steps); any other is ``not_computed``, its value
    the worst share (%) of its ocean cells off the domain's edge ring holding it.
    """
    held = f"{format_value(missing)}, which its limits read as not computed"
    none, n = int(row.not_computed_steps), int(row.n_steps)
    if none == n:
        return (
            f"{prefix}.never_computed",
            f"{variable} is never computed: it holds {held}, in every ocean cell of "
            f"every {step}.",
            float(n),
        )
    pct = float(row.pct_missing_inside)
    if pct:
        message = (
            f"{variable} holds {held}, in {format_value(pct)}% of its ocean cells off "
            f"the domain's edge ring at worst ({when})"
        )
        if none:
            message += f", and in every ocean cell in {none} of {n} {step}s"
        message += "."
    elif row.n_missing:
        message = (
            f"{variable} is computed in every ocean cell off the domain's edge ring; "
            f"at most {int(row.n_missing)} cells on the ring hold {held}."
        )
    else:
        message = f"{variable} is computed in every ocean cell of every {step}."
    return f"{prefix}.not_computed", message, pct


class RunHealth:
    """The result of :func:`health`: per-step statistics, and what they say.

    Attributes
    ----------
    source
        The catalog nickname that was scanned.
    steps
        :class:`pandas.DataFrame`, one row per (time, variable): the counts of NaN/Inf,
        negative and out-of-bounds ocean cells and their percentages, the minimum and
        maximum with their longitude, latitude and depth, the all-zero flag, the
        variable it is an exact copy of (``copy_of``), the sum and sum of squares (to
        see a repeat of the previous restart), and ``value``: the volume integral of a
        3-D rho variable, or the number of a derived row (``kind == "derived"``: ``KE``,
        ``O2_lt60``, ``O2_lt20``, ``deep_<variable>``, ``cdr_<variable>``).
        ``n_bad`` counts the cells that break any report rule of the variable's
        limit; ``rule_counts`` is JSON text, ``"[[n_out, n_in], ...]"``, per rule of
        the limit (``info``, ``report``, ``stop``, in that order): the cells outside
        it, of the finite ocean cells it covers. Empty for a derived row.
    limits
        The :class:`~ocean_metrics.limits.Limits` the ranges and the check records are
        judged by (the shipped defaults when ``None`` is given).
    joins
        The job-segment start dates given to :func:`health`, as timestamps.
    test_mode
        Whether the source was read under ``truncate_time``; every figure then says so.
    growing
        Whether ``steps`` would gain the restarts the run writes next. Only then can a
        series too short to judge a step be marked as not yet due.
    """

    def __init__(
        self,
        source: str,
        steps: pd.DataFrame,
        *,
        joins=None,
        test_mode: bool = False,
        adjacent=None,
        limits: Limits | None = None,
        growing: bool = True,
    ) -> None:
        self.source = source
        self.steps = steps
        self.limits = resolve(limits)
        self.joins = sorted(pd.Timestamp(j) for j in (joins or ()))
        self.test_mode = test_mode
        self.growing = growing
        self._adjacent = adjacent  # per neighboring pair of steps; None = all adjacent
        self._problems: list[dict] | None = None
        self._checks: list[CheckRecord] | None = None
        self._jump_table: pd.DataFrame | None = None
        self._step_checked: list[str] = []
        self._step_ratio: dict[str, float] = {}
        self._range_cache: dict[str, dict] = {}

    def __repr__(self) -> str:
        t = self._times()
        span = f"{_day(t[0])} to {_day(t[-1])}" if len(t) else "no steps"
        return f"RunHealth({self.source!r}, {len(t)} steps, {span})"

    # ---- series ------------------------------------------------------------------

    def _times(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self.steps["time"].unique()))

    def _series(self, variable: str) -> pd.Series:
        """Return the ``value`` of ``variable`` through time (NaN where it has none)."""
        rows = self.steps[self.steps["variable"] == variable]
        return rows.set_index("time")["value"].sort_index()

    def _inventories(self) -> list[str]:
        """Return the 3-D variables that have an inventory, in scan order."""
        rows = self.steps[(self.steps["kind"] == "3d") & self.steps["value"].notna()]
        # A total of temperature, salinity or pH has no meaning as an amount (it
        # depends on where zero is); their deep means carry the drift instead.
        return [
            v
            for v in dict.fromkeys(rows["variable"])
            if v not in ("temp", "salt") and not is_ph(v)
        ]

    def _derived(self) -> list[str]:
        rows = self.steps[self.steps["kind"] == "derived"]
        return list(dict.fromkeys(rows["variable"]))

    def _pair_adjacent(self, times: pd.DatetimeIndex) -> np.ndarray:
        """Per neighboring pair of ``times``: are they adjacent restarts of the run."""
        if self._adjacent is None or len(self._adjacent) != len(times) - 1:
            return np.ones(max(len(times) - 1, 0), dtype=bool)
        return np.asarray(self._adjacent, dtype=bool)

    # ---- tables ------------------------------------------------------------------

    def table(self) -> pd.DataFrame:
        """Return the integrity table: a row per variable, its worst case over steps.

        Columns: ``variable``, the worst percentage of ocean cells negative
        (``worst_pct_neg``, ``worst_neg_time``) and out of bounds (``worst_pct_bad``,
        ``worst_bad_time``), the same at the latest step, the run-wide ``min`` and
        ``max`` with ``_lon``, ``_lat``, ``_depth`` and ``_time``, ``n_nonfinite`` (NaN
        plus Inf ocean cells at the worst step, at ``nonfinite_time``),
        ``all_nan_steps`` (steps in which not one ocean cell is valid, of ``n_steps``),
        ``n_missing`` (ocean cells holding the variable's ``missing_value`` at the
        worst step), ``not_computed_steps`` (steps where every ocean cell does),
        ``pct_missing_inside`` (the worst share of ocean cells off the domain's edge
        ring that do, at ``missing_inside_time``) and ``flags``.
        For a concentration the out-of-bounds cells *are* the negative ones, so
        ``worst_pct_bad`` is the one percentage to read.
        """
        rows = []
        latest = self.steps["time"].max()
        for variable, g in self.steps[self.steps["kind"] != "derived"].groupby(
            "variable", sort=False
        ):
            g = g.sort_values("time")
            last = g[g["time"] == latest]
            last = last.iloc[0] if len(last) else g.iloc[-1]
            neg, bad = g.loc[g["pct_neg"].idxmax()], g.loc[g["pct_bad"].idxmax()]
            row: dict[str, Any] = {
                "variable": variable,
                "worst_pct_neg": float(neg["pct_neg"]),
                "worst_neg_time": neg["time"],
                "worst_pct_bad": float(bad["pct_bad"]),
                "worst_bad_time": bad["time"],
                "latest_pct_neg": float(last["pct_neg"]),
                "latest_pct_bad": float(last["pct_bad"]),
            }
            for which in ("min", "max"):
                has = g[which].notna()
                if has.any():
                    pick = g.loc[
                        g[which][has].idxmin()
                        if which == "min"
                        else g[which][has].idxmax()
                    ]
                    row.update(
                        {
                            which: float(pick[which]),
                            f"{which}_lon": float(pick[f"{which}_lon"]),
                            f"{which}_lat": float(pick[f"{which}_lat"]),
                            f"{which}_depth": float(pick[f"{which}_depth"]),
                            f"{which}_time": pick["time"],
                        }
                    )
                else:
                    row.update(
                        {
                            f"{which}{k}": np.nan
                            for k in ("", "_lon", "_lat", "_depth", "_time")
                        }
                    )
            nonfinite = g["n_nan"] + g["n_inf"]
            row["n_nonfinite"] = int(nonfinite.max())
            row["nonfinite_time"] = g.loc[nonfinite.idxmax(), "time"]
            row["all_nan_steps"] = _all_nan_steps(g)
            row["n_missing"] = int(g["n_missing"].fillna(0).max())
            row["not_computed_steps"] = _not_computed_steps(g)
            pct, at = _missing_inside(g)
            row["pct_missing_inside"] = pct
            row["missing_inside_time"] = at["time"] if at is not None else pd.NaT
            row["n_steps"] = len(g)
            row["flags"] = self._flags(variable, g)
            rows.append(row)
        return pd.DataFrame(rows)

    def _repeats(self, variable: str) -> pd.Series:
        """Per step of ``variable`` (indexed by time): identical to the previous step.

        True where the count, minimum, maximum, sum and sum of squares of a non-zero
        field all equal the previous step's exactly -- the same restart written twice, a
        field the model no longer updates.
        """
        g = self.steps[self.steps["variable"] == variable].sort_values("time")
        g = g.set_index("time")
        keys = g[["min", "max", "total", "sumsq", "n_ocean"]]
        same = (keys == keys.shift()).all(axis=1) & ~g["all_zero"] & g["min"].notna()
        same.iloc[0:1] = False
        return same

    def _flags(self, variable: str, g: pd.DataFrame) -> str:
        n = len(g)
        flags = []
        nan = _all_nan_steps(g)
        if nan:
            flags.append("all NaN" if nan == n else f"all NaN in {nan}/{n}")
        computed = _not_computed_flag(g)
        if computed:
            flags.append(computed)
        zero = int(g["all_zero"].sum())
        if zero:
            flags.append("all zero" if zero == n else f"all zero in {zero}/{n}")
        copy = g[g["copy_of"] != ""]
        if len(copy):
            of = copy["copy_of"].iloc[0]
            flags.append(
                f"copy of {of}"
                if len(copy) == n
                else f"copy of {of} in {len(copy)}/{n}"
            )
        repeat = int(self._repeats(variable).sum())
        if repeat:
            flags.append(f"same as previous restart x{repeat}")
        return "; ".join(flags)

    def drift(self) -> pd.DataFrame:
        """Percent change per year of each inventory and deep mean, by a linear fit.

        Columns ``series`` (``"inventory"`` or ``"deep mean"``), ``variable``, ``label``
        and ``pct_per_year``: the slope of the fit through the steps over the absolute
        value of its mean, times 100. Empty when there are fewer than three steps or
        they span under a day.
        """
        rows = []
        names = [("inventory", v, v) for v in self._inventories()]
        names += [
            ("deep mean", f"deep_{v}", v)
            for v in _DEEP_MEANS
            if f"deep_{v}" in self._derived()
        ]
        for kind, variable, short in names:
            s = self._series(variable).dropna()
            if len(s) < 3:
                continue
            years = (s.index - s.index[0]) / pd.Timedelta(days=365.25)
            mean = float(np.mean(np.abs(s.values)))
            if years[-1] * 365.25 < 1 or mean == 0:
                continue
            slope = float(np.polyfit(np.asarray(years, dtype=float), s.values, 1)[0])
            label = f"{_name(short)} {kind}"
            rows.append(
                {
                    "series": kind,
                    "variable": variable,
                    "label": label,
                    "pct_per_year": 100.0 * slope / mean,
                }
            )
        out = pd.DataFrame(
            rows, columns=["series", "variable", "label", "pct_per_year"]
        )
        return out.reindex(out["pct_per_year"].abs().sort_values(ascending=False).index)

    def _jumps(self) -> pd.DataFrame:
        """Sudden steps of the inventory series, between adjacent steps.

        The living plankton pools are not looked at (see the module docstring). A step
        is flagged where the rate of change between two neighboring restarts
        exceeds the ``health.step`` limit's smallest ``above`` (:meth:`_step_factor`)
        times the series' median rate and the change is more than
        :data:`_JUMP_MIN_FRACTION` of its value. Columns ``time`` (the later
        step), ``previous``, ``variable``, ``change_pct``, ``ratio`` (inf if the series
        is otherwise flat) and ``at_join``.
        """
        if self._jump_table is None:
            self._jump_table = self._find_jumps()
        return self._jump_table

    def _step_names(self) -> list[str]:
        """Return the series looked at for sudden steps (not the living pools)."""
        return [
            *(v for v in self._inventories() if not _LIVING.fullmatch(v)),
            *(v for v in self._derived() if v in ("KE", "O2_lt60", "O2_lt20")),
        ]

    def _step_factor(self) -> float:
        """Return how many times the median rate a change is looked at as a step.

        The smallest ``above`` among the rules (every level) of the limits'
        ``health.step`` entry: a change under it is no step at any level.
        """
        entry = self.limits.check_for(_STEP_CHECK)
        above = (
            [r.above for _, r in entry.rules() if r.above is not None] if entry else []
        )
        if not above:
            raise ValueError(
                f"limits: checks: {_STEP_CHECK} needs a rule with above: (how many times "
                "the median rate of change a step is looked for at); the sudden-step "
                "check has no threshold without one"
            )
        return float(min(above))

    def _find_jumps(self) -> pd.DataFrame:
        factor = self._step_factor()
        self._step_ratio = {}
        times = self._times()
        adjacent = self._pair_adjacent(times)
        days = np.asarray((times[1:] - times[:-1]) / pd.Timedelta(days=1), dtype=float)
        usable = adjacent & (days > 0)
        rows = []
        # the series that had enough adjacent pairs to be judged (see checks())
        self._step_checked: list[str] = []
        if usable.sum() < _JUMP_MIN_PAIRS:
            return pd.DataFrame(
                columns=[
                    "time",
                    "previous",
                    "variable",
                    "change_pct",
                    "ratio",
                    "at_join",
                ]
            )
        for variable in self._step_names():
            v = self._series(variable).reindex(times).to_numpy(dtype=float)
            delta = v[1:] - v[:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = np.abs(delta) / days
            ok = usable & np.isfinite(rate)
            if ok.sum() < _JUMP_MIN_PAIRS:
                continue
            self._step_checked.append(variable)
            median = float(np.median(rate[ok]))
            largest = 0.0
            for j in np.flatnonzero(ok):
                big = abs(delta[j]) > _JUMP_MIN_FRACTION * abs(v[j])
                if big:
                    largest = max(largest, rate[j] / median if median > 0 else math.inf)
                if big and rate[j] > factor * median:
                    rows.append(
                        {
                            "time": times[j + 1],
                            "previous": times[j],
                            "variable": variable,
                            "change_pct": 100.0 * delta[j] / abs(v[j])
                            if v[j]
                            else np.inf,
                            "ratio": rate[j] / median if median > 0 else np.inf,
                            "at_join": any(
                                times[j] < t <= times[j + 1] for t in self.joins
                            ),
                        }
                    )
            self._step_ratio[variable] = largest
        return pd.DataFrame(
            rows,
            columns=["time", "previous", "variable", "change_pct", "ratio", "at_join"],
        )

    # ---- problems ----------------------------------------------------------------

    def problems(self) -> list[dict]:
        """Return what is wrong, most severe first, as JSON-safe dicts.

        Each has ``kind`` (``nonfinite``, ``all_nan``, ``negative``, ``out_of_bounds``,
        ``copy``, ``all_zero``, ``step`` or ``repeat``), ``variable``, a plain-words
        ``message`` and the numbers behind it (a ``step`` has one item per series, with
        the ``previous`` and ``time`` of its two restarts). A ``negative`` or
        ``out_of_bounds`` problem also has the ``level`` (``info``, ``report`` or
        ``stop``) of the limit's rule that applies, and ``worst_pct``: the share of the
        cells that rule covers which are outside it. A variable no rule of its limit
        applies to is in :meth:`table` only. The summary page groups these by kind.
        """
        if self._problems is None:
            found = [
                *self._bound_problems(),
                *self._copy_problems(),
                *self._step_problems(),
                *self._repeat_problems(),
            ]
            found.sort(
                key=lambda p: (_SEVERITY.index(p["kind"]), -p.get("magnitude", 0.0))
            )
            self._problems = found
        return self._problems

    def _range(self, variable: str) -> dict[str, Any]:
        """Return how ``variable`` fares against the ``ranges`` limit it is judged by.

        Reads the per-rule counts of the variable's steps. A rule *applies* when its
        worst share (percent of the cells it covers that are outside it, at the worst
        restart) is over its ``share_pct``; the level is the most severe level with an
        applying rule, else ``pass``. A dict with ``level``, ``entry`` and ``limit``
        (the limits entry, ``None`` for a boundary-layer depth), ``rule`` (the deciding
        rule: the applying one at that level with the largest worst share, ``None`` for
        a pass), ``worst_pct`` and its ``time``, ``latest_pct`` (the same rule at the
        latest restart), ``n_out`` and ``n_in`` (at the worst restart) and ``kind``
        (``"negative"`` for a rule of ``below: 0`` alone, else ``"out_of_bounds"``).
        A pass carries the variable's worst ``pct_bad`` instead. A variable whose steps
        carry no counts (a boundary-layer depth, a hand-made table) has no rules and
        passes; a table counted against other rules than these limits' is an error.
        """
        if variable in self._range_cache:
            return self._range_cache[variable]
        g = self.steps[self.steps["variable"] == variable].sort_values("time")
        entry, limit = (None, None)
        rules: list[tuple[str, Rule]] = []
        if variable not in _LAYER_DEPTHS:
            entry, limit = self.limits.range_for(variable)
            rules = limit.rules()
        counts = [
            json.loads(c) if isinstance(c, str) and c else []
            for c in (g["rule_counts"] if "rule_counts" in g else [])
        ]
        if not any(counts):
            rules = []
        elif any(c and len(c) != len(rules) for c in counts):
            raise ValueError(
                f"health: the steps of {variable!r} were counted against "
                f"{len({len(c) for c in counts if c})} different rule sets, not the "
                f"{len(rules)} rules of limits: ranges: {entry}; scan again with "
                "these limits"
            )
        bad = g.loc[g["pct_bad"].idxmax()] if len(g) else None
        out: dict[str, Any] = {
            "level": "pass",
            "entry": entry,
            "limit": limit,
            "rule": None,
            "kind": "out_of_bounds",
            "worst_pct": float(bad["pct_bad"]) if bad is not None else 0.0,
            "time": bad["time"] if bad is not None else None,
            "latest_pct": float(g["pct_bad"].iloc[-1]) if len(g) else 0.0,
            "n_out": 0,
            "n_in": 0,
        }
        if variable in _LAYER_DEPTHS:
            # no ranges: rule can say "deeper than the water around it": judged here
            layer = self.limits.check_for(_LAYER_CHECK)
            if layer is None:
                raise ValueError(
                    f"limits: checks: {_LAYER_CHECK} is missing: it judges the share of "
                    "cells where a boundary-layer depth is outside 0 to the water depth "
                    "around it"
                )
            out["level"] = layer.level(out["worst_pct"])
        if rules:
            v = limit.evaluate([c if c else [[0, 0]] * len(rules) for c in counts])
            if v.level != "pass":
                out.update(
                    level=v.level,
                    rule=v.rule,
                    worst_pct=v.share,
                    time=g["time"].iloc[v.step],
                    latest_pct=v.latest,
                    n_out=v.n_out,
                    n_in=v.n_in,
                    kind="negative" if v.negative else "out_of_bounds",
                )
        self._range_cache[variable] = out
        return out

    def _range_place(self, variable: str, ev: dict) -> dict[str, float]:
        """Return the ``lon``/``lat``/``depth`` of the extreme that is out of bounds.

        The minimum for a rule bounding below, the maximum for one bounding above, and
        for a two-sided rule whichever is outside it, at the restart the rule was worst.
        """
        g = self.steps[self.steps["variable"] == variable]
        row = g[g["time"] == ev["time"]]
        rule = ev["rule"]
        if not len(row) or rule is None:
            return {}
        row = row.iloc[0]
        if rule.below is not None and rule.above is not None:
            which = "min" if bool(rule.outside(row["min"])) else "max"
        else:
            which = "min" if rule.below is not None else "max"
        return {k: row[f"{which}_{k}"] for k in ("lon", "lat", "depth")}

    def _bound_problems(self) -> list[dict]:
        out = []
        for row in self.table().itertuples(index=False):
            variable = row.variable
            if row.all_nan_steps == row.n_steps:
                out.append(
                    {
                        "kind": "all_nan",
                        "variable": variable,
                        "message": f"{variable} is NaN in every ocean cell, always.",
                        "count": int(row.n_nonfinite),
                        "restarts": int(row.n_steps),
                        "n_restarts": int(row.n_steps),
                        "magnitude": float(row.n_nonfinite),
                    }
                )
                continue
            if row.n_nonfinite:
                out.append(
                    {
                        "kind": "nonfinite",
                        "variable": variable,
                        "message": (
                            f"{variable} has {row.n_nonfinite} NaN or Inf ocean "
                            f"cells at its worst restart ({_day(row.nonfinite_time)})."
                        ),
                        "count": int(row.n_nonfinite),
                        "time": _day(row.nonfinite_time),
                        "magnitude": float(row.n_nonfinite),
                    }
                )
            ev = self._range(variable)
            if ev["level"] == "pass":
                continue
            kind = ev["kind"]
            rule = ev["rule"]
            if kind == "negative":
                what = "negative"
                where = (
                    f" (lowest {format_value(row.min)} at "
                    f"{_lonlat(row.min_lon, row.min_lat)}, "
                    f"{_meters(row.min_depth)}, {_day(row.min_time)})"
                )
            else:
                what = "outside its physical bounds"
                where = f" (range {format_value(row.min)} to {format_value(row.max)})"
            say = (
                f"; {ev['level']} when {rule.text()}"
                if rule is not None
                else (
                    "; a boundary-layer depth must lie between 0 and the deepest water "
                    "column around it"
                )
            )
            out.append(
                {
                    "kind": kind,
                    "variable": variable,
                    "level": ev["level"],
                    "message": (
                        f"{variable} is {what} in {format_value(ev['worst_pct'])}% of "
                        f"the ocean cells it counts at worst ({_day(ev['time'])}) and "
                        f"{format_value(ev['latest_pct'])}% at the latest restart"
                        f"{where}{say}."
                    ),
                    "worst_pct": ev["worst_pct"],
                    "latest_pct": ev["latest_pct"],
                    "time": _day(ev["time"]),
                    # oxygen below zero is the one that matters most; it sorts first
                    "magnitude": ev["worst_pct"] + (1e6 if variable == "O2" else 0.0),
                }
            )
        return out

    def _copy_problems(self) -> list[dict]:
        out = []
        steps = self.steps[self.steps["kind"] != "derived"]
        n_steps = steps["time"].nunique()
        for variable, g in steps.groupby("variable", sort=False):
            copy = g[g["copy_of"] != ""]
            zero = g[g["all_zero"]]
            if len(copy):
                of = copy["copy_of"].iloc[0]
                span = (
                    "in every restart"
                    if len(copy) == n_steps
                    else f"in {len(copy)} of {n_steps} restarts"
                )
                out.append(
                    {
                        "kind": "copy",
                        "variable": variable,
                        "message": f"{variable} is identical to {of} {span}.",
                        "copy_of": of,
                        "restarts": len(copy),
                        "n_restarts": int(n_steps),
                        "magnitude": float(len(copy)),
                    }
                )
            if len(zero):
                span = (
                    "in every restart"
                    if len(zero) == n_steps
                    else f"in {len(zero)} of {n_steps} restarts"
                )
                out.append(
                    {
                        "kind": "all_zero",
                        "variable": variable,
                        "message": f"{variable} is zero everywhere {span}.",
                        "restarts": len(zero),
                        "n_restarts": int(n_steps),
                        "magnitude": float(len(zero)),
                    }
                )
        return out

    def _step_problems(self) -> list[dict]:
        out = []
        for row in self._jumps().itertuples(index=False):
            size = (
                "while it is otherwise flat"
                if np.isinf(row.ratio)
                else f"{format_value(row.ratio)} times the typical step"
            )
            out.append(
                {
                    "kind": "step",
                    "variable": row.variable,
                    "message": (
                        f"{row.variable} changed {_signed(row.change_pct)}% between "
                        f"{_day(row.previous)} and {_day(row.time)}, {size}"
                        f"{JOIN_NOTE if row.at_join else ''}."
                    ),
                    "previous": _day(row.previous),
                    "time": _day(row.time),
                    "change_pct": float(row.change_pct),
                    "ratio": None if np.isinf(row.ratio) else float(row.ratio),
                    "at_join": bool(row.at_join),
                    "magnitude": 1e3 if np.isinf(row.ratio) else float(row.ratio),
                }
            )
        return out

    def _repeat_problems(self) -> list[dict]:
        out = []
        names = [
            v for v in self.steps[self.steps["kind"] != "derived"]["variable"].unique()
        ]
        stuck = {v: self._repeats(v) for v in names}
        frame = pd.DataFrame(stuck)
        if frame.empty:
            return out
        share = frame.mean(axis=1)  # the fraction of variables repeating, per step
        whole = share[share >= 0.5]
        for when in whole.index:
            out.append(
                {
                    "kind": "repeat",
                    "variable": "(all)",
                    "message": (
                        f"The restart at {_day(when)} is identical to the previous "
                        f"one in {_pct(100 * share[when])}% of variables."
                    ),
                    "time": _day(when),
                    "share_pct": float(100 * share[when]),
                    "magnitude": float(share[when]) + 1.0,
                }
            )
        for variable, flags in stuck.items():
            part = flags[~flags.index.isin(whole.index)]
            if part.any():
                first = part[part].index[0]
                out.append(
                    {
                        "kind": "repeat",
                        "variable": variable,
                        "message": (
                            f"{variable} is identical to the previous restart in "
                            f"{part.sum()} restarts (first at {_day(first)})."
                        ),
                        "time": _day(first),
                        "restarts": int(part.sum()),
                        "magnitude": float(part.sum()),
                    }
                )
        return out

    # ---- check records ------------------------------------------------------------

    def checks(self) -> list[CheckRecord]:
        r"""Return what the scan judged, as :class:`~ocean_metrics.checks.CheckRecord`\ s.

        One record per :meth:`problems` entry, and a ``pass`` record for each check and
        variable that found nothing, so "checked and fine" is never confused with "not
        checked": ``health.nonfinite``, ``health.range``, ``health.copy``,
        ``health.all_zero`` and ``health.repeat`` for every scanned variable, and
        ``health.step`` for every series looked at for sudden steps. A series with too
        few adjacent restarts to judge a step is ``unevaluated``. A variable whose
        ``ranges`` entry has a ``missing_value`` also gets ``health.not_computed``: its
        value is the worst share (%) of its ocean cells off the domain's edge ring
        holding that value. One holding it in every ocean cell of every restart gets
        ``health.never_computed`` and ``health.nonfinite`` only, since nothing was
        computed to judge.

        Each record's ``value`` (a count, a share, a ratio) is judged by the limits'
        ``checks`` entry for its id (:func:`~ocean_metrics.checks.judge`), which is
        also its ``limit``. A ``health.range`` record is judged by the variable's
        ``ranges`` entry instead, its level that of the rule that applies (see
        :meth:`_range`): its value is that rule's worst share (percent of the cells it
        covers outside it), or for a pass the variable's worst ``pct_bad``. ``when`` is
        the window scanned; the worst step's time (and, for a range, the extreme's
        place) is in ``where``.
        """
        if self._checks is None:
            self._checks = self._make_checks()
        return list(self._checks)

    def _make_checks(self) -> list[CheckRecord]:
        t = self._times()
        when = None
        if len(t):
            when = _day(t[0]) if len(t) == 1 else f"{_day(t[0])}/{_day(t[-1])}"
        found: dict[tuple[str, str], list[dict]] = {}
        for p in self.problems():
            found.setdefault((_CHECK_OF_KIND[p["kind"]], p["variable"]), []).append(p)

        def record(check, variable, *, message, value=None, where=None, **more):
            return CheckRecord(
                id=check,
                source=self.source,
                quantity=variable,
                value=value,
                where=where or {},
                when=when,
                message=message,
                **more,
            )

        def judged(check, variable, **kw):
            return judge(record(check, variable, **kw), self.limits)

        def unevaluated(check, variable, message):
            return record(check, variable, message=message, level=UNEVALUATED)

        out: list[CheckRecord] = []
        for row in self.table().itertuples(index=False):
            v = row.variable
            ev = self._range(v)
            # one line in a message, however many the table cell takes
            bound = _bound_text(v, self.limits).replace("\n", "; ")
            passes = {
                "health.nonfinite": (0.0, f"{v} has no NaN or Inf ocean cells."),
                "health.range": (
                    ev["worst_pct"],
                    f"{v} is within its bounds ({bound}) in every ocean cell."
                    if not ev["worst_pct"]
                    else f"{v} is outside its bounds ({bound}) in "
                    f"{format_value(ev['worst_pct'])}% of ocean cells at worst, "
                    "under its report limit.",
                ),
                "health.copy": (0.0, f"{v} is not identical to another variable."),
                "health.all_zero": (0.0, f"{v} is nonzero in every restart."),
                "health.repeat": (
                    0.0,
                    f"{v} is never identical to the previous restart.",
                ),
            }
            no_value = row.all_nan_steps == row.n_steps
            never = not no_value and row.not_computed_steps == row.n_steps
            for check, (value, message) in passes.items():
                hits = found.pop((check, v), [])
                if no_value and check != "health.nonfinite":
                    # a field with no finite value cannot be judged
                    out.append(
                        unevaluated(
                            check, v, f"{v} has no finite value, so it was not checked."
                        )
                    )
                    continue
                if never and check != "health.nonfinite":
                    continue  # nothing computed to judge: health.never_computed says so
                if check == "health.range":
                    out.append(self._range_record(record, v, ev, hits, message))
                    continue
                for p in hits:
                    out.append(
                        judged(
                            check,
                            v,
                            message=p["message"],
                            value=_problem_value(p),
                            where={"time": p.get("time")},
                        )
                    )
                if not hits:
                    out.append(judged(check, v, message=message, value=value))
            missing = (
                None
                if v in _LAYER_DEPTHS
                else self.limits.range_for(v)[1].missing_value
            )
            if missing is not None:
                worst = row.missing_inside_time
                check, message, value = _not_computed_finding(
                    "health",
                    v,
                    row,
                    missing,
                    "restart",
                    _day(worst) if pd.notna(worst) else "",
                )
                out.append(judged(check, v, message=message, value=value))
        self._jumps()  # finds which series could be judged
        step_limit = self.limits.check_for(_STEP_CHECK)
        for v in self._step_names():
            hits = found.pop((_STEP_CHECK, v), [])
            for p in hits:
                kw: dict[str, Any] = {
                    "message": p["message"],
                    "value": p["ratio"],
                    "where": {"time": p["time"], "previous": p["previous"]},
                }
                if p["ratio"] is None:
                    # otherwise flat: an infinite ratio breaks every rule above its
                    # lowest, and an infinite number cannot be a record's value
                    kw.update(
                        level=step_limit.level(math.inf),
                        limit=self.limits.describe("checks", _STEP_CHECK),
                    )
                    out.append(record(_STEP_CHECK, v, **kw))
                else:
                    out.append(judged(_STEP_CHECK, v, **kw))
            if hits:
                continue
            if v in self._step_checked:
                out.append(
                    judged(
                        _STEP_CHECK,
                        v,
                        message=f"{v} has no sudden step between adjacent restarts.",
                        value=self._step_ratio.get(v, 0.0),
                    )
                )
            elif (
                self.growing
                and len(t) - 1 < _JUMP_MIN_PAIRS  # outside test mode every pair counts
                and np.isfinite(self._series(v).reindex(t).to_numpy(dtype=float)).all()
            ):
                restarts = f"{len(t)} restart{'' if len(t) == 1 else 's'}"
                out.append(
                    record(
                        _STEP_CHECK,
                        v,
                        message=f"{v} has {len(t) - 1} of the "
                        f"{_JUMP_MIN_PAIRS} pairs of adjacent restarts that a sudden "
                        f"step is judged from ({restarts}; {_JUMP_MIN_PAIRS + 1} are "
                        "needed).",
                        level=UNEVALUATED,
                        cause=NOT_DUE,
                    )
                )
            else:
                out.append(
                    unevaluated(
                        _STEP_CHECK,
                        v,
                        f"{v} has fewer than {_JUMP_MIN_PAIRS} pairs of adjacent "
                        "restarts with a value, too few to tell a sudden step "
                        "from its ordinary rate.",
                    )
                )
        # what is left: a whole restart repeated ("(all)")
        for (check, v), hits in found.items():
            for p in hits:
                out.append(
                    judged(
                        check,
                        v,
                        message=p["message"],
                        value=_problem_value(p),
                        where={"time": p.get("time")},
                    )
                )
        return out

    def _range_record(self, record, variable: str, ev: dict, hits, message: str):
        """Return the ``health.range`` record of ``variable``, judged by its ``ranges``."""
        limit = (
            self.limits.describe("ranges", ev["entry"])
            if ev["entry"] is not None
            else self.limits.describe("checks", _LAYER_CHECK)
        )
        if ev["level"] == "pass":
            return record(
                "health.range",
                variable,
                message=message,
                value=ev["worst_pct"],
                level="pass",
                limit=limit,
            )
        where = {"time": _day(ev["time"])}
        if ev["rule"] is not None:
            where.update(self._range_place(variable, ev))
        else:  # a boundary-layer depth: its deepest, not always the cell past its bound
            row = self.table().set_index("variable").loc[variable]
            where.update({k: row[f"max_{k}"] for k in ("lon", "lat", "depth")})
        return record(
            "health.range",
            variable,
            message=hits[0]["message"],
            value=ev["worst_pct"],
            where=where,
            level=ev["level"],
            limit=limit,
        )

    def extremes(self, variables: Sequence[str]) -> list[CheckRecord]:
        """Return the smallest and largest value of ``variables``, restart by restart.

        Two records per restart and variable, ``health.extremes.smallest`` and
        ``health.extremes.largest``, in the order of restart then variable, whether or
        not the values are within bounds. The cells are all the ocean cells of the
        variable's own grid (u and v: both rho neighbors ocean), at every level, the
        domain's outer ring included, that are finite and do not hold the variable's
        ``missing_value``. ``value`` is the number and ``where`` its ``lon``, ``lat``
        and ``depth`` (none for a 2-D variable); the smallest's message counts the
        cells below 0, not finite and holding the ``missing_value``. The level is
        ``info``, unless a ``checks:`` entry of the limits with the record's id judges
        the value. Where there is nothing to give, one ``health.extremes`` record is
        ``unevaluated``: with no cause for a variable with no such cell in the restart,
        with the cause ``fault`` for a name the scan does not have and for a derived
        series (``KE``), which has no value by cell. :meth:`checks` holds none of
        these records.
        """
        names = check_extremes(variables)
        derived = set(self.steps.loc[self.steps["kind"] == "derived", "variable"])
        rows = self.steps[self.steps["kind"] != "derived"]
        rows = rows.set_index(["time", "variable"])
        return [
            judge(record, self.limits)
            for t in self._times()
            for name in names
            for record in self._extremes_records(
                t,
                name,
                rows.loc[(t, name)] if (t, name) in rows.index else None,
                name in derived,
            )
        ]

    def _extremes_records(
        self, time: pd.Timestamp, variable: str, row, derived: bool
    ) -> list[CheckRecord]:
        """Return one restart's extremes records of ``variable``, from its ``steps`` row."""
        stamp = time.isoformat()
        record = functools.partial(
            CheckRecord, source=self.source, quantity=variable, when=stamp
        )
        unevaluated = functools.partial(record, id="health.extremes", level=UNEVALUATED)
        head = f"{variable} at {stamp}"
        if derived:
            why = "is a derived series, with no smallest or largest value by cell."
            return [unevaluated(cause=FAULT, message=f"{head} {why}")]
        if row is None:
            why = "the scan has no variable of that name"
            return [
                unevaluated(
                    cause=FAULT,
                    message=f"{head}: {why}, so it has no smallest or largest value.",
                )
            ]
        counts = (
            f"Ocean cells below 0: {int(row['n_neg'])}; not finite: "
            f"{int(row['n_nan']) + int(row['n_inf'])}"
        )
        if row["n_missing"]:
            counts += (
                "; holding its missing_value, and counted in neither: "
                f"{int(row['n_missing'])}"
            )
        if pd.isna(row["min"]):
            return [
                unevaluated(
                    message=f"{head} has no ocean cell with a finite value other than "
                    f"its missing_value, so it has no smallest or largest one. {counts}."
                )
            ]
        out = []
        for which, word, tail in (
            ("min", "smallest", f" {counts}."),
            ("max", "largest", ""),
        ):
            lon, lat = float(row[f"{which}_lon"]), float(row[f"{which}_lat"])
            where = {"lon": lon, "lat": lat}
            place = _lonlat(lon, lat)
            if row["kind"] != "2d":
                where["depth"] = float(row[f"{which}_depth"])
                place += f", {_meters(where['depth'])}"
            out.append(
                record(
                    id=f"health.extremes.{word}",
                    value=float(row[which]),
                    where=where,
                    level="info",
                    message=f"{head}: {word} {row[which]:.6g} at {place}.{tail}",
                )
            )
        return out

    # ---- figures -----------------------------------------------------------------

    def figures(self, draw: str) -> list[tuple[str, Any]]:
        """Draw one report page: ``(suffix, Figure)`` pairs, ``""`` then ``"-2"``, ...

        ``draw`` is one of :data:`HEALTH_DRAWS`: ``"summary"`` (problems and drift as
        text), ``"integrity"`` (a table per variable), ``"inventory"`` (series of every
        tracer inventory, kinetic energy, low-oxygen volumes, deep means and CDR
        differences) or ``"plankton"`` (each plankton group's carbon, chlorophyll,
        phosphorus and iron, and their ratios; empty for a run without them).
        """
        if draw not in HEALTH_DRAWS:
            raise ValueError(
                f"unknown health draw {draw!r}; choose from {list(HEALTH_DRAWS)}."
            )
        pages = getattr(self, f"_draw_{draw}")()
        return [("" if i == 0 else f"-{i + 1}", fig) for i, fig in enumerate(pages)]

    def _title(self, what: str) -> str:
        t = self._times()
        span = f"{len(t)} restart{'s' if len(t) != 1 else ''}"
        if len(t):
            span += (
                f", {_day(t[0])} to {_day(t[-1])}" if len(t) > 1 else f", {_day(t[0])}"
            )
        return f"Run health: {what}\n{self.source} ({span})"

    # ---- the summary page

    def _cdr_is_zero(self, variable: str) -> bool:
        """Return whether ``variable`` (``cdr_X``) is zero in every restart.

        Zero means within :data:`_CDR_ZERO` of the inventory of ``X`` itself: the
        rounding of subtracting two equal numbers, nothing a perturbation could be.
        """
        s = self._series(variable).dropna()
        if s.empty:
            return False
        base = self._series(variable[4:]).dropna()
        reference = float(base.abs().mean()) if len(base) else 0.0
        return float(s.abs().max()) <= _CDR_ZERO * reference

    def _summary_rows(self, cap: int, step_rows: int) -> list[tuple[str, str, str]]:
        """Return the summary table: ``(check, what was found, where/when)`` per kind.

        One row per kind of problem, left out when there is none. A list in a row shows
        at most ``cap`` items and says how many more the integrity table has; at most
        ``step_rows`` sudden-step dates get a row of their own.
        """
        problems = self.problems()
        rows: list[tuple[str, str, str]] = []

        def of(kind: str) -> list[dict]:
            return [p for p in problems if p["kind"] == kind]

        def listing(items: list[str], sep: str = ", ", more: str = "") -> str:
            text = sep.join(items[:cap])
            rest = len(items) - cap
            if rest > 0:
                text += f"{sep.rstrip()} +{rest} more {more or '(see integrity table)'}"
            return text

        def sticky(text: str) -> str:
            return text.replace(" ", "\u00a0")  # a name and its number wrap together

        def span(items: list[dict]) -> str:
            full = all(p["restarts"] == p["n_restarts"] for p in items)
            return "every restart" if full else "some restarts"

        def partial(p: dict) -> str:
            full = p["restarts"] == p["n_restarts"]
            return "" if full else f" ({p['restarts']}/{p['n_restarts']})"

        bad = sorted(of("nonfinite"), key=lambda p: -p["count"])
        if bad:
            top = bad[0]
            items = [sticky(f"{p['variable']} {format_value(p['count'])}") for p in bad]
            rows.append(
                (
                    "NaN / Inf",
                    (
                        f"{len(bad)} variable{'s' if len(bad) != 1 else ''}, worst "
                        f"cell count: {listing(items)}"
                    ),
                    f"worst {top['variable']}, {top['time']}",
                )
            )
        nan = of("all_nan")
        if nan:
            names = [sticky(p["variable"]) for p in nan]
            rows.append(
                (
                    "Entirely NaN",
                    f"no valid ocean cell at all: {listing(names)}",
                    span(nan),
                )
            )
        zero = of("all_zero")
        if zero:
            names = [sticky(p["variable"] + partial(p)) for p in zero]
            rows.append(("All zero", listing(names), span(zero)))

        neg = sorted(of("negative"), key=lambda p: -p["worst_pct"])
        if neg:
            table = self.table()
            # a tracer is what its limits judge as a concentration: never below zero
            n_tracers = sum(
                1
                for v in table["variable"]
                if v not in _LAYER_DEPTHS
                and any(
                    r.is_nonnegative() for _, r in self.limits.range_for(v)[1].rules()
                )
            )
            items = [sticky(f"{p['variable']} {_pct(p['worst_pct'])}%") for p in neg]
            still = sum(1 for p in neg if p["latest_pct"] > 0)
            rows.append(
                (
                    "Negative concentrations",
                    f"{len(neg)} of {n_tracers} tracers; worst {listing(items)}",
                    (
                        f"worst {neg[0]['variable']}, {neg[0]['time']}; "
                        + (
                            f"{still} still negative at the latest restart"
                            if still
                            else "none negative at the latest restart"
                        )
                    ),
                )
            )
        oob = sorted(of("out_of_bounds"), key=lambda p: -p["worst_pct"])
        if oob:
            items = [sticky(f"{p['variable']} {_pct(p['worst_pct'])}%") for p in oob]
            rows.append(
                (
                    "Outside physical bounds",
                    f"share of ocean cells at worst: {listing(items)}",
                    f"worst {oob[0]['variable']}, {oob[0]['time']}",
                )
            )
        copies = of("copy")
        if copies:
            items = [
                sticky(f"{p['variable']} = {p['copy_of']}{partial(p)}") for p in copies
            ]
            rows.append(("Exact copies", listing(items, "; "), span(copies)))
        rows += self._cdr_rows()
        rows += self._step_rows(of("step"), cap, step_rows)
        repeats = of("repeat")
        if repeats:
            items = [
                sticky(
                    f"{p['time']}: {_pct(p['share_pct'])}% of variables"
                    if p["variable"] == "(all)"
                    else f"{p['variable']} x{p['restarts']}"
                )
                for p in repeats
            ]
            rows.append(
                (
                    "Repeated restart",
                    f"identical to the previous restart: {listing(items)}",
                    "",
                )
            )
        drift = self.drift()
        # a living pool's drift is mostly spin-up biology, as for the steps
        drift = drift[~drift["variable"].map(lambda v: bool(_LIVING.fullmatch(v)))]
        if len(drift):
            items = []
            for r in drift.head(min(cap, 6)).itertuples(index=False):
                name = _name(r.variable[5:] if r.series == "deep mean" else r.variable)
                name = f"deep {name.lower()}" if r.series == "deep mean" else name
                items.append(sticky(f"{name} {_signed(r.pct_per_year)}"))
            rows.append(
                (
                    "Largest drift",
                    f"{', '.join(items)} %/yr",
                    "linear fit over the record",
                )
            )
        if not rows:
            rows.append(("Result", "nothing flagged by any check", ""))
        return rows

    def _cdr_rows(self) -> list[tuple[str, str, str]]:
        """Return the CDR row: is any added alkalinity or carbon in the tracers."""
        cdr = [v for v in self._derived() if v.startswith("cdr_")]
        if not cdr:
            return []
        zero = [v[4:] for v in cdr if self._cdr_is_zero(v)]
        moving = [v for v in cdr if v[4:] not in zero]
        parts = []
        if zero:
            parts.append(
                " and ".join(f"{x} − {x}{_ALT}" for x in zero) + " = 0 in every restart"
            )
        unit = display("mmol")
        for v in moving:
            s = self._series(v).dropna()
            if len(s):
                parts.append(
                    f"{v[4:]} − {v[4:]}{_ALT} {format_value(float(s.iloc[0]))} → "
                    f"{format_value(float(s.iloc[-1]))} {unit} (first → latest)"
                )
        if not moving:
            parts[-1] += ": no CDR signal in the tracers"
        return [("CDR tracers", "; ".join(parts), "all restarts" if not moving else "")]

    def _step_rows(
        self, steps: list[dict], cap: int, step_rows: int
    ) -> list[tuple[str, str, str]]:
        """One row per pair of restarts a sudden step falls between."""
        pairs: dict[tuple[str, str], list[dict]] = {}
        for p in steps:
            pairs.setdefault((p["previous"], p["time"]), []).append(p)

        def size(g: list[dict]) -> float:
            return max(p["magnitude"] for p in g)

        chosen = sorted(pairs, key=lambda k: -size(pairs[k]))[:step_rows]
        rows = []
        for key in sorted(chosen):
            g = sorted(pairs[key], key=lambda p: -p["magnitude"])
            items = [
                f"{_DERIVED_NAMES.get(p['variable'], p['variable'])} "
                f"{_signed(p['change_pct'])}%".replace(" ", "\u00a0")
                for p in g
            ]
            text = ", ".join(items[:cap])
            if len(items) > cap:
                text += f", +{len(items) - cap} more (see inventory figures)"
            if any(p["ratio"] is None for p in g):
                text += " (otherwise flat)"
            else:
                biggest = format_value(max(p["ratio"] for p in g))
                text += f" (up to {biggest}× the typical change)"
            first, last = key
            last = last[5:] if last[:4] == first[:4] else last
            when = f"{first} → {last}" + ("\nat a job join" if g[0]["at_join"] else "")
            rows.append(("Sudden step", text, when))
        rest = len(pairs) - len(chosen)
        if rest > 0:
            rows.append(
                ("Sudden step", f"+{rest} more step dates", "see inventory figures")
            )
        return rows

    def _draw_summary(self) -> list:
        from matplotlib.figure import Figure

        from ocean_metrics.plot.typography import PAGE_W

        # shorten the lists until the table fits the page (one item is the floor)
        for cap in (8, 6, 5, 4, 3, 2, 1):
            rows = self._summary_rows(cap, cap)
            cells, widths, heights = _lay_out(
                [("Check", "What was found", "Where / when"), *rows],
                PAGE_W - 0.6,
                _SUMMARY_PT,
                fixed={0: 1.1, 2: 1.8},
                flexible=1,
            )
            top = _TITLE_IN + (0.3 if self.test_mode else 0.0)
            height = top + sum(heights) + 0.25
            if height <= _LETTER[1]:
                break
        fig = Figure(figsize=(PAGE_W, height))
        _draw_title(fig, self._title("summary"), self.test_mode)
        _draw_grid(fig, 0.3, height - top, widths, heights, cells, _SUMMARY_PT)
        return [fig]

    def _draw_integrity(self) -> list:
        from matplotlib.figure import Figure

        from ocean_metrics.plot.typography import PAGE_W

        head = (
            "Variable",
            "Bound",
            "Worst %\nbad (date)",
            "Latest\n%",
            "Minimum",
            "Maximum",
            "NaN/Inf",
            "Flags",
        )
        rows = []
        for r in self.table().itertuples(index=False):
            rows.append(
                (
                    r.variable,
                    _bound_text(r.variable, self.limits),
                    f"{format_value(r.worst_pct_bad)}\n{_day(r.worst_bad_time)}"
                    if r.worst_pct_bad
                    else "0",
                    format_value(r.latest_pct_bad),
                    _extreme(r, "min"),
                    _extreme(r, "max"),
                    format_value(int(r.n_nonfinite)),
                    r.flags,
                )
            )
        size = _INTEGRITY_PT
        while True:  # the font shrinks only if the columns cannot fit at this one
            cells, widths, heights = _lay_out(
                [head, *rows], PAGE_W - 0.6, size, flexible=7, min_flexible=0.9
            )
            if sum(widths) <= PAGE_W - 0.6 + 1e-9 or size <= 5.0:
                break
            size -= 0.5
        top = _TITLE_IN + (0.3 if self.test_mode else 0.0)
        budget = _FIG_MAX_H - top - 0.25
        pages, chunk, used = [], [], 0.0
        for row, h in zip(cells[1:], heights[1:], strict=True):
            if chunk and used + h > budget - heights[0]:
                pages.append(chunk)
                chunk, used = [], 0.0
            chunk.append((row, h))
            used += h
        pages.append(chunk)
        figures = []
        for part, chunk in enumerate(pages):
            hs = [heights[0], *(h for _, h in chunk)]
            height = top + sum(hs) + 0.25
            fig = Figure(figsize=(PAGE_W, height))
            title = self._title("integrity by variable") + (" (cont.)" if part else "")
            _draw_title(fig, title, self.test_mode)
            _draw_grid(
                fig,
                0.3,
                height - top,
                widths,
                hs,
                [cells[0], *(row for row, _ in chunk)],
                size,
                centered=(1, 2, 3, 6),
            )
            figures.append(fig)
        return figures

    # ---- the series pages

    def _panel(
        self, variable: str, title: str, units: str, note: str | None = None
    ) -> dict | None:
        """One series panel of ``variable``, or ``None`` if the run has no such series.

        ``units="%"`` draws the series as percent change from its first step (so many
        inventories share a scale); any other ``units`` draws it as it is, in those
        units (spelled by :func:`ocean_metrics.units.display`). A series that starts at
        zero has nothing to scale by and is drawn as it is. ``note`` replaces the line
        with a centered sentence (a series with nothing to show).
        """
        s = (
            self._series(variable).dropna()
            if variable in set(self.steps["variable"])
            else None
        )
        if s is None or s.empty:
            return None
        flagged = self._flagged(variable)
        first = float(s.iloc[0])
        if units == "%" and first != 0:
            s = 100.0 * (s / first - 1.0)
            unit = "% change"
        else:
            unit = "" if units == "%" else display(units)
        return {
            "title": title,
            "series": s,
            "unit": unit,
            "flagged": flagged,
            "note": note,
        }

    def _flagged(self, variable: str) -> list:
        """Return the steps at which ``variable`` jumps."""
        jumps = self._jumps()
        return list(jumps.loc[jumps["variable"] == variable, "time"])

    def _series_figures(self, panels: list[dict], what: str) -> list:
        """Lay ``panels`` out as grids of small series panels (the series family).

        Each panel is one line (:class:`~ocean_metrics.plot.spec.PlotSpec` ``series``
        family, so the static and interactive renderers draw it alike), every other job
        segment shaded and each flagged step ringed in red. Every title is the same
        size; a panel with a ``note`` shows that sentence instead of its line.
        """
        import xarray as xr
        from matplotlib.ticker import FuncFormatter

        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.series import HIGHLIGHT_ALPHA, HIGHLIGHT_COLORS
        from ocean_metrics.plot.spec import PlotSpec
        from ocean_metrics.plot.typography import PAGE_W

        bands = self._bands()
        footer = [TEST_MODE_BANNER] if self.test_mode else []
        if bands:
            footer.append(SEGMENT_NOTE)
        foot_in = 0.14 * len(footer) + (0.1 if footer else 0.0)
        pages = []
        for part, start in enumerate(range(0, len(panels), _PANELS_PER_PAGE)):
            chunk = panels[start : start + _PANELS_PER_PAGE]
            items = []
            for p in chunk:
                da = xr.DataArray(
                    p["series"].to_numpy(dtype=float),
                    dims="time",
                    coords={"time": p["series"].index.to_numpy()},
                    name="value",
                )
                items.append(
                    {
                        "aligned": xr.Dataset({"value": da}),
                        "metrics": None,
                        "units": None,
                        "label": p["title"],
                        "standard_name": p["title"],
                        "labels": ("run",),
                    }
                )
            ncols = min(3, len(chunk))
            nrows = -(-len(chunk) // ncols)
            height = 0.9 + _SERIES_ROW_IN * nrows + foot_in
            options: dict[str, Any] = {
                "titles": [p["title"] for p in chunk],
                "ncols": ncols,
                "legend": False,
                "encode": {"color": None, "marker": None, "linestyle": None},
                "figsize": (PAGE_W, height),
                "title": self._title(what) + (" (cont.)" if part else ""),
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec = PlotSpec(family="series", items=items, options=options)
                fig = render(spec, renderer="matplotlib")
            if footer:
                fig.get_layout_engine().set(
                    rect=(0, foot_in / height, 1, 1 - foot_in / height)
                )
            by_title = {ax.get_title(): ax for ax in fig.axes}
            for p in chunk:
                ax = by_title.get(p["title"])
                if ax is None:
                    continue
                ax.title.set_fontsize(_PANEL_TITLE_PT)
                ax.set_ylabel(p["unit"], fontsize=7)
                # tick values the way every number here is printed, and no offset label
                # ("1e-5+2.1975"), which collides with the panel title above it
                ax.yaxis.set_major_formatter(FuncFormatter(_tick_label(ax)))
                xlim = ax.get_xlim()
                for low, high in bands:
                    ax.axvspan(
                        low,
                        high,
                        color=HIGHLIGHT_COLORS[0],
                        alpha=HIGHLIGHT_ALPHA,
                        linewidth=0,
                        zorder=0,
                    )
                ax.set_xlim(xlim)
                _date_ticks(ax)
                marks = [t for t in p["flagged"] if t in p["series"].index]
                if marks:
                    ax.plot(
                        marks,
                        p["series"].loc[marks].to_numpy(),
                        "o",
                        mfc="none",
                        mec="tab:red",
                        ms=7,
                        zorder=5,
                    )
                if p.get("note"):
                    for line in list(ax.lines):
                        line.remove()
                    ax.set_yticks([])
                    ax.set_ylabel("")
                    ax.text(
                        0.5,
                        0.5,
                        p["note"],
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="0.35",
                    )
            for k, line in enumerate(footer):
                fig.text(
                    0.5,
                    (0.05 + 0.14 * (len(footer) - 1 - k)) / height,
                    line,
                    ha="center",
                    va="bottom",
                    color="firebrick" if line == TEST_MODE_BANNER else "0.35",
                    fontsize=8 if line == TEST_MODE_BANNER else 7,
                )
            pages.append(fig)
        return pages

    def _bands(self) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Return the job segments to shade (every other one) as ``(start, end)``."""
        times = self._times()
        if not len(times):
            return []
        joins = [j for j in self.joins if times[0] < j <= times[-1]]
        edges = [times[0], *joins, times[-1]]
        return [(edges[i], edges[i + 1]) for i in range(1, len(edges) - 1, 2)]

    def _draw_inventory(self) -> list:
        plankton = {f"{g}{p}" for g, _ in _GROUPS for p in _PLANKTON_PARTS} | {_ZOO}
        tracers = sorted(
            (v for v in self._inventories() if v not in plankton),
            key=lambda v: ({"temp": 0, "salt": 1}.get(v, 2), v),
        )
        deep = f"(> {format_value(_DEEP_M)} m)"
        conc = display("mmol/m3")
        wanted = [(v, _name(v), "%") for v in tracers[:2]]
        wanted += [
            ("KE", "Kinetic energy", "%"),
            ("O2_lt60", f"O2 volume < 60 {conc}", "%"),
            ("O2_lt20", f"O2 volume < 20 {conc}", "%"),
            ("deep_temp", f"Deep temperature {deep}", "degC"),
            ("deep_salt", f"Deep salinity {deep}", "psu"),
            ("deep_O2", f"Deep oxygen {deep}", "mmol/m3"),
            ("deep_DIC", f"Deep DIC {deep}", "mmol/m3"),
        ]
        wanted += [(v, _name(v), "%") for v in tracers[2:]]
        panels = [self._panel(*w) for w in wanted]
        for v in self._derived():
            if not v.startswith("cdr_"):
                continue
            x = v[4:]
            same = self._cdr_is_zero(v)
            panel = self._panel(
                v,
                f"{_name(x)} minus ALT_CO2",
                "mmol",
                note=f"identical to {x} in every restart" if same else None,
            )
            panels.append(panel)
        return self._series_figures([p for p in panels if p], "inventories")

    def _draw_plankton(self) -> list:
        have = set(self.steps["variable"])
        panels = []
        for group, label in _GROUPS:
            for part in _PLANKTON_PARTS:
                panels.append(
                    self._panel(f"{group}{part}", f"{label.capitalize()} {part}", "%")
                )
        panels.append(self._panel(_ZOO, _name(_ZOO), "%"))
        panels = [p for p in panels if p]
        for group, label in _GROUPS:
            for den, scale, name, unit in (
                ("P", 1.0, "C:P", "mol/mol"),
                ("Chl", _G_C_PER_MMOL, "C:Chl", "g C / g Chl"),
            ):
                if f"{group}C" in have and f"{group}{den}" in have:
                    ratio = (
                        scale
                        * self._series(f"{group}C")
                        / self._series(f"{group}{den}")
                    )
                    ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()
                    if len(ratio):
                        panels.append(
                            {
                                "title": f"{label.capitalize()} {name}",
                                "series": ratio,
                                "unit": display(unit),
                                "flagged": [],
                                "note": None,
                            }
                        )
        return self._series_figures(panels, "plankton") if panels else []


# --------------------------------------------------------------------------------------
# Tables and text


def _problem_value(p: dict) -> float | None:
    """Return the number a problem's check record judges: its count, share or ratio.

    A step whose series is otherwise flat has no finite ratio: ``None``.
    """
    for key in ("count", "worst_pct", "ratio", "share_pct", "restarts"):
        if key in p:
            return p[key]
    return None


def _rule_bound(rule: Rule) -> str:
    """Return a rule's bounds short: ``≥ 0``, ``≤ 3``, ``−2.5 to 36``."""
    if rule.below is not None and rule.above is not None:
        text = f"{_minus(rule.below)} to {_minus(rule.above)}"
    elif rule.below is not None:
        text = f"≥ {_minus(rule.below)}"
    else:
        text = f"≤ {_minus(rule.above)}"
    if rule.where is not None:
        text += f" ({rule.where.text().replace('where the bottom is ', 'bottom ')})"
    return text


def _stop_bound(rule: Rule) -> str:
    """Return what a stop rule stops on, short: ``stop < −2 (bottom > 20 m)``."""
    if rule.below is not None and rule.above is not None:
        text = f"stop outside {_minus(rule.below)} to {_minus(rule.above)}"
    elif rule.below is not None:
        text = f"stop < {_minus(rule.below)}"
    else:
        text = f"stop > {_minus(rule.above)}"
    where = rule.where
    if where is not None:
        parts = [
            f"{sign} {value:g} m"
            for sign, value in (
                (">", where.bottom_deeper_than),
                ("<", where.bottom_shallower_than),
            )
            if value is not None
        ]
        text += f" (bottom {', '.join(parts)})"
    return text


def _limit_bound_text(limit) -> str:
    """Return a range limit short, a line each: what it allows, then what stops.

    The report rules as the values they allow (``−2 to 25``, ``≥ 0``), then each stop
    rule as the values it stops on (``stop < −2 (bottom > 20 m)``): a cell outside
    either is counted as out of bounds. The info rules for a limit with neither.
    """
    lines = [_rule_bound(r) for r in limit.report]
    lines += [_stop_bound(r) for r in limit.stop]
    return "\n".join(lines or [_rule_bound(r) for r in limit.info])


def _bound_text(variable: str, limits: Limits) -> str:
    """Return the bound a variable's "bad" count is measured against, short.

    :func:`_limit_bound_text` of its ``ranges`` limit; a boundary-layer depth lies
    between 0 and the deepest water column around it (:func:`_layer_bound`).
    """
    if variable in _LAYER_DEPTHS:
        return "0 to depth nearby"
    return _limit_bound_text(limits.range_for(variable)[1])


def _tick_label(ax):
    """Return a tick formatter for ``ax``'s value axis that spells ticks as numbers are.

    Zero is ``0`` however near it the tick landed, and a tick gets as many digits as it
    takes to tell it from its neighbor (a total of 1.0399e13 beside 1.0401e13).
    """

    def label(value: float, _position) -> str:
        ticks = np.asarray(ax.get_yticks(), dtype=float)
        gaps = np.abs(np.diff(ticks))
        step = float(gaps[gaps > 0].min()) if (gaps > 0).any() else 0.0
        if step == 0.0 or abs(value) < 1e-6 * step:
            return "0" if step else format_value(value)
        digits = int(np.ceil(np.log10(abs(value) / step))) + 1
        return format_value(value, max(3, min(digits, 9))).replace("-", "−")

    return label


def _minus(x: float) -> str:
    """Return a number with a true minus sign."""
    return format_value(x).replace("-", "−")


def _extreme(r, which: str) -> str:
    """Return the table cell of a run-wide minimum or maximum: value, date, place."""
    value = getattr(r, which)
    if np.isnan(value):
        return "–"
    lon, lat, depth = (getattr(r, f"{which}_{k}") for k in ("lon", "lat", "depth"))
    when = _day(getattr(r, f"{which}_time"))
    return f"{format_value(value)}  {when}\n{_lonlat(lon, lat)}, {_meters(depth)}"


def _meters(depth: float) -> str:
    """``"130 m"``; a cell just above z = 0 reads ``"0 m"``, not ``"-0 m"``."""
    return f"{format_value(round(max(float(depth), 0.0)))} m"


@functools.lru_cache(maxsize=1)
def _measurer():
    """Return a renderer that measures text in points (72 dpi), without a figure."""
    from matplotlib.backends.backend_agg import RendererAgg

    return RendererAgg(100, 100, 72)


def _text_width(text: str, size: float, bold: bool = False) -> float:
    """Return the width in inches of one line of ``text`` at ``size`` pt."""
    from matplotlib.font_manager import FontProperties

    prop = FontProperties(size=size, weight="bold" if bold else "normal")
    width, _, _ = _measurer().get_text_width_height_descent(text, prop, ismath=False)
    return width / 72.0


def _wrap(text: str, width: float, size: float, bold: bool = False) -> list[str]:
    """Wrap ``text`` to lines no wider than ``width`` inches; break a too-long word."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split(" "):
            trial = f"{current} {word}" if current else word
            if not current or _text_width(trial, size, bold) <= width:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
    out = []
    for line in lines:
        while len(line) > 1 and _text_width(line, size, bold) > width:
            k = max(
                (
                    i
                    for i in range(1, len(line))
                    if _text_width(line[:i], size, bold) <= width
                ),
                default=1,
            )
            out.append(line[:k])
            line = line[k:]
        out.append(line)
    return [line.replace("\u00a0", " ") for line in out]


#: Space (in) around the text of a table cell, and between its lines.
_PAD_X, _PAD_Y = 0.05, 0.035
#: Height (in) the page title and its gap take at the top of a table page.
_TITLE_IN = 0.75


def _lay_out(
    rows: list,
    avail: float,
    size: float,
    *,
    fixed: dict[int, float] | None = None,
    flexible: int,
    min_flexible: float = 0.0,
) -> tuple[list[list[str]], list[float], list[float]]:
    r"""Size a text table from its content: return ``(cells, widths, heights)``.

    Every column is as wide as its widest line (``fixed`` ones have the width given), so
    no cell is ever cut off; the ``flexible`` column takes what is left of ``avail``
    inches and wraps. A cell's lines are its text with the wrapped breaks joined by
    ``\n``; a row is as tall as its tallest cell.
    """
    fixed = fixed or {}
    ncol = len(rows[0])
    widths = [0.0] * ncol
    for j in range(ncol):
        if j == flexible:
            continue
        if j in fixed:
            widths[j] = fixed[j]
            continue
        longest = max(
            _text_width(line, size, bold=i == 0)
            for i, row in enumerate(rows)
            for line in str(row[j]).replace("\u00a0", " ").split("\n")
        )
        widths[j] = longest + 2 * _PAD_X + 0.02
    widths[flexible] = max(avail - sum(widths), min_flexible)
    cells: list[list[str]] = []
    heights: list[float] = []
    line_in = size * 1.3 / 72.0
    for i, row in enumerate(rows):
        wrapped = [
            "\n".join(_wrap(str(text), widths[j] - 2 * _PAD_X, size, bold=i == 0))
            if j in fixed or j == flexible
            else str(text)
            for j, text in enumerate(row)
        ]
        cells.append(wrapped)
        heights.append(max(c.count("\n") + 1 for c in wrapped) * line_in + 2 * _PAD_Y)
    return cells, widths, heights


def _draw_grid(
    fig,
    left: float,
    top: float,
    widths: list[float],
    heights: list[float],
    cells: list[list[str]],
    size: float,
    *,
    centered: tuple[int, ...] = (),
) -> None:
    """Draw ``cells`` as a grid, the top-left corner at ``(left, top)`` inches.

    The first row is the header (gray, bold); the others alternate white and light
    gray. ``centered`` columns center their text, the others align left. ``fig`` is
    labelled a text table (:data:`~ocean_metrics.plot.typography.TABLE_FIGURE`).
    """
    from matplotlib.patches import Rectangle

    from ocean_metrics.plot.typography import TABLE_FIGURE

    fig.set_label(TABLE_FIGURE)
    w, h = fig.get_size_inches()
    y = top
    for i, (row, height) in enumerate(zip(cells, heights, strict=True)):
        x = left
        face = "0.9" if i == 0 else ("0.96" if i % 2 == 0 else "w")
        for j, (text, width) in enumerate(zip(row, widths, strict=True)):
            fig.add_artist(
                Rectangle(
                    (x / w, (y - height) / h),
                    width / w,
                    height / h,
                    transform=fig.transFigure,
                    facecolor=face,
                    edgecolor="0.75",
                    linewidth=0.4,
                )
            )
            middle = i == 0 or j in centered
            fig.text(
                (x + width / 2 if middle else x + _PAD_X) / w,
                (y - height / 2) / h,
                text,
                ha="center" if middle else "left",
                va="center",
                fontsize=size,
                fontweight="bold" if i == 0 else "normal",
                linespacing=1.15,
            )
            x += width
        y -= height


def _draw_title(fig, title: str, test_mode: bool) -> float:
    """Hang the page title (and the test-mode banner) from the top of ``fig``.

    Returns the figure fraction the next line starts below.
    """
    h = fig.get_size_inches()[1]
    fig.text(
        0.5,
        1 - 0.15 / h,
        title,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        linespacing=1.3,
    )
    y = 1 - 0.7 / h
    if test_mode:
        fig.text(
            0.5,
            y,
            TEST_MODE_BANNER,
            ha="center",
            va="top",
            fontsize=8,
            color="firebrick",
        )
        y -= 0.3 / h
    return y - 0.1 / h


def _date_ticks(ax) -> None:
    """Give a time axis few enough ticks that its labels never run together.

    Three small panels share a page width, so a multi-year record gets one tick a year
    (``2011``, ``2012``), and a shorter one a tick every few months (``Jan``, ``Apr``),
    with the year on its first tick.
    """
    import matplotlib.dates as mdates

    low, high = ax.get_xlim()
    days = high - low
    if days > 540:
        step = max(1, round(days / 365.25 / 4))
        ax.xaxis.set_major_locator(mdates.YearLocator(step))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        months = 1 if days < 120 else 3
        locator = mdates.MonthLocator(interval=months)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
