r"""Named regions of a grid, from a table of outlines.

A region table is a YAML file of polygons and longitude and latitude ranges, so it is
easy to write and to read and fits any grid::

    source: "where the outlines are from"
    exclude:                       # optional: cells in one of these are in no region
      - {lon: [140, 142]}
    regions:
      - name: bay_a
        polygon: [[150, -40], [154, -40], [152, -36]]   # longitude, latitude
      - name: box_b
        lon: [150, 160]
        lat: [-44, -38]
        without: [bay_a]           # less the cells of regions above it
      - name: rest                 # no shape: every wet cell of the grid
        without: [bay_a, box_b]

:func:`region_cells` says which cells are in each region; the region checks of
:mod:`ocean_metrics.region_checks` read such a table as their ``region_mask``, and
:func:`region_sizes`, for a ``check:`` page, shows a table on a grid. See "Region
checks" in ``docs/guide/checks.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ocean_metrics.build import _open_whole
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.tide_checks import _NAME, _load_yaml

__all__ = [
    "RegionTable",
    "is_region_table",
    "read_region_table",
    "region_cells",
    "region_sizes",
]

# strict: a quoted number or a yes/no is a slip; and YAML reads 32:00 as 1920
_Lon = Annotated[float, Field(strict=True, ge=-360, le=720)]
_Lat = Annotated[float, Field(strict=True, ge=-90, le=90)]


# -- the table ----------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _Shape(_Strict):
    """A polygon, a range of longitude or latitude, or several: a cell is in all."""

    polygon: list[tuple[_Lon, _Lat]] | None = None
    lon: tuple[_Lon, _Lon] | None = None
    lat: tuple[_Lat, _Lat] | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_empty_key(cls, raw: Any) -> Any:
        """Refuse a key without a value, which would read as no shape: every cell."""
        if isinstance(raw, dict):
            for key in ("polygon", "lon", "lat"):
                if key in raw and raw[key] is None:
                    raise ValueError(f"{key}: it is empty")
        return raw

    @model_validator(mode="after")
    def _can_hold_cells(self):
        if self.polygon is not None:
            if len(set(self.polygon)) < 3:
                raise ValueError("polygon: it has fewer than three corners")
            lons = [x for x, _ in self.polygon]
            if max(lons) - min(lons) >= 360:
                raise ValueError("polygon: it is 360 degrees wide or more")
            for a, b in zip(lons, [*lons[1:], lons[0]], strict=True):
                if abs(b - a) > 180:
                    raise ValueError(
                        f"polygon: its side from longitude {a:g} to {b:g} is more than "
                        "180 degrees long; across the date line write 170 to 190, not "
                        "170 to -170, and give a side that is so long a corner between"
                    )
        for key, span in (("lon", self.lon), ("lat", self.lat)):
            if span is not None and span[1] <= span[0]:
                raise ValueError(f"{key}: {list(span)} does not increase")
        if self.lon is not None and self.lon[1] - self.lon[0] >= 360:
            raise ValueError(f"lon: {list(self.lon)} is 360 degrees wide or more")
        return self

    @property
    def shaped(self) -> bool:
        return (self.polygon, self.lon, self.lat) != (None, None, None)


class _Excluded(_Shape):
    @model_validator(mode="after")
    def _has_a_shape(self):
        if not self.shaped:
            raise ValueError("it has no shape (polygon, lon or lat)")
        return self


class _Region(_Shape):
    name: str = Field(pattern=_NAME)
    without: list[str] = Field(default_factory=list)


class RegionTable(_Strict):
    """A region table: its ``source``, its ``exclude`` shapes and its ``regions``."""

    source: str = Field(min_length=1)
    exclude: list[_Excluded] = Field(default_factory=list)
    regions: list[_Region] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_once_and_without_above(self):
        above: set[str] = set()
        for region in self.regions:
            if region.name in above:
                raise ValueError(f"region {region.name!r} is given more than once")
            if bad := [n for n in region.without if n not in above]:
                raise ValueError(
                    f"region {region.name!r}: without: {bad} do not stand above it"
                )
            above.add(region.name)
        return self

    @property
    def names(self) -> list[str]:
        return [region.name for region in self.regions]


def is_region_table(path: str | Path) -> bool:
    """Return whether ``path`` names a region table, by its ending (YAML)."""
    return str(path).lower().endswith((".yaml", ".yml"))


def read_region_table(path: str | Path) -> RegionTable:
    """Read a region table, raising :class:`ValueError` for one that is not right."""
    what = f"region table {str(path)!r}"
    text = Path(path).expanduser().read_text(encoding="utf-8")
    try:
        raw = _load_yaml(text)
        if raw is None:
            raise ValueError("it is empty")
        return RegionTable.model_validate(raw)
    except ValidationError as exc:
        said = "; ".join(_said(error, raw) for error in exc.errors())
        raise ValueError(f"{what}: {said}") from exc
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{what}: {exc}") from exc


def _said(error: Any, raw: Any) -> str:
    """Return one pydantic error, naming its region rather than its position."""
    loc = list(error["loc"])
    where = []
    if len(loc) > 1 and loc[0] == "regions" and isinstance(loc[1], int):
        entry = raw["regions"][loc[1]]
        name = entry.get("name") if isinstance(entry, dict) else None
        where.append(f"region {name!r}" if name is not None else f"region {loc[1] + 1}")
        loc = loc[2:]
    elif len(loc) > 1 and loc[0] == "exclude" and isinstance(loc[1], int):
        where.append(f"exclude entry {loc[1] + 1}")
        loc = loc[2:]
    if loc:
        where.append(".".join(str(part) for part in loc))
    return ": ".join([*where, error["msg"].removeprefix("Value error, ")])


# -- the cells ----------------------------------------------------------------------------


def _in_polygon(
    corners: Sequence[tuple[float, float]], lon: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """Even-odd rule with straight sides in degrees, half-open.

    A side holds the latitudes from its lower end up to, not including, its upper one,
    and a point is left of it only if strictly so. Each side is computed from its lower
    end, so a point on a side two polygons share is in exactly one, whichever way round
    each lists it.
    """
    inside = np.zeros(lon.shape, dtype=bool)
    for a, b in zip(corners, [*corners[1:], corners[0]], strict=True):
        if a[1] == b[1]:
            continue
        (x1, y1), (x2, y2) = sorted((a, b), key=lambda corner: corner[1])
        left = (lon - x1) * (y2 - y1) < (x2 - x1) * (lat - y1)
        inside ^= (lat >= y1) & (lat < y2) & left
    return inside


def _turns(lon: np.ndarray, west: float, east: float) -> range:
    """Return the whole turns that can bring a longitude between ``west`` and ``east``."""
    if not lon.size:
        return range(0)
    return range(
        int(np.floor((west - lon.max()) / 360)),
        int(np.ceil((east - lon.min()) / 360)) + 1,
    )


def _in_shape(shape: _Shape, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Return which points are in all of a shape's parts, longitudes modulo 360.

    Each turn of the longitudes is tried against the numbers as written; a shape
    narrower than 360 degrees holds a point in one turn at most.
    """
    inside = np.ones(lon.shape, dtype=bool)
    if shape.lat is not None:
        inside &= (lat >= shape.lat[0]) & (lat < shape.lat[1])
    if shape.lon is not None:
        west, east = shape.lon
        found = np.zeros(lon.shape, dtype=bool)
        for k in _turns(lon, west, east):
            turned = lon + 360.0 * k
            found |= (turned >= west) & (turned < east)
        inside &= found
    if shape.polygon is not None:
        inside &= in_ring(shape.polygon, lon, lat)
    return inside


def in_ring(
    corners: Sequence[tuple[float, float]], lon: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """Return which points are inside a ring of corners, longitudes modulo 360.

    The rule of a region table's polygon: even-odd, sides straight in degrees, half-open.
    """
    lons = [x for x, _ in corners]
    found = np.zeros(lon.shape, dtype=bool)
    for k in _turns(lon, min(lons), max(lons)):
        found |= _in_polygon(corners, lon + 360.0 * k, lat)
    return found


def region_cells(
    table: RegionTable,
    lon: np.ndarray,
    lat: np.ndarray,
    wet: np.ndarray,
    name: str | None = None,
) -> dict[str, np.ndarray]:
    """Return which cells are in each region of a table: ``{name: bool array}``.

    A cell belongs to a shape by its center. Only wet cells are ever in a region, and
    none that an ``exclude`` shape holds. A region with no shape of its own has every
    such cell, less those of its ``without``.

    Parameters
    ----------
    table
        The table, from :func:`read_region_table`.
    lon, lat
        Longitude and latitude of the cell centers, arrays of one shape. A wet cell
        without a finite one raises; those of land are not looked at.
    wet
        Which of them are water, of the same shape.
    name
        Return only this region. A name that is not in the table raises.

    Returns
    -------
    dict
        In the table's order, arrays of the shape of ``lon``. A region may have no cell.
    """
    if name is not None and name not in table.names:
        raise ValueError(f"no region {name!r}: the table has {table.names}")
    wet = np.asarray(wet, dtype=bool)
    lon = np.asarray(lon, dtype="float64")[wet]
    lat = np.asarray(lat, dtype="float64")[wet]
    if bad := int((~(np.isfinite(lon) & np.isfinite(lat))).sum()):
        raise ValueError(f"{bad} wet cell(s) have no finite longitude and latitude")
    free = np.ones(lon.shape, dtype=bool)
    for shape in table.exclude:
        free &= ~_in_shape(shape, lon, lat)
    regions = {region.name: region for region in table.regions}
    needed = set(table.names if name is None else [name])
    for region in reversed(table.regions):  # a without names only regions above
        if region.name in needed:
            needed.update(region.without)
    out: dict[str, np.ndarray] = {}
    for key, region in regions.items():
        if key in needed:
            cells = free & _in_shape(region, lon, lat)
            for other in region.without:
                cells &= ~out[other]
            out[key] = cells
    regions_asked = table.names if name is None else [name]
    on_grid = {key: np.zeros(wet.shape, dtype=bool) for key in regions_asked}
    for key, cells in on_grid.items():
        cells[wet] = out[key]
    return on_grid


# -- a table on a grid --------------------------------------------------------------------


@dataclass(frozen=True)
class _Grid:
    lon: np.ndarray
    lat: np.ndarray
    wet: np.ndarray
    area: np.ndarray  # km2; meaningful at the wet cells
    h: np.ndarray


def _read_grid(path: str | Path) -> _Grid:
    what = f"grid file {str(path)!r}"
    names = ("lon_rho", "lat_rho", "mask_rho", "pm", "pn", "h")
    with _open_whole(path, "grid file", decode_times=False) as ds:
        if missing := [n for n in names if n not in ds.variables]:
            raise ValueError(f"{what} has no {missing}")
        values = {n: np.asarray(ds[n].values, dtype="float64") for n in names}
    shapes = {n: v.shape for n, v in values.items()}
    if len(set(shapes.values())) > 1 or values["mask_rho"].ndim != 2:
        raise ValueError(f"{what}: its fields are not of one 2-D shape: {shapes}")
    mask = values["mask_rho"]
    if not np.isin(mask, (0, 1)).all():
        raise ValueError(f"{what}: mask_rho must hold only 0 and 1")
    wet = mask == 1
    for n in names:
        if not np.isfinite(values[n][wet]).all():
            raise ValueError(f"{what}: {n} is not finite in a wet cell")
    for n in ("pm", "pn"):
        if not (values[n][wet] > 0).all():
            raise ValueError(f"{what}: {n} is not positive in every wet cell")
    with np.errstate(divide="ignore", invalid="ignore"):
        area = 1.0 / (values["pm"] * values["pn"]) / 1e6
    return _Grid(values["lon_rho"], values["lat_rho"], wet, area, values["h"])


def _unbroken(lon: np.ndarray) -> np.ndarray:
    """Return longitudes without a seam, if another convention spans them in less.

    Unchanged, or in 0 to 360 or -180 to 180, whichever span is the narrowest.
    """
    finite = np.isfinite(lon)
    if not finite.any():
        return lon
    best = lon
    for other in (lon % 360.0, (lon + 180.0) % 360.0 - 180.0):
        if np.ptp(other[finite]) < np.ptp(best[finite]) - 1e-6:
            best = other
    return best


def region_sizes(grid: str | Path, regions: str | Path) -> CheckResult:
    """Show a region table on a grid: the size of each region, overlaps and gaps.

    Parameters
    ----------
    grid
        Path of a ROMS grid file (``lon_rho``, ``lat_rho``, ``mask_rho``, ``pm``,
        ``pn``, ``h``). A missing or unreadable file raises.
    regions
        Path of the region table (YAML).

    Returns
    -------
    CheckResult
        ``info`` records, which a limits file may judge:

        * ``regions.cells.<name>``: the number of wet cells of each region, with its
          area and area-weighted mean depth in the message; ``unevaluated``, with the
          cause ``fault``, for a region without a wet cell;
        * ``regions.overlap``: the number of wet cells in more than one region, the
          message listing each pair with its count;
        * ``regions.none``: the number of wet cells in no region, the message giving
          their share of the wet cells.

        For a grid without a wet cell the last two are ``unevaluated`` too. The table
        has a row for each region, and a figure maps them.
    """
    listed = read_region_table(regions)
    g = _read_grid(grid)
    cells = region_cells(listed, g.lon, g.lat, g.wet)
    lon = _unbroken(np.where(g.wet, g.lon, np.nan))
    wet = int(g.wet.sum())

    def record(check_id: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=check_id,
            source=str(grid),
            quantity="cells",
            message=message,
            **fields,
        )

    shared: dict[str, list[str]] = {name: [] for name in cells}
    pairs = []
    names = list(cells)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if n := int((cells[a] & cells[b]).sum()):
                pairs.append(f"{a} and {b}: {n}")
                shared[a].append(f"{b}: {n}")
                shared[b].append(f"{a}: {n}")

    records, rows = [], []
    for name, inside in cells.items():
        count = int(inside.sum())
        row = {"name": name, "cells": count, "area_km2": 0.0}
        check_id = f"regions.cells.{name}"
        if not count:
            records.append(
                record(
                    check_id,
                    f"region {name} has no wet cell of the grid",
                    level=UNEVALUATED,
                    cause=FAULT,
                )
            )
        else:
            area = g.area[inside]
            row |= {
                "area_km2": float(area.sum()),
                "mean_depth_m": float((g.h[inside] * area).sum() / area.sum()),
                "lon_min": float(lon[inside].min()),
                "lon_max": float(lon[inside].max()),
                "lat_min": float(g.lat[inside].min()),
                "lat_max": float(g.lat[inside].max()),
            }
            records.append(
                record(
                    check_id,
                    f"region {name}: {count} wet cells, {row['area_km2']:.6g} km2, "
                    f"mean depth {row['mean_depth_m']:.4g} m",
                    value=count,
                    level="info",
                )
            )
        row["overlaps"] = "; ".join(shared[name])
        rows.append(row)

    times = sum(inside.astype("int32") for inside in cells.values())
    overlap = g.wet & (times > 1)
    if not wet:
        for check_id in ("regions.overlap", "regions.none"):
            records.append(
                record(
                    check_id,
                    "the grid has no wet cell",
                    level=UNEVALUATED,
                    cause=FAULT,
                )
            )
    else:
        said = f" ({'; '.join(pairs)})" if pairs else ""
        records.append(
            record(
                "regions.overlap",
                f"{int(overlap.sum())} wet cell(s) are in more than one region{said}",
                value=int(overlap.sum()),
                level="info",
            )
        )
        none = int((g.wet & (times == 0)).sum())
        records.append(
            record(
                "regions.none",
                f"{none} of {wet} wet cells ({100 * none / wet:.3g} %) are in no region",
                value=none,
                level="info",
            )
        )
    columns = [
        "name",
        "cells",
        "area_km2",
        "mean_depth_m",
        "lon_min",
        "lon_max",
        "lat_min",
        "lat_max",
        "overlaps",
    ]
    table = pd.DataFrame(rows, columns=columns).set_index("name")
    title = f"Regions on {Path(grid).name}"
    return CheckResult(records, table, {"map": lambda: _figure(g, cells, title)})


def _figure(grid: _Grid, cells: dict[str, np.ndarray], title: str):
    """Draw the grid with its regions in colors, land gray and overlaps hatched.

    A cell in several regions has the color of the last of them in the table.
    """
    from matplotlib import colormaps
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    from ocean_metrics.plot.typography import PAGE_W

    tab20 = colormaps["tab20"].colors
    # the strong colors first, then the pale ones; its grays are taken for land
    palette = [tab20[i] for i in (*range(0, 14, 2), 16, 18, *range(1, 14, 2), 17, 19)]
    land, water = "0.6", "white"
    colors = [land, water, *(palette[i % len(palette)] for i in range(len(cells)))]
    shown = np.where(grid.wet, 1, 0)
    times = np.zeros(shown.shape, dtype="int32")
    for i, inside in enumerate(cells.values()):
        shown[inside] = i + 2
        times += inside

    lon = _unbroken(grid.lon)
    fig = Figure(figsize=(PAGE_W, 6.0), layout="constrained")
    overlapped = bool((times > 1).any())
    fig.suptitle(
        title + ("\nhatched: in more than one region" if overlapped else ""), size=9
    )
    ax = fig.subplots()
    ax.pcolormesh(
        lon,
        grid.lat,
        shown,
        cmap=ListedColormap(colors),
        norm=BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors)),
        shading="nearest",
        rasterized=True,
    )
    if overlapped:
        ax.contourf(
            lon,
            grid.lat,
            (times > 1).astype(float),
            levels=[0.5, 1.5],
            colors="none",
            hatches=["////"],
        )
    middle = np.cos(np.radians(np.nanmean(grid.lat)))
    ax.set_aspect(1.0 / max(float(middle), 0.2))
    ax.set(xlabel="Longitude", ylabel="Latitude")
    ax.tick_params(labelsize=7)
    entries = [
        Patch(facecolor=color, edgecolor="0.3", linewidth=0.4, label=label)
        for color, label in zip(colors, ["land", "no region", *cells], strict=True)
    ]
    fig.legend(
        handles=entries,
        loc="outside lower center",
        ncols=4,
        fontsize=7,
        frameon=False,
    )
    return fig
