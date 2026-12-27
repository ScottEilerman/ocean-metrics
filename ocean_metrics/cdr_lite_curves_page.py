"""A page of the efficiency curves of a CDR-Lite run's releases, by site.

:func:`curves`, for a suite's ``check:`` page, reads tables of
:func:`ocean_metrics.cdr_lite_curves.monthly` (or of its
:func:`~ocean_metrics.cdr_lite_curves.lower_edge`) and a file that names the sites, and
draws one figure for each site and one with a small panel for every site. All panels have
the same axes. It draws what the tables hold: nothing is interpolated or changed. See
"A page of curves" in ``docs/guide/cdr-lite.md``.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ocean_metrics import cdr_lite, cdr_lite_curves
from ocean_metrics.checks import FAULT, UNEVALUATED, CheckRecord, CheckResult
from ocean_metrics.config import _load_yaml
from ocean_metrics.plot.style import BAND_ALPHA
from ocean_metrics.plot.typography import MIN_PT, PAGE_H, PAGE_W, reference_scale

__all__ = ["curves"]

#: The mean length of a month, days: the unit of the time axis.
_DAYS_PER_MONTH = 365.25 / 12

#: A marker for each start month, January to December: all different, and none the
#: cross that marks an early end.
_MARKERS = ("o", "v", ">", "D", "<", "p", "^", "h", "*", "s", "d", "P")

#: A color for each start month, January to December, the same in every figure: the
#: colorblind-safe set of Okabe and Ito for January, April, July and October, the usual
#: four. With :data:`_MARKERS`, no start month is told by color alone.
_COLORS = (
    "#0072B2",
    "#56B4E9",
    "#009E73",
    "#E69F00",
    "#B2A100",
    "#8C564B",
    "#000000",
    "#7F7F7F",
    "#5E3C99",
    "#CC79A7",
    "#D55E00",
    "#004D40",
)

#: Releases of one site, kind and start month are told apart by these, in the order of
#: their names: the line and, since a dotted stretch (repeated sensitivities) has no line
#: style of its own left, the marker's fill. None is "--", the line of a lower edge.
_LINES = (
    "-",
    "-.",
    (0, (3, 1, 1, 1, 1, 1)),
    (0, (8, 2, 2, 2, 2, 2)),
    (0, (12, 3)),
    (0, (5, 1)),
)
_FILLS = ("full", "none", "left", "right", "bottom", "top")

_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

#: The panels by ``kind``, in order: the title, and the label of a small panel.
_PANELS = {
    "oae": ("Adds alkalinity", "+Alk"),
    "mixed": ("Changes alkalinity and DIC", "+Alk ±DIC"),
    "dor": ("Removes DIC", "−DIC"),
}

_AREA = "may be too low by up to the bound"

#: The lower edge: its legend entry, how light its fill is, and its line.
_ESTIMATE = "may be too high: an estimate"
_ESTIMATE_ALPHA = 0.1
_ESTIMATE_LINE = (0, (4, 2))


@dataclass(frozen=True)
class _Curve:
    """One release's months after its start, to the first without an efficiency."""

    release: str
    kind: str
    start: np.datetime64
    x: np.ndarray  # months since the release began
    y: np.ndarray
    bound: np.ndarray
    low: np.ndarray  # NaN where there is no lower edge
    repeated: np.ndarray  # bool
    months: list[str]
    #: Why the curve stops before the table does, or has no month; ``""`` if neither.
    ended: str
    flag: int | None = None  # the first index of the area for flag_from
    cut: int | None = None  # the first index at which the curve is not drawn

    @property
    def panel(self) -> str:
        return self.kind if self.kind in _PANELS else "oae"

    @property
    def shown(self) -> int:
        """The number of months of the line: all of them, or those before the cut."""
        return self.x[: self.cut].size

    @property
    def month(self) -> int:
        """The start month, 1 to 12; 0 for a release with no start, which has no curve."""
        if np.isnat(self.start):
            return 0
        return int(str(self.start.astype("datetime64[M]"))[5:7])

    @property
    def cut_at(self) -> int | None:
        """The index at which a cut is marked: the last month of the line, or the first."""
        return None if self.cut is None else max(self.cut - 1, 0)

    @property
    def area(self) -> int | None:
        """The first index of the area between the curve and curve + bound.

        That of a cut curve begins no later than the last month of its line.
        """
        found = [i for i in (self.flag, self.cut_at) if i is not None]
        return min(found) if found else None


def _first(bound: np.ndarray, threshold: float | None) -> int | None:
    if threshold is None:
        return None
    at = np.flatnonzero(bound >= threshold)
    return int(at[0]) if at.size else None


def _read_curves(
    path: str | Path, flag_from: float | None, cut_from: float | None
) -> list[_Curve]:
    table, _ = cdr_lite_curves._read_table(path)
    months = [str(m) for m in table["month"].values]
    out = []
    for j in range(table.sizes["release"]):
        row = table.isel(release=j)
        days = np.asarray(row["days_since_start"].values, dtype="float64")
        begun = np.flatnonzero(days > 0)
        efficiency = row["efficiency"].values[begun]
        missing = np.flatnonzero(~np.isfinite(efficiency))
        ended = ""
        if missing.size:
            at = begun[missing[0]]
            why = str(row["problem"].values[at]) or "no efficiency"
            ended = f"{months[at]}: {why}"
            begun = begun[: missing[0]]
        elif not begun.size:  # also a release with no start: the table says why
            whys = [str(p) for p in row["problem"].values if str(p)]
            ended = whys[-1] if whys else "no month has ended since its start"
        bound = row["bound"].values[begun]
        nothing = np.full(len(months), np.nan)
        name = cdr_lite_curves._LOW
        low = row[name].values if name in row else nothing
        repeated = row["repeated"].values if "repeated" in row else nothing * 0
        out.append(
            _Curve(
                release=str(row["release"].values),
                kind=str(row["kind"].values),
                start=row["release_start"].values,
                x=days[begun] / _DAYS_PER_MONTH,
                y=row["efficiency"].values[begun],
                bound=bound,
                low=low[begun],
                repeated=repeated[begun] == 1,
                months=[months[i] for i in begun],
                ended=ended,
                flag=_first(bound, flag_from),
                cut=_first(bound, cut_from),
            )
        )
    return out


# -- the sites file -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Site:
    name: str
    releases: list[str]
    notes: list[str]


def _texts(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(v, str) and v.strip() for v in value
    )


def _read_sites(path: str | Path) -> tuple[list[_Site], list[str] | None]:
    """Read the sites file: its sites, and ``elsewhere`` (``None`` without the key).

    Raise :class:`OSError` if it cannot be read or holds no site, and
    :class:`ValueError` if a key or value in it is wrong.
    """
    where = f"the sites file {str(path)!r}"
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise OSError(f"{where} cannot be read: {exc}") from exc
    try:
        data = _load_yaml(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{where} is not YAML: {exc}") from exc
    except ValueError as exc:  # a key given twice
        raise ValueError(f"{where}: {exc}") from exc
    if data is None:
        raise OSError(f"{where} is empty")
    if not isinstance(data, Mapping) or not (
        {"sites"} <= set(data) <= {"sites", "elsewhere"}
    ):
        raise ValueError(f"{where}: give sites and optionally elsewhere, not {data!r}")
    if not isinstance(data["sites"], list):
        raise ValueError(f"{where}: sites: give a list, not {data['sites']!r}")
    if not data["sites"]:
        raise OSError(f"{where} names no site")
    out = []
    for site in data["sites"]:
        if not isinstance(site, Mapping) or not (
            {"name", "releases"} <= set(site) <= {"name", "releases", "notes"}
        ):
            raise ValueError(
                f"{where}: a site has name, releases and optionally notes, not {site!r}"
            )
        name, releases, notes = site["name"], site["releases"], site.get("notes", [])
        if not (_texts([name]) or type(name) in (int, float)):
            raise ValueError(f"{where}: name: give a text or a number, not {name!r}")
        if not _texts(releases) or not releases:
            raise ValueError(
                f"{where}: site {name}: releases: give a list of names or patterns, "
                f"not {releases!r}"
            )
        if not _texts(notes):
            raise ValueError(
                f"{where}: site {name}: notes: give a list of texts, not {notes!r}"
            )
        out.append(_Site(str(name), releases, notes))
    if len({s.name for s in out}) != len(out):
        raise ValueError(f"{where}: two sites have one name")
    elsewhere = data.get("elsewhere")
    if "elsewhere" in data and not _texts(elsewhere):
        raise ValueError(
            f"{where}: elsewhere: give a list of names or patterns, not {elsewhere!r}"
        )
    return out, elsewhere


def _matches(release: str, patterns: list[str]) -> bool:
    return any(fnmatchcase(release, pattern) for pattern in patterns)


def _assign(
    sites: list[_Site], elsewhere: list[str], found: list[_Curve]
) -> tuple[list[list[_Curve]], list[_Curve]]:
    """Return each site's curves and those of ``elsewhere``.

    Raise :class:`ValueError` if a release is matched by two of them.
    """
    owner: dict[str, str] = {}

    def take(patterns: list[str], whose: str) -> list[_Curve]:
        mine = []
        for curve in found:
            if not _matches(curve.release, patterns):
                continue
            if curve.release in owner:
                raise ValueError(
                    f"release {curve.release!r} is matched by two sites, "
                    f"{owner[curve.release]} and {whose}"
                )
            owner[curve.release] = whose
            mine.append(curve)
        order = list(_PANELS)
        return sorted(mine, key=lambda c: (order.index(c.panel), c.month, c.release))

    by_site = [take(site.releases, repr(site.name)) for site in sites]
    return by_site, take(elsewhere, "elsewhere")


# -- drawing ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Axes:
    """What every panel of the page shares."""

    x: float  # the right end
    y: tuple[float, float]
    span: float | None  # months every release with a curve or area has numbers for
    edge_after_cut: bool  # whether the area of a cut curve has a lower edge, too


def _shared(drawn: list[_Curve], edge_after_cut: bool) -> _Axes:
    have = [c for c in drawn if c.x.size]
    if not have:
        return _Axes(12.0, (0.0, 1.0), None, edge_after_cut)
    values = [np.zeros(1)]
    for c in have:
        values.append(c.y[: c.cut])
        values.append(c.low[: c.cut])
        if c.area is not None:
            values += [c.y[c.area :], (c.y + c.bound)[c.area :]]
    all_values = np.concatenate(values)
    all_values = all_values[np.isfinite(all_values)]
    low, high = float(all_values.min()), float(all_values.max())
    pad = 0.05 * (high - low or 1.0)
    return _Axes(
        max(float(c.x[-1]) for c in have) * 1.02,
        (low - pad if low < 0 else 0.0, high + pad),
        min(float(c.x[-1]) for c in have),
        edge_after_cut,
    )


def _variants(mine: list[_Curve]) -> dict[str, int]:
    """Return each release's place among those of its kind and start month.

    Only releases with something drawn have one.
    """
    seen: dict[tuple[str, int], int] = {}
    out = {}
    for curve in mine:
        if curve.x.size:
            key = (curve.panel, curve.month)
            out[curve.release] = seen.get(key, 0)
            seen[key] = out[curve.release] + 1
    return out


def _look(variant: int) -> tuple[Any, str]:
    """Return the line style and marker fill of a variant; no two of 36 are alike."""
    turn, at = divmod(variant, len(_LINES))
    return _LINES[at], _FILLS[(at + turn) % len(_FILLS)]


def _draw_curve(
    ax: Any, curve: _Curve, variant: int, scale: float, edge_after_cut: bool
) -> None:
    """Draw one release: line, markers, areas, and the mark of a cut or an early end."""
    x, y, shown = curve.x, curve.y, curve.shown
    color = _COLORS[curve.month - 1]
    marker = _MARKERS[curve.month - 1]
    style, fill = _look(variant)
    gid = f"curve:{curve.release}"
    # the repeated months are the last ones; their line starts at the point before
    again = np.flatnonzero(curve.repeated[:shown])
    split = int(again[0]) if again.size else shown
    width = 1.4 * scale
    if split:
        ax.plot(x[:split], y[:split], ls=style, lw=width, color=color, gid=gid)
    if split < shown:
        a = max(split - 1, 0)
        ax.plot(x[a:shown], y[a:shown], ls=":", lw=width * 1.3, color=color, gid=gid)
    if shown:
        step = 6 if scale == 1 else 12
        # the first and the last month always, so that a short line has them
        at = sorted({0, shown - 1, *range((curve.month - 1) % step, shown, step)})
        ax.plot(
            x[at],
            y[at],
            ls="none",
            marker=marker,
            ms=4.5 * scale,
            mew=0.9 * scale,
            color=color,
            fillstyle=fill,
        )
    if curve.area is not None:
        top = y + curve.bound
        a = curve.area
        if x.size - a > 1:
            ax.fill_between(
                x[a:], y[a:], top[a:], color=color, alpha=BAND_ALPHA, lw=0, label=_AREA
            )
            edge = {"ls": style, "lw": 0.6 * scale, "color": color}
            ax.plot(x[a:], top[a:], gid=f"top:{curve.release}", **edge)
            if edge_after_cut and curve.cut_at is not None:
                b = curve.cut_at
                ax.plot(x[b:], y[b:], gid=f"bottom:{curve.release}", **edge)
        else:  # an area of one month has no width
            ax.vlines(x[a:], y[a:], top[a:], color=color, alpha=0.6, lw=2, label=_AREA)
    low = curve.low[:shown]
    have = np.flatnonzero(np.isfinite(low))
    if have.size:
        edge = {"color": color, "ls": _ESTIMATE_LINE, "lw": 0.9 * scale}
        if have.size > 1:
            ax.fill_between(
                x[:shown],
                low,
                y[:shown],
                where=np.isfinite(low),
                color=color,
                alpha=_ESTIMATE_ALPHA,
                lw=0,
                label=_ESTIMATE,
            )
        else:  # an area of one month has no width
            ax.vlines(x[have], low[have], y[have], label=_ESTIMATE, **edge)
        ax.plot(x[:shown], low, gid=f"low:{curve.release}", **edge)
    if curve.cut_at is not None and x.size:
        ax.plot(
            x[[curve.cut_at]],
            y[[curve.cut_at]],
            ls="none",
            marker="|",
            ms=11 * scale,
            mew=1.8 * scale,
            color="black",
            zorder=5,
            gid=f"cut:{curve.release}",
        )
    if curve.ended and curve.cut is None and x.size:
        ax.plot(
            x[-1:],
            y[-1:],
            ls="none",
            marker="X",
            ms=7 * scale,
            mfc="white",
            mec="black",
            zorder=5,
        )


#: Text in a panel stands on white, above the dashed line that would cross it.
_ON_WHITE = {"bbox": {"facecolor": "white", "edgecolor": "none", "pad": 1}, "zorder": 6}


def _draw_panel(
    ax: Any, mine: list[_Curve], shared: _Axes, variants: dict[str, int], scale: float
) -> None:
    from matplotlib.ticker import MultipleLocator

    for curve in mine:
        if curve.x.size:
            _draw_curve(
                ax, curve, variants[curve.release], scale, shared.edge_after_cut
            )
    if not any(c.shown for c in mine):
        ax.text(
            0.5,
            0.5,
            "no curve",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=reference_scale()["tick_label"],
            **_ON_WHITE,
        )
    if shared.span is not None:
        ax.axvline(shared.span, color="0.35", ls=(0, (2, 3)), lw=0.9, zorder=0)
    ax.set_xlim(0, shared.x)
    ax.set_ylim(*shared.y)
    every = 12 if shared.x > 24 else 6 if shared.x > 12 else 2
    if scale < 1:  # a small panel: the labels of two panels must not touch
        every *= 2
    ax.xaxis.set_major_locator(MultipleLocator(every))
    ax.grid(color="0.9", lw=0.6)
    ax.set_axisbelow(True)


def _wrap(text: str, width_in: float, size: float, weight: str = "normal") -> list[str]:
    """Break ``text`` into lines no wider than ``width_in``; nothing is left out."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    font = FontProperties(size=size, weight=weight)
    measure = TextToPath()

    def wide(s: str) -> bool:
        # a little is kept free: a renderer's width differs from the outline's
        width = measure.get_text_width_height_descent(s, font, False)[0]
        return width > 0.98 * width_in * 72

    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split():
            joined = f"{line} {word}" if line else word
            if not wide(joined):
                line = joined
                continue
            if line:
                lines.append(line)
            while len(word) > 1 and wide(word):  # a word longer than a line
                n = len(word) - 1
                while n > 1 and wide(word[:n]):
                    n -= 1
                lines.append(word[:n])
                word = word[n:]
            line = word
        lines.append(line)
    return lines


def _months_text(months: float) -> str:
    """Return a length in words, to a tenth of a month; ``30 months`` where whole."""
    number = f"{months:.1f}".removesuffix(".0")
    return f"{number} month{'' if number == '1' else 's'}"


def _reach(span: float) -> str:
    return f"every release with a curve or area has numbers for {_months_text(span)}"


def _undrawn(curve: _Curve, cut_from: float | None) -> list[str]:
    """Return what is to be said of a release that has no line, or ends early."""
    name = curve.release
    if not curve.x.size:
        return [f"{name} has no curve: {curve.ended}"]
    out = []
    if not curve.shown:
        out.append(
            f"{name} has no curve: its bound is {cut_from:g} or more from its first "
            "month, so only its area is drawn"
        )
    if curve.ended:
        at = _months_text(curve.x[-1])
        out.append(f"{name} ends early, at {at}: {curve.ended}")
    return out


def _proxies(
    mine: list[_Curve],
    shared: _Axes,
    variants: dict[str, int],
    *,
    named: bool,
    cut_from: float | None,
) -> list[Any]:
    """Return the legend's handles for the curves ``mine``.

    With ``named``, releases that share a kind and a start month have an entry each,
    by name; without it, one note says how they are told apart.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    drawn = [c for c in mine if c.x.size]
    several = {(c.panel, c.month) for c in drawn if variants[c.release]}
    alone, names = {}, []
    for curve in drawn:
        month = curve.month
        look = {"color": _COLORS[month - 1], "marker": _MARKERS[month - 1]}
        style, fill = _look(variants[curve.release])
        if named and (curve.panel, month) in several:
            kind = _PANELS[curve.panel][0]
            kind = kind[0].lower() + kind[1:]
            label = f"{_MONTHS[month - 1]} start, {kind}: {curve.release}"
            names.append(Line2D([], [], ls=style, fillstyle=fill, label=label, **look))
        else:
            label = f"{_MONTHS[month - 1]} start"
            alone[month] = Line2D([], [], ls="-", label=label, **look)
    out = [alone[m] for m in sorted(alone)] + names

    def line(label: str, **look: Any) -> None:
        out.append(Line2D([], [], label=label, **look))

    if several and not named:
        line(
            "other lines, open or half markers: more releases of one start month",
            color="0.3",
            ls="-.",
            marker="o",
            fillstyle="none",
        )
    if any(c.repeated[: c.cut].any() for c in drawn):
        line("repeated sensitivities", color="0.3", ls=":")
    if any(c.area is not None for c in drawn):
        out.append(Patch(color="0.3", alpha=BAND_ALPHA, label=_AREA))
    if any(np.isfinite(c.low[: c.cut]).any() for c in drawn):
        out.append(
            Patch(
                facecolor=(0.3, 0.3, 0.3, _ESTIMATE_ALPHA),
                edgecolor="0.3",
                ls=_ESTIMATE_LINE,
                label=_ESTIMATE,
            )
        )
    bar = {"ls": "none", "marker": "|", "ms": 8, "mew": 1.8, "color": "black"}
    if any(c.cut for c in drawn):
        said = f"from the next month on the bound is {cut_from:g} or more"
        if shared.edge_after_cut:
            # broken so that it is no wider than the entry it replaces: the widest one
            # sets how many columns the legend has
            said += (
                ":\nonly the band is drawn, from the uptake inside"
                "\nthe domain to that plus the bound"
            )
        else:
            said = f"cut: {said}"
        line(said, **bar)
    if any(c.cut == 0 for c in drawn):
        said = "cut in its first month"
        if shared.edge_after_cut:
            said = (
                f"the bound is {cut_from:g} or more from the first month:\n"
                "only the band is drawn"
            )
        line(said, **bar)
    if any(c.ended and c.cut is None for c in drawn):
        line(
            "ends here: the next month has no number",
            ls="none",
            marker="X",
            ms=7,
            mfc="white",
            mec="black",
        )
    if shared.span is not None:
        line(_reach(shared.span), color="0.35", ls=(0, (2, 3)))
    return out


def _legend(fig: Any, handles: list[Any], size: float) -> tuple[Any, float]:
    """Return a legend of ``handles`` that fits the page, and its height in inches.

    It has as many columns, up to 4, as fit side by side; a label that is too long for
    one column is wrapped.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if not handles:
        return None, 0.0
    renderer = FigureCanvasAgg(fig).get_renderer()
    room = PAGE_W - 0.2
    length = 3.2
    for columns in (4, 3, 2, 1, 0):
        if not columns:  # one column, and still too wide
            columns = 1
            text_w = room - (length + 1.0) * size / 72
            for handle in handles:
                label = handle.get_label()
                handle.set_label("\n".join(_wrap(label, text_w, size)))
            last = True
        else:
            last = False
        legend = fig.legend(
            handles=handles,
            loc="lower center",
            ncols=columns,
            fontsize=size,
            frameon=False,
            handlelength=length,
            borderaxespad=0,
            borderpad=0,
        )
        for text in legend.get_texts():
            text.set_parse_math(False)
        box = legend.get_window_extent(renderer)
        if last or box.width / fig.dpi <= room:
            break
        legend.remove()
    return legend, box.height / fig.dpi


def _place(legend: Any, fig: Any, bottom: float) -> None:
    """Put the lower edge of a legend ``bottom`` inches above the figure's."""
    if legend is not None:
        legend.set_bbox_to_anchor((0.5, bottom / fig.get_figheight()), fig.transFigure)


def _site_figure(
    site: _Site,
    mine: list[_Curve],
    shared: _Axes,
    variants: dict[str, int],
    cut_from: float | None,
) -> Any:
    from matplotlib.figure import Figure

    sizes = reference_scale()
    left, right, plot_h = 0.7, 0.2, 3.3
    text_w = PAGE_W - left - right
    title_pt, note_pt, small_pt = (
        sizes[role] for role in ("title", "axes_label", "tick_label")
    )
    title = _wrap(site.name, text_w, title_pt, "bold")
    notes = [line for n in site.notes for line in _wrap(n, text_w, note_pt)]
    said = [text for curve in mine for text in _undrawn(curve, cut_from)]
    if not mine:
        said = [f"no release matches {', '.join(site.releases)}"]
    said = [line for text in said for line in _wrap(text, text_w, small_pt)]
    blocks = (
        (title, title_pt, "bold"),
        (notes, note_pt, "normal"),
        (said, small_pt, "normal"),
    )
    head = 0.5 + sum(len(lines) * pt * 1.35 / 72 for lines, pt, _ in blocks)

    handles = _proxies(mine, shared, variants, named=True, cut_from=cut_from)
    foot = 0.55
    fig = Figure(figsize=(PAGE_W, head + plot_h + foot))
    # the legend says how tall it is, then the figure is laid out round it
    legend, legend_h = _legend(fig, handles, sizes["legend"])
    height = head + plot_h + foot + legend_h + 0.1
    fig.set_size_inches(PAGE_W, height)
    _place(legend, fig, 0.05)

    at = height - 0.1
    for lines, pt, weight in blocks:
        for line in lines:
            fig.text(
                left / PAGE_W,
                at / height,
                line,
                va="top",
                fontsize=pt,
                fontweight=weight,
                parse_math=False,
            )
            at -= pt * 1.35 / 72

    kinds = [k for k in _PANELS if any(c.panel == k for c in mine)] or [None]
    gap = 0.2
    width = (text_w - gap * (len(kinds) - 1)) / len(kinds)
    bottom = legend_h + 0.1 + foot
    for k, kind in enumerate(kinds):
        ax = fig.add_axes(
            (
                (left + k * (width + gap)) / PAGE_W,
                bottom / height,
                width / PAGE_W,
                plot_h / height,
            )
        )
        panel = [c for c in mine if c.panel == kind]
        _draw_panel(ax, panel, shared, variants, 1.0)
        ax.tick_params(labelsize=small_pt, labelleft=k == 0)
        if k == 0:
            ax.set_ylabel("Efficiency", fontsize=note_pt)
        if kind is not None:
            ax.set_title(_PANELS[kind][0], fontsize=note_pt)
    fig.text(
        (left + text_w / 2) / PAGE_W,
        (bottom - 0.45) / height,
        "Months since the release began",
        ha="center",
        fontsize=note_pt,
    )
    return fig


def _overview(
    sites: list[_Site],
    found: list[list[_Curve]],
    shared: _Axes,
    variants: dict[str, int],
    cut_from: float | None,
) -> Any:
    """Return one figure with a small panel, or one for each kind, for every site."""
    from matplotlib.figure import Figure

    sizes = reference_scale()
    text_pt, label_pt = sizes["tick_label"], sizes["colorbar_tick"]
    # the small panels' ticks and labels: the smallest size worth producing, since the
    # page's own scale has nothing below the size of the titles
    small_pt = MIN_PT
    kinds = [k for k in _PANELS if any(c.panel == k for m in found for c in m)]
    kinds = kinds or ["oae"]
    across = 4 if len(kinds) == 1 else 3
    rows = math.ceil(len(sites) / across)
    left, right, between, inner = 0.55, 0.15, 0.3, 0.07
    block_w = (PAGE_W - left - right - between * (across - 1)) / across
    width = (block_w - inner * (len(kinds) - 1)) / len(kinds)
    titles = [_wrap(s.name, block_w, text_pt) for s in sites]
    title_h = max(map(len, titles)) * text_pt * 1.25 / 72 + 0.06
    foot = 0.38  # the tick labels and the label of the x axis

    every = [c for mine in found for c in mine]
    handles = _proxies(every, shared, variants, named=False, cut_from=cut_from)
    fig = Figure(figsize=(PAGE_W, PAGE_H))
    legend, legend_h = _legend(fig, handles, text_pt)
    head = 0.34 + legend_h + 0.04  # the title above the legend
    # the panels take what a page leaves them
    plot_h = min(2.0, max(0.6, (PAGE_H - 0.6 - head - foot) / rows - title_h))
    height = head + rows * (title_h + plot_h) + foot
    fig.set_size_inches(PAGE_W, height)
    _place(legend, fig, height - head + 0.04)
    fig.text(
        0.5,
        1 - 0.08 / height,
        "All sites: efficiency against months since the release began",
        ha="center",
        va="top",
        fontsize=sizes["title"],
        fontweight="bold",
    )
    for n, (site, mine) in enumerate(zip(sites, found, strict=True)):
        row, column = divmod(n, across)
        x0 = left + column * (block_w + between)
        y0 = height - head - (row + 1) * (title_h + plot_h)
        fig.text(
            (x0 + block_w / 2) / PAGE_W,
            (y0 + plot_h + 0.04) / height,
            "\n".join(titles[n]),
            ha="center",
            va="bottom",
            fontsize=text_pt,
            parse_math=False,
        )
        for k, kind in enumerate(kinds):
            ax = fig.add_axes(
                (
                    (x0 + k * (width + inner)) / PAGE_W,
                    y0 / height,
                    width / PAGE_W,
                    plot_h / height,
                )
            )
            panel = [c for c in mine if c.panel == kind]
            _draw_panel(ax, panel, shared, variants, 0.6)
            last = n + across >= len(sites)
            ax.tick_params(
                labelsize=small_pt,
                length=2,
                pad=1,
                labelleft=column == 0 and k == 0,
                labelbottom=last,
            )
            tag = _PANELS[kind][1]
            have = sum(c.x.size > 0 for c in panel)
            if have < len(panel):
                tag += f", {have} of {len(panel)}"
            ax.text(
                0.04,
                0.96,
                "\n".join(_wrap(tag, 0.9 * width, small_pt)),
                transform=ax.transAxes,
                va="top",
                fontsize=small_pt,
                color="0.3",
                # beneath the curves and areas: its box must hide none
                **_ON_WHITE | {"zorder": 0.9},
            )
    fig.text(
        0.5,
        0.04 / height,
        "Months since the release began",
        ha="center",
        fontsize=label_pt,
    )
    fig.text(
        0.1 / PAGE_W,
        0.5,
        "Efficiency",
        va="center",
        rotation="vertical",
        fontsize=label_pt,
    )
    return fig


# -- the check ----------------------------------------------------------------------------


def _earliest(mine: list[_Curve], which: str) -> str:
    """Return ``month (release)`` of the first flag or cut among ``mine``, or ``""``."""
    at = [
        (c.months[i], c.release) for c in mine if (i := getattr(c, which)) is not None
    ]
    return "{} ({})".format(*min(at)) if at else ""


def _site_record(
    site: _Site,
    mine: list[_Curve],
    shared: _Axes,
    cut_before: int,
    thresholds: dict[str, float | None],
) -> dict[str, Any]:
    """Return what one site's record says, as fields of the record."""
    empty = [
        p for p in site.releases if not any(fnmatchcase(c.release, p) for c in mine)
    ]
    unmatched = [f"no release matches {', '.join(empty)}"] if empty else []
    if not mine:
        return {
            "message": f"could not evaluate: {unmatched[0]}",
            "level": UNEVALUATED,
        }
    numbers_for = [c.x[-1] for c in mine if c.x.size]
    missing = [text for c in mine for text in _undrawn(c, thresholds["cut_from"])]
    if not numbers_for:
        return {
            "message": "; ".join(
                ["could not evaluate: no curve", *missing, *unmatched]
            ),
            "level": UNEVALUATED,
        }
    drawn = sum(c.shown > 0 for c in mine)
    said = [
        f"{drawn} curve(s) drawn, of releases with numbers for "
        f"{_months_text(min(numbers_for))} to {_months_text(max(numbers_for))}",
        _reach(shared.span),
    ]
    if thresholds["cut_from"] is not None:
        said.append(f"{cut_before} curve(s) of the page are cut before that")
    for which, words, argument in (
        ("flag", "flagged", "flag_from"),
        ("cut", "cut", "cut_from"),
    ):
        if thresholds[argument] is None:
            continue
        first = _earliest([c for c in mine if c.x.size], which)
        said.append(f"first {words} in {first}" if first else f"none {words}")
    return {
        "message": "; ".join([*said, *missing, *unmatched]),
        "value": drawn,
        "level": "info",
    }


def _elsewhere_record(patterns: list[str], mine: list[_Curve]) -> dict[str, Any]:
    """Return what the record of the releases shown on another page says."""
    names = ", ".join(c.release for c in mine)
    said = [f"{len(mine)} release(s) shown on another page" + f": {names}" * bool(mine)]
    if empty := [
        p for p in patterns if not any(fnmatchcase(c.release, p) for c in mine)
    ]:
        said.append(f"no release matches {', '.join(empty)}")
    return {"message": "; ".join(said), "value": len(mine), "level": "info"}


def _rows(site: str, mine: list[_Curve]) -> list[dict[str, Any]]:
    return [
        {
            "release": c.release,
            "site": site,
            "kind": c.kind,
            "start": "" if np.isnat(c.start) else str(c.start.astype("datetime64[D]")),
            "months": c.x.size,
            "months_drawn": c.shown,
            "flagged_from": "" if c.flag is None else c.months[c.flag],
            "cut_from": "" if c.cut is None else c.months[c.cut],
            "last_value": c.y[-1] if c.y.size else np.nan,
        }
        for c in mine
    ]


def curves(
    tables: str | Path | Sequence[str | Path],
    sites: str | Path,
    *,
    flag_from: float | None = None,
    cut_from: float | None = None,
    edge_after_cut: bool = False,
) -> CheckResult:
    """Draw the efficiency curves of a run's releases, one figure for each site.

    For a suite's ``check:`` page. Each curve runs over the months after its release's
    start to the last in the table, or to the first without an efficiency.

    Parameters
    ----------
    tables
        One or more ``.nc`` tables of :func:`ocean_metrics.cdr_lite_curves.monthly` or
        :func:`~ocean_metrics.cdr_lite_curves.lower_edge`. A release is in one only.
    sites
        A YAML file with a list ``sites`` of ``{name, releases, notes}``: releases are
        names or ``fnmatch`` patterns (upper and lower case apart); notes, optional, are
        texts that stand under the site's title. The order is kept. Beside ``sites``,
        optionally, ``elsewhere``: names or patterns of releases that another page shows.
        They are not drawn and do not count in the shared axes or the dashed line.
    flag_from
        From a release's first month whose ``bound`` is at least this, the area between
        the curve and curve + ``bound`` is filled.
    cut_from
        From a release's first month whose ``bound`` is at least this, the curve is not
        drawn, only that area, which begins at the last month of the line.
    edge_after_cut
        Also draw a thin line on the lower edge of the area from the cut on, like that on
        its upper edge, and let the legend say what is drawn after a cut. It needs
        ``cut_from``, and changes no record and no table.

    Returns
    -------
    CheckResult
        A record ``cdr.curves.<site>`` (``info``, with the number of curves drawn;
        ``unevaluated`` when no release of the site has a number),
        ``cdr.curves.(elsewhere)`` (``info``) with the key ``elsewhere``, and
        ``cdr.curves.(unassigned)`` (``unevaluated``) if a release of the tables is in
        neither. All are ``unevaluated``, with the cause ``fault`` and no figure, when a
        table or the sites file cannot be read. The table has a row for each release,
        with ``months`` (with a number), ``months_drawn`` (before the cut) and
        ``last_value``, the last number, also past a cut. The figures are the overview
        and one for each site. A dashed line marks the months that every release with a
        curve or area has numbers for.

    Raises
    ------
    ValueError
        If an argument or the sites file is wrong, two releases of the tables have one
        name (in one table or in two), or two of the sites and ``elsewhere`` match one
        release.
    """
    thresholds = {"flag_from": flag_from, "cut_from": cut_from}
    for argument, value in thresholds.items():
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not (math.isfinite(value) and value >= 0)
        ):
            raise ValueError(f"{argument}: give a number of 0 or more, not {value!r}")
    if not isinstance(edge_after_cut, bool):
        raise ValueError(f"edge_after_cut: give true or false, not {edge_after_cut!r}")
    if edge_after_cut and cut_from is None:
        raise ValueError("edge_after_cut: give cut_from too, without it nothing is cut")
    paths = [tables] if isinstance(tables, (str, Path)) else list(tables)
    if not paths:
        raise ValueError("no tables were given")
    source = cdr_lite._name_files([*paths, sites])

    def record(name: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr.curves.{name}", source=source, quantity=name, **fields
        )

    def nothing(names: list[str], why: str) -> CheckResult:
        message = f"could not evaluate: {why}"
        return CheckResult(
            [record(n, message=message, level=UNEVALUATED, cause=FAULT) for n in names]
        )

    try:
        named, elsewhere = _read_sites(sites)
    except OSError as exc:
        return nothing(["(all)"], str(exc))
    found: list[_Curve] = []
    for path in paths:
        try:
            found += _read_curves(path, flag_from, cut_from)
        except (OSError, ValueError, KeyError) as exc:
            why = f"the table {str(path)!r} cannot be used: {exc}"
            return nothing([s.name for s in named], why)
    releases = [c.release for c in found]
    if twice := sorted({r for r in releases if releases.count(r) > 1}):
        raise ValueError(f"tables: more than one release named {', '.join(twice)}")

    by_site, away = _assign(named, elsewhere or [], found)
    drawn = [c for mine in by_site for c in mine]
    shared = _shared(drawn, edge_after_cut)
    variants: dict[str, int] = {}
    for mine in by_site:
        variants |= _variants(mine)
    cut_before = sum(
        c.cut is not None and (c.x[c.cut - 1] if c.cut else 0) < shared.span
        for c in drawn
        if c.x.size
    )
    records = [
        record(site.name, **_site_record(site, mine, shared, cut_before, thresholds))
        for site, mine in zip(named, by_site, strict=True)
    ]
    if elsewhere is not None:
        records.append(record("(elsewhere)", **_elsewhere_record(elsewhere, away)))
    placed = {c.release for c in [*drawn, *away]}
    left = [c for c in found if c.release not in placed]
    if left:
        records.append(
            record(
                "(unassigned)",
                message="could not evaluate: no site names these releases of the "
                f"tables: {', '.join(c.release for c in left)}",
                value=len(left),
                level=UNEVALUATED,
            )
        )
    rows = [
        row
        for site, mine in zip(named, by_site, strict=True)
        for row in _rows(site.name, mine)
    ]
    rows += _rows("(elsewhere)", away) + _rows("", left)

    look = (shared, variants, cut_from)
    figures = {"overview": partial(_overview, named, by_site, *look)}
    for n, (site, mine) in enumerate(zip(named, by_site, strict=True), 1):
        slug = re.sub(r"[^A-Za-z0-9]+", "-", site.name).strip("-")[:40]
        figures[f"site-{n:02d}-{slug}"] = partial(_site_figure, site, mine, *look)
    return CheckResult(records, pd.DataFrame(rows), figures)
