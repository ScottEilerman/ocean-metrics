"""Limits as data: when a check's finding is a pass, a report or a stop, and why.

Every number a check judges is judged against a limit read from YAML, never one written
into the code. The package ships its defaults in ``limits.yaml`` beside this module; a
suite's ``limits: <file>`` names a site profile whose entries replace the defaults of
the same name (:func:`load`). A limits file has three sections, each a mapping of names
to a :class:`Limit`:

``ranges``
    Per variable of model output (:func:`ocean_metrics.health`) and input files
    (:func:`ocean_metrics.input_health`): the values one ocean cell may hold. ``pH`` is
    every pH variable (``MARBL_PH_3D``, ``PH_ALT_CO2``, ...), and ``*`` every variable
    with no entry of its own, a concentration. A boundary file's side suffix
    (``temp_south``) is dropped before the lookup. A CDR-Lite tracer's name without its
    number (``CDR_OAE_ALK``) is that tracer of every release.
``rivers``
    Per tracer of the river forcing (:func:`ocean_metrics.rivers`): the values river
    water may carry. ``*`` is any other tracer.
``checks``
    Per check ``id`` (``health.nonfinite``, ``halifax.cfl_hotspots``): the number a
    check's record carries -- a count, a share, a ratio, a project's own measure.
    A name that ends in ``.*`` is the entry of every id that starts with what is before
    the star and has no entry of its own; of several, the longest
    (:meth:`Limits.check_name`).

A :class:`Limit` gives ``info``, ``report`` and ``stop`` rules (:class:`Rule`), each one
rule or a list, and the ``basis`` of its numbers. A rule names the values that are
outside it (``below``, ``above``). In ``ranges`` it is applied to every ocean cell, and
the rule applies when more than ``share_pct`` percent of the cells it counts are outside
at some step; ``where`` narrows the cells it counts by the depth of the bottom
(:class:`Where`). Halifax's "T below -2 C stops, except in cells shallower than 20 m"::

    ranges:
      temp:
        report: {below: -2.0, above: 25.0}
        stop:
          - {below: -2.0, where: {bottom_deeper_than: 20}}
          - {below: -3.0}
          - {above: 25.0}
        basis: "D41: shelf water near freezing; shallow cells may dip below -2 C."

The level of a finding is the most severe whose rules any value breaks: ``stop`` over
``report`` over ``info``, else ``pass``. See "Limits" in ``docs/guide/checks.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from ocean_metrics.checks import LEVELS
from ocean_metrics.roms import CDR_LITE_TRACERS

__all__ = [
    "DEFAULT_FILE",
    "SECTIONS",
    "Limit",
    "Limits",
    "Missing",
    "RangeVerdict",
    "Rule",
    "Where",
    "computed_cells",
    "count_cells",
    "is_ph",
    "load",
    "resolve",
]

#: The limits the package ships: every number the built-in checks judge by.
DEFAULT_FILE = Path(__file__).with_name("limits.yaml")

#: The sections of a limits file, in order.
SECTIONS = ("ranges", "rivers", "checks")

#: The levels a :class:`Limit`'s rules give, least severe first: the judged levels of
#: :data:`ocean_metrics.checks.LEVELS` above ``pass``.
_RULE_LEVELS = LEVELS[1:]

#: The built-in checks judged by a ``ranges:`` or ``rivers:`` entry (or the run itself),
#: never by a ``checks:`` entry of their own id.
_NOT_CHECK_IDS = re.compile(r"^(health|inputs|rivers|check)\.(range|page)$")

#: The check whose ``checks:`` entry sets the threshold sudden steps are looked for at.
_STEP_CHECK = "health.step"

#: The side a boundary file's variable names end with (``temp_south``).
_SIDE_SUFFIX = re.compile(r"_(south|north|east|west)$")

#: A CDR-Lite tracer's number: ``CDR_OAE_ALK73``, also inside ``FG_CDR_DOR_DIC2``. A run
#: carries one tracer per release, so an entry may name them all by leaving it out.
_TRACER_NUMBER = re.compile(rf"(?<={'|'.join(CDR_LITE_TRACERS)})\d+")


def is_ph(name: str) -> bool:
    """Return whether ``name`` is a pH variable (``pH``, ``MARBL_PH_3D``, ...)."""
    return "_PH_" in name or name.upper().split("_")[0] == "PH"


class Where(BaseModel):
    """Which cells a range rule counts, by the depth of the bottom (``h``, in m).

    ``bottom_deeper_than: 20`` counts only cells over water deeper than 20 m;
    ``bottom_shallower_than`` only cells over water shallower than that. Both may be
    given (a band of depths).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    bottom_deeper_than: float | None = None
    bottom_shallower_than: float | None = None

    @model_validator(mode="after")
    def _says_something(self) -> Where:
        if self.bottom_deeper_than is None and self.bottom_shallower_than is None:
            raise ValueError(
                "where: needs bottom_deeper_than or bottom_shallower_than (m)"
            )
        return self

    def mask(self, h: Any) -> Any:
        """Return which cells count, for the bottom depth ``h`` (an array)."""
        keep = h == h  # True wherever h is a number
        if self.bottom_deeper_than is not None:
            keep = keep & (h > self.bottom_deeper_than)
        if self.bottom_shallower_than is not None:
            keep = keep & (h < self.bottom_shallower_than)
        return keep

    def text(self) -> str:
        parts = []
        if self.bottom_deeper_than is not None:
            parts.append(f"deeper than {self.bottom_deeper_than:g} m")
        if self.bottom_shallower_than is not None:
            parts.append(f"shallower than {self.bottom_shallower_than:g} m")
        return "where the bottom is " + " and ".join(parts)


class Rule(BaseModel):
    """Values outside a rule: below ``below`` or above ``above`` (either may be absent).

    For a cell-wise range, ``share_pct`` is how much of the counted cells (percent)
    may be outside at a step before the rule applies, and ``where`` which cells are
    counted. A rule of a ``checks`` or ``rivers`` entry judges one number and takes
    neither.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    below: float | None = None
    above: float | None = None
    share_pct: float = Field(default=0.0, ge=0.0)
    where: Where | None = None

    @model_validator(mode="after")
    def _bounded(self) -> Rule:
        if self.below is None and self.above is None:
            raise ValueError("a rule needs below: or above: (or both)")
        for key in ("below", "above"):
            value = getattr(self, key)
            if value is not None and not math.isfinite(value):
                raise ValueError(
                    f"a rule's {key}: must be a finite number, got {value}"
                )
        if not math.isfinite(self.share_pct) or self.share_pct >= 100:
            raise ValueError(
                f"a rule's share_pct: is the percentage of cells that may be outside it "
                f"(0 to under 100: at 100 it could never apply), got {self.share_pct}"
            )
        if self.below is not None and self.above is not None:
            if self.below > self.above:
                raise ValueError(
                    f"a rule's below: ({self.below:g}) is above its above: "
                    f"({self.above:g})"
                )
        return self

    def bounds(self) -> tuple[float, float]:
        """Return ``(below, above)``, ``-inf``/``inf`` for a side with no bound."""
        return (
            -math.inf if self.below is None else self.below,
            math.inf if self.above is None else self.above,
        )

    def is_nonnegative(self) -> bool:
        """Whether this is "not below zero" alone, anywhere: a concentration's rule."""
        return self.below == 0 and self.above is None and self.where is None

    def counted(self) -> dict[str, Any]:
        """Return what a cell count depends on: the bounds and ``where``, not the rest.

        ``share_pct`` and the basis only judge counts already made.
        """
        return self.model_dump(mode="json", include={"below", "above", "where"})

    def outside(self, x: Any) -> Any:
        """Return whether ``x`` (a number or an array) breaks the rule; NaN never does."""
        out = False
        if self.below is not None:
            out = out | (x < self.below)
        if self.above is not None:
            out = out | (x > self.above)
        return out

    def text(self) -> str:
        """Return the rule in words: ``below -2``, ``outside -2.5 to 36``, ..."""
        if self.below is not None and self.above is not None:
            text = f"outside {self.below:g} to {self.above:g}"
        elif self.below is not None:
            text = f"below {self.below:g}"
        else:
            text = f"above {self.above:g}"
        if self.where is not None:
            text += f" {self.where.text()}"
        if self.share_pct:
            text += f" in more than {self.share_pct:g}% of cells"
        return text


@dataclass(frozen=True)
class Missing:
    """How many ocean cells of a block hold a ranges entry's ``missing_value``.

    ``n`` in all, ``n_inside`` of them off the domain's edge ring (the outer row and
    column of the field's last two axes), and ``n_ocean_inside``: the ocean cells off
    that ring. MARBL, as ucla-roms runs it, does not compute on the edge ring, so its
    ``missing_value`` there is expected; inside it, it is not. The ring is the domain's
    only where the field is the whole grid; a window that reaches an edge keeps that
    edge's cells on its own outer row or column.
    """

    n: int = 0
    n_inside: int = 0
    n_ocean_inside: int = 0


def _inside(shape: tuple[int, ...]) -> Any:
    """Return the boolean of the cells off the edge ring of the last two axes."""
    inside = np.zeros(shape[-2:], dtype=bool)
    inside[1:-1, 1:-1] = True
    return inside


def computed_cells(x: Any, ok: Any, missing_value: float | None) -> tuple[Any, Missing]:
    """Return ``(fin, missing)``: ``x``'s cells a scan counts, and those it leaves out.

    ``fin`` is the finite cells of ``ok`` (the ocean, broadcast against ``x``) that hold
    a computed value: not ``missing_value``, the value a ranges entry says the model
    writes where it does not compute (:attr:`Limit.missing_value`). A nonzero value
    matches to within float32 rounding, as a file written in single precision holds
    it; 0 matches exactly.
    ``missing`` counts the ocean cells holding it (:class:`Missing`); they are neither
    counted against the rules nor non-finite.
    """
    fin = np.isfinite(x)
    fin &= ok
    if missing_value is None:
        return fin, Missing()
    tol = abs(missing_value) * float(np.finfo(np.float32).eps)
    unset = fin & (np.abs(x - missing_value) <= tol)
    fin &= ~unset
    inside = _inside(x.shape)
    per_level = x.size // ok.size
    return fin, Missing(
        n=int(np.count_nonzero(unset)),
        n_inside=int(np.count_nonzero(unset & inside)),
        n_ocean_inside=int(np.count_nonzero(ok & inside)) * per_level,
    )


def count_cells(
    rules: list[tuple[str, Rule]], x: Any, fin: Any, h: Any = None
) -> tuple[Any, int]:
    """Count one block of a field against ``rules``: ``(counts, n_bad)``.

    ``x`` is the block, ``fin`` its finite ocean cells (a boolean array of ``x``'s
    shape), ``h`` the bottom depth on the same horizontal points (broadcast against
    ``x``; ``None`` when unknown). ``counts`` has a row ``[n_out, n_in]`` per rule: the
    cells it counts (``fin``, or those its ``where`` keeps) and how many of those are
    outside it; a rule with a ``where`` and no ``h`` counts ``[0, 0]``. ``n_bad`` is
    the cells outside any ``report`` or ``stop`` rule, within that rule's ``where``. At
    most three block-sized masks are live at a time.
    """
    counts = np.zeros((len(rules), 2), dtype=np.int64)
    bad = None
    n_fin = None
    for i, (level, rule) in enumerate(rules):
        if rule.where is None:
            inside = fin
            if n_fin is None:
                n_fin = int(np.count_nonzero(fin))
            n_in = n_fin
        elif h is None:
            continue
        else:
            inside = fin & rule.where.mask(h)
            n_in = int(np.count_nonzero(inside))
        out = inside & rule.outside(x)
        counts[i] = (int(np.count_nonzero(out)), n_in)
        if level in ("report", "stop"):
            bad = out if bad is None else bad | out
        del inside, out
    return counts, 0 if bad is None else int(np.count_nonzero(bad))


@dataclass(frozen=True)
class RangeVerdict:
    """How a :class:`Limit`'s range rules judge a variable's steps (:meth:`Limit.evaluate`).

    ``level`` is the most severe level with an applying rule (``pass`` if none);
    ``rule`` the deciding rule (of that level, the one with the highest worst share;
    ``None`` for a pass), ``share`` its worst share (percent of the cells it counts),
    ``step`` the position of that step, ``latest`` its share at the last step, and
    ``n_out``/``n_in`` its counts at the worst step.
    """

    level: str = "pass"
    rule: Rule | None = None
    share: float = 0.0
    step: int = 0
    latest: float = 0.0
    n_out: int = 0
    n_in: int = 0

    @property
    def negative(self) -> bool:
        """Whether the deciding rule is "not below zero" alone: a negative value."""
        return self.rule is not None and self.rule.is_nonnegative()


def _rules(value: Any) -> Any:
    """Let a level be written as one rule (a mapping) as well as a list of them."""
    return [value] if isinstance(value, dict) else value


class Limit(BaseModel):
    """The rules of one name (a variable, a tracer, a check) and the basis for them.

    A ``ranges`` entry may also give ``missing_value``: a value the model writes where
    it does not compute (MARBL's 0 for pH). Cells holding it are not counted against
    the rules, nor as non-finite (:func:`computed_cells`). Off the domain's edge ring,
    in a field computed elsewhere, they are judged by ``health.not_computed``
    (``inputs.not_computed``); a field holding it in every ocean cell of every step by
    ``health.never_computed`` (``inputs.never_computed``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    info: list[Rule] = Field(default_factory=list)
    report: list[Rule] = Field(default_factory=list)
    stop: list[Rule] = Field(default_factory=list)
    missing_value: float | None = None
    basis: str = Field(min_length=1)

    @field_validator("missing_value")
    @classmethod
    def _finite_missing_value(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError(
                "missing_value must be a finite number (NaN is non-finite already)"
            )
        return v

    _one_or_many = field_validator("info", "report", "stop", mode="before")(
        lambda cls, v: _rules(v)
    )

    @model_validator(mode="after")
    def _has_a_rule(self) -> Limit:
        if not (self.info or self.report or self.stop):
            raise ValueError("a limit needs at least one info:, report: or stop: rule")
        return self

    def rules(self) -> list[tuple[str, Rule]]:
        """Return ``(level, rule)`` for every rule, least severe level first."""
        return [(level, r) for level in _RULE_LEVELS for r in getattr(self, level)]

    def report_bounds(self) -> tuple[float, float]:
        """Return the first report rule's :meth:`Rule.bounds`; ``(-inf, inf)`` if none.

        The plausible range a table or figure shows for a variable.
        """
        return self.report[0].bounds() if self.report else (-math.inf, math.inf)

    def evaluate(self, counts: Any) -> RangeVerdict:
        """Return how the rules judge a variable from its per-step cell counts.

        ``counts`` is ``(steps, rules, 2)``: :func:`count_cells`' ``[n_out, n_in]`` per
        rule (in :meth:`rules` order) at each step. A rule's share at a step is ``100 *
        n_out / n_in`` (0 when it counts no cell); it *applies* when its worst share is
        more than its ``share_pct``. See :class:`RangeVerdict`.
        """
        rules = self.rules()
        counts = np.asarray(counts, dtype=float).reshape(-1, len(rules), 2)
        if not len(counts):
            return RangeVerdict()
        n_out, n_in = counts[..., 0], counts[..., 1]
        share = np.divide(100.0 * n_out, n_in, out=np.zeros_like(n_out), where=n_in > 0)
        best: tuple[int, float] | None = None
        verdict = RangeVerdict()
        for i, (level, rule) in enumerate(rules):
            k = int(np.argmax(share[:, i]))
            worst = float(share[k, i])
            if not worst > rule.share_pct:
                continue
            rank = _RULE_LEVELS.index(level)
            if best is None or (rank, worst) > best:
                best = (rank, worst)
                verdict = RangeVerdict(
                    level=level,
                    rule=rule,
                    share=worst,
                    step=k,
                    latest=float(share[-1, i]),
                    n_out=int(n_out[k, i]),
                    n_in=int(n_in[k, i]),
                )
        return verdict

    def level(self, value: float) -> str:
        """Return the level of one number: the most severe level whose rule it breaks.

        An infinite value breaks every rule on its side; NaN breaks none (a caller
        that has NaN cannot judge, and says so).
        """
        for level in reversed(_RULE_LEVELS):
            if any(bool(r.outside(value)) for r in getattr(self, level)):
                return level
        return "pass"

    def text(self) -> str:
        """Return the rules in words, by level: ``report below 0; stop above 3``."""
        return "; ".join(
            f"{level} {' or '.join(r.text() for r in getattr(self, level))}"
            for level in _RULE_LEVELS
            if getattr(self, level)
        )


class Limits(BaseModel):
    """A whole limits file: ``ranges``, ``rivers`` and ``checks`` (see the module).

    Build one with :func:`load`. It remembers where each entry came from (the shipped
    defaults or a site file) and the files' hashes, for the records and the manifest.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    ranges: dict[str, Limit] = Field(default_factory=dict)
    rivers: dict[str, Limit] = Field(default_factory=dict)
    checks: dict[str, Limit] = Field(default_factory=dict)

    #: ``{(section, name): "default" or the site file's path}``
    _origin: dict[tuple[str, str], str] = PrivateAttr(default_factory=dict)
    #: what :meth:`info` reports
    _files: dict[str, Any] = PrivateAttr(default_factory=dict)
    #: ``(section, name)`` of every entry a lookup has returned (see :meth:`unused`).
    #: Lookups add to it, so they stay on the calling thread: the scans resolve every
    #: variable's rules before their worker threads start.
    _used: set[tuple[str, str]] = PrivateAttr(default_factory=set)

    @model_validator(mode="after")
    def _names_that_can_match(self) -> Limits:
        for name in self.ranges:
            if _SIDE_SUFFIX.search(name):
                raise ValueError(
                    f"ranges: {name}: a boundary side is dropped before a variable is "
                    f"looked up, so this entry would never be used -- name it "
                    f"{_SIDE_SUFFIX.sub('', name)!r}"
                )
        for name in self.checks:
            if "*" in name.removesuffix(".*") or name == ".*":
                raise ValueError(
                    f"checks: {name}: a star is only the end of a name, after a dot: "
                    "'a_check.*' is every id that starts with 'a_check.'"
                )
            if _NOT_CHECK_IDS.match(name):
                raise ValueError(
                    f"checks: {name}: this check is judged by its ranges: or rivers: "
                    "entries (or is the run's own record), not by a checks: entry"
                )
        step = self.checks.get(_STEP_CHECK)
        if step is not None and not any(r.above is not None for _, r in step.rules()):
            raise ValueError(
                f"checks: {_STEP_CHECK}: needs a rule with above: -- how many times "
                "the median rate of change a sudden step is looked for at"
            )
        return self

    @model_validator(mode="after")
    def _no_missing_value_for_every_variable(self) -> Limits:
        if "*" in self.ranges and self.ranges["*"].missing_value is not None:
            raise ValueError(
                "ranges: '*': missing_value: would leave that value out of every "
                "variable with no entry of its own (an all-zero tracer would read as "
                "not computed); give it on the entries of the variables that use it"
            )
        return self

    @model_validator(mode="after")
    def _one_number_per_rule(self) -> Limits:
        for section in ("rivers", "checks"):
            for name, limit in getattr(self, section).items():
                if limit.missing_value is not None:
                    raise ValueError(
                        f"{section}: {name}: missing_value: is for cell-wise ranges "
                        f"(the ranges: section); a {section}: entry judges one number"
                    )
                for level, rule in limit.rules():
                    if rule.where is not None or rule.share_pct:
                        raise ValueError(
                            f"{section}: {name}: {level}: where: and share_pct: are "
                            "for cell-wise ranges (the ranges: section); a "
                            f"{section}: rule judges one number"
                        )
        return self

    # -- looking a name up

    def range_for(self, variable: str) -> tuple[str, Limit]:
        """Return ``(entry name, Limit)`` of a variable's cell-wise range.

        Its own entry (after dropping a boundary side suffix), else for a CDR-Lite
        tracer the entry of its name without the number (``CDR_OAE_ALK`` for
        ``CDR_OAE_ALK73``), else ``pH`` for a pH variable, else ``*``.
        """
        base = _SIDE_SUFFIX.sub("", variable)
        numberless = _TRACER_NUMBER.sub("", base)
        for name in (base, numberless, "pH" if is_ph(base) else None, "*"):
            if name is not None and name in self.ranges:
                self._used.add(("ranges", name))
                return name, self.ranges[name]
        raise KeyError(f"limits: ranges: has no entry for {variable!r} and no '*'")

    def river_for(self, tracer: str) -> tuple[str, Limit]:
        """Return ``(entry name, Limit)`` of a river tracer: its own entry, else ``*``."""
        for name in (tracer, "*"):
            if name in self.rivers:
                self._used.add(("rivers", name))
                return name, self.rivers[name]
        raise KeyError(f"limits: rivers: has no entry for {tracer!r} and no '*'")

    def check_name(self, id: str) -> str | None:
        """Return the name of the ``checks`` entry that judges a check ``id``, or ``None``.

        Its own entry, else the longest ``prefix.*`` whose ``prefix.`` the id starts
        with. An id that no ``checks`` entry may judge (``health.range``, ``*.page``)
        has none.
        """
        if _NOT_CHECK_IDS.match(id):
            return None
        if id in self.checks:
            return id
        patterns = [
            name
            for name in self.checks
            if name.endswith(".*") and id.startswith(name[:-1])
        ]
        return max(patterns, key=len, default=None)

    def check_for(self, id: str) -> Limit | None:
        """Return the ``checks`` entry that judges a check ``id``, or ``None``."""
        name = self.check_name(id)
        if name is None:
            return None
        self._used.add(("checks", name))
        return self.checks[name]

    def unused(self) -> list[str]:
        """Return the site file's entries no lookup has used, as ``section: name``.

        A misspelled variable or check id in a site file is not an error when it loads
        (any name may be a project's own); after a run, this names the entries that
        judged nothing, so a rule that never applied does not go unnoticed.
        """
        return [
            f"{section}: {name}"
            for (section, name) in self._origin
            if (section, name) not in self._used
        ]

    # -- what judged a record

    def describe(self, section: str, name: str) -> dict[str, Any]:
        """Return a limit as a check record carries it: rules, basis and origin.

        In ``checks``, ``name`` may be a check's id: the ``name`` returned is that of
        the entry that judges it (:meth:`check_name`).
        """
        if section == "checks":
            name = self.check_name(name) or name
        limit = getattr(self, section)[name]
        return {
            "section": section,
            "name": name,
            **limit.model_dump(mode="json", exclude_defaults=True),
            "from": self._origin.get((section, name), "default"),
        }

    def fingerprint(self, section: str, names: list[str]) -> str:
        """Return a hash of the rules ``names`` resolve to, for a cache key.

        A scan's counts depend on the rules it counted against (their levels, bounds
        and ``where``) and on the entry's ``missing_value`` (which cells are counted);
        a change to any of them must miss the cache. A rule's ``share_pct`` and an
        entry's basis only judge the counts, and are left out.
        """
        look = {"ranges": self.range_for, "rivers": self.river_for}[section]
        payload = {}
        for name in sorted(set(names)):
            _, limit = look(name)
            payload[name] = {
                "rules": [[level, r.counted()] for level, r in limit.rules()],
                "missing_value": limit.missing_value,
            }
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def info(self) -> dict[str, Any]:
        """Return which files these limits came from, with their sha256 hashes."""
        return dict(self._files)

    def to_yaml(self) -> str:
        """Return the limits in force as YAML, under a line naming the site file."""
        import yaml

        data = self.model_dump(mode="json", exclude_defaults=True)
        head = "# The limits that judged this run: the shipped defaults"
        if self._files.get("file"):
            head += f", with the entries of {self._files['file']}"
        return head + ".\n" + yaml.safe_dump(data, sort_keys=False)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> Limits:
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"limits: {path} is empty")
    if not isinstance(raw, dict):
        raise ValueError(f"limits: {path} must be a mapping of {list(SECTIONS)}")
    try:
        return Limits.model_validate(raw)
    except ValueError as exc:
        raise ValueError(f"limits: {path}: {exc}") from exc


def resolve(limits: Limits | str | Path | None) -> Limits:
    """Return ``limits`` as :class:`Limits`: given, loaded from a path, or the defaults."""
    if isinstance(limits, Limits):
        return limits
    return load(limits)


def load(path: str | Path | None = None) -> Limits:
    """Return the limits in force: the shipped defaults, with ``path``'s entries over them.

    A site file's entry replaces the default of the same section and name whole (its
    rules and basis); everything it does not name keeps the default. ``None`` is the
    defaults alone. A file that is empty, or that does not parse or validate, raises
    :class:`ValueError` naming it.
    """
    default = _read(DEFAULT_FILE)
    files: dict[str, Any] = {
        "file": None,
        "sha256": None,
        "default_sha256": _sha256(DEFAULT_FILE),
    }
    if path is None:
        default._files = files
        return default
    path = Path(path).expanduser().resolve()
    site = _read(path)
    merged = {s: {**getattr(default, s), **getattr(site, s)} for s in SECTIONS}
    out = Limits.model_validate(
        {s: {k: v.model_dump() for k, v in m.items()} for s, m in merged.items()}
    )
    out._origin = {(s, name): str(path) for s in SECTIONS for name in getattr(site, s)}
    out._files = {**files, "file": str(path), "sha256": _sha256(path)}
    return out
