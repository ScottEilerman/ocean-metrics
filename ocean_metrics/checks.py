r"""Check records and the verdict: what every check found, in one shape.

A check -- the run-health scan (:func:`ocean_metrics.health`), the input-file scan
(:func:`ocean_metrics.input_health`), the river-forcing scan
(:func:`ocean_metrics.rivers`), or a project's own function -- reports what it found as
:class:`CheckRecord`\ s: one per thing it judged, each with a ``level``.

* ``pass``: checked, and within its limit.
* ``info``: worth knowing, not wrong.
* ``report``: outside the report limit: a person should look.
* ``stop``: outside the stop limit: a run that gates on its checks should not go on.
* ``unevaluated``: the check could not say (a value that is NaN, a check that failed).
  It is never a pass, and it never stops a run by itself.

A suite run collects every record into ``checks.json`` beside its report and gives the
**verdict**, the worst level of all its records, in the order of
:data:`VERDICT_ORDER`: could-not-evaluate ranks above ``report`` and below ``stop``.
The verdict is separate from the run's exit code, which says whether the pages drew.
See ``docs/guide/checks.md``.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from ocean_metrics.limits import Limits

__all__ = [
    "LEVELS",
    "UNEVALUATED",
    "VERDICT_ORDER",
    "CheckRecord",
    "CheckResult",
    "as_json",
    "describe",
    "judge",
    "verdict",
    "writable",
    "write",
]

#: The levels a judged record can have, from least to most severe.
LEVELS = ("pass", "info", "report", "stop")

#: The level of a record whose number could not be had or judged.
UNEVALUATED = "unevaluated"

#: How a verdict ranks the levels, least severe first. Could-not-evaluate is above
#: ``report``, so a check that said nothing never reads as a pass, and below ``stop``,
#: so it never stops a run by itself.
VERDICT_ORDER = ("pass", "info", "report", UNEVALUATED, "stop")

Level = Literal["pass", "info", "report", "unevaluated", "stop"]


class CheckRecord(BaseModel):
    """One thing a check judged: what, where, when, its number and its level.

    Attributes
    ----------
    id
        The check that made it, dotted: ``health.range``, ``inputs.nonfinite``, or a
        project's own (``halifax.cfl_hotspots``).
    source
        What it read: a catalog source name, or a file or folder.
    quantity
        The variable or derived quantity judged (``temp``, ``KE``, ``river_volume``),
        ``(all)`` for the whole source.
    value
        The number judged, in the check's own terms (a percentage of cells, a count, a
        maximum); ``None`` when the check has no number. A value that is NaN or
        infinite cannot be judged: it is kept as ``None``, and the record is
        ``unevaluated`` unless its check gave it ``stop`` (a run that blew up may have
        no finite number left to judge, and that must still stop).
    where
        Where the finding is, as plain values (``{"time": ..., "lon": ..., "lat":
        ..., "depth": ...}``); empty for the whole domain.
    when
        The window the check covered, an ISO time or ``start/end``; ``None`` for a
        source with no time axis.
    limit
        The limit that judged it, with its basis.
    level
        One of :data:`LEVELS`, or ``unevaluated``. ``None`` from a check that gives no
        level; :func:`judge` then makes it ``unevaluated``.
    message
        What was found, in plain words.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    source: str
    quantity: str
    value: float | None = None
    where: dict[str, Any] = Field(default_factory=dict)
    when: str | None = None
    limit: dict[str, Any] | None = None
    level: Level | None = None
    message: str

    @model_validator(mode="before")
    @classmethod
    def _non_finite_cannot_be_judged(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for key in ("where", "limit"):  # plain JSON values, NaN dropped
            if isinstance(data.get(key), dict):
                data = {**data, key: _plain(data[key])}
        number = _number(data.get("value"))
        if number is not None and not math.isfinite(number):
            data = {
                **data,
                "value": None,
                "level": "stop" if data.get("level") == "stop" else UNEVALUATED,
                "message": f"{data.get('message', '')} (its value is {number}, "
                "so it could not be judged)".lstrip(),
            }
        return data


@dataclass(frozen=True)
class CheckResult:
    """What a check function returns to give its page more than its records.

    Attributes
    ----------
    records
        The check records, as a function would return them alone.
    table
        A :class:`~pandas.DataFrame`, written as a CSV file under the report's
        ``metrics/``, or ``None``.
    figures
        ``{suffix: draw}``: ``draw()`` returns a matplotlib figure, which follows the
        table of records in the report, its file name ending in ``-<suffix>``. It is
        called after the records are judged and kept, so a figure that fails to draw
        costs no record.
    """

    records: list[CheckRecord]
    table: Any = None
    figures: Mapping[str, Callable[[], Any]] = field(default_factory=dict)


def _number(value: Any) -> float | None:
    """Return ``value`` as the float pydantic would make of it, or ``None`` if none.

    So a value given as text (``"nan"``) or a :class:`~decimal.Decimal` is seen for
    the number it is before it is judged.
    """
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (numbers.Number, str, bytes, bytearray)) and not hasattr(
        value, "__float__"
    ):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None  # not a number: pydantic says so


def _plain(value: Any) -> Any:
    """Return ``value`` as plain JSON: times as ISO text, numpy scalars as Python ones.

    Mappings and lists are walked; a NaN (or NaT) becomes ``None``, and a mapping
    drops the keys that hold one.
    """
    if isinstance(value, dict):
        out = {str(k): _plain(v) for k, v in value.items()}
        return {k: v for k, v in out.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "isoformat"):  # datetime, pandas Timestamp
        return None if value != value else value.isoformat()  # NaT != NaT
    if hasattr(value, "item") and not isinstance(value, str):
        value = value.item()  # a numpy scalar
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def judge(record: CheckRecord, limits: Limits | None = None) -> CheckRecord:
    """Return ``record`` with its level, judged by ``limits`` where they have a say.

    A record whose ``id`` has an entry in the limits' ``checks`` section, and whose
    value is a number, gets that entry's level for it and the entry as its ``limit``,
    whatever level it came with: the limits file is where a level is decided, so
    changing it changes the verdict. The exception is an ``unevaluated`` record: its
    check said it could not judge, and a number beside that is never made a pass. Any
    other record keeps its own level; one with none cannot be judged, and is
    ``unevaluated``.
    """
    if record.level == UNEVALUATED:
        return record
    entry = limits.check_for(record.id) if limits is not None else None
    if entry is not None and record.value is not None:
        return record.model_copy(
            update={
                "level": entry.level(record.value),
                "limit": limits.describe("checks", record.id),
            }
        )
    if record.level is not None:
        return record
    return record.model_copy(
        update={
            "level": UNEVALUATED,
            "message": f"{record.message} (no level, and no limit for {record.id!r})",
        }
    )


def verdict(records: Iterable[CheckRecord]) -> str:
    """Return the worst level of ``records`` (:data:`VERDICT_ORDER`).

    No records at all is ``unevaluated``: nothing was judged. A record still without a
    level counts as ``unevaluated`` too.
    """
    rank = [VERDICT_ORDER.index(r.level or UNEVALUATED) for r in records]
    return VERDICT_ORDER[max(rank)] if rank else UNEVALUATED


def describe(record: CheckRecord) -> str:
    """Return one line for a log: level, check, quantity, source, message."""
    level = (record.level or UNEVALUATED).upper()
    return f"{level} {record.id} {record.quantity} ({record.source}): {record.message}"


def as_json(record: CheckRecord) -> dict[str, Any]:
    """Return ``record`` as plain JSON, raising :class:`ValueError` if it is not one."""
    try:
        data = record.model_dump(mode="json")
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"check record {record.id!r} of {record.quantity!r} is not plain JSON: {exc}"
        ) from exc
    return data


def writable(record: CheckRecord) -> CheckRecord:
    """Return ``record``, or a plain one in its place if it is not JSON.

    The stand-in keeps a ``stop`` (a gate must still see it) and is ``unevaluated``
    otherwise.
    """
    try:
        as_json(record)
    except ValueError as exc:
        return CheckRecord(
            id=record.id,
            source=str(record.source),
            quantity=str(record.quantity),
            level="stop" if record.level == "stop" else UNEVALUATED,
            message=f"this record could not be written: {exc}",
        )
    return record


def write(
    path: Path,
    records: Iterable[CheckRecord],
    *,
    verdict: str | None,
    limits: dict[str, Any] | None,
    modes: dict[str, Any] | None = None,
    hooks: list[dict[str, Any]] | None = None,
    complete: bool = True,
) -> None:
    """Write ``checks.json``: the verdict, the count per level, and every record.

    Records are listed worst first, in the order they were made within a level.
    ``limits`` names the limits that judged them; ``modes`` the run's test modes
    (``smoke``, ``only``, ...), so a test-mode verdict is never read as a real one;
    ``hooks`` the project checks that ran (their call, file and the file's sha256).
    ``complete=False`` marks a file written before the run finished: a run that dies
    leaves that, not the last run's verdict. A record that cannot be written as JSON
    (an object a check put in its ``where``) is written as an ``unevaluated`` record
    saying so, so one bad record never costs the others.
    """
    records = [writable(r) for r in records]
    order = sorted(
        range(len(records)),
        key=lambda i: -VERDICT_ORDER.index(records[i].level or UNEVALUATED),
    )
    counts = dict.fromkeys(VERDICT_ORDER, 0)
    for r in records:
        counts[r.level or UNEVALUATED] += 1
    payload = {
        "complete": complete,
        "verdict": verdict,
        "counts": counts,
        "limits": limits,
        "modes": modes,
        "hooks": hooks or [],
        "checks": [records[i].model_dump(mode="json") for i in order],
    }
    text = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
