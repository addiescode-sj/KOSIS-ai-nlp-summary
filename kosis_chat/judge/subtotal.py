"""T3-120 R8 (PlanPolicy.subtotal_fix): a total read when the question is asked, not in the index.

prepare/index.is_total reads 'A(단위): 계(범위)' as a total of its category ('생산연령인구(천명): 계(15~64세)'). When the
same category holds names of other stems in the same form ('고령인구(천명): 65세+'), it is the total of stem A only (a
subtotal), not of the category: with the switch on, such a name is not the category's total, so a category left open
is not read at it (analyze/rules._total; the judge's has_total). The index and prepare/·shared/ are unchanged (their
code is the index's key), so off is exactly as before.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar

from kosis_ai.units import UNIT_PAREN

from kosis_chat.prepare.index import is_total

_ON: ContextVar[bool] = ContextVar("kosis_subtotal_fix", default=False)
_STEM_TOTAL = re.compile(r"^(.+?)\s*:\s*(?:합계|총계|소계|계|전체)$")  # 'A(단위): 계', its trailing '(범위)' cut off


@contextmanager
def subtotal_fix(on: bool):
    """Read stemmed totals as subtotals while the block runs (on), or as before (off)."""
    token = _ON.set(on)
    try:
        yield
    finally:
        _ON.reset(token)


def _core(label: str) -> str:
    return UNIT_PAREN.sub("", label).strip().lstrip("-").strip()


def _stem(label: str) -> str | None:
    """'생산연령인구(천명): 15~24세' -> '생산연령인구'; None for a name with no 'stem:' part."""
    core = _core(label)
    if ":" not in core:
        return None
    return UNIT_PAREN.sub("", core.split(":", 1)[0]).strip() or None


def is_subtotal(label: str, labels) -> bool:
    """Is this total name the total of its stem only (another stem of the same form is in the category)? False off."""
    if not _ON.get():
        return False
    found = _STEM_TOTAL.match(_core(label))
    if found is None:
        return False
    own = _stem(label)
    # a '- 구성비(%): …' row hangs under a stem (the leading '-'): it is not another stem
    return any((other := _stem(o)) is not None and other != own and not o.strip().startswith("-")
               for o in labels if o != label)


def axis_total(label: str, axis) -> bool:
    """is_total, and (on) not a stem's subtotal."""
    return is_total(label) and not is_subtotal(label, axis.labels.values())


def has_total(axis) -> bool:
    """Axis.has_total, and (on) a total that is not a stem's subtotal."""
    if not _ON.get():
        return axis.has_total
    return any(axis_total(label, axis) for label in axis.labels.values())
