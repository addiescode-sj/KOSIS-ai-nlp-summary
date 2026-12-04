"""Period strings as people read them (T1-28 S2b). Periods follow the Parquet files: 'YYYY' a year, 'YYYYMM' a month.

Moved from kosis_chat/answer/render.py, which re-exports them: compute/build.py and compute/plan_engine.py wrote the
notes of their computed facts with them and so imported the answer layer (a layer turned the wrong way).
judge/answerability._period_text was the same body as period_text and is now an alias of it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date


def period_text(period: str) -> str:
    """'2024' -> '2024년'; '202406' -> '2024년 6월'."""
    return f"{period[:4]}년 {int(period[4:])}월" if len(period) == 6 and period.isdigit() else f"{period}년"


def span_text(first: str, last: str) -> str:
    """'2019년~2023년'; a half or a quarter of a year by name ('2024년 상반기', '2025년 1분기'), else '2024년 1월~6월'."""
    if first == last:
        return period_text(first)
    if len(first) == 6 and len(last) == 6 and first[:4] == last[:4]:
        a, b = int(first[4:]), int(last[4:])
        if (a, b) == (1, 6):
            return f"{first[:4]}년 상반기"
        if (a, b) == (7, 12):
            return f"{first[:4]}년 하반기"
        if b - a == 2 and a % 3 == 1:
            return f"{first[:4]}년 {a // 3 + 1}분기"
        return f"{first[:4]}년 {a}월~{b}월"
    return f"{period_text(first)}~{period_text(last)}"


def shown(period: str) -> str:
    """T3-107: a month as people read it ('202609' -> '2026년 9월'); a year or anything else as it is ('2026')."""
    return period_text(period) if len(period) == 6 and period.isdigit() else period


# T3-107 (PlanPolicy.period_cap): the default period a question leaves open is not after today (a projection table
# runs to 2072). The cap is today's 'YYYYMM'; None (the default, or a question asking about the future): no cap.
_PERIOD_CAP: ContextVar[str | None] = ContextVar("kosis_period_cap", default=None)
FUTURE_ASKED = re.compile(r"전망|예상|장래|추계|향후|앞으로|미래")


@contextmanager
def period_cap(now: date | None, question: str = "") -> Iterator[None]:
    """Cap the default periods at now's month while the block runs; now None or a future word: no cap."""
    cap = None if now is None or FUTURE_ASKED.search(question or "") else f"{now.year:04d}{now.month:02d}"
    token = _PERIOD_CAP.set(cap)
    try:
        yield
    finally:
        _PERIOD_CAP.reset(token)


def capped(periods: Iterable[str]) -> list[str]:
    """The periods not after the cap (a year by its year, a month by its month), in their order; all of them when no
    cap is set or none is left."""
    periods = list(periods)
    cap = _PERIOD_CAP.get()
    if cap is None:
        return periods
    kept = [p for p in periods if not p.isdigit() or (p[:4] <= cap[:4] if len(p) == 4 else p <= cap)]
    return kept or periods
