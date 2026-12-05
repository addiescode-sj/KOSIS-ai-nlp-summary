"""T3-109 S2b (PlanPolicy.rank_n): a question that asks for the first N places ("상위 3곳") is answered with N places.

Set for one question by the pipeline (pipeline.py ask), like region_short: a context variable, so the plan, the sentence
(template and the model's), its check and the chart read the same switch without an argument each. Off: as before.

- the model's plan: a rank block keeps the N places the question asks for (analyze/write.py asked_places);
- the template names every place in order, with its value (compose/template.py _extreme);
- the model's sentence names each ranked place, and verify checks the name is there (compose/compose.py, verify.py);
- the chart of a ranking draws the N places asked (RankStep keep with report=places), not every candidate
  (chart/builders.py _extreme; chart/decide.py still cuts at MAX_BARS).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_RANK_N: ContextVar[bool] = ContextVar("kosis_rank_n", default=False)


@contextmanager
def rank_n(on: bool):
    """Read and answer "상위 N" as N places while the block runs (on), or as before (off)."""
    token = _RANK_N.set(on)
    try:
        yield
    finally:
        _RANK_N.reset(token)


def rank_n_on() -> bool:
    return _RANK_N.get()


def asked_keep(plan) -> int | None:
    """The places a ranking reports ("상위 N곳": a RankStep with report=places keeps N), for the chart; None when off,
    without a plan, or when no rank step reports places (a "세 번째로 많은 곳" is report=place: the chart as before)."""
    if not rank_n_on() or plan is None:
        return None
    keeps = [s.keep for s in getattr(plan, "steps", []) if getattr(s, "op", None) == "rank" and s.report == "places"]
    return keeps[0] if keeps else None


def place_keys(picked: dict[str, str]) -> list[str]:
    """The places a ranking kept, in rank order: winner, runner_up, place_3, place_4, ... (compute/plan_engine.py rank)."""
    keys = [k for k in ("winner", "runner_up") if k in picked]
    n = 3
    while f"place_{n}" in picked:
        keys.append(f"place_{n}")
        n += 1
    return keys
