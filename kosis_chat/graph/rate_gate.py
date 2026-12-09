"""T3-130 (PlanPolicy.rate_gate): the one-table answer that gives a count for a rate asked is refused.

rate_gated() wraps the plan_check node (graph/build.py): the gate reads the answer that node settles, whichever way
(plan_check "off", the first answer, the model's plan adopted after a failed check, the first answer kept with a doubt),
so it comes after every replan the graph already gives. "off" (the default) returns the node's output unchanged.

With "on" and a rate asked (analyze/rate_gate.asked_words), the main facts are read (rate_gate.verdict): "refused" turns
the answer into a refusal (out_of_scope, rate_gate.MESSAGE; answer_final writes it with the table's source), "passed"
lets it on. Either is recorded: meta "rate_gate" and a step span "rate_gate" (attribute rate_gate, the words asked, the
units read). A fault in the gate passes the answer, as a check that could not be made.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from kosis_chat.analyze import rate_gate
from kosis_chat.graph.spans import step_span
from kosis_chat.schemas.resources import StatResources
from kosis_chat.schemas.state import StatState

from kosis_ai.schemas import Refusal  # isort: skip

SPAN = "rate_gate"


def rate_gated(node: Callable, res: StatResources) -> Callable:
    def plan_check(state: StatState, runtime) -> dict:
        out = node(state, runtime)
        if runtime.context.policy.rate_gate != "on" or out.get("step_route") != "ok":
            return out
        started = time.perf_counter()
        computed = out["computed"] if "computed" in out else state.computed
        plan = out["plan"] if "plan" in out else state.plan
        if computed is None:
            return out
        try:
            asked = rate_gate.asked_words(state.question, res.index, plan)
            facts, every = rate_gate.main_facts(computed)
            defaulted = set(getattr(state.verdict, "default_applied", None) or {})
            said = rate_gate.verdict(asked, facts, question=state.question, defaulted=defaulted, context=every)
        except Exception as exc:  # noqa: BLE001  recorded, never raised: the answer goes on
            span = step_span(SPAN, started, status="error", **{"rate_gate": "error", "rate_gate.error": type(exc).__name__})
            return out | {"records": [*out.get("records", []), span]}
        if said is None:
            return out
        units = sorted({f["unit"] or "" for f in facts if f.get("value") is not None})
        span = step_span(SPAN, started, **{"rate_gate": said, "rate_gate.asked": ", ".join(asked),
                                            "rate_gate.units": ", ".join(units)})
        meta = {**out.get("meta", {}), "rate_gate": said}
        out = out | {"records": [*out.get("records", []), span], "meta": meta}
        if said == rate_gate.REFUSED:
            route = meta.get("route") or state.meta.get("route") or "rules"
            out |= {"refusal": Refusal(reason="out_of_scope", message=rate_gate.MESSAGE), "step_route": "refused",
                    "meta": meta | {"route": f"{route}+rate_refused"}}
        return out
    return plan_check
