"""The multi-table graph (T1-30): a question over two or three tables, beside the one-table graph (graph/build.py).

    START -> judge -(final)-> answer_final -> END
                   -(plan)-> plan_multi_llm -(placed)-> compute -> plan_check -(ok)-> caveats -> compose_llm <-> verify -> compose_done
                                            -(clarify | refused | failed)-> answer_final         -> template -> compose_done
                                                                          caveats -> chart
             [compose_done, chart] -> render -> END

The one-table graph is not changed: a question with one table never reaches this module. judge runs only the
question-level rules (judge/rules.py judge_multi); the plan is the model's (analyze/multi.py, no rules' plan, no
compact-v2 fallback); compose_llm, verify, template and chart are the one-table nodes as they are (they read the
computed facts only). The answer names every table: StatAnswer.sources (source = the first) and one '출처:' line.
T3-112 (PlanPolicy.plan_check): plan_check checks the computed answer and, when it fails, asks the multi-table plan once
more with the reason as a hint inside the node (as the one-table graph's plan_check); "off": it only passes on.
T3-120 (PlanPolicy.check_fail "on"): a failed check refused by its kind goes plan_check -(refused)-> answer_final.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

from langgraph.graph import END, START, StateGraph

from kosis_chat.analyze import asked_match, plan_check, write
from kosis_chat.analyze.node import step_plan_multi_llm
from kosis_chat.analyze.rules import rule_plan
from kosis_chat.analyze.schemas import Plan, PlanMultiIn
from kosis_chat.chart.node import step_chart
from kosis_chat.compose.caveats import caveats_of
from kosis_chat.compose.node import step_compose_llm, step_template, step_verify
from kosis_chat.compose.schemas import COMPOSE_MAX_ATTEMPTS
from kosis_chat.graph import adapters
from kosis_chat.graph import check_handling
from kosis_chat.graph.adapters import StatContext, _ctx
from kosis_chat.graph.spans import step_span
from kosis_chat.judge.node import step_judge_multi
from kosis_chat.prepare.schemas import Cell
from kosis_chat.prepare.store import store_of
from kosis_chat.render.node import step_answer_final, step_render
from kosis_chat.render.schemas import AnswerFinalIn, RenderIn
from kosis_chat.render.source import to_source
from kosis_chat.render.text import final_text_multi
from kosis_chat.schemas.resources import MultiResources
from kosis_chat.schemas.state import StatState, called_before

from kosis_ai.schemas import Caveat, Refusal, StatAnswer, StatQuery  # isort: skip

# The longest path: judge plan_multi_llm compute plan_check caveats, compose_llm + verify per attempt, template,
# compose_done, render.
LONGEST_PATH = 9 + 2 * COMPOSE_MAX_ATTEMPTS
RECURSION_LIMIT = 2 * LONGEST_PATH
FAILED_MESSAGE = "주어진 표들을 함께 읽어 이 질문을 계산하는 방법을 정하지 못했습니다."


def sources_of(res: MultiResources) -> list:
    return [to_source(r.table.meta, org_id=r.org_id) for r in res.tables]


def with_sources(stat: StatAnswer, res: MultiResources) -> StatAnswer:
    """The answer naming every table: sources, and the '출처:' line the one-table render wrote replaced by one for all."""
    if stat.source is None:  # out of scope: no table
        return stat
    sources = sources_of(res)
    body = stat.text.rsplit("\n\n출처: ", 1)[0]
    return StatAnswer.model_validate(stat.model_dump() | {"sources": [s.model_dump() for s in sources],
                                                          "text": final_text_multi(body, sources)})


def _route(state: StatState) -> str:
    return state.step_route


def plan_multi_node(res: MultiResources) -> Callable:
    def plan_multi_llm(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        written = step_plan_multi_llm(PlanMultiIn(question=state.question, called=called_before(state.records),
                                                  layout=ctx.policy.plan_layout,
                                                  names=ctx.policy.multi_names == "on"), res, llm=ctx.planner)
        out = {"records": list(written.calls), "meta": written.meta, "step_route": written.route}
        trace = _refusal_trace(written)  # T3-99 D0: why a multi-table plan was not answered, on its plan spans
        if written.route == "placed":
            placed = written.placed
            kind = None if placed.plan.present == "table" else placed.plan.present
            out |= {"plan": Plan(question=state.question, type=kind, codes={}, periods=[]), "built": placed.built,
                    "computed": placed.computed}
        elif written.route == "clarify":
            out |= {"clarify": written.clarify, "meta": written.meta | {"route": "llm_plan_multi+clarify"}}
        elif written.route == "refused":
            exc = written.refusal
            out |= {"refusal": Refusal(reason=exc.reason, message=exc.message),
                    "meta": written.meta | {"route": "llm_plan_multi+calc_refused"}}
        else:
            problems = written.meta.get("plan_retry_problems") or written.meta.get("plan_problems") or []
            out |= {"refusal": Refusal(reason="class_mismatch", message=FAILED_MESSAGE, available="; ".join(problems) or None),
                    "meta": written.meta | {"route": "llm_plan_multi+failed"}, "step_route": "refused"}
        if trace:
            out["meta"] = out["meta"] | {"refusal_kind": trace["refusal_kind"]}
            out = adapters._with_attributes(out, trace, span="analyze.llm_plan")
        return out
    return plan_multi_llm


def _refusal_trace(written) -> dict:
    """T3-99 D0: what kept a multi-table plan from an answer, as span attributes (text, every exporter keeps it):
    refusal_kind plan_failed (no plan placed after the rewrite) | calc_refused (the calculation refused the plan) |
    model_failed (a model call failed), the problems of both attempts, and the calculation's refusal. Nothing changes
    what is answered or refused."""
    if written.route == "placed" or written.route == "clarify":
        return {}
    meta = written.meta
    kind = ("calc_refused" if written.route == "refused" else
            "model_failed" if any(k.endswith("_status") for k in meta) else "plan_failed")
    out = {"refusal_kind": kind,
           "plan_problems": " | ".join(meta.get("plan_problems") or [])[:1500] or None,
           "plan_retry_problems": " | ".join(meta.get("plan_retry_problems") or [])[:1500] or None}
    if written.refusal is not None:
        out |= {"calc_refusal_reason": written.refusal.reason, "calc_refusal": (written.refusal.message or "")[:500]}
    return {k: v for k, v in out.items() if v is not None}


def compute_node(res: MultiResources) -> Callable:
    """The plan was computed by plan_multi_llm (as plan_write_llm does): the query and the source are added here."""
    def compute(state: StatState) -> dict:
        started_meta = {"type": state.plan.type, "pattern": state.built.pattern,
                        "plan": state.built.plan.model_dump(mode="json", exclude_none=True)}
        computed = state.computed
        periods = sorted({f.period for f in computed.result.facts if f.source_ref and f.period})
        query = StatQuery(question=state.question, type=state.plan.type, periods=periods, plan=state.built.plan)
        span = step_span("compute", state.started, facts=len(computed.result.facts), tables=len(res.tables))
        return {"source": to_source(res.table.meta, org_id=res.org_id), "query": query, "records": [span],
                "meta": started_meta, "step_route": "ok"}
    return compute


def tables_text(question: str, res: MultiResources) -> str:
    """T3-112: every table as the checker sees it: name, units, the categories with the names nearest to the question
    (write.menu_near over the rules' reading, as the plan's prompt with multi_names) and the periods."""
    blocks = []
    for label, r in zip(res.labels, res.tables):
        units = f"\n[단위] {', '.join(r.index.units[:6])}" if r.index.units else ""
        blocks.append(f"[표 {label}] {r.table.meta.tbl_nm}{units}\n{write.menu_near(question, r.index, rule_plan(question, r.index))}"
                      f"\n[시점] {write._periods_line(r.index)}")
    return "\n\n".join(blocks)


def _query(question: str, kind, built, computed) -> StatQuery:
    periods = sorted({f.period for f in computed.result.facts if f.source_ref and f.period})
    return StatQuery(question=question, type=kind, periods=periods, plan=built.plan)


def _lacking(reply, meta: dict, res: MultiResources) -> list[str]:
    """T3-120 R1 cell over several tables: the names no table holds (a name one table holds is not lacking)."""
    lacks = [check_handling.lacking(reply, meta, r.index, r.table.meta.tbl_nm) for r in res.tables]
    if not lacks or not all(lacks):
        return []
    return [name for name in lacks[0] if all(name in other for other in lacks[1:])]


def plan_check_node(res: MultiResources) -> Callable:
    """T3-112: the one-table graph's plan_check for several tables (graph/adapters.py plan_check_node): the check, the
    multi-table plan once more with the reason as a hint, its check; the first answer with plan_check.DOUBT otherwise.
    A failed call of the second plan is kept in the records only (not in meta plan_status, which would raise).
    T3-120: as the one-table node (check_asked, check_fail, check_log; graph/check_handling.py); a refusal goes to
    answer_final (step_route "refused"), with the first table's periods."""
    def plan_check_step(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        policy = ctx.policy
        mode = policy.plan_check
        if mode == "off":
            return {"step_route": "ok"}
        started = time.perf_counter()
        handle = check_handling.handling(policy)
        records: list = []

        def done(out: dict, final: str, first: dict | None = None, again: dict | None = None) -> dict:
            if check_handling.wanted(policy):
                span = step_span(check_handling.SPAN, started,
                                 **check_handling.attributes(policy, final=final, first=first, again=again))
                out = out | {"records": [*out.get("records", []), span]}
            return out

        def checked(kind, built, computed, called: bool):
            asked = policy.check_asked
            try:  # a fault while the check's text is made: no check, it passes
                reply, call, meta = plan_check.check(state.question, plan=plan_check.plan_text(kind, built.plan),
                                                     facts=plan_check.facts_text(computed.result.facts, computed.main),
                                                     table=tables_text(state.question, res), llm=ctx.planner,
                                                     today=policy.today, called=called, asked=asked != "off")
            except Exception as exc:  # noqa: BLE001  recorded, never raised
                return None, {"status": "error", "error": type(exc).__name__}
            names = (asked_match.joined(asked_match.table_names(r.index, r.table.meta.tbl_nm) for r in res.tables)
                     if asked != "off" else [])
            reply, meta = check_handling.combined(reply, meta, state.question, built.plan, computed.result.facts, asked,
                                                  names)
            reply, meta = check_handling.claims(  # T3-128: a cell no table holds is checked first
                reply, meta, computed, policy.check_claims, indexes=lambda: [r.index for r in res.tables],
                lacks=lambda r, m: _lacking(r, m, res))
            if call is not None:
                if "match" in meta:
                    call = call.model_copy(update={"attributes": {**call.attributes,
                                                                  "check.match": str(meta["match"])[:300]}})
                if "claim" in meta:
                    call = call.model_copy(update={"attributes": {**call.attributes,
                                                                  "check.claim": str(meta["claim"])[:200]}})
                records.append(call)
            return reply, meta

        reply, first = checked(state.plan.type, state.built, state.computed, called_before(state.records))
        if mode == "shadow" or reply is None or reply.ok:
            final = "unchecked" if reply is None else (check_handling.passed(first) if reply.ok else "failed")
            return done({"records": records, "meta": {"plan_check": first}, "step_route": "ok"}, final, first)
        index = res.tables[0].index if handle != "off" else None  # the first table's periods (a refusal)
        route = state.meta.get("route") or "llm_plan_multi"
        # a cell failure the comparison made (a measure the table holds, not read) is not a cell the table lacks
        names = _lacking(reply, first, res) if handle != "off" and first.get("by") != "match" else []
        if names and handle == "on":  # T3-120 R1: no table holds what the answer needs: no replan
            meta = {"plan_check": first | {"again": {"replan": "skipped"}}, "route": f"{route}+check_refused"}
            return done({"records": records, "meta": meta, "step_route": "refused",
                         "refusal": check_handling.refusal("cell", first, index, names)},
                        "refused:cell_lacking", first, {"replan": "skipped"})
        try:
            # T3-116: the replan lists the names nearest to the question (names, the one-table replan's near). The
            # multi-table prompt has no [규칙으로 찾은 것] line, so there is no blank to set.
            written = step_plan_multi_llm(PlanMultiIn(question=state.question, called=True, layout=policy.plan_layout,
                                                      names=True, hints=check_handling.hints(reply, first, policy.check_asked)),
                                          res, llm=ctx.planner)
            records.extend(written.calls)
            again: dict = {"replan": written.route}
            if check_handling.model_failed(written):  # T3-120: a failed call mends nothing and refuses nothing
                again["model_failed"] = True
            if written.route == "placed":
                placed = written.placed
                kind = None if placed.plan.present == "table" else placed.plan.present
                reply2, second = checked(kind, placed.built, placed.computed, True)
                again["check"] = second
                if reply2 is None or reply2.ok:
                    meta = {"type": kind, "pattern": placed.built.pattern,
                            "plan": placed.built.plan.model_dump(mode="json", exclude_none=True),
                            "route": "check+llm_plan_multi", "plan_check": first | {"again": again}}
                    return done({"records": records, "meta": meta, "step_route": "ok",
                                 "plan": Plan(question=state.question, type=kind, codes={}, periods=[]),
                                 "built": placed.built, "computed": placed.computed,
                                 "query": _query(state.question, kind, placed.built, placed.computed)},
                                "adopted", first, again)
        except Exception as exc:  # noqa: BLE001  the second plan failed: the first answer stands
            again = {"replan": "error", "error": type(exc).__name__}
        meta = {"plan_check": first | {"again": again}}
        refusal = (check_handling.refusal(reply.kind, first, index, names)
                   if handle != "off" and check_handling.refusable(again) else None)
        which = "cell_lacking" if names else reply.kind
        if refusal is not None and handle == "on":  # T3-120 R1: refused by its kind, not the first answer with DOUBT
            return done({"records": records, "meta": meta | {"route": f"{route}+check_refused"}, "refusal": refusal,
                         "step_route": "refused"}, f"refused:{which}", first, again)
        final = f"would_refuse:{which}" if refusal is not None else "kept_doubt"
        return done({"records": records, "step_route": "ok",
                     "doubts": list(dict.fromkeys([*state.doubts, plan_check.DOUBT])),
                     "meta": meta | {"route": f"{route}+check_kept"}}, final, first, again)
    return plan_check_step


class _Cells:
    """Every table's cells seen as one, for caveats_of, which only looks up the cited cells by source_ref: each table's
    own store is asked once, and on a ref two tables share the later table's cell wins."""

    def __init__(self, res: MultiResources) -> None:
        self.stores = [store_of(r.table) for r in res.tables]

    def by_refs(self, refs: Iterable[str]) -> dict[str, Cell]:
        refs = list(refs)
        found: dict[str, Cell] = {}
        for store in self.stores:
            found.update(store.by_refs(refs))
        return found


def caveats_node(res: MultiResources) -> Callable:
    def caveats(state: StatState) -> dict:
        found = caveats_of(state.computed, _Cells(res), [], [])
        said = {c.text for c in found}  # T3-112: what plan_check says of a first answer kept (state.doubts)
        found = [*found, *(Caveat(kind="default_applied", text=t) for t in getattr(state, "doubts", []) if t not in said)]
        shown = [c.text for c in found]
        return {"caveats_out": found, "shown": shown, "context_ids": []}
    return caveats


def render_node(res: MultiResources) -> Callable:
    def render(state: StatState) -> dict:
        chart = state.chart_out
        out = step_render(RenderIn(question=state.question, query=state.query, computed=state.computed, parts=state.parts,
                                   verified=state.verified, source=state.source, default_applied={},
                                   caveats=state.caveats_out, shown=state.shown, context_ids=state.context_ids), res)
        meta = {"chart": chart.kind if chart else None, "caveats": [c.kind for c in out.stat.caveats]}
        if out.dropped:  # T3-127: caveats the contract would refuse, left out instead of failing the answer
            meta["caveats_dropped"] = out.dropped
        return {"stat": with_sources(out.stat, res), "meta": meta}
    return render


def answer_final_node(res: MultiResources) -> Callable:
    def answer_final(state: StatState) -> dict:
        if state.step_route == "refused":
            source = to_source(res.table.meta, org_id=res.org_id)
            inp = AnswerFinalIn(kind="refused", question=state.question, refusal=state.refusal,
                                query=StatQuery(question=state.question), source=source)
            return {"stat": with_sources(step_answer_final(inp, res).stat, res)}
        if state.step_route == "clarify":
            inp = AnswerFinalIn(kind="clarify", question=state.question, clarify=state.clarify)
            return {"stat": with_sources(step_answer_final(inp, res).stat, res)}
        stat = step_answer_final(AnswerFinalIn(kind="verdict", question=state.question, verdict=state.verdict), res).stat
        return {"stat": with_sources(stat, res), "meta": {"route": "rules_final"}}
    return answer_final


def build_multi_graph(res: MultiResources):
    """The compiled graph for one set of two or three tables (one graph per MultiStatPipeline)."""
    g = StateGraph(StatState, context_schema=StatContext)
    g.add_node("judge", adapters.judge_node(step_judge_multi, res))
    g.add_node("plan_multi_llm", plan_multi_node(res))
    g.add_node("compute", compute_node(res))
    g.add_node("plan_check", plan_check_node(res))  # T3-112
    g.add_node("caveats", caveats_node(res))
    g.add_node("compose_llm", adapters.compose_llm_node(step_compose_llm, res))
    g.add_node("verify", adapters.verify_node(step_verify, res))
    g.add_node("template", adapters.template_node(step_template, res))
    g.add_node("compose_done", adapters.compose_done_node(res))
    g.add_node("chart", adapters.chart_node(step_chart, res))
    g.add_node("render", render_node(res))
    g.add_node("answer_final", answer_final_node(res))

    g.add_edge(START, "judge")
    g.add_conditional_edges("judge", _route, {"final": "answer_final", "plan": "plan_multi_llm"})
    g.add_conditional_edges("plan_multi_llm", _route,
                            {"placed": "compute", "clarify": "answer_final", "refused": "answer_final"})
    g.add_edge("compute", "plan_check")
    # T3-120: a failed check refused by its kind (PlanPolicy.check_fail "on") answers there
    g.add_conditional_edges("plan_check", _route, {"ok": "caveats", "refused": "answer_final"})
    g.add_edge("caveats", "compose_llm")
    g.add_edge("caveats", "chart")
    g.add_conditional_edges("compose_llm", _route, {"verify": "verify", "template": "template"})
    g.add_conditional_edges("verify", _route, {"ok": "compose_done", "retry": "compose_llm", "template": "template"})
    g.add_edge("template", "compose_done")
    g.add_edge(["compose_done", "chart"], "render")
    g.add_edge("render", END)
    g.add_edge("answer_final", END)
    return g.compile()


def run_multi(graph, question: str, *, context: StatContext, meta: dict[str, Any], started: float) -> StatState:
    out = graph.invoke({"question": question, "started": started, "meta": meta}, {"recursion_limit": RECURSION_LIMIT},
                       context=context)
    return out if isinstance(out, StatState) else StatState(**out)


__all__ = ["FAILED_MESSAGE", "LONGEST_PATH", "RECURSION_LIMIT", "build_multi_graph", "run_multi", "sources_of",
           "with_sources"]
