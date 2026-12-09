"""The graph's node functions (T1-28 S4): state -> XxxIn -> step -> XxxOut -> dict of the state fields it changes.

Each adapter reads what its step needs from the StatState, calls the step from the graph's node table (graph/build.py
NODE_TABLE, or a node_overrides entry, E4) and returns a dict: LangGraph applies it to the state (records and meta
through their reducers). They do what StatPipeline.ask did around each step before S4, in the same order: the same
spans (graph/spans.py step_span; a model step's LLMCall records as it returned them), the same decision_metadata
entries in the order the router wrote them, the same In values. The per-question things that are not resources (the
model access, the fallback chatbot, the block builder StatPipeline passes) come in the run's context (StatContext).

Only the main path writes records, meta and step_route. The chart branch (chart_node) runs beside compose_llm and
writes only `chart_out`, so the records stay in the order the main path made them (the old _Calls order) however the
branches finish, and nothing two threads share is changed (chart_spec only reads the computed facts).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from kosis_chat.analyze import asked_match, conf_gate, confidence, pick, plan_check, plan_guard, table_rewrite, table_slots, write
from kosis_chat.analyze.node import step_plan_pick, step_plan_write_llm
from kosis_chat.analyze.rules import asked_reference, build_plan
from kosis_chat.analyze.schemas import (
    Confidence,
    PlanFillIn,
    PlanPickIn,
    PlanPickOut,
    PlanRulesIn,
    PlanRulesOut,
    PlanWriteIn,
)
from kosis_chat.chart.schemas import ChartIn
from kosis_chat.compose import pick as answer_pick_mod
from kosis_chat.compose.schemas import COMPOSE_MAX_ATTEMPTS, CaveatsIn, ComposeLLMIn, TemplateIn, VerifyIn
from kosis_chat.compose.verify import label_digits
from kosis_chat.compute.schemas import ComputeIn
from kosis_chat.graph import check_handling  # T3-120
from kosis_chat.graph.spans import step_span
from kosis_chat.judge.question import ITEM_AXIS
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.graph.legacy import FallbackIn  # legacy/fallback.py, through graph/legacy.py
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_OK as _CALL_OK
from kosis_chat.render.schemas import AnswerFinalIn, RenderIn
from kosis_chat.render.source import to_source
from kosis_chat.render import text as render_text
from kosis_chat.schemas.resources import PlanPolicy, StatResources
from kosis_chat.schemas.state import StatState, StepSpan, called_before

from kosis_ai.schemas import Caveat, Refusal  # isort: skip

Step = Callable[..., Any]
# The refusal of a question whose plan failed on a file-backed table (no fallback chatbot there; plan_write_llm_node).
FAILED_MESSAGE = "이 표를 읽어 이 질문을 계산하는 방법을 정하지 못했습니다."


@dataclass(frozen=True)
class StatContext:
    """The run's context (LangGraph context_schema): what a question's model steps reach beside the resources.

    llm: the owner's model access (its client read at the first model call: LLMKeyMissing then, S2c); chatbot: the
    fallback Chatbot, built on first use; build: the block builder plan_rules and plan_fill_llm use (StatPipeline
    passes its module's build_plan at every ask, which tests replace).
    T1-34 P1-b: policy is the caller's PlanPolicy (the default changes nothing); plan_llm is the planning steps' model
    access when the policy names one (PlanPolicy.plan_llm), else those steps use llm."""

    llm: ModelAccess
    chatbot: Callable[[], Any] = field(default=lambda: None)
    build: Callable[..., Any] = build_plan
    policy: PlanPolicy = field(default_factory=PlanPolicy)
    plan_llm: ModelAccess | None = None

    @property
    def planner(self) -> ModelAccess:
        """The model access of the planning steps (plan_fill_llm, plan_write_llm, plan_multi_llm)."""
        return self.plan_llm or self.llm


def timed(step: Step, *args, **kwargs) -> tuple[Any, float]:
    """(the step's output, time.perf_counter() before it ran): the start of the span recorded for it."""
    started = time.perf_counter()
    return step(*args, **kwargs), started


def _ctx(runtime) -> StatContext:
    return runtime.context


# ---------------------------------------------------------------- judge, analyze


def judge_node(step: Step, res: StatResources) -> Callable:
    def judge(state: StatState, runtime) -> dict:
        judged = step(JudgeIn(question=state.question, today=_ctx(runtime).policy.today), res)
        verdict = judged.verdict
        # the judge's span starts with the question (StatPipeline.ask's start), as before S4
        span = step_span("judge", state.started, outcome=verdict.outcome, rule=verdict.rule, final=verdict.final)
        return {"verdict": verdict, "records": [span], "step_route": judged.route}
    return judge


# T3-87 (PlanPolicy.ask_kind "full"): the routes of a plan handed to the model's own plan for the rate it does not compute
# alone (confidence.rate_hint), of the rules and of the fill: it still answers when the model's plan gives no percent either
RATE_ROUTE, RATE_FILL_ROUTE = "rules+rate", "llm_fill+rate"
_HANDS_OVER = ("model", "model_wide")  # PlanPolicy.confidence: a doubt may go to the model's own plan


def _checks_rates(policy: PlanPolicy) -> bool:
    return policy.ask_kind == "full" and policy.confidence in _HANDS_OVER


def _open_route(opened: list[str]) -> str:
    return RATE_ROUTE if all(h.startswith(confidence.RATE_HINT) for h in opened) else "rules+open"


def _gives_percent(placed) -> bool:
    """Whether what the model's plan shows holds a percent."""
    units = {f.id: f.unit or "" for f in placed.computed.result.facts}
    return any("%" in units.get(i, "") for i in placed.computed.main)


def _gate(question: str, plan, res: StatResources, policy: PlanPolicy, built, graded):
    """T3-100 G0 (PlanPolicy.conf_gate "on"): (the grade with conf_gate's signals, their hints, their doubts); the grade
    as it was and nothing more with "off"."""
    if policy.conf_gate != "on":
        return graded, [], []
    extra = conf_gate.signals(question, res.index, plan, built)
    if not extra:
        return graded, [], []
    return (conf_gate.merged(graded, extra), conf_gate.hints(question, res.index, plan, built), conf_gate.doubts(extra))


def _graded(question: str, rule, res: StatResources, policy: PlanPolicy, started: float, built=None) -> dict:
    """What plan_rules adds for a plan the rules placed when the policy grades it (T1-34 P1-b): the grade and its
    signals on the "analyze.rules" span, the caveat texts of a suspect plan (`doubts`), and with policy "model" the
    route "suspect" (to plan_write_llm, with `hints`) when a doubt is about a condition the model can look for.

    The grade is new on the service path, so a fault in it must not cost the answer: it is recorded on the span
    (confidence "error") and the rules' plan goes on as it did before T1-34."""
    try:
        base = confidence.grade_plan(question, res.index, rule)
        graded, gate_hints, gate_doubts = _gate(question, rule, res, policy, built, base)  # T3-100 G0
        doubts = [*confidence.doubt_texts(base), *gate_doubts] if graded.grade == "suspect" else []
        hints = [*confidence.hints(base), *gate_hints] if graded.grade == "suspect" else []
        # T1-36 (policy "model_wide"): what no signal covers also goes to the model's plan (confidence.open_hints)
        # T3-87 (policy.ask_kind "full"): a rate asked and not computed goes there too, with "model" as well
        wide, rate = policy.confidence == "model_wide", _checks_rates(policy)
        opened = confidence.open_hints(question, res.index, rule, graded, built, wide=wide, rate=rate) if wide or rate else []
    except Exception as exc:  # noqa: BLE001  recorded, never raised (see above)
        span = step_span("analyze.rules", started, type=rule.type, confidence="error", confidence_error=type(exc).__name__)
        return {"records": [span]}
    span = step_span("analyze.rules", started, type=rule.type, confidence=graded.grade,
                     signals=[s.kind for s in graded.signals] or None, **({"opened": len(opened)} if opened else {}))
    out = {"records": [span], "doubts": doubts, "hints": [*hints, *opened]}
    if policy.confidence in _HANDS_OVER and hints:
        out |= {"step_route": "suspect", "meta": {"route": "rules+suspect"}}
    elif opened:
        out |= {"step_route": "suspect", "meta": {"route": _open_route(opened)}}
    return out


# ---------------------------------------------------------------- conditions filled in (T3-86, PlanPolicy.cond_fill)


def _pick_attributes(entry: dict, log: bool) -> dict:
    """What a pick did (decision_metadata["pick"]) as attributes of the "analyze.rules" span: text, so that every
    exporter keeps it (a list would be dropped). None values are left out of a span. log (PlanPolicy.fill_log): also what
    comes from the question (the words, the pairs, the sentence); the span is exported, so not without it."""
    out = {f"pick.{k}": entry.get(k) for k in ("status", "basis", "error")}
    out |= {"pick.axes": ", ".join(entry.get("axes", [])) or None, "pick.left_open": ", ".join(entry.get("left_open", [])) or None,
            "pick.refused": "; ".join(f"{key}={reason}" for key, reason in entry.get("refused", {}).items()) or None}
    if not log:
        return out
    pairs = [f"{'+'.join(p['words']) or '-'}={p['axis']}/" + (f"#{p['number']} " if "number" in p else "")
             + f"{p['label']}({p['code']}) {p['by']}" for p in entry.get("pairs", [])]
    said = {"words": ", ".join(entry.get("words", [])), "pairs": "; ".join(pairs), "none": ", ".join(entry.get("none", [])),
            "skipped": ", ".join(entry.get("skipped", [])), "sentence": entry.get("sentence")}
    return out | {f"pick.{k}": v or None for k, v in said.items()}


def _left_open_texts(done, plan) -> list[str]:
    """What is said of a ranking whose category nothing settled, when the rules' plan answers after all."""
    if done is None or pick.RANK_KEY not in done.left_open or not plan.over:
        return []
    name = "" if any(ch.isdigit() for ch in plan.over) else f" '{plan.over}'"  # a caveat names no number
    return [f"질문이 무엇의 순위를 묻는지 분명히 읽지 못해 규칙이 고른 분류{name} 기준으로 답했습니다."]


def _open_hints(done) -> list[str]:
    """What the model that writes its own plan is told of a pick that settled nothing (beside confidence.hints)."""
    out = [f"'{w}': 규칙이 읽지 못한 말. 뜻이 맞는 항목이나 분류 코드가 있으면 고르고, 없으면 전체로 둡니다."
           for w in pick.unread(done)]
    said = {pick.RANK_KEY: "순위를 매길 분류를 규칙이 정하지 못했습니다. 질문이 무엇의 순위를 묻는지 보고 그 분류의 코드들로 순위를 매깁니다.",
            ITEM_AXIS: "항목을 규칙이 정하지 못했습니다. 질문이 묻는 수치의 항목을 고릅니다."}
    return out + [said[key] for key in done.left_open if key in said]


def _cond_filled(state: StatState, rules: PlanRulesOut, started: float, ctx: StatContext, res: StatResources) -> dict:
    """What plan_rules returns when the policy fills conditions (cond_fill "values" | "full"): the words the rules could
    not read are paired with names of the table first (step_plan_pick, at most one call), and only then is the plan
    graded, as an answer to the question asked: so a suspect plan is one the pick could not settle.

    - placed (by the rules, or by what was picked): the conditions the plan does not hold (pick.doubts) are said with the
      answer whatever policy.confidence is, the grade's other doubts unless it is "off". The model's own plan (route "suspect") is asked when the ranked category or
      the item is still open (left_open), and for what policy.confidence "model" / "model_wide" ask it for, read from
      this grade;
    - not placed: the route of before ("unresolved": plan_fill_llm, then plan_write_llm), with the rules' own plan."""
    ended = time.perf_counter()
    rule, policy = rules.rule, ctx.policy
    out: PlanPickOut = step_plan_pick(
        PlanPickIn(rule=rule, built=rules.built, unresolved=rules.unresolved or [], mode=policy.cond_fill,
                   default_applied=state.verdict.default_applied, group_sum=policy.group_sum != "off",
                   group_chain=policy.group_sum == "chain", ask_shape=policy.ask_shape == "on", today=policy.today,
                   rank_totals=policy.rank_totals == "on", called=called_before(state.records),
                   log=policy.fill_log == "on", ask_kind=policy.ask_kind != "off",
                   ratio_dir=policy.ratio_dir == "level"), res, llm=ctx.planner, build=ctx.build)
    plan, built, done = out.plan, out.built, out.done
    log = policy.fill_log == "on"
    attributes = {"type": rule.type, "cond_fill": policy.cond_fill, **_pick_attributes(out.meta.get("pick", {}), log)}

    def result(status: str, extra: dict, meta: dict, **more) -> dict:
        span = StepSpan(name="analyze.rules", started=started, ended=ended, status=status, attributes={**attributes, **more})
        return {"rule": plan, "plan": plan, "built": built, "records": [span, *out.calls], "meta": {**meta, **out.meta}} | extra

    if built is None:
        return result("error", {"step_route": "unresolved", "unresolved": rules.unresolved}, {"unresolved": rules.unresolved},
                      unresolved=rules.unresolved)
    route = {"step_route": "built"}
    meta = {"route": "rules+pick"} if out.route == "picked" else {}
    left_open = done.left_open if done is not None else ()
    more = {"unresolved": rules.unresolved if log and rules.unresolved else None}  # what the rules left open and the pick settled
    try:
        said = plan.said
        if out.route == "picked":  # what a pair says is accounted for, also where Plan.said could not hold it (pick.apply)
            said = {**said, "": [*said.get("", []), *pick.read_words(done, out.meta["pick"].get("words", []))]}
        base = confidence.grade_plan(state.question, res.index, plan.model_copy(update={"said": said}))
        graded, gate_hints, gate_doubts = _gate(state.question, plan, res, policy, built, base)  # T3-100 G0
        # with confidence "off" only what the pick looks for is said: the other doubts are that policy's
        every = policy.confidence != "off"
        doubts = pick.doubts(done, base, every=every) if done is not None else confidence.doubt_texts(base) if every else []
        doubts = [*doubts, *gate_doubts]
        hints = [*confidence.hints(base), *gate_hints] if graded.grade == "suspect" else []
        opened = []
        wide, rate = policy.confidence == "model_wide", _checks_rates(policy)
        if wide or rate:  # only the words the pick left unread: no second call for the ones it settled
            flagged = {w for s in graded.signals for w in s.words}
            unread = graded if done is None else graded.model_copy(update={"unexplained": tuple(
                w for w in pick.unread(done) if w not in flagged)})
            opened = confidence.open_hints(state.question, res.index, plan, unread, built, wide=wide, rate=rate)
        more |= {"confidence": graded.grade, "signals": [s.kind for s in graded.signals] or None, "opened": len(opened) or None}
    except Exception as exc:  # noqa: BLE001  recorded, never raised (as in _graded); a refused pair's words are still said
        doubts, hints, opened = (pick.doubts(done, Confidence(grade="suspect")) if done is not None else []), [], []
        more |= {"confidence": "error", "confidence_error": type(exc).__name__}
    doubts = list(dict.fromkeys([*doubts, *_left_open_texts(done, plan)]))
    if left_open:
        route, meta = {"step_route": "suspect"}, {"route": "rules+cond"}
        opened = [*opened, *(h for h in _open_hints(done) if h not in opened)]
    elif policy.confidence in _HANDS_OVER and hints:
        route, meta = {"step_route": "suspect"}, {"route": "rules+suspect"}
    elif opened:
        route, meta = {"step_route": "suspect"}, {"route": _open_route(opened)}
    extra = route | {"doubts": doubts, "hints": list(dict.fromkeys([*hints, *opened]))}
    if pick.RANK_KEY in left_open:  # the model is not held to the category the rules guessed (plan stays the fallback)
        extra["rule"] = plan.model_copy(update={"over": None})
    return result("ok", extra, meta, **more)


def _guarded_codes(question: str, rule, read, res: StatResources) -> str:
    found = plan_guard.guard(question, res.index, rule, read)
    return f"hard={len(found.hard)} soft={len(found.soft)}"


def _shadow(state: StatState, rules: PlanRulesOut, ctx: StatContext, res: StatResources) -> dict[str, Any]:
    """T3-91 (json_plan "shadow"): what the "first" plan would have answered, as attributes of the "analyze.rules" span:
    text, so that every exporter keeps it. Its calls are no records; a fault in it costs no answer."""
    out: dict[str, Any] = {}
    try:
        if rules.built is not None:
            out["shadow.rules_guard"] = _guarded_codes(state.question, rules.rule, rules.rule, res)
        policy = ctx.policy
        written = step_plan_write_llm(
            PlanWriteIn(question=state.question, rule=rules.rule, layout=policy.plan_layout, today=policy.today,
                        rank_totals=policy.rank_totals == "on", near=True, blank=True, guard=policy.json_checks == "on"),
            res, llm=ctx.planner)
        out |= {"shadow.route": written.route, "shadow.calls": len(written.calls),
                "shadow.ms": round(sum(c.ended - c.started for c in written.calls) * 1000)}
        if written.placed is not None:
            facts = {f.id: f for f in written.placed.computed.result.facts}
            main = [facts[i] for i in written.placed.computed.main if i in facts]
            out["shadow.values"] = "; ".join(f"{f.value}{f.unit or ''}" for f in main)[:500]
            out["shadow.cells"] = "; ".join(f.source_ref for f in facts.values() if f.source_ref)[:6000]
            out["shadow.doubts"] = len(written.doubts)
        else:
            problems = written.meta.get("plan_retry_problems") or written.meta.get("plan_problems") or []
            out["shadow.problems"] = " | ".join(problems)[:500] or None
    except Exception as exc:  # noqa: BLE001  recorded, never raised
        out["shadow.error"] = type(exc).__name__
    return out


def _with_attributes(out: dict, extra: dict[str, Any], span: str = "analyze.rules") -> dict:
    """The same step result with more attributes on its `span` span ("analyze.rules"; the fill's own spans for T3-95)."""
    records = [r.model_copy(update={"attributes": {**r.attributes, **extra}}) if r.name.startswith(span) else r
               for r in out.get("records", [])]
    return out | {"records": records}


def plan_rules_node(step: Step, res: StatResources) -> Callable:
    def plan_rules(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        out, rules = planned(state, ctx)
        mode = ctx.policy.table_rewrite
        if ctx.planner is not None and (mode == "always" or (mode != "off" and out.get("step_route") == "unresolved")):
            out = rewritten(state, ctx, out)
        if ctx.policy.json_plan == "shadow":
            return _with_attributes(out, _shadow(state, rules, ctx, res))
        return out

    def planned(state: StatState, ctx: StatContext) -> tuple[dict, PlanRulesOut]:
        rules, started = timed(step, PlanRulesIn(question=state.question, default_applied=state.verdict.default_applied,
                                                 group_sum=ctx.policy.group_sum != "off",
                                                 group_chain=ctx.policy.group_sum == "chain",
                                                 ask_shape=ctx.policy.ask_shape == "on", today=ctx.policy.today,
                                                 rank_totals=ctx.policy.rank_totals == "on",
                                                 ask_kind=ctx.policy.ask_kind != "off",
                                                 ratio_dir=ctx.policy.ratio_dir == "level"), res, build=ctx.build)
        if ctx.policy.json_plan == "first":  # T3-91: the rules' plan is kept beside the model's, never answered
            span = step_span("analyze.rules", started, type=rules.rule.type, rules_route=rules.route)
            return {"rule": rules.rule, "plan": rules.rule, "built": None, "step_route": "suspect", "records": [span],
                    "meta": {"route": "llm_plan_first"}}, rules
        if ctx.policy.cond_fill != "off":
            filled = _cond_filled(state, rules, started, ctx, res)
            return filled, rules
        rule = rules.rule
        out = {"rule": rule, "plan": rule, "built": rules.built, "step_route": rules.route}
        if rules.route == "built" and ctx.policy.confidence != "off":
            return out | _graded(state.question, rule, res, ctx.policy, started, rules.built), rules
        if rules.route == "built":
            return out | {"records": [step_span("analyze.rules", started, type=rule.type)]}, rules
        return out | {"unresolved": rules.unresolved, "meta": {"unresolved": rules.unresolved},
                      "records": [step_span("analyze.rules", started, "error", type=rule.type, unresolved=rules.unresolved)]}, rules

    def rewritten(state: StatState, ctx: StatContext, out: dict) -> dict:
        """T3-104 (PlanPolicy.table_rewrite not "off"): the question the rules left unresolved, rewritten once in the
        table's names and planned again: "slot" the model picks names from a numbered list and code writes them in
        (analyze/table_slots.py), "on" the model writes the sentence (analyze/table_rewrite.py), "both" slot first and
        then on. A reread plan is used only when the rules place it with no doubt (step_route "built": not "suspect", not
        "unresolved"); the answer is still written for the question asked (state.question is not changed). Otherwise
        the route of before, with the calls and what happened recorded (meta "rewrite": one entry per way tried)."""
        records = list(out.get("records", []))
        mode = ctx.policy.table_rewrite
        ways = {"slot": ("slot",), "on": ("on",), "both": ("slot", "on"), "always": ("on",)}[mode]
        tried: dict = {}
        rule = out.get("rule")
        if rule is not None and out.get("unresolved"):
            rule = rule.model_copy(update={"unresolved": list(out["unresolved"])})
        for way in ways:
            meta: dict = {"status": "error"}
            at: int | None = None  # T3-120 R0: where this way's call is in records
            sentence = periods = None
            try:
                called = called_before([*state.records, *records])
                if way == "slot":
                    sentence, call, meta = table_slots.ask(state.question, res.index, res.table.meta.tbl_nm, rule,
                                                           ctx.planner, called=called)
                else:
                    sentence, call, meta = table_rewrite.ask(state.question, res.index, res.table.meta.tbl_nm,
                                                             ctx.planner, called=called, today=ctx.policy.today)
                if call is not None:
                    if ctx.policy.fill_log == "on":  # what comes from the question, only when the policy logs it
                        logged = {f"rewrite.{k}": (v if isinstance(v, str) else repr(v))[:2000] for k, v in meta.items()}
                        call = call.model_copy(update={"attributes": {**call.attributes, **logged}})
                    records.append(call)
                    at = len(records) - 1
                if sentence is not None:
                    again, _ = planned(state.model_copy(update={"question": sentence}), ctx)
                    meta["route"] = again.get("step_route")
                    periods = getattr(again.get("plan"), "periods", None)
                    if again.get("step_route") == "built" and rule is not None and again.get("plan") is not None:
                        # T3-116: the sentence written with [오늘] (way "on") may read other periods when the question,
                        # its words said from today or the rules account for them; the slots were told no date: none
                        told = way != "slot"
                        lost = table_rewrite.lost(rule, again["plan"], settled=out.get("step_route") == "built",
                                                  index=res.index, question=state.question if told else None,
                                                  today=ctx.policy.today if told else None)
                        # T3-129 (ratio_dir "level"): the reference cell the question's own plan compares against is kept
                        if ctx.policy.ratio_dir == "level" and _reference_lost(state.question, out, again, res):
                            lost = [*lost, "reference"]
                        if lost:
                            meta["lost"] = lost  # the rewrite changed what the rules had read: not used
                            meta["route"] = "lost"
                    if meta["route"] == "built":
                        meta["used"] = True
                        tried[way] = meta
                        _log_rewrite(records, at, ctx.policy, sentence, periods, meta)
                        # T3-112: only a rewrite that was used is shown to the checker beside the question (a
                        # rewrite lost or not placed was not what the calculation read)
                        again = again | {k: v.model_copy(update={"question": state.question})  # the question asked
                                         for k in ("plan", "rule") if (v := again.get(k)) is not None
                                         and getattr(v, "question", None) is not None}
                        return again | {"records": [*records, *again.get("records", [])], "rewrite": sentence,
                                        "meta": {**again.get("meta", {}), "rewrite": tried}}
            except Exception as exc:  # noqa: BLE001  recorded, never raised: the route of before answers
                meta = {"status": "error", "error": type(exc).__name__}
            meta.setdefault("used", False)
            tried[way] = meta
            _log_rewrite(records, at, ctx.policy, sentence, periods, meta)
        kept = out | {"records": records, "rewrite": None, "meta": {**out.get("meta", {}), "rewrite": tried}}
        if any("reference" in (m.get("lost") or ()) for m in tried.values()):
            # T3-129: why the question as asked answers (its plan's reference), on its "analyze.rules" span
            return _with_attributes(kept, {"rewrite.reference": "kept_original"})
        return kept
    return plan_rules


def _reference_lost(question: str, out: dict, again: dict, res: StatResources) -> bool:
    """T3-129 (PlanPolicy.ratio_dir "level"): the rewrite's plan (again) loses the reference the question asked: the
    question's own plan (out, built or not) compares against another cell or computes a level the rewrite's does not
    (table_rewrite.reference_lost), or the question's own plan names no reference cell (it was not placed, or not as a
    compare) while the question names one of the rewrite's two targets as the reference (rules.asked_reference) and the
    rewrite's plan reads none (it would divide the larger by the smaller)."""
    before, after = out.get("built"), again.get("built")
    if table_rewrite.reference_lost(before, after):
        return True
    plan = again.get("plan")
    if table_rewrite.reference_cell(before) is not None or after is None or after.reference is not None or plan is None:
        return False
    try:
        return asked_reference(question, res.index, plan) is not None
    except Exception:  # noqa: BLE001  a question the rules cannot read again loses nothing here
        return False


REWRITE_LOG_CHARS = 300  # T3-120 R0: the rewritten sentence kept on its call


def _log_rewrite(records: list, at: int | None, policy: PlanPolicy, sentence, periods, meta: dict) -> None:
    """T3-120 R0 (PlanPolicy.check_log "on"): what became of a table rewrite, on its own call (analyze.llm_rewrite):
    the sentence, the periods its plan read, the route, what it lost and whether it was used."""
    if policy.check_log != "on" or at is None or not (0 <= at < len(records)):
        return
    call = records[at]
    logged = {"rewrite.text": (sentence or "")[:REWRITE_LOG_CHARS], "rewrite.periods": str(list(periods or [])),
              "rewrite.route": str(meta.get("route") or meta.get("status") or ""), "rewrite.lost": str(meta.get("lost") or ""),
              "rewrite.used": bool(meta.get("used"))}
    records[at] = call.model_copy(update={"attributes": {**call.attributes, **logged}})


def _fill_rate_hint(question: str, filled, res: StatResources, policy: PlanPolicy) -> str | None:
    """T3-87: the rate check of a plan the fill placed (it is not graded otherwise); a fault in it costs no answer."""
    if filled.route != "built" or not _checks_rates(policy):
        return None
    try:
        return confidence.rate_hint(question, res.index, filled.plan, filled.built)
    except Exception:  # noqa: BLE001  the filled plan goes on, as with no check
        return None


def plan_fill_llm_node(step: Step, res: StatResources) -> Callable:
    def plan_fill_llm(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        filled = step(PlanFillIn(rule=state.rule, unresolved=state.unresolved, called=called_before(state.records),
                                 log=ctx.policy.fill_log == "on"), res,
                      llm=ctx.planner, build=ctx.build)
        out = {"records": list(filled.calls), "meta": filled.meta, "plan": filled.plan, "built": filled.built,
               "step_route": filled.route}
        if (hint := _fill_rate_hint(state.question, filled, res, ctx.policy)) is not None:
            out |= {"step_route": "suspect", "hints": [*state.hints, hint], "meta": filled.meta | {"route": RATE_FILL_ROUTE}}
        return out
    return plan_fill_llm


def plan_write_llm_node(step: Step, res: StatResources) -> Callable:
    def plan_write_llm(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        # T1-34 P1-b: reached from plan_rules with a suspect plan (the rules' plan is placed and kept in the state); T3-87:
        # or from plan_fill_llm with the fill's
        suspect = state.step_route == "suspect" and state.built is not None
        json_plan, first_plan = ctx.policy.json_plan in ("fallback", "first"), ctx.policy.json_plan == "first"  # T3-91
        written = step(PlanWriteIn(question=state.question, rule=state.rule, called=called_before(state.records),
                                   hints=list(state.hints), layout=ctx.policy.plan_layout, today=ctx.policy.today,
                                   rank_totals=ctx.policy.rank_totals == "on", near=json_plan, blank=first_plan,
                                   guard=json_plan and ctx.policy.json_checks == "on"), res, llm=ctx.planner)
        if ctx.policy.json_plan == "shadow" and written.placed is not None:  # T3-91: would the checks have kept this plan
            said = {"shadow.plan_guard": _guarded_codes(state.question, state.rule, written.placed.query_plan, res)}
            written = written.model_copy(update={"calls": [
                c.model_copy(update={"attributes": {**c.attributes, **said}}) for c in written.calls]})
        out = {"records": list(written.calls), "meta": written.meta, "step_route": written.route}
        first = state.meta.get("route")
        if suspect and first in (RATE_ROUTE, RATE_FILL_ROUTE) and (
                written.route == "clarify" or (written.route == "placed" and not _gives_percent(written.placed))):
            # T3-87: handed over for the rate alone and no percent came back: the first plan answers, nothing is asked back
            return out | {"step_route": "rules", "meta": written.meta | {"route": first}}
        if written.route == "clarify":
            return out | {"clarify": written.clarify, "meta": written.meta | {"route": "llm_plan+clarify"}}
        if written.route == "placed":  # computed by code already (D12 a): compute only adds the query and checks
            placed = written.placed
            # the model's plan replaces the rules': their doubts are not said about it
            out |= {"plan": placed.query_plan, "built": placed.built, "computed": placed.computed,
                    "doubts": list(written.doubts)}  # T3-91: what its own checks left (none without them)
        if written.route == "failed" and suspect:
            # the model could not do better: the rules' plan answers, with what it could not read said as caveats
            return out | {"step_route": "rules", "meta": written.meta | {"route": state.meta.get("route") or "rules+suspect"}}
        if written.route == "failed" and (res.table.file_backed or first_plan or ctx.policy.fallback == "refuse"):
            # the fallback chatbot reads every cell of the table, which a file-backed table never holds (T1-31 S3):
            # the question is refused as the multi-table graph refuses a plan that failed (graph/multi.py). A plan call
            # that failed (timeout, API error, input too long) is not a refusal: StatPipeline.ask raises RuntimeError
            problems = written.meta.get("plan_retry_problems") or written.meta.get("plan_problems") or []
            out |= {"refusal": Refusal(reason="class_mismatch", message=FAILED_MESSAGE, available="; ".join(problems) or None),
                    "source": to_source(res.table.meta, org_id=res.org_id), "meta": written.meta | {"route": "llm_plan+failed"},
                    "step_route": "refused"}
        return out
    return plan_write_llm


def fallback_node(step: Step, res: StatResources) -> Callable:
    def fallback_chatbot(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        fell = step(FallbackIn(question=state.question, golden_scope=state.golden_scope), res, chatbot=ctx.chatbot,
                    llm=ctx.llm)
        return {"records": [fell.call], "fallback": fell.answer}
    return fallback_chatbot


# ---------------------------------------------------------------- compute, caveats


# T3-112: the calculation's refusals of a rules' (or the fill's) plan that the model's own plan may do better (its classes or
# its units); a missing value is the table's answer and is said as it is
REPLAN_REASONS = ("class_mismatch", "unit_mismatch", "not_aggregatable")


def compute_node(step: Step, res: StatResources) -> Callable:
    def compute(state: StatState, runtime) -> dict:
        source = to_source(res.table.meta, org_id=res.org_id)
        built = state.built
        meta = {"type": state.plan.type, "pattern": built.pattern,
                "plan": built.plan.model_dump(mode="json", exclude_none=True)}  # the plan code computed (S9)
        done, started = timed(step, ComputeIn(plan=state.plan, built=built, default_applied=state.verdict.default_applied,
                                              computed=state.computed), res)
        out = {"source": source, "query": done.query, "built": done.built, "step_route": done.route}
        if done.route == "refused":  # a refusal is an answer, not a failure
            span = step_span("compute", started, outcome="refused", reason=done.refusal.reason)
            route = {"route": f"{(state.meta | meta)['route']}+calc_refused"}
            if (_ctx(runtime).policy.plan_check == "on" and state.computed is None
                    and done.refusal.reason in REPLAN_REASONS):  # T3-112: the model's own plan once (plan_check)
                out["step_route"] = "replan"
            return out | {"refusal": done.refusal, "records": [span], "meta": meta | route}
        span = step_span("compute", started, facts=len(done.computed.result.facts))
        return out | {"computed": done.computed, "alternatives": done.alternatives, "records": [span], "meta": meta}
    return compute


def table_text(question: str, res: StatResources, plan) -> str:
    """T3-112: the table as the checker sees it: its name, every category with the codes the plan read, the total and
    the names nearest to the question (write.menu_near), its periods and its units. No cell value but the facts'."""
    units = f"\n[단위] {', '.join(res.index.units[:6])}" if res.index.units else ""
    try:
        names = write.menu_near(question, res.index, plan)
    except Exception:  # noqa: BLE001  a plan menu_near cannot read: the categories' first names
        from kosis_chat.analyze.per_table import table_line
        names = table_line(res.index, res.table.meta.tbl_nm)
    return f"{res.table.meta.tbl_nm}\n{names}\n[시점] {write._periods_line(res.index)}{units}"


def _checked(state: StatState, ctx: StatContext, res: StatResources, plan, built, computed, called: bool,
             records: list) -> tuple[plan_check.CheckReply | None, dict]:
    """One check of a computed plan (the call, if any, appended to records). A fault while the check's text is made
    is a check that could not be made: it passes. T3-120 (PlanPolicy.check_asked): what was asked is written first and
    compared with the plan by code (graph/check_handling.combined)."""
    asked = ctx.policy.check_asked
    try:
        reply, call, meta = plan_check.check(
            state.question, plan=plan_check.plan_text(getattr(plan, "type", None), built.plan),
            facts=plan_check.facts_text(computed.result.facts, computed.main), table=table_text(state.question, res, plan),
            llm=ctx.planner, rewrite=state.rewrite, today=ctx.policy.today, called=called, asked=asked != "off")
    except Exception as exc:  # noqa: BLE001  recorded, never raised
        return None, {"status": "error", "error": type(exc).__name__}
    names = asked_match.table_names(res.index, res.table.meta.tbl_nm) if asked != "off" else []
    reply, meta = check_handling.combined(reply, meta, state.question, built.plan, computed.result.facts, asked, names)
    reply, meta = check_handling.claims(  # T3-128: a cell refusal code confirms is checked first
        reply, meta, computed, ctx.policy.check_claims, indexes=lambda: [res.index],
        lacks=lambda r, m: check_handling.lacking(r, m, res.index, res.table.meta.tbl_nm))
    if call is not None:
        if "match" in meta:
            call = call.model_copy(update={"attributes": {**call.attributes, "check.match": str(meta["match"])[:300]}})
        if "claim" in meta:
            call = call.model_copy(update={"attributes": {**call.attributes, "check.claim": str(meta["claim"])[:200]}})
        records.append(call)
    return reply, meta


def plan_check_node(res: StatResources) -> Callable:
    """T3-112 (PlanPolicy.plan_check): compute -> plan_check -> caveats. The check, the model's own plan once and its
    check all happen inside this node, so no edge leads back (no loop, no ask-back, no chatbot, no raise):

    - "off": nothing; "shadow": the check is made and recorded (span analyze.plan_check, meta plan_check), the answer
      is as with "off".
    - "on": a computed answer that fails gets step_plan_write_llm with the reason as a hint; a placed plan is checked
      again and, when it passes (or cannot be checked), it is the answer (its query from step_compute). Otherwise the
      first answer stands, with plan_check.DOUBT said (state.doubts, read by caveats).
    - "on", reached from compute's "replan" (a rules' plan the calculation refused for its classes or units): the model's
      plan once; placed and not failing its check, it answers; otherwise the refusal stands (step_route "refused").

    T3-120: check_asked compares what was asked with the plan (check_handling.combined); check_fail "on" refuses a
    failed check by its kind instead of the first answer with DOUBT (a cell the table lacks, confirmed by code, without
    the model's plan; the other kinds when the model's plan does not mend them), "shadow" only records it; check_log and
    check_fail keep a step span "plan_check.result" (check_handling.attributes)."""
    from kosis_chat.compute.node import step_compute  # here: the graph's compute step, as build.py's node table has it

    def plan_check_step(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        mode = ctx.policy.plan_check
        refused = state.step_route == "replan"
        if mode == "off" and not refused:
            return {"step_route": "ok"}
        started = time.perf_counter()
        policy = ctx.policy
        handle = check_handling.handling(policy)
        records: list = []

        def done(out: dict, final: str, first: dict | None = None, again: dict | None = None) -> dict:
            """The node's output with the T3-120 step span (made only when its switches are on)."""
            if check_handling.wanted(policy):
                span = step_span(check_handling.SPAN, started,
                                 **check_handling.attributes(policy, final=final, first=first, again=again))
                out = out | {"records": [*out.get("records", []), span]}
            return out

        names: list[str] = []
        if refused:
            hints = [*state.hints, plan_check.refusal_hint(state.refusal.reason, state.refusal.message)]
            first: dict = {"refused": state.refusal.reason}
            reply = None
        else:
            reply, first = _checked(state, ctx, res, state.plan, state.built, state.computed,
                                    called_before(state.records), records)
            if mode == "shadow" or reply is None or reply.ok:
                final = "unchecked" if reply is None else (check_handling.passed(first) if reply.ok else "failed")
                return done({"records": records, "meta": {"plan_check": first}, "step_route": "ok"}, final, first)
            hints = [*state.hints, *check_handling.hints(reply, first, policy.check_asked)]
            # a cell failure the comparison made (a measure the table holds, not read) is not a cell the table lacks
            names = (check_handling.lacking(reply, first, res.index, res.table.meta.tbl_nm)
                     if handle != "off" and first.get("by") != "match" else [])
            if names and handle == "on":  # T3-120 R1: the table lacks what the answer needs: no replan
                refusal = check_handling.refusal("cell", first, res.index, names)
                meta = {"plan_check": first | {"again": {"replan": "skipped"}},
                        "route": f"{state.meta.get('route') or 'rules'}+check_refused"}
                return done({"records": records, "meta": meta, "refusal": refusal, "step_route": "refused"},
                            "refused:cell_lacking", first, {"replan": "skipped"})
        json_plan = policy.json_plan in ("fallback", "first")
        try:
            # T3-116: after a failed check the replan is not shown what the rules read (blank; the check's [검사] hint
            # stays, write.REVIEW_MARKS) and a long category lists the names nearest to the question (near), as
            # _shadow. After a calculation's refusal the rules' reading and the other hints are shown, as before.
            written = step_plan_write_llm(
                PlanWriteIn(question=state.question, rule=state.rule if state.rule is not None else state.plan,
                            called=True, hints=list(dict.fromkeys(hints)), layout=policy.plan_layout,
                            today=policy.today, rank_totals=policy.rank_totals == "on",
                            near=json_plan or not refused, blank=not refused,
                            guard=json_plan and policy.json_checks == "on", log=policy.check_log == "on"),
                res, llm=ctx.planner)
            records.extend(written.calls)
            placed = written.placed if written.route == "placed" else None
            again: dict = {"replan": written.route}
            if check_handling.model_failed(written):  # T3-120: a failed call mends nothing and refuses nothing
                again["model_failed"] = True
            if placed is not None:
                reply2, second = _checked(state, ctx, res, placed.query_plan, placed.built, placed.computed, True, records)
                again |= {"check": second}
                if reply2 is None or reply2.ok:
                    done_ = step_compute(ComputeIn(plan=placed.query_plan, built=placed.built,
                                                   default_applied=state.verdict.default_applied,
                                                   computed=placed.computed), res)
                    if done_.route == "ok":
                        meta = {"type": placed.query_plan.type, "pattern": done_.built.pattern,
                                "plan": done_.built.plan.model_dump(mode="json", exclude_none=True),
                                "route": "check+llm_plan", "plan_check": first | {"again": again}}
                        return done({"records": records, "meta": meta, "plan": placed.query_plan,
                                     "built": done_.built, "computed": done_.computed, "query": done_.query,
                                     "alternatives": done_.alternatives, "doubts": list(written.doubts),
                                     "refusal": None, "step_route": "ok"}, "adopted", first, again)
                    again["compute"] = done_.route
        except Exception as exc:  # noqa: BLE001  the model's plan or its compute failed: the first answer stands
            again = {"replan": "error", "error": type(exc).__name__}
        meta = {"plan_check": first | {"again": again}}
        if refused:
            return done({"records": records, "meta": meta, "step_route": "refused"}, "refused:calculation", first, again)
        kind = reply.kind if reply is not None else None
        refusal = (check_handling.refusal(kind, first, res.index, names)
                   if handle != "off" and check_handling.refusable(again) else None)
        which = "cell_lacking" if names else kind
        if refusal is not None and handle == "on":  # T3-120 R1: refused by its kind, not the first answer with DOUBT
            meta |= {"route": f"{state.meta.get('route') or 'rules'}+check_refused"}
            return done({"records": records, "meta": meta, "refusal": refusal, "step_route": "refused"},
                        f"refused:{which}", first, again)
        final = f"would_refuse:{which}" if refusal is not None else "kept_doubt"
        doubts = list(dict.fromkeys([*state.doubts, plan_check.DOUBT]))
        return done({"records": records, "meta": meta | {"route": f"{state.meta.get('route') or 'rules'}+check_kept"},
                     "doubts": doubts, "step_route": "ok"}, final, first, again)
    return plan_check_step


def caveats_node(step: Step, res: StatResources) -> Callable:
    def caveats(state: StatState) -> dict:
        noted = step(CaveatsIn(computed=state.computed, built=state.built, alternatives=state.alternatives,
                               default_applied=state.verdict.default_applied), res)
        out = {"caveats_out": noted.caveats, "shown": noted.shown, "context_ids": noted.context_ids}
        if state.doubts:  # T1-34 P1-b: what a suspect rules' plan could not read, said with the answer
            said = {c.text for c in noted.caveats}
            extra = [Caveat(kind="default_applied", text=text) for text in state.doubts if text not in said]
            out |= {"caveats_out": [*noted.caveats, *extra], "shown": [*noted.shown, *(c.text for c in extra)]}
        return out
    return caveats


# ---------------------------------------------------------------- answer pick (T3-117), before the first sentence


def answer_pick(state: StatState, ctx: StatContext) -> dict:
    """T3-117 (PlanPolicy.answer_pick, compose/pick.py): run inside compose_llm before its first attempt (no node of its
    own: a node there would make the first compose call wait for the chart branch). The state update it makes.

    "off": {} (nothing recorded). Otherwise: when main has a computed fact and two or more facts with a value, one call
    of the sentence's model (ctx.llm) picks the facts the sentence must cite and the key number, checked by code
    (pick.checked). One main fact with a value: that fact is the key, no call. "on" with a pick that stands sets
    cite_ids (compose and verify read it); "shadow", a failed call or a pick that fails its checks leave cite_ids None
    (main, as before). Span "answer_pick" records pick.key / pick.answer / pick.applied / pick.status; meta
    "answer_pick" the same."""
    mode = ctx.policy.answer_pick
    if mode == "off" or state.computed is None:
        return {}
    facts = answer_pick_mod.candidates(state.computed)
    started = time.perf_counter()
    if len(facts) == 1:
        key = facts[0].id
        span = step_span(answer_pick_mod.SPAN, started, "ok", **{"pick.by": "rule", "pick.key": key,
                                                                "pick.applied": mode == "on", "pick.status": "one"})
        return {"records": [span], "meta": {"answer_pick": {"mode": mode, "by": "rule", "key": key, "status": "one",
                                                             "applied": mode == "on"}}}
    if not answer_pick_mod.needed(facts):
        status = "too_many" if len(facts) > answer_pick_mod.MAX_CARDS else "skipped"
        return {"meta": {"answer_pick": {"mode": mode, "status": status}}}
    try:  # fail-open: a card or a check that raises leaves main (the answer as with "off"), never the turn
        cards = answer_pick_mod.cards(facts, state.computed)
    except Exception as error:  # noqa: BLE001
        return {"meta": {"answer_pick": {"mode": mode, "status": "error", "error": repr(error)[:200]}}}
    result, call = ctx.llm.ask(answer_pick_mod.SPAN, answer_pick_mod.SYSTEM_PROMPT,
                               answer_pick_mod.user_prompt(state.question, cards), answer_pick_mod.PickReply,
                               called=called_before(state.records), max_tokens=answer_pick_mod.MAX_TOKENS)
    if result.status != _CALL_OK:
        picked, status = None, result.status
    else:
        try:
            picked, why = answer_pick_mod.checked(result.value, facts, state.computed)
        except Exception:  # noqa: BLE001 - fail-open, as above
            picked, why = None, "error"
        status = why or "ok"
    applied = mode == "on" and picked is not None
    found = {"pick.by": "llm", "pick.status": status, "pick.applied": applied, "pick.cards": len(cards),
             "pick.key": picked.key if picked else None,
             "pick.answer": ",".join(picked.cite_ids) if picked else None,
             "pick.added": ",".join(picked.added) if picked and picked.added else None}
    call = call.model_copy(update={"attributes": {**call.attributes, **found}})
    meta = {"answer_pick": {"mode": mode, "by": "llm", "status": status, "applied": applied,
                            "key": found["pick.key"], "cite_ids": picked.cite_ids if picked else None}}
    out: dict = {"records": [call], "meta": meta}
    if applied:
        out["cite_ids"] = picked.cite_ids
    return out


# ---------------------------------------------------------------- compose <-> verify, template (the one loop, D3)


def compose_llm_node(step: Step, res: StatResources) -> Callable:
    def compose_llm(state: StatState, runtime) -> dict:
        ctx = _ctx(runtime)
        picked = answer_pick(state, ctx) if state.compose_attempt == 0 else {}  # T3-117: "off" -> {}
        records = picked.get("records", [])
        cite_ids = picked.get("cite_ids", state.cite_ids)
        projected = render_text.projection_caution(state.verdict.default_applied if state.verdict else {})
        cautions = [*state.shown, projected] if projected else state.shown  # T3-120 P2 (proj_note on only)
        written = step(ComposeLLMIn(question=state.question, computed=state.computed, cautions=cautions,
                                    context_ids=state.context_ids, attempt=state.compose_attempt,
                                    problems=state.compose_problems, prompt=state.compose_prompt,
                                    called=called_before([*state.records, *records]), cite_ids=cite_ids), res,
                       llm=ctx.llm)
        out = {"records": [*records, written.call], "meta": {**picked.get("meta", {}), **written.meta},
               "compose_prompt": written.prompt, "parts": written.parts, "step_route": written.route}
        if "cite_ids" in picked:
            out["cite_ids"] = cite_ids
        return out
    return compose_llm


def verify_node(step: Step, res: StatResources) -> Callable:
    def verify(state: StatState, runtime) -> dict:
        attempt = state.compose_attempt
        reasons = _ctx(runtime).policy.answer_pick != "off"  # T3-117: the reasons on the span; "off" as before
        checked, started = timed(step, VerifyIn(parts=state.parts, computed=state.computed, attempt=attempt,
                                                cite_ids=state.cite_ids), res)
        problems = checked.problems
        # T3-117: why a sentence was sent back (verify.reasons), for the caller's trace
        span = step_span("verify", started, "error" if problems else "ok", attempt=attempt, problems=len(problems),
                         **({"verify.reasons": " | ".join(problems)[:500]} if problems and reasons else {}))
        meta: dict[str, Any] = {"verify_problems": [*state.meta.get("verify_problems", []), problems]}
        out = {"records": [span], "meta": meta}
        if checked.route == "ok":
            meta["compose"] = "model" if attempt == 0 else "model_retry"
            return out | {"verified": True, "step_route": "ok"}
        if checked.route == "retry" and attempt + 1 < COMPOSE_MAX_ATTEMPTS:  # the loop's cap, whatever verify says
            return out | {"compose_attempt": attempt + 1, "compose_problems": problems, "step_route": "retry"}
        return out | {"step_route": "template"}
    return verify


def template_node(step: Step, res: StatResources) -> Callable:
    def template(state: StatState) -> dict:
        meta = {"compose": "template"}
        # a template cites every main fact by construction; its problems are recorded, not assumed
        templated, started = timed(step, TemplateIn(type=state.meta["type"], computed=state.computed), res)
        if templated.problems:
            meta["template_problems"] = templated.problems
        span = step_span("template", started, "error" if templated.problems else "ok")
        return {"records": [span], "meta": meta, "parts": templated.parts, "verified": templated.verified}
    return template


def compose_done_node(res: StatResources) -> Callable:
    """The end of the compose path (verify ok or template): what the answer's parts are, before the join with chart."""
    def compose_done(state: StatState) -> dict:
        return {"meta": {"label_digits": label_digits(state.parts, state.computed), "numbers_verified": state.verified}}
    return compose_done


# ---------------------------------------------------------------- chart (beside compose), render, answer_final


def chart_node(step: Step, res: StatResources) -> Callable:
    """The chart branch: runs beside the compose path (it needs only the computed facts) and writes only `chart_out`."""
    def chart(state: StatState) -> dict:
        return {"chart_out": step(ChartIn(type=state.plan.type, computed=state.computed, question=state.question), res).chart}
    return chart


def render_node(step: Step, res: StatResources) -> Callable:
    def render(state: StatState) -> dict:
        chart = state.chart_out
        out = step(RenderIn(question=state.question, query=state.query, computed=state.computed, parts=state.parts,
                            verified=state.verified, source=state.source, default_applied=state.verdict.default_applied,
                            caveats=state.caveats_out, shown=state.shown, context_ids=state.context_ids), res)
        meta = {"chart": chart.kind if chart else None, "caveats": [c.kind for c in out.stat.caveats]}
        if out.dropped:  # T3-127: caveats the contract would refuse, left out instead of failing the answer
            meta["caveats_dropped"] = out.dropped
        return {"stat": out.stat, "meta": meta}
    return render


def answer_final_node(step: Step, res: StatResources) -> Callable:
    """The answers without facts: the judge's refusal or ask-back, the plan's ask-back, the calculation's refusal."""
    def answer_final(state: StatState) -> dict:
        if state.step_route == "refused":
            inp = AnswerFinalIn(kind="refused", question=state.question, refusal=state.refusal, query=state.query,
                                source=state.source)
            return {"stat": step(inp, res).stat}
        if state.step_route == "clarify":
            return {"stat": step(AnswerFinalIn(kind="clarify", question=state.question, clarify=state.clarify), res).stat}
        stat = step(AnswerFinalIn(kind="verdict", question=state.question, verdict=state.verdict), res).stat
        return {"stat": stat, "meta": {"route": "rules_final"}}
    return answer_final
