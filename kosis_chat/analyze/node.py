"""analyze nodes (T1-28 S3a, S3b): the rules' plan, the model's fill of what the rules left open, the model's own plan
and the event lookup that plan may need.

Steps: (XxxIn, StatResources) -> XxxOut. step_plan_rules is pure. The model steps (step_plan_fill_llm,
step_plan_write_llm, step_event_lookup) call the model through a ModelAccess (keyword llm=, kosis_chat/llm/calls.py)
and return the calls they made as LLMCall records and the decision_metadata entries they wrote; StatPipeline.ask
adds both to the question's record in the order they come.
"""

from __future__ import annotations

from kosis_chat.analyze import confidence, event_lookup, fill, multi, pick, plan_guard, write
from kosis_chat.analyze.rules import AGE_UNREAD, GROUP_OF_TARGETS, NOT_ADDABLE, PERIOD_AXIS, UNSAID, Plan, Unresolved, build_plan, rule_plan
from kosis_chat.analyze.schemas import (
    ConfidenceIn,
    ConfidenceOut,
    EventLookupIn,
    EventLookupOut,
    PlanFillIn,
    PlanFillOut,
    PlanMultiIn,
    PlanMultiOut,
    PlanPickIn,
    PlanPickOut,
    PlanRulesIn,
    PlanRulesOut,
    PlanWriteIn,
    PlanWriteOut,
)
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_OK
from kosis_chat.judge.question import ITEM_AXIS
from kosis_chat.schemas.resources import MultiResources, StatResources
from kosis_chat.schemas.state import LLMCall, called_before

from kosis_ai.schemas import PlanV3  # isort: skip


def step_plan_rules(inp: PlanRulesIn, res: StatResources, *, build=build_plan) -> PlanRulesOut:
    """The rules' plan for the question (rule_plan) and its v3 blocks (build_plan) when the rules can place it.

    In: PlanRulesIn(question, default_applied, group_sum, today, rank_totals, ask_kind)
    Out: PlanRulesOut(rule, built, unresolved, route "built" | "unresolved")
    Side effects: none (reads resources.table and resources.index; fills the table's lookup caches)
    Node: plan_rules (span "analyze.rules")

    build: the block builder, build_plan unless a caller swaps it (StatPipeline passes its module's build_plan, which
    tests replace to force the model's route; the graph's node table will do the same, E4).
    """
    rule = rule_plan(inp.question, res.index, inp.default_applied, group_sum=inp.group_sum, today=inp.today,
                     rank_totals=inp.rank_totals, ask_kind=inp.ask_kind, group_chain=inp.group_chain,
                     ask_shape=inp.ask_shape, ratio_dir=inp.ratio_dir)
    try:
        return PlanRulesOut(rule=rule, built=build(rule, res.index, res.table), route="built")
    except Unresolved as exc:
        return PlanRulesOut(rule=rule, unresolved=exc.what, route="unresolved")


# ---------------------------------------------------------------- confidence (T1-34 P1)


def step_confidence(inp: ConfidenceIn, res: StatResources) -> ConfidenceOut:
    """How far the plan can be trusted as an answer to the question (analyze/confidence.py grade_plan).

    In: ConfidenceIn(question, plan)
    Out: ConfidenceOut(confidence, route "confirmed" | "suspect" | "failed")
    Side effects: none (reads resources.index; no model call)
    Node: none of its own. The plan_rules node calls it when PlanPolicy.confidence is not "off" (graph/adapters.py,
      T1-34 P1-b); calc.calculate calls it.
    """
    graded = confidence.grade_plan(inp.question, res.index, inp.plan)
    return ConfidenceOut(confidence=graded, route=graded.grade)


# ---------------------------------------------------------------- the pick after plan_rules (analyze-pick-v1, T3-86)


LOG_CHARS = 4000  # T3-79 (PlanPolicy.fill_log): how much of a fill's (and a pick's) message and of its reply a span keeps
PICK_KINDS = {"values": ("value",), "full": pick.KINDS}  # PlanPolicy.cond_fill -> what may be picked


def _out_of_reach(left: str, inp: PlanPickIn, res: StatResources) -> bool:
    """What the rules could not decide stays undecided whatever is picked. Only mode "full" settles any of it: the items,
    the ranked category, and the words an age group's plan could not read (a reread question may say them). Not a category
    they narrowed or that has no total (a pick reads only the ones left at their total), nor a cell, a period or another
    target that is missing."""
    name = left.split(":")[0].strip()
    return inp.mode != "full" or not (name == ITEM_AXIS or left == "over" or (
        name not in res.index.axes and left.startswith(UNSAID)))


def _picked_plan(done: pick.PickOut, inp: PlanPickIn, res: StatResources, meta: dict, build) -> tuple[Plan, object] | None:
    """(the plan with the pairs, its blocks): the rules' reading of the question in the table's names when it stands for
    the pairs (mode "full", pick.reread), else the rules' plan with the paired codes; None when neither builds."""
    for basis in ("sentence", "codes"):
        try:
            if basis == "codes":
                # a build's own problems are found again by the build; what rule_plan left open must be settled
                plan = done.plan.model_copy(update={"unresolved": [u for u in done.plan.unresolved if u in inp.rule.unresolved]})
            else:
                if inp.mode != "full" or done.sentence is None:
                    continue
                again = rule_plan(done.sentence, res.index, inp.default_applied, group_sum=inp.group_sum, today=inp.today,
                                  rank_totals=inp.rank_totals, ask_kind=inp.ask_kind, group_chain=inp.group_chain,
                                  ask_shape=inp.ask_shape, ratio_dir=inp.ratio_dir)
                if (plan := pick.reread(done, again)) is None:
                    continue
                # build_plan reads words of Plan.question (a share, a month, an amount, a decline): the ones asked, not a label's
                plan = plan.model_copy(update={"question": inp.rule.question})
            built = build(plan, res.index, res.table)
        except Unresolved:
            continue
        except Exception as exc:  # noqa: BLE001  recorded: the next plan answers, in the end the rules' own
            meta["error"] = type(exc).__name__
            continue
        meta["basis"] = basis
        return plan, built
    return None


def step_plan_pick(inp: PlanPickIn, res: StatResources, *, llm: ModelAccess | None, build=build_plan) -> PlanPickOut:
    """The words the rules could not read, paired with names of the table (analyze/pick.py), and the plan they make.

    In: PlanPickIn(rule, built, unresolved, mode, default_applied, group_sum, today, rank_totals, called, log, ask_kind)
    Out: PlanPickOut(plan, built, done, calls, meta, route "picked" | "kept")
    Side effects: at most one model call through llm (analyze.llm_pick)
    Node: none of its own. The plan_rules node calls it when PlanPolicy.cond_fill is not "off" (graph/adapters.py).

    A question whose plan stays unresolved whatever is picked is not looked at (no call: the fill is next). Nothing here
    costs the answer: an exception is recorded (meta["pick"]["error"]) and the rules' plan goes on."""
    calls: list[LLMCall] = []
    meta: dict = {}
    plan = inp.rule.model_copy(update={"unresolved": inp.rule.unresolved or inp.unresolved})

    def out(made: tuple[Plan, object] | None, done) -> PlanPickOut:
        kept, built = made or (inp.rule, inp.built)
        return PlanPickOut(plan=kept, built=built, done=done, calls=calls, meta={"pick": meta} if meta else {},
                           route="kept" if made is None else "picked")

    if left := [u for u in plan.unresolved if _out_of_reach(u, inp, res)]:
        meta["skipped"] = left
        return out(None, None)
    kinds = PICK_KINDS[inp.mode]
    try:
        words = pick.leftover_of(confidence.grade_plan(plan.question, res.index, plan), res.index, plan)
        done = pick.pick_values(plan.question, res.index, plan, words, llm, called=inp.called, kinds=kinds,
                                log_chars=LOG_CHARS if inp.log else 0, made=calls)
        calls = done.calls
        meta = dict(done.meta.get("pick", {}))
        if inp.mode != "full":
            meta.pop("sentence", None)  # not read
        if done.route == "picked":
            if (made := _picked_plan(done, inp, res, meta, build)) is not None:
                return out(made, done)
            meta["basis"] = "rules"
            # no pair is in the plan: every word is unread again, the paired ones as a refused pair's
            tried = (*done.refused_words, *(x for p in done.picked if p.kind != "rank" for x in p.phrases))
            done = pick.apply(plan, [], res.index, words, kinds=kinds)
            done = done.model_copy(update={"refused_words": tuple(dict.fromkeys(tried))})
        return out(None, done)
    except Exception as exc:  # noqa: BLE001  recorded, never raised (see above)
        meta["error"] = type(exc).__name__
        return out(None, None)


# ---------------------------------------------------------------- plan_fill_llm (analyze-fill-v2)


def _fill(plan: Plan, system: str, user: str, key: str, res: StatResources, llm: ModelAccess, inp: PlanFillIn,
          calls: list[LLMCall], meta: dict):
    """(plan filled by the model, problems to say back, what the model wrote), or (None, [], None)."""
    stage = "analyze.llm_fill" if key == "fill" else "analyze.llm_fill_retry"
    called = inp.called or called_before(calls)
    result, call = llm.ask(stage, system, user, fill.AnalyzeFill, called=called)
    if inp.log:
        said = {"fill.user": user[:LOG_CHARS], "fill.output": "\n---\n".join(call.raw)[:LOG_CHARS]}
        call = call.model_copy(update={"attributes": {**call.attributes, **said}})
    calls.append(call)
    if result.status != STATUS_OK:
        meta[f"{key}_status"] = result.status
        return None, [], None
    filled, ignored, problems = fill.apply(plan, result.value, res.index)
    meta[key] = result.value.model_dump(exclude_defaults=True) | ({"ignored": ignored} if ignored else {})
    return filled, problems, result.value


def _build(filled: Plan, kind, res: StatResources, meta: dict, build):
    """(plan, built) for the filled plan, or for it with the type the model named; None when neither builds."""
    tries = [filled]
    # T3-84: a ranking read by the rules is not built as another type (the total of the category it ranks, as a value)
    ranking = filled.rank_totals and filled.type == "extreme" and filled.over != PERIOD_AXIS
    if kind and kind != filled.type and not filled.pattern and not ranking:  # a period pattern fixes its own type
        tries.append(filled.model_copy(update={"type": kind}))
    for candidate in tries:
        try:
            return candidate, build(candidate, res.index, res.table)
        except Unresolved as exc:
            meta["unresolved_after_fill"] = exc.what
    return None


def step_plan_fill_llm(inp: PlanFillIn, res: StatResources, *, llm: ModelAccess, build=build_plan) -> PlanFillOut:
    """The model fills what the rules left open (analyze-fill-v2); a correctable fault is said back once.

    In: PlanFillIn(rule, unresolved, called, log)
    Out: PlanFillOut(plan, built, calls, meta, route "built" | "unplaced")
    Side effects: model calls through llm (at most 2: analyze.llm_fill, analyze.llm_fill_retry); none else
    Node: plan_fill_llm (spans "analyze.llm_fill", "analyze.llm_fill_retry")

    build: the block builder, as for step_plan_rules (StatPipeline passes its module's build_plan).
    T3-79 (PlanPolicy.group_sum): an age the rules could not read (AGE_UNREAD) is not left at its total by the fill
    (fill.changes_plan, fill.falls_to_total). A group of ages that cannot be added, or with words the rules could not
    read (NOT_ADDABLE, GROUP_OF_TARGETS, UNSAID), is unplaced with no model call: no code the fill could choose changes that, and the
    model's own plan is next.
    """
    calls: list[LLMCall] = []
    meta: dict = {}
    plan = inp.rule.model_copy(update={"unresolved": inp.rule.unresolved or inp.unresolved})
    system, user = fill.SYSTEM_PROMPT, fill.user_prompt(plan.question, res.index, plan)
    meta["route"] = "llm_fill"

    def out(plan: Plan, built=None) -> PlanFillOut:
        return PlanFillOut(plan=plan, built=built, calls=calls, meta=meta, route="built" if built is not None else "unplaced")

    if {NOT_ADDABLE, GROUP_OF_TARGETS} & set(plan.unresolved) or any(u.startswith(UNSAID) for u in plan.unresolved):
        return out(plan)

    held = any(AGE_UNREAD in u for u in plan.unresolved)  # group_sum: an age left open is not left at its total

    def accepted(placed, said: fill.AnalyzeFill, first: fill.AnalyzeFill | None = None) -> bool:
        """The plan stands: it builds and, with an age the rules could not read, no fault of the fill may have
        changed it (changes_plan; for the retry of a first reply: nor did it go to a total the first had not chosen)."""
        if placed is None or not held:
            return placed is not None
        fallen = first is not None and fill.falls_to_total(plan, first, said, res.index)
        return not fallen and not fill.changes_plan(plan, said, placed[0], res.index)

    filled, problems, said = _fill(plan, system, user, "fill", res, llm, inp, calls, meta)
    if filled is None:
        return out(plan)
    placed = _build(filled, said.type, res, meta, build)
    if accepted(placed, said):
        return out(*placed)
    if problems:  # the model's answer had a correctable fault: say it back once (analyze-fill-v2)
        again, _, said2 = _fill(plan, system, fill.retry_prompt(user, problems), "fill_retry", res, llm, inp, calls, meta)
        if again is not None:
            placed = _build(again, said2.type, res, meta, build)
            if accepted(placed, said2, said):
                return out(*placed)
            filled = again
    return out(filled)


# ---------------------------------------------------------------- plan_write_llm (analyze-plan-v1, event-lookup-v1)


PLAN_LOG_CHARS = 1500  # T3-120 R0: what of a plan or its problems is kept on a span


def step_event_lookup(inp: EventLookupIn, res: StatResources, *, llm: ModelAccess) -> EventLookupOut:
    """When an event the calendar lacks began, asked of the model (event-lookup-v1).

    In: EventLookupIn(name, called)
    Out: EventLookupOut(start (None when unknown or the call failed), call)
    Side effects: one model call through llm
    Node: event_lookup, called back from inside plan_write_llm (span "event_lookup")
    """
    result, call = llm.ask("event_lookup", event_lookup.SYSTEM_PROMPT, event_lookup.user_prompt(inp.name),
                           event_lookup.EventStart, called=inp.called, event=inp.name)
    return EventLookupOut(start=result.value.start if result.status == STATUS_OK else None, call=call)


def step_plan_write_llm(inp: PlanWriteIn, res: StatResources, *, llm: ModelAccess) -> PlanWriteOut:
    """The model's own plan as v3 blocks (analyze-plan-v1), computed by code and said back once when it fails.

    In: PlanWriteIn(question, rule, called, near, blank, guard)
    Out: PlanWriteOut(placed, clarify, calls, meta, doubts, route "placed" | "clarify" | "failed")
    Side effects: model calls through llm (at most 2 plans: analyze.llm_plan, analyze.llm_plan_retry, and one
      event_lookup per event a plan names that the calendar lacks, asked once per question, made while the plan is
      computed); computes the plan (compute stage, D12 a)
    Node: plan_write_llm (spans "analyze.llm_plan", "event_lookup", "analyze.llm_plan_retry")

    T3-91 (inp.guard): a plan that computes is also checked against the question (plan_guard.guard). What it finds is said
    back once; a second plan that still leaves a condition out (hard) is no answer, whatever the first one was.
    """
    calls: list[LLMCall] = []
    meta: dict = {}
    known: dict[str, str | None] = meta.setdefault("event_lookup", {})

    def lookup(name: str) -> str | None:
        if name not in known:
            looked = step_event_lookup(EventLookupIn(name=name, called=inp.called or called_before(calls)), res, llm=llm)
            calls.append(looked.call)
            known[name] = looked.start
        return known[name]

    def out(route, placed=None, clarify=None, doubts=()) -> PlanWriteOut:
        return PlanWriteOut(placed=placed, clarify=clarify, calls=calls, meta=meta, route=route, doubts=list(doubts))

    def guarded(placed) -> plan_guard.Guarded:
        """The checks of a placed plan, kept on its call's span; nothing is checked without inp.guard."""
        if not inp.guard or placed.computed is None:
            return plan_guard.Guarded()
        found = plan_guard.guard(inp.question, res.index, inp.rule, placed.query_plan)
        at = max(n for n, call in enumerate(calls) if call.name.startswith("analyze.llm_plan"))
        kept = {"guard.hard": len(found.hard), "guard.soft": len(found.soft)}
        calls[at] = calls[at].model_copy(update={"attributes": {**calls[at].attributes, **kept}})
        return found

    user = write.user_prompt(inp.question, res.index, inp.rule, hints=inp.hints, layout=inp.layout, today=inp.today,
                             near=inp.near, blank=inp.blank)
    meta["route"] = "llm_plan"
    clarify = None
    # T3-84: the category the rules read a ranking over (not periods); "" when they could not say which
    ranked = (inp.rule.over or "") if inp.rule.type == "extreme" and inp.rule.over != PERIOD_AXIS else None
    kept_doubts: list[str] = []  # T3-91: the doubts of the plan kept in soft
    soft = None  # T1-35 (layout v3): a first plan that computes but fails a plan check; it answers if the retry does not
    def logged(at: int, **attributes) -> None:
        """T3-120 R0 (inp.log): what came of a plan, on its call's span (cut: a plan is mostly its codes)."""
        if inp.log:
            kept = {f"plan.{k}": v if isinstance(v, (bool, int)) else str(v)[:PLAN_LOG_CHARS]
                    for k, v in attributes.items()}
            calls[at] = calls[at].model_copy(update={"attributes": {**calls[at].attributes, **kept}})

    for key in ("plan", "plan_retry"):
        result, call = llm.ask(f"analyze.llm_{key}", write.SYSTEM_PROMPT, user, PlanV3,
                               called=inp.called or called_before(calls))
        calls.append(call)
        at = len(calls) - 1
        if result.status != STATUS_OK:
            meta[f"{key}_status"] = result.status
            logged(at, status=result.status, placed=False)
            if soft is not None:
                break
            return out("failed")
        meta[key] = result.value.model_dump(exclude_defaults=True)
        # the checks are asked of the first plan only: the retry is taken as it computes
        placed = write.place(inp.question, result.value, res.table, res.index, lookup,
                             checks=inp.layout in ("v3", "v4") and key == "plan", strict=inp.layout == "v4",
                             rank_totals=inp.rank_totals, ranked=ranked)
        found = guarded(placed)
        problems = [*placed.problems, *found.hard, *(found.soft if key == "plan" else [])]  # soft: said back once
        if inp.log:
            logged(at, body=result.value.model_dump_json(exclude_defaults=True), computed=placed.computed is not None,
                   placed=not problems, problems=" | ".join(map(str, problems)))
        if not problems:
            return out("placed", placed=placed, doubts=found.doubts)
        meta[f"{key}_problems"] = problems
        if placed.computed is not None and not found.hard:
            soft, kept_doubts = placed.model_copy(update={"problems": []}), found.doubts
            meta["plan_checks"] = list(problems)
        clarify = placed.clarify
        user = write.retry_prompt(user, problems)
    if soft is not None:
        meta["plan_checks_kept_first"] = True
        return out("placed", placed=soft, doubts=kept_doubts)
    # what several codes could be is asked back; an event nobody knows, or a plan that is still wrong, is not
    if clarify is not None and len(clarify.options) >= 2:
        return out("clarify", clarify=clarify)
    return out("failed")


# ---------------------------------------------------------------- plan_multi_llm (analyze-plan-multi-v1, T1-30)


def step_plan_multi_llm(inp: PlanMultiIn, res: MultiResources, *, llm: ModelAccess) -> PlanMultiOut:
    """The model's plan over two or three tables (analyze-plan-multi-v1), computed by code and said back once.

    In: PlanMultiIn(question, called)
    Out: PlanMultiOut(placed, clarify, refusal, calls, meta, route "placed" | "clarify" | "refused" | "failed")
    Side effects: model calls through llm (at most 2: analyze.llm_plan, analyze.llm_plan_retry); computes the plan
    Node: plan_multi_llm (spans "analyze.llm_plan", "analyze.llm_plan_retry", attribute tables=<n>)
    """
    calls: list[LLMCall] = []
    meta: dict = {"route": "llm_plan_multi", "tables": [r.table.meta.tbl_id for r in res.tables]}

    def out(route, **kw) -> PlanMultiOut:
        return PlanMultiOut(calls=calls, meta=meta, route=route, **kw)

    user = multi.user_prompt(inp.question, res, layout=inp.layout, names=inp.names, hints=inp.hints)
    last = refusal = None
    for key in ("plan", "plan_retry"):
        result, call = llm.ask(f"analyze.llm_{key}", multi.SYSTEM_PROMPT, user, PlanV3,
                               called=inp.called or called_before(calls), tables=len(res.tables))
        calls.append(call)
        if result.status != STATUS_OK:
            meta[f"{key}_status"] = result.status
            return out("failed")
        meta[key] = result.value.model_dump(exclude_defaults=True)
        placed, refusal = multi.place(inp.question, result.value, res, names=inp.names)
        if not placed.problems:
            return out("placed", placed=placed)
        meta[f"{key}_problems"] = placed.problems
        last = placed
        user = multi.retry_prompt(user, placed.problems)
    if last.clarify is not None and len(last.clarify.options) >= 2:
        return out("clarify", clarify=last.clarify)
    if refusal is not None:
        return out("refused", refusal=refusal)
    return out("failed")

