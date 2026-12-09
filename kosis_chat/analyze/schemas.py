"""What the analyze stage passes on (T1-28 S1b): the rules' plan, the built v3 plan and the model plan's outcome.

Moved from compute/analyze.py (Plan), compute/build.py (Pattern, Agg, TermSteps, Built) and llm/analyze_plan.py
(Placed); the old modules re-export them. Same fields, order, defaults and frozenness as the dataclasses; see
shared/boundary.py for how validation is kept from changing a value. AnalyzeFill and EventStart were Pydantic
already; S3b moved them with their modules to analyze/fill.py and analyze/event_lookup.py (the model's reply schemas).
S3a/S3b: the In/Out models of the analyze steps (analyze/node.py).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import ConfigDict, Field, SkipValidation

from kosis_chat.schemas.state import LLMCall
from kosis_chat.shared.boundary import BoundaryModel

from kosis_ai.schemas import PlanV3, QuestionType  # isort: skip

# What the plan does, for the sentence and the chart: the five plain types, one number over periods (avg, sum), two
# period groups compared (pavg, psum), a period against an average (vsa), two shares compared (shr), the gap between
# two targets at two periods (gap), and the change of two targets compared (grw); plan: a plan the model wrote
# (analyze_plan, S5b), whose shape has no name, so its sentence and chart list the numbers it shows.
# cagr (loop 3, a Plan's pattern only: its blocks are built as "plan"): the average yearly rate of change between the
# first and the last asked year.
Pattern = Literal["value", "trend", "compare", "share", "extreme", "avg", "sum", "pavg", "psum", "vsa", "shr", "gap", "grw",
                  "plan", "cagr", "excl", "apc", "pratio", "each", "tavg", "gsum"]
# T3-99 (PlanPolicy.group_sum "chain"): gsum, an age group over several targets: each target's sum, then compared.
# loop 7 (Plan patterns, built as "compare" / "plan"): pratio, one period over another of one series ("2013년의 몇
# 배"); each, each of two targets' change between two periods ("서울과 부산은 각각 얼마나 줄었어").
# loop 8 (a Plan's pattern, built as "avg"): tavg, the average of targets named one by one at one period.
Agg = Literal["avg", "sum"]


# ---------------------------------------------------------------- compute/analyze.py


class Plan(BoundaryModel):
    question: str
    type: QuestionType | None
    codes: SkipValidation[dict[str, list[str]]]  # axis -> named codes ("항목" for items), in the order the question names them
    periods: SkipValidation[list[str]]  # table periods asked (all of a range), [] when the question names none
    over: str | None = None  # extreme: the axis ranked over, or PERIOD_AXIS
    pick: str | None = None
    missing_years: SkipValidation[list[str]] = Field(default_factory=list)  # asked years the table does not have
    default_applied: SkipValidation[dict[str, str]] = Field(default_factory=dict)
    unresolved: SkipValidation[list[str]] = Field(default_factory=list)
    # A pattern over periods (avg, sum, pavg, psum, vsa, shr; see Pattern) and its period groups (table periods, in
    # question order). vsa: groups[0] is the averaged range, groups[1] the single period compared with it.
    pattern: Pattern | None = None
    groups: SkipValidation[list[list[str]]] = Field(default_factory=list)
    # (phrase, start) of calendar events periods came from
    events: SkipValidation[list[tuple[str, str]]] = Field(default_factory=list)
    # loop 5: two named flows of a table whose two categories hold the same names in two roles (from, to): one code
    # per category each, in question order (a compare of the two, or for a share: the part, then the whole)
    pairs: SkipValidation[list[dict[str, str]]] = Field(default_factory=list)
    pair_reference: int | None = None  # the index of the flow compared against (blocks.compare reference)
    # loop 11: the candidates of a ranking the question names one by one (codes of plan.over); [] = the category's pool
    candidates: SkipValidation[list[str]] = Field(default_factory=list)
    # T3-79 (PlanPolicy.group_sum): the category whose codes are one group of ages to add ("30대" over one-year names, or
    # a compared group), and the words the question said a code by that the parser does not match (code -> words; an age:
    # its first code)
    group: str | None = None
    said: SkipValidation[dict[str, list[str]]] = Field(default_factory=dict)
    dated: bool = False  # T3-82 (PlanPolicy.today): the periods are the years the question said from today
    rank_totals: bool = False  # T3-84 (PlanPolicy.rank_totals): a ranking's candidates leave the totals out
    # T3-87 (PlanPolicy.ask_kind): the ordinals of the question that are a part of a category's name ('1순위'), no ranking
    ordinals: SkipValidation[list[str]] = Field(default_factory=list)
    ask_kind: bool = False  # T3-87 (PlanPolicy.ask_kind: not "off"): build_plan reads 비율 of cells in % as their name
    ratio_dir: bool = False  # T3-129 (PlanPolicy.ratio_dir "level"): build_plan reads "A 대비 B 비율" of counts as B / A * 100


# ---------------------------------------------------------------- compute/build.py


class TermSteps(BoundaryModel):
    """One number a period pattern compares: its cell step (the parts for a share), its value step, its total."""

    model_config = ConfigDict(frozen=True)

    cells: str
    value: str
    total: str | None = None
    agg: str | None = None
    periods: SkipValidation[tuple[str, str]] = ("", "")


class Built(BoundaryModel):
    model_config = ConfigDict(frozen=True)

    plan: SkipValidation[PlanV3]
    pattern: Pattern
    terms: SkipValidation[list[TermSteps]] = Field(default_factory=list)
    # cells shown beside the answer, never computed (a 전국 value)
    context: SkipValidation[list[str]] = Field(default_factory=list)
    reference: int | None = None  # compare: which of the two cells the question names as the reference


# ---------------------------------------------------------------- llm/analyze_plan.py


class Placed(BoundaryModel):
    """What place() made of the model's plan: the computed answer, or the problems to say back (and, when the
    plan named something several codes could be, the ask-back)."""

    plan: SkipValidation[PlanV3 | None] = None
    query_plan: SkipValidation[Plan | None] = None  # the plan as the rules' Plan, for to_query (StatQuery slots)
    built: SkipValidation[Built | None] = None
    # compute.schemas.Computed: Any here, since compute/schemas.py imports this module (Pattern)
    computed: Any = None
    problems: SkipValidation[list[str]] = Field(default_factory=list)
    clarify: Any = None  # compute.resolve.NeedsClarify (an exception of the compute stage)


# ---------------------------------------------------------------- analyze/node.py (T1-28 S3a)


class PlanRulesIn(BoundaryModel):
    """step_plan_rules's input: the question and the defaults the judge applied (Verdict.default_applied)."""

    question: str
    default_applied: SkipValidation[dict[str, str]] = Field(default_factory=dict)
    group_sum: bool = False  # T3-79 (PlanPolicy.group_sum)
    group_chain: bool = False  # T3-99 (PlanPolicy.group_sum "chain")
    ask_shape: bool = False  # T3-99 (PlanPolicy.ask_shape "on")
    today: SkipValidation[date | None] = None  # T3-82 (PlanPolicy.today)
    rank_totals: bool = False  # T3-84 (PlanPolicy.rank_totals)
    ask_kind: bool = False  # T3-87 (PlanPolicy.ask_kind: not "off")
    ratio_dir: bool = False  # T3-129 (PlanPolicy.ratio_dir "level")


class PlanRulesOut(BoundaryModel):
    """step_plan_rules's output: the rules' plan and, when the rules could place it, the built v3 plan.

    route "built": built is set. route "unresolved": built is None and unresolved names what the rules could not
    decide (Unresolved.what), for the model's fill (plan_fill_llm)."""

    rule: SkipValidation[Plan]
    built: SkipValidation[Built | None] = None
    unresolved: SkipValidation[list[str] | None] = None
    route: Literal["built", "unresolved"]


# ---------------------------------------------------------------- analyze/node.py (T1-28 S3b): the model steps


class PlanPickIn(BoundaryModel):
    """step_plan_pick's input (T3-86, PlanPolicy.cond_fill): the rules' plan with what plan_rules made of it (built, or
    what it could not decide), what may be picked (mode: "values", or "full": the ranked category and the items too, and
    the question written in the table's names), and what rule_plan read the question with. called: a model answer came
    back already for this question; log: the call's message and reply are kept on its span (PlanPolicy.fill_log)."""

    rule: SkipValidation[Plan]
    built: SkipValidation[Built | None] = None
    unresolved: SkipValidation[list[str]] = Field(default_factory=list)
    mode: Literal["values", "full"]
    default_applied: SkipValidation[dict[str, str]] = Field(default_factory=dict)
    group_sum: bool = False
    group_chain: bool = False  # T3-99 (PlanPolicy.group_sum "chain")
    ask_shape: bool = False  # T3-99 (PlanPolicy.ask_shape "on")
    today: SkipValidation[date | None] = None
    rank_totals: bool = False
    called: bool = False
    log: bool = False
    ask_kind: bool = False  # T3-87 (PlanPolicy.ask_kind: not "off")
    ratio_dir: bool = False  # T3-129 (PlanPolicy.ratio_dir "level")


class PlanPickOut(BoundaryModel):
    """step_plan_pick's output. route "picked": plan (its question is the one asked) and built hold what was paired.
    route "kept": they are the rules' own (built None: still unresolved, as PlanRulesOut said). done: the pairs of the
    plan returned and the words left unread (analyze/pick.py Applied), None when nothing was looked for or it failed.
    calls: the model call made (none, or one); meta: the decision_metadata entry "pick" ({}: nothing to read)."""

    plan: SkipValidation[Plan]
    built: SkipValidation[Built | None] = None
    done: Any = None  # analyze.pick.Applied, which imports this module
    calls: SkipValidation[list[LLMCall]] = Field(default_factory=list)
    meta: SkipValidation[dict[str, Any]] = Field(default_factory=dict)
    route: Literal["picked", "kept"]


class PlanFillIn(BoundaryModel):
    """step_plan_fill_llm's input: the rules' plan, what they could not decide (PlanRulesOut.unresolved), and whether a
    model answer came back already for this question (then a call waits retry_interval first)."""

    rule: SkipValidation[Plan]
    unresolved: SkipValidation[list[str]] = Field(default_factory=list)
    called: bool = False
    # T3-79 (PlanPolicy.fill_log); the default is the step before it
    log: bool = False


class PlanFillOut(BoundaryModel):
    """step_plan_fill_llm's output. route "built": the model's fill placed the question, plan and built are set.
    route "unplaced": built is None (plan: the last fill, or the rules' plan when no fill came back; with an age
    the rules could not read, also a fill that builds but may answer something else: analyze/node.py).
    calls: the model calls made (analyze.llm_fill, analyze.llm_fill_retry); meta: the decision_metadata entries
    written (route, fill, fill_status, fill_retry, fill_retry_status, unresolved_after_fill), in the order written."""

    plan: SkipValidation[Plan]
    built: SkipValidation[Built | None] = None
    calls: SkipValidation[list[LLMCall]] = Field(default_factory=list)
    meta: SkipValidation[dict[str, Any]] = Field(default_factory=dict)
    route: Literal["built", "unplaced"]


class PlanWriteIn(BoundaryModel):
    """step_plan_write_llm's input: the question, the rules' plan (what they found is shown to the model) and whether a
    model answer came back already for this question."""

    question: str
    rule: SkipValidation[Plan]
    called: bool = False
    # T1-34 P1-b: what the rules could not read (analyze/confidence.py hints), and the prompt's order (PlanPolicy)
    hints: SkipValidation[list[str]] = Field(default_factory=list)
    layout: str = "v1"
    today: SkipValidation[date | None] = None  # T3-82 (PlanPolicy.today): said in the prompt; None: the prompt before it
    rank_totals: bool = False  # T3-84 (PlanPolicy.rank_totals): a ranking is computed without totals and never answers one
    # T3-91 (PlanPolicy.json_plan): near, the menu of a long category shows the names nearest to the question; blank,
    # nothing of the rules is shown ("first"); guard, the plan is checked against the question (analyze/plan_guard.py)
    near: bool = False
    blank: bool = False
    guard: bool = False
    # T3-120 R0 (PlanPolicy.check_log): each plan as written and what came of it is kept on its call's span
    log: bool = False


class PlanWriteOut(BoundaryModel):
    """step_plan_write_llm's output. route "placed": placed holds the computed plan (query_plan, built, computed).
    route "clarify": clarify is the ask-back (compute.resolve.NeedsClarify, two options or more). route "failed": no
    plan (the compact-v2 fallback answers). calls: analyze.llm_plan, event_lookup, analyze.llm_plan_retry in the order
    made; meta: event_lookup, route, plan, plan_status, plan_problems, plan_retry, ... in the order written.
    doubts (T3-91, guard): what the placed plan does not account for, as the sentences an answer carries."""

    placed: SkipValidation[Placed | None] = None
    doubts: SkipValidation[list[str]] = Field(default_factory=list)
    clarify: Any = None  # compute.resolve.NeedsClarify
    calls: SkipValidation[list[LLMCall]] = Field(default_factory=list)
    meta: SkipValidation[dict[str, Any]] = Field(default_factory=dict)
    route: Literal["placed", "clarify", "failed"]


class EventLookupIn(BoundaryModel):
    """step_event_lookup's input: the event a model's plan named that the calendar lacks."""

    name: str
    called: bool = False


class EventLookupOut(BoundaryModel):
    """step_event_lookup's output: its start (YYYY-MM or YYYY), None when the model does not know or the call failed."""

    start: str | None = None
    call: SkipValidation[LLMCall]


# ---------------------------------------------------------------- analyze/multi.py (T1-30)


class PlanMultiIn(BoundaryModel):
    """step_plan_multi_llm's input: the question and whether a model answer came back already for it."""

    question: str
    called: bool = False
    layout: str = "v1"  # the prompt's order (PlanPolicy.plan_layout)
    names: bool = False  # T3-99 D1 (PlanPolicy.multi_names "on"): per table the names nearest to the question + candidates
    hints: SkipValidation[list[str]] = Field(default_factory=list)  # T3-112: a failed check's reason, for the one replan


class PlanMultiOut(BoundaryModel):
    """step_plan_multi_llm's output. route "placed": placed holds the computed plan (built, computed). "clarify": the
    plan named something several codes could be (two options or more). "refused": the second plan also computed to a
    refusal (refusal: compute.CalcRefused), which is the answer. "failed": no usable plan (a refusal with reason
    "class_mismatch" is answered; there is no compact-v2 fallback over several tables)."""

    placed: SkipValidation[Placed | None] = None
    clarify: Any = None
    refusal: Any = None
    calls: SkipValidation[list[LLMCall]] = Field(default_factory=list)
    meta: SkipValidation[dict[str, Any]] = Field(default_factory=dict)
    route: Literal["placed", "clarify", "refused", "failed"]



# ---------------------------------------------------------------- analyze/confidence.py (T1-34 P1)

# How far a rules' plan can be trusted, from the signals code leaves while it reads the question (never from a model's
# opinion of itself). "failed": the table cannot hold what was asked; "suspect": the plan may have dropped or guessed
# a condition; "confirmed": no signal.
Grade = Literal["confirmed", "suspect", "failed"]
# S1: a condition word of a category the plan filled with its total (or the table has no such category).
# S2: something the question says that the plan did not use (a describing clause, a bound, an exclusion, a number).
# S3: a period read without a base (a relative year, a two-digit year) or a period the table lacks.
SignalCode = Literal["S1", "S2", "S3"]


class Signal(BoundaryModel):
    """One reason to doubt a plan. kind: the check that fired (see analyze/confidence.py); axis: the category in
    doubt, None when the signal is not about one; words: the question's words that fired it, as the question says
    them."""

    model_config = ConfigDict(frozen=True)

    code: SignalCode
    kind: str
    grade: Grade
    axis: str | None = None
    words: SkipValidation[tuple[str, ...]] = ()


class Confidence(BoundaryModel):
    """The grade of a plan and the signals behind it. unexplained: question words no check could account for; they
    are recorded for measuring and do not change the grade."""

    model_config = ConfigDict(frozen=True)

    grade: Grade
    signals: SkipValidation[tuple[Signal, ...]] = ()
    unexplained: SkipValidation[tuple[str, ...]] = ()

    def record(self) -> dict[str, Any]:
        """A JSON-ready summary (CalcResult.record, decision_metadata)."""
        return {"grade": self.grade,
                "signals": [{"code": s.code, "kind": s.kind, "grade": s.grade, "axis": s.axis, "words": list(s.words)}
                            for s in self.signals],
                "unexplained": list(self.unexplained)}


class ConfidenceIn(BoundaryModel):
    """step_confidence's input: the question and the plan to grade (the rules' plan, or the plan a model filled)."""

    question: str
    plan: SkipValidation[Plan]


class ConfidenceOut(BoundaryModel):
    """step_confidence's output. route: the grade ("confirmed" | "suspect" | "failed")."""

    confidence: SkipValidation[Confidence]
    route: Grade
