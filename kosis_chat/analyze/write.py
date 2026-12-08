"""analyze-plan-v1: the model writes the calculation as v3 blocks when neither the rules nor the fill could place the
question (T0-04 S5b, D3).

The model names cells by meaning only (item and category codes from the menu, periods as PeriodSpec), never by
source_ref, and never writes a number: code resolves the cells, runs the plan through the meaning checks
(semantics.py) and computes the facts. place() turns the model's plan into a computed answer or into the problems to
say back once; a plan that still fails goes to the compact-v2 fallback, as before S5b. A label written where a code
belongs is turned back into its code (as analyze_fill does), and a combine step without a note gets the word for
what it computes, so the sentence can name it.
T1-28 S3b: moved from llm/analyze_plan.py (which re-exports it); the prompts are analyze/prompts/analyze-plan-v1*.md.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date

from pydantic import ValidationError

from kosis_chat.analyze import blocks as build  # was kosis_chat.compute.build (the shim of analyze/blocks.py)
from kosis_chat.analyze import prompts
from kosis_chat.analyze.blocks import Built
from kosis_chat.analyze.confidence import DIFF_ASKED
from kosis_chat.analyze.fill import MENU_LIMIT, resolve_code
from kosis_chat.analyze.rules import PERIOD_AXIS, Plan, _total, names_whole, without_totals
from kosis_chat.compute import CalcRefused, Computed, compute
from kosis_chat.compute.engine import _cells, _read
from kosis_chat.compute.plan_engine import PlanUnsupported
from kosis_chat.compute.resolve import EventLookup, NeedsClarify
from kosis_chat.judge.question import FROM_TODAY, ITEM_AXIS, Axis, TableIndex, asked_periods, squash
from kosis_chat.prepare.schemas import TableInput
from kosis_chat.shared.patterns import SHARE_ASKED  # re-export: moved in T3-87
from kosis_chat.shared.patterns import rank_places
from kosis_chat.shared.rank_n import rank_n_on

from kosis_ai.schemas import AggregateStep, CombineStep, MapStep, PlanV3, RankStep, SelectStep, TargetSpec  # isort: skip
from kosis_chat.analyze.schemas import Placed  # isort: skip  # re-export: moved in T1-28 S1b

VERSION = prompts.version(prompts.PLAN)
PERIODS_SHOWN = 8  # a long period list shows its first and last periods
# every CombineFn has its word (T3-116: the plan prompt tells the model of avg_change, which had none: a KeyError)
FN_WORDS = {"diff": "차이", "pp_diff": "차이(%p)", "ratio": "배수", "pct_change": "증감률", "share": "비중",
            "per": "비율", "cagr": "연평균 증감률", "index": "지수(기준=100)", "avg_change": "연평균 증감", "sum": "합"}
SYSTEM_PROMPT = prompts.load(prompts.PLAN)
EXAMPLES = prompts.load(prompts.PLAN_EXAMPLES)
RETRY = prompts.load(prompts.PLAN_RETRY)


def _periods_line(index: TableIndex) -> str:
    periods = index.periods
    shown = periods if len(periods) <= PERIODS_SHOWN else periods[:3] + ["…"] + periods[-3:]
    years = any(len(p) == 4 for p in periods)
    months = any(len(p) == 6 for p in periods)
    kind = "월(YYYYMM)" + (", 연 값(YYYY)도 있음" if years else "") if months else "연(YYYY)"
    return f"{', '.join(shown)} (모두 {len(periods)}개, 단위 {kind})"


# T3-91 (near): the menu of a long category. The same reading as the fill's v3 menu had (T3-79, taken back 2026-12-01).
_YEAR_SAID = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")  # a year's digits say nothing about a label ('20-24세')
_WORD_SAID = re.compile(r"[0-9A-Za-z가-힣]+")


def _pairs(text: str) -> set[str]:
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _nearest(axis: Axis, question: str) -> list[str]:
    """The codes whose names share a pair of characters with a word of the question, the most shared first."""
    said = {p for word in _WORD_SAID.findall(_YEAR_SAID.sub(" ", question)) for p in _pairs(word)}
    shared = {c: len(_pairs(squash(label)) & said) for c, label in axis.labels.items()}
    return sorted((c for c in axis.labels if shared[c]), key=lambda c: -shared[c])


def _shown(axis: Axis, codes: list[str]) -> str:
    """'code=name' of the codes; a name other codes of the category share is told apart by its parent's name."""
    same = Counter(squash(label) for label in axis.labels.values())

    def name(code: str) -> str:
        label, parent = axis.labels[code].strip(), axis.parents.get(code)
        return f"{axis.labels[parent].strip()} > {label}" if parent in axis.labels and same[squash(label)] > 1 else label

    return ", ".join(f"{c}={name(c)}" for c in codes)


def menu_near(question: str, index: TableIndex, rule: Plan) -> str:
    """T3-91: every category with its codes; of a long one the rules' codes, the total, the names nearest to the question
    and the top level, with how many are left out."""
    lines = []
    for name, axis in index.axes.items():
        codes = list(axis.labels)
        if len(codes) > MENU_LIMIT:
            total = _total(index, name)
            first = [c for c in rule.codes.get(name, []) if c in axis.labels] + ([total] if total is not None else [])
            top = [c for c in codes if axis.parents.get(c) is None]
            codes = list(dict.fromkeys([*first, *_nearest(axis, question), *top]))[:MENU_LIMIT]
        left = len(axis.labels) - len(codes)
        lines.append(f"- {name}: {_shown(axis, codes)}" + (f" (외 {left}개 생략)" if left else ""))
    return "\n".join(lines)


def menu(index: TableIndex, rule: Plan) -> str:
    """Every category with its codes; a long one lists its top level and the codes the rules matched."""
    lines = []
    for name, axis in index.axes.items():
        named = rule.codes.get(name, [])
        codes = list(axis.labels)
        if len(codes) > MENU_LIMIT:
            top = [c for c in codes if axis.parents.get(c) is None][:MENU_LIMIT]
            codes = top + [c for c in named if c not in top and c in axis.labels]
        lines.append(f"- {name}: " + ", ".join(f"{c}={axis.labels[c].strip()}" for c in codes))
    return "\n".join(lines)


# Layout "v2" (T1-34 P1-b, PlanPolicy.plan_layout): the examples come first under this line and the question comes last.
# In "v1" the examples end the message, after the question, and their made-up names ("지역", "T1", "A") read as the
# table's own.
EXAMPLES_HEAD = ("[형식 예시] 아래 예시는 JSON 형식만 보여 줍니다. 예시의 분류 이름과 코드(지역, A, B, T1 등)는 지어낸 것이므로 "
                 "그대로 쓰지 않습니다. 분류 이름과 코드는 아래 [분류 목록]에서만 고릅니다.")
QUESTION_TAIL = "위 [분류 목록]의 분류 이름과 코드만 써서 이 질문의 계획을 JSON 객체 하나로 씁니다."
HINTS_HEAD = "[규칙이 읽지 못한 조건] (아래 말에 맞는 코드를 [분류 목록]에서 찾아 적습니다. 맞는 코드가 없으면 적지 않습니다)"


# Layout "v3" (T1-35): v2 plus these two rules, which code checks on the first plan (plan_checks below). They replace
# rule 2 of the system prompt ("a category left out is filled with its total"): the model has to decide every category.
CHECKS_HEAD = "[계획 점검] (코드가 확인합니다. 시스템 규칙 2 대신 아래를 따릅니다)"
CHECK_RULES = (
    "- 모든 select의 dims에 [분류 목록]의 분류를 하나도 빠짐없이 적습니다(항목은 item). 질문에 그 분류의 조건이 있으면 "
    "뜻이 맞는 코드를 적고(질문의 표현이 목록의 이름과 달라도 뜻이 같으면 그 코드입니다), 조건이 없으면 "
    '{"total": true}를 적습니다.\n'
    "- present가 compare, share, trend이면 값을 읽는 데서 끝내지 않고 combine 블록으로 계산해 show에 넣습니다. "
    "차이는 diff, 몇 배는 ratio, 증감률은 pct_change(여러 해의 한 해 평균이면 cagr), 비중은 share입니다."
)
# a question that asks for a rate or a multiple, not a difference (F2); an item that is itself a % is left alone
RATE_ASKED = re.compile(r"몇\s*배|(증가|감소|증감|변화|상승|하락|성장)\s*[률율]|몇\s*(%|퍼센트|프로)")
RATIO_FNS = frozenset({"ratio", "pct_change", "share", "per", "cagr", "index"})
SHARE_FNS = frozenset({"share", "ratio", "per"})
# Layout "v4" (T1-36): v3 plus three rules on what the answer has to carry, checked by plan_checks(strict=True).
CHECK_RULES_V4 = (
    "- 질문이 비율이나 비중을 묻는데 읽을 값이 %가 아니면(명, 건, 원 등) 값을 그대로 답하지 않습니다. 전체에 대한 비중은 "
    "share로, 증감률은 pct_change로 계산해 show에 넣습니다.\n"
    "- 두 시점 사이에 얼마나 변했는지 묻는 질문은 증감(diff)과 증감률(pct_change)을 모두 계산해 show에 넣습니다. "
    "값의 단위가 %이면 차이(pp_diff)만 계산합니다.\n"
    "- 어느 쪽이 더 큰지와 함께 차이를 묻는 질문은 두 값을 읽고 그 차이도 combine으로 계산해 show에 넣습니다."
)
# SHARE_ASKED (shared/patterns.py): a share or a rate asked in words (the cells may be rates themselves: plan_checks reads
# their units)
# how much something changed, asked without saying whether as an amount or a rate
CHANGE_ASKED = re.compile(r"얼마나\s*(?:늘|줄|증가|감소|변|올|내려|떨어|바뀌|달라)|증감(?![률율])|변화(?![률율])")


def checks_block(layout: str) -> str:
    if layout == "v4":
        return f"\n\n{CHECKS_HEAD}\n{CHECK_RULES}\n{CHECK_RULES_V4}"
    return f"\n\n{CHECKS_HEAD}\n{CHECK_RULES}" if layout == "v3" else ""


def rank_n_hint(question: str) -> str | None:
    """T3-109 S2b (PlanPolicy.rank_n): the places a question asks for ("상위 3곳"), said to the model's plan; None when off
    or the question asks for the first place only."""
    places = rank_places(question) if rank_n_on() else None
    if places is None or places[0] != "places":
        return None
    return (f'질문이 순위의 상위 {places[1]}곳을 묻습니다. rank 블록에 "keep": {places[1]}, "report": "places"를 적어 '
            f"{places[1]}곳을 모두 답합니다.")


def asked_places(question: str, plan: PlanV3) -> PlanV3:
    """T3-109 S2b: a rank block of the model's plan keeps the first N places the question asks for (the rules' own
    reading, shared/patterns.py rank_places), when it kept fewer and reported the first place only (the defaults
    keep=2, report=first). As before when PlanPolicy.rank_n is off."""
    places = rank_places(question) if rank_n_on() else None
    if places is None or places[0] != "places":
        return plan
    n = places[1]
    steps = [s.model_copy(update={"keep": n, "report": "places"})
             if isinstance(s, RankStep) and s.report == "first" and s.keep < n else s for s in plan.steps]
    return plan.model_copy(update={"steps": steps})


# T3-112 (12/7 audit): what a check of an earlier answer said (analyze/plan_check.py hint / refusal_hint) is its own
# block, so the model does not read it as a word to find a code for
REVIEW_HEAD = "[앞 답 검사 결과] (앞서 세운 계획·계산에 대한 말입니다. 이를 고려해 질문이 묻는 칸과 계산으로 계획을 새로 세웁니다)"
REVIEW_MARKS = ("[검사]", "[계산 거절]")


def hints_block(hints: list[str] | None) -> str:
    """The conditions the rules could not read under HINTS_HEAD, then what a check said under REVIEW_HEAD."""
    words = [h for h in hints or [] if not h.startswith(REVIEW_MARKS)]
    review = [h for h in hints or [] if h.startswith(REVIEW_MARKS)]
    out = f"\n\n{HINTS_HEAD}\n" + "\n".join(f"- {h}" for h in words) if words else ""
    return out + (f"\n\n{REVIEW_HEAD}\n" + "\n".join(f"- {h}" for h in review) if review else "")


def user_prompt(question: str, index: TableIndex, rule: Plan, hints: list[str] | None = None,
                layout: str = "v1", today: date | None = None, near: bool = False, blank: bool = False) -> str:
    """near (T3-91): menu_near. blank: nothing of the rules is shown (PlanPolicy.json_plan "first")."""
    if blank:  # what a check said of an earlier answer is not the rules': it is kept (T3-112)
        rule = Plan(question=question, type=None, codes={}, periods=[])
        hints = [h for h in hints or [] if h.startswith(REVIEW_MARKS)] or None
    rank = rank_n_hint(question)  # T3-109 S2b: off adds nothing (the prompt as before)
    found = {n: [index.axes[n].labels[c].strip() for c in cs if c in index.axes[n].labels]
             for n, cs in rule.codes.items() if n in index.axes}
    events = ", ".join(f"{phrase} = {start}" for phrase, start in rule.events)
    table = (
        f"[표]\n{index.table.meta.tbl_nm}\n\n[분류 목록] (항목은 item, 나머지는 dims)\n"
        f"{menu_near(question, index, rule) if near else menu(index, rule)}\n\n[시점]\n{_periods_line(index)}\n"
        # T3-82: what 올해 and 작년 are counted from; a question that says neither reads the same prompt as without a date
        + (f"오늘: {today.isoformat()}\n" if today is not None and FROM_TODAY.search(question) else "")
        + ("" if blank else f"\n[규칙으로 찾은 것] (참고, 틀릴 수 있음)\n유형={rule.type}, 분류={found}, 시점={rule.periods}")
        + (f", 사건={events}" if events else "")
        + hints_block(hints)
        + (f"\n\n[순위]\n{rank}" if rank else "")
    )
    if layout in ("v2", "v3", "v4"):
        return (f"{EXAMPLES_HEAD}\n{EXAMPLES}\n\n{table}{checks_block(layout)}\n\n[질문]\n{question}\n\n"
                f"{QUESTION_TAIL}")
    return f"[질문]\n{question}\n\n{table}\n\n{EXAMPLES}"


def retry_prompt(user: str, problems: list[str]) -> str:
    return user + "\n\n" + RETRY.format(problems="\n".join(f"- {p}" for p in problems))


# ---------------------------------------------------------------- checking the model's plan


def _codes(index: TableIndex, name: str, spec: TargetSpec | None, problems: list[str]) -> TargetSpec | None:
    """spec with labels turned back into codes; a code not in the menu is a problem."""
    if spec is None or not spec.codes or spec.codes == ["*"]:
        if spec is not None and spec.children_of is not None and spec.children_of not in index.axes[name].labels:
            problems.append(f"'{spec.children_of}'은(는) {name} 목록에 없는 코드입니다.")
        return spec
    axis = index.axes[name]
    codes = []
    for c in spec.codes:
        code = resolve_code(axis, c)
        if code is None:
            problems.append(f"'{c}'은(는) {name} 목록에 없는 값입니다. 목록에서 '=' 앞의 코드를 씁니다.")
        elif code not in codes:
            codes.append(code)
    return spec.model_copy(update={"codes": codes}) if codes else spec


def _select(step: SelectStep, index: TableIndex, problems: list[str]) -> SelectStep:
    if step.cells or step.table:
        problems.append(f"select {step.id}: cells·table 대신 item·dims·periods로 칸을 적습니다.")
        return step
    dims = {}
    for name, spec in step.dims.items():
        if name == ITEM_AXIS:
            problems.append(f"select {step.id}: 항목은 dims가 아니라 item에 적습니다.")
        elif name not in index.axes:
            choices = ", ".join(n for n in index.axes if n != ITEM_AXIS)
            problems.append(f"select {step.id}: '{name}'은(는) 분류 이름이 아닙니다. dims의 키는 {choices} 중에서 씁니다.")
        else:
            dims[name] = _codes(index, name, spec, problems)
    item = _codes(index, ITEM_AXIS, step.item, problems) if ITEM_AXIS in index.axes else step.item
    return step.model_copy(update={"item": item, "dims": dims})


def normalized(plan: PlanV3, index: TableIndex) -> tuple[PlanV3, list[str]]:
    """(the plan with codes for labels and a note on every combine, the problems found before running it)."""
    problems: list[str] = []
    steps = []
    for step in plan.steps:
        if isinstance(step, SelectStep):
            step = _select(step, index, problems)
        elif isinstance(step, CombineStep) and not step.note:
            step = step.model_copy(update={"note": FN_WORDS[step.fn]})
        elif isinstance(step, MapStep):
            body = [_select(b, index, problems) if isinstance(b, SelectStep) else b for b in step.body]
            step = step.model_copy(update={"body": body})
        elif isinstance(step, RankStep) and step.candidates:
            problems.append(f"rank {step.id}: candidates 대신 map 블록의 결과(of)로 순위를 매깁니다.")
        steps.append(step)
    if plan.present == "table":
        problems.append("present는 value, trend, compare, share, extreme 중 하나입니다.")
    try:
        fixed = PlanV3.model_validate(plan.model_dump() | {"steps": [s.model_dump() for s in steps]})
    except ValidationError as exc:  # a fix above cannot make a valid plan invalid, but say so if it does
        return plan, problems + [str(exc).splitlines()[0]]
    return fixed, problems


def _selects(plan: PlanV3) -> list[SelectStep]:
    return [s for step in plan.steps for s in ([step] if isinstance(step, SelectStep) else
                                               step.body if isinstance(step, MapStep) else [])
            if isinstance(s, SelectStep)]


def _combines(plan: PlanV3) -> list[CombineStep]:
    return [s for step in plan.steps for s in ([step] if isinstance(step, CombineStep) else
                                               step.body if isinstance(step, MapStep) else [])
            if isinstance(s, CombineStep)]


def plan_checks(question: str, plan: PlanV3, axes: list[str], units: list[str | None] = (),
                strict: bool = False) -> list[str]:
    """T1-35 (layout v3): what a plan that computes still leaves in doubt, in words the model can act on.

    F1: a select that does not name a category of the table (axes: the table's category names without the items) left
    the decision to the total. F2: a compare / share / trend without the calculation its answer needs, a calculation
    no shown block carries, or a difference where the question asks a rate or a multiple (units: the units of the
    cells read; a cell that is itself a % makes a difference of rates right, so the last check is skipped).
    strict (T1-36, layout v4) adds: a share or a rate asked while the cells read are not rates and nothing computes
    one; a difference asked and no calculation at all; a change ("얼마나 늘었", "증감", "변화") between two values that
    are not rates answered with only its amount or only its rate (a plan that ranks candidates is left alone).
    """
    problems: list[str] = []
    for step in _selects(plan):
        missing = [n for n in axes if n not in step.dims]
        if missing and not (step.cells or step.table):
            problems.append(f"select {step.id}: 분류 {', '.join(missing)}을(를) 적지 않았습니다. 질문에 그 분류의 조건이 "
                            '있으면 뜻이 맞는 코드를, 없으면 {"total": true}를 적습니다.')
    combines = _combines(plan)
    fns = {c.fn for c in combines}
    if plan.present in ("compare", "share", "trend") and not combines:
        word = {"compare": "두 값의 차이나 배수", "share": "비중", "trend": "처음과 마지막 시점 사이의 변화"}[plan.present]
        problems.append(f"present가 {plan.present}인데 계산 블록이 없습니다. {word}을(를) combine으로 계산해 show에 넣습니다.")
    elif plan.present == "share" and not fns & SHARE_FNS:
        problems.append("present가 share인데 비중을 계산하는 combine(fn: share)이 없습니다.")
    top = [s for s in plan.steps if isinstance(s, CombineStep)]
    ranked = any(isinstance(s, (RankStep, MapStep)) for s in plan.steps)
    if top and not ranked and not any(c.id in plan.show for c in top):
        problems.append("계산한 combine 블록이 show에 없습니다. 답에 보여 줄 계산 결과의 id를 show에 넣습니다.")
    if combines and fns <= {"diff"} and RATE_ASKED.search(question) and not any("%" in (u or "") for u in units):
        problems.append("질문이 배수나 증감률을 묻습니다. diff 대신 ratio(몇 배)나 pct_change(증감률)로 계산합니다.")
        return problems
    if not strict:
        return problems
    known = [u for u in units if u]
    rates = any("%" in u for u in known)
    if SHARE_ASKED.search(question) and known and not rates and not fns & (RATIO_FNS | {"pp_diff"}):
        said = ", ".join(dict.fromkeys(known))
        problems.append(f"질문이 비율을 묻는데 읽은 값의 단위는 {said}이고 비율을 계산하는 블록이 없습니다. 전체에 대한 비중은 "
                        "share(부분 칸들 / 전체 칸 하나), 증감률은 pct_change로 계산해 show에 넣습니다.")
    if DIFF_ASKED.search(question) and not combines and plan.present not in ("compare", "share", "trend"):
        problems.append("질문이 차이를 묻는데 계산 블록이 없습니다. 두 값을 읽고 그 차이를 combine(diff, 단위가 %이면 pp_diff)으로 "
                        "계산해 show에 넣습니다.")
    if CHANGE_ASKED.search(question) and not RATE_ASKED.search(question) and known and not rates and not ranked:
        if "diff" in fns and not fns & {"pct_change", "cagr"}:
            problems.append("얼마나 변했는지 묻는 질문입니다. 증감(diff)과 함께 증감률(pct_change)도 combine으로 계산해 show에 넣습니다.")
        elif fns & {"pct_change", "cagr"} and "diff" not in fns:
            problems.append("얼마나 변했는지 묻는 질문입니다. 증감률과 함께 증감(diff)도 combine으로 계산해 show에 넣습니다.")
    return problems


def _without_totals(plan: PlanV3) -> PlanV3:
    """The plan with every dims entry that only says {"total": true} left out again: code fills a category nobody
    named with its total, as before T1-35, so naming the total changes what the model decides and not what is read."""
    def strip(step):
        if isinstance(step, SelectStep):
            return step.model_copy(update={"dims": {n: s for n, s in step.dims.items() if not (s is not None and s.total)}})
        if isinstance(step, MapStep):
            return step.model_copy(update={"body": [strip(b) for b in step.body]})
        return step

    return PlanV3.model_validate(plan.model_dump() | {"steps": [strip(s).model_dump() for s in plan.steps]})


def _ranking_steps(plan: PlanV3) -> list[RankStep | AggregateStep]:
    """The blocks that pick one of several: rank, and the largest or smallest of a block."""
    return [s for s in plan.steps if isinstance(s, RankStep) or (isinstance(s, AggregateStep) and s.fn in ("max", "min"))]


def _rank_without_totals(plan: PlanV3, index: TableIndex) -> tuple[PlanV3, list[str]]:
    """T3-84: (the plan with the totals left out of each map a ranking block reads, the problems: fewer than two
    candidates are left)."""
    ranked = {s.of for s in _ranking_steps(plan)}
    problems: list[str] = []
    steps = []
    for step in plan.steps:
        if isinstance(step, MapStep) and step.id in ranked and step.axis in index.axes:
            codes = without_totals(index, step.axis, step.codes)
            if len(codes) < 2:
                problems.append(f"map {step.id}: 합계를 빼면 순위를 매길 {step.axis} 코드가 2개 미만입니다. 합계가 아닌 코드를 2개 이상 적습니다.")
            elif codes != step.codes:
                step = step.model_copy(update={"codes": codes})
        steps.append(step)
    return plan.model_copy(update={"steps": steps}), problems


def _total_first(plan: PlanV3, computed: Computed, ranked: str | None) -> str | None:
    """T3-84: the name of the total a ranking answers, else None: the first cell the answer cites is a whole (names_whole)
    of a category the plan ranks over, or, when the plan picks nothing though the question ranks `ranked` ("": the rules
    could not say what), every cell it cites is that category's whole ("": the whole of every category)."""
    cited = {f.id: f for f in computed.result.facts}
    cells = [f for i in computed.main if (f := cited.get(i)) is not None and f.source_ref and f.dims]
    if not cells:
        return None
    picks = _ranking_steps(plan)
    if not picks:
        if ranked is None:
            return None
        names = [f.dims.get(ranked, "") for f in cells] if ranked else [
            label for f in cells for name, label in f.dims.items() if name != ITEM_AXIS]
        return names[0] if names and all(names_whole(n) for n in names) else None
    by_id = {s.id: s for s in plan.steps}
    for pick in picks:
        step = by_id.get(pick.of)
        if isinstance(step, MapStep):
            axes = [step.axis]
        elif isinstance(step, SelectStep):
            specs = {**step.dims, **({ITEM_AXIS: step.item} if step.item is not None else {})}
            axes = [n for n, s in specs.items() if s is not None and (len(s.codes) > 1 or s.children_of is not None)]
        else:
            axes = []
        for name in axes:
            if names_whole(cells[0].dims.get(name, "")):
                return cells[0].dims[name]
    return None


def _missing_periods(question: str, computed: Computed) -> list[str]:
    """Years or months the question names that no cell of the plan reads."""
    asked = asked_periods(question)
    named = list(asked.singles) + [p for r in asked.ranges for p in r]
    read = {f.period for f in computed.result.facts if f.source_ref and f.period}
    return [p for p in dict.fromkeys(named) if not any(q.startswith(p) for q in read)]


def query_plan(question: str, plan: PlanV3, computed: Computed, table: TableInput, index: TableIndex) -> Plan:
    """The cells the plan read, as the rules' Plan (codes per category in reading order), for StatQuery."""
    codes: dict[str, list[str]] = {}
    periods: list[str] = []
    found = _cells(table, [f.source_ref for f in computed.result.facts if f.source_ref])  # one store request
    for fact in computed.result.facts:
        if not fact.source_ref:
            continue
        cell = _read(table, fact.source_ref, found).cell
        for name in index.axes:
            code = index.axis_of(cell, name)
            if code and code not in codes.setdefault(name, []):
                codes[name].append(code)
        if cell.period_raw not in periods:
            periods.append(cell.period_raw)
    rank = next((s for s in plan.steps if isinstance(s, RankStep)), None)
    mapped = next((s for s in plan.steps if isinstance(s, MapStep)), None)
    kind = None if plan.present == "table" else plan.present
    return Plan(question=question, type=kind, codes={n: c for n, c in codes.items() if c}, periods=sorted(periods),
                over=(mapped.axis if mapped else PERIOD_AXIS) if rank else None, pick=rank.pick if rank else None)


def place(question: str, plan: PlanV3, table: TableInput, index: TableIndex,
          lookup: EventLookup | None = None, checks: bool = False, strict: bool = False, rank_totals: bool = False,
          ranked: str | None = None) -> Placed:
    """Run the model's plan; what went wrong comes back as problems in words the model can act on.

    rank_totals (T3-84): the totals are taken out of what the plan ranks (_rank_without_totals), and a plan whose
    ranking answers a total is a problem (_total_first; ranked: the category the rules read a ranking over, "" when they could not say).

    checks (T1-35, layout v3): also run plan_checks. A plan that computes but fails a check comes back with both its
    computed answer and the problems (a soft failure): the caller says the problems back once and, when the second
    plan is no better, answers with this one."""
    plan, problems = normalized(plan, index)
    plan = asked_places(question, plan)  # T3-109 S2b (PlanPolicy.rank_n; off: the plan as written)
    if rank_totals and not problems:
        plan, problems = _rank_without_totals(plan, index)
    if problems:
        return Placed(plan, problems=problems)
    written = plan  # as the model wrote it (the checks read this one)
    if checks:
        plan = _without_totals(plan)
    built = build.written(plan)
    try:
        computed = compute(table, built, lookup)
    except NeedsClarify as exc:
        return Placed(plan, problems=[exc.message], clarify=exc)
    except (CalcRefused, PlanUnsupported) as exc:
        return Placed(plan, problems=[getattr(exc, "message", None) or str(exc)])
    missing = _missing_periods(question, computed)
    if missing:
        return Placed(plan, problems=[f"질문이 말한 시점 {', '.join(missing)}을(를) 읽는 select가 없습니다."])
    if rank_totals and (total := _total_first(plan, computed, ranked)) is not None:
        return Placed(plan, problems=[f"순위 답이 합계('{total}')입니다. 합계를 뺀 후보로 순위를 매깁니다(map과 rank)."])
    soft: list[str] = []
    if checks:
        axes = [n for n in index.axes if n != ITEM_AXIS]
        soft = plan_checks(question, written, axes, [f.unit for f in computed.result.facts if f.source_ref], strict=strict)
    read = query_plan(question, plan, computed, table, index)
    return Placed(plan, read, built, computed, problems=soft)
