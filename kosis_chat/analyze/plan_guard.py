"""What code checks of a plan the model wrote, once it computes (T3-91, PlanPolicy.json_plan).

analyze/write.py place() already refuses a plan that does not run, misses a period or reads an unknown code. This module
asks whether the plan answers the question asked:

  hard   a condition the question says is at its whole: a region, a sex or an age no label matched (confidence S1), or a
         name the rules matched in a category the plan reads only as a total; some of the targets of a comparison are not
         read. Such a plan is not an answer.
  soft   said back once, not refused: another code than the one the rules matched in a category (the rules may be wrong),
         a negated word no code stands for.
  doubts the rest of what the confidence checks could not account for, in the sentences an answer carries as care.

Only names are compared; no number of the table is read here and no table, label or question is known by name.
"""

from __future__ import annotations

from pydantic import Field, SkipValidation

from kosis_chat.analyze import confidence, pick, rules
from kosis_chat.analyze.schemas import Plan
from kosis_chat.judge.question import ITEM_AXIS, TableIndex, region_short_on
from kosis_chat.shared.boundary import BoundaryModel


class Guarded(BoundaryModel):
    """hard: problems that refuse the plan; soft: problems said back once; both in words the model can act on."""

    hard: SkipValidation[list[str]] = Field(default_factory=list)
    soft: SkipValidation[list[str]] = Field(default_factory=list)
    doubts: SkipValidation[list[str]] = Field(default_factory=list)


def _whole(index: TableIndex, name: str, code: str) -> bool:
    return code == rules._total(index, name) or rules.names_whole(index.axes[name].labels.get(code, ""))


def without_wholes(plan: Plan, index: TableIndex) -> Plan:
    """The plan with the totals it reads left out: a category read only at its total is one the question says nothing of.
    (write.query_plan lists the code of every category of every cell, the totals too.)"""
    codes = {name: [c for c in cs if name not in index.axes or not _whole(index, name, c)] for name, cs in plan.codes.items()}
    return plan.model_copy(update={"codes": {name: cs for name, cs in codes.items() if cs}})


def _names(index: TableIndex, name: str, codes: list[str]) -> str:
    return ", ".join(f"'{index.axes[name].labels[c].strip()}'" for c in codes)


def guard(question: str, index: TableIndex, ruled: Plan, read: Plan) -> Guarded:
    """The problems of the plan read (write.query_plan of the model's plan, or a rules' plan) as an answer to the
    question; ruled: the rules' plan of the question, for the names they matched in it."""
    plan = without_wholes(read, index)
    graded = confidence.grade_plan(question, index, plan)
    hard, soft = [], []
    kept = []
    for signal in graded.signals:
        words = ", ".join(f"'{w}'" for w in signal.words)
        if signal.kind.endswith("_defaulted"):
            hard.append(f"질문의 조건 {words}이(가) 계획에 없습니다. 분류 '{signal.axis}'에서 뜻이 맞는 코드를 고릅니다.")
        elif signal.kind == "missing_period":
            hard.append(f"질문이 말한 시점 {words}이(가) 표에 없습니다.")
        else:
            kept.append(signal)
    for name, codes in ruled.codes.items():
        if name not in index.axes:
            continue
        said = [c for c in codes if c in index.axes[name].labels and not _whole(index, name, c)]
        got = plan.codes.get(name, [])
        missing = [c for c in said if c not in got]
        if not missing:
            continue
        axis = index.axes[name]
        if region_short_on() and axis.regional and (up := [g for g in got if any(g in axis.ancestors(c) for c in missing)]):
            # T3-106: a place the question names read as the region above it (춘천시 as 강원특별자치도) is no answer
            hard.append(f"질문에 있는 {name}의 {_names(index, name, missing)} 대신 상위 지역 {_names(index, name, up)}을(를) "
                        "읽습니다. 질문이 말한 지역의 코드를 씁니다.")
            continue
        if len(missing) < len(said):  # some of the named ones are read: a comparison of them needs them all
            (hard if ruled.type == "compare" else soft).append(
                f"질문에 있는 {name}의 {_names(index, name, missing)}을(를) 읽지 않습니다. 질문이 말한 대상을 모두 읽습니다.")
            continue
        if name == ITEM_AXIS or got or plan.over == name:
            soft.append(f"질문에 있는 {name}의 {_names(index, name, said)}을(를) 읽지 않습니다. 질문이 말한 것이면 그 코드를 씁니다.")
        else:
            hard.append(f"질문에 있는 {name}의 {_names(index, name, said)}이(가) 합계로 남았습니다. 그 코드를 dims에 적습니다.")
    if negated := pick._negated_unread(question, index, plan):
        soft.append(f"질문이 부정한 말({', '.join(negated)})에 맞는 코드를 읽지 않습니다. '없음'·'하지 않음' 쪽 코드가 있으면 씁니다.")
    rest = graded.model_copy(update={"signals": tuple(kept)})
    return Guarded(hard=list(dict.fromkeys(hard)), soft=list(dict.fromkeys(soft)), doubts=confidence.doubt_texts(rest))


__all__ = ["Guarded", "guard", "without_wholes"]
