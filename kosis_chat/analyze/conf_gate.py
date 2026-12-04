"""T3-100 G0 (PlanPolicy.conf_gate "on"): two more doubts about a rules' plan the confidence grade calls confirmed.

The grade (analyze/confidence.py) excuses a question word that is a word of the table's own names; the item names and
the labels are among them. A word that lives only inside label values ("미혼" in the items 남자_미혼, 내국인_미혼) is
then never looked for: the plan keeps the total and the answer is a number of other people, with no word of care.
And a rate asked of one group the rules read as several names ("30대 … 비율" over 30~34세 and 35~39세) is read as the
multiple of one name over the other, a ratio of two targets, where the question asks for a part of the group.

  value_unused   a question word found inside the labels of a category (or of the items), not in the table's title
                 nor in a category's name, not in every label of that category, while none of the cells the plan reads
                 carries a label with it (the plan left that category at another value, mostly its total)
  group_rate     a rate word (비율, 비중, ...) with one group of ages said (a ten group "30대", or "N세 이상/미만"), the
                 plan reading two or more ages of one category of counts (no unit of a rate) and computing no share: the
                 ages are one group, and the rate is the share of a part of it in the whole of it

Both are S2 signals (grade "suspect"): with confidence "model" / "model_wide" the plan goes to the model's own plan with
the hints below; the doubts are said when the rules' plan answers after all. Neither refuses. Every check reads the
question, the table's index and the plan's cells; none knows a table or a question by name.
"""

from __future__ import annotations

import re

from kosis_chat.analyze import confidence
from kosis_chat.analyze.schemas import Confidence, Plan, Signal
from kosis_chat.judge.question import ITEM_AXIS, TableIndex, parse
from kosis_chat.prepare.store import store_of
from kosis_chat.shared.labels import TEN_GROUP, interval_bounds, squash
from kosis_chat.shared.patterns import SHARE_ASKED

VALUE_UNUSED, GROUP_RATE = "value_unused", "group_rate"
_AGE_BOUND = re.compile(r"(\d{1,3})\s*세\s*(이상|이하|미만|초과)")
_NEGATED_AFTER = re.compile(r"^\s*(?:이|가|은|는)?\s*(?:아닌|아니|아니고|아니라|제외|빼고|뺀|말고)")
# words a question is asked with, and words of comparing: they choose no label
_ASKED = re.compile(r"^(?:비율|비중|구성비|퍼센트|차이|격차|배수|몇배|증감|변화|추이|순위|평균|합계|전체|모두|얼마|얼마나)$")
_SHOWN = 4  # labels shown in a hint, at most


def _title_words(index: TableIndex) -> set[str]:
    """The words of the table's title, its survey's name and its categories' names (squashed, without 별)."""
    meta = index.table.meta
    text = " ".join([getattr(meta, "tbl_nm", "") or "", getattr(meta, "survey_nm", "") or "",
                     *(n for n in index.axes if n != ITEM_AXIS)])
    return {re.sub(r"별$", "", squash(w)) for w in re.split(r"[\s,·()/]+", text) if len(squash(w)) >= 2}


def _read_labels(index: TableIndex, built) -> dict[str, set[str]]:
    """category -> the labels (squashed) of the cells the plan's blocks read."""
    steps = confidence._steps(built)
    refs = list(dict.fromkeys(ref for s in steps for ref in (getattr(s, "cells", None) or [])))
    out: dict[str, set[str]] = {name: set() for name in index.axes}
    for cell in store_of(index.table).by_refs(refs).values() if refs else ():
        for name, axis in index.axes.items():
            code = index.axis_of(cell, name)
            if code in axis.labels:
                out[name].add(squash(axis.labels[code]))
    return out


def value_unused(question: str, index: TableIndex, plan: Plan, built) -> list[tuple[str, str, list[str]]]:
    """(word, category, labels holding it) for each question word that only labels hold and the plan's cells do not."""
    if built is None:
        return []
    parsed = parse(index, question)
    covered = confidence.covered_spans(index, parsed)
    title = _title_words(index)
    said = {w for words in plan.said.values() for w in words}
    read = _read_labels(index, built)
    if not any(read.values()):
        return []
    out = []
    for m in confidence._WORD.finditer(question):
        token = m.group(0)
        at = confidence._at(question, m.start())
        if not confidence._free((at, at + len(token)), covered):
            continue
        word = confidence._PARTICLE.sub("", "".join(confidence._HANGUL.findall(token)))
        if (len(word) < 2 or word in confidence._FUNCTION_EXACT or confidence._FUNCTION.match(word) or _ASKED.match(word)
                or SHARE_ASKED.search(word) or word in said or any(word in t for t in title)
                or any(p.search(token) for p in confidence._KIND_WORD.values())
                or _NEGATED_AFTER.match(question[m.end():])):
            continue
        for name, axis in index.axes.items():
            labels = [squash(label) for label in axis.labels.values()]
            holding = [label for label in labels if _holds(label, word, title)]
            if not holding or len(holding) == len(labels):  # no label, or every label: the word chooses none
                continue
            if not read.get(name) or any(_holds(label, word, title) for label in read[name]):
                continue
            out.append((word, name, holding))
            break
    return out


def _holds(label: str, word: str, title: set[str]) -> bool:
    """The label holds the word ("미혼" in 내국인_미혼), or the word holds a part of the label that is no word of the
    title ("사과나무" holds 사과 of 과수_사과; not 나무 of a title "…과수원 나무 현황")."""
    if word in label:
        return True
    parts = [p for p in re.split(r"[_()·,\s]+", label) if len(p) >= 2 and not any(p in t or t in p for t in title)]
    return any(p in word for p in parts)


def _group(question: str) -> tuple[int, int] | None:
    """The one group of ages the question says: a ten group (30대 -> 30..39) or a bound (65세 이상 -> 65..999)."""
    groups = [(int(m.group(1)), int(m.group(1)) + 9) for m in TEN_GROUP.finditer(question)]
    for m in _AGE_BOUND.finditer(question):
        n, side = int(m.group(1)), m.group(2)
        groups.append({"이상": (n, 999), "초과": (n + 1, 999), "이하": (0, n), "미만": (0, n - 1)}[side])
    return groups[0] if len(set(groups)) == 1 else None


def group_rate(question: str, index: TableIndex, plan: Plan, built) -> list[str]:
    """The words (the group, the rate word) when a rate is asked of one group the plan reads as several targets."""
    rate = [squash(m.group(0)) for m in SHARE_ASKED.finditer(question)]
    group = _group(question)
    if not rate or group is None or plan.type in ("share", "extreme"):
        return []
    fns = {getattr(s, "fn", None) for s in confidence._steps(built) if getattr(s, "op", None) == "combine"}
    if fns & {"share"} or any(confidence._RATE_UNIT.search(u) for u in confidence._units_read(index, built)):
        return []  # a share is computed, or the values are rates already (a rate of rates is no share of a group)
    low, high = group
    for name in confidence.axis_kinds(index)["age"]:
        codes = plan.codes.get(name) or []
        if len(codes) < 2 or name not in index.axes:
            continue
        bounds = [interval_bounds(index.axes[name].labels.get(c, "")) for c in codes]
        if all(b and low <= b[0] and (b[1] or 999) <= high for b in bounds):
            said = TEN_GROUP.search(question) or _AGE_BOUND.search(question)
            return [squash(said.group(0)), rate[0]]
    return []


def signals(question: str, index: TableIndex, plan: Plan, built) -> list[Signal]:
    """The G0 signals of a rules' plan (see the module)."""
    out = []
    found = value_unused(question, index, plan, built)
    if found:
        axis = found[0][1]
        out.append(Signal(code="S2", kind=VALUE_UNUSED, grade="suspect", words=tuple(dict.fromkeys(w for w, _, _ in found)),
                          axis=None if axis == ITEM_AXIS else axis))
    words = group_rate(question, index, plan, built)
    if words:
        out.append(Signal(code="S2", kind=GROUP_RATE, grade="suspect", words=tuple(words)))
    return out


def merged(graded: Confidence, extra: list[Signal]) -> Confidence:
    """The grade with the G0 signals added (their words leave `unexplained`)."""
    if not extra:
        return graded
    every = (*graded.signals, *extra)
    flagged = {w for s in extra for w in s.words}
    return graded.model_copy(update={"signals": every, "grade": confidence.grade_of(list(every)),
                                     "unexplained": tuple(w for w in graded.unexplained if w not in flagged)})


def hints(question: str, index: TableIndex, plan: Plan, built) -> list[str]:
    """What the model's own plan is told of each G0 signal (it may still answer that no code fits)."""
    out = []
    for word, name, holding in value_unused(question, index, plan, built):
        where = "항목" if name == ITEM_AXIS else f"분류 '{name}'"
        shown = ", ".join(f"'{label}'" for label in holding[:_SHOWN]) + (" 등" if len(holding) > _SHOWN else "")
        out.append(f"'{word}': 질문의 조건. {where}의 값 이름({shown})에 든 말인데 규칙의 계획이 쓰지 않았습니다. "
                   "질문 전체를 보고 맞는 코드를 고릅니다.")
    words = group_rate(question, index, plan, built)
    if words:
        out.append(f"'{words[0]}'는 연령 묶음 하나입니다. 그 묶음에 드는 연령 코드를 더한 것이 대상이고, '{words[1]}'은 두 연령의 "
                   "배수가 아니라 그 묶음 전체에서 질문의 조건에 드는 부분이 차지하는 비중입니다: share(부분 칸들 / 같은 묶음의 전체 칸들)로 "
                   "계산해 show에 넣습니다.")
    return out


def doubts(extra: list[Signal]) -> list[str]:
    """The care said with a rules' answer that kept a G0 doubt (no number in it)."""
    out = []
    for s in extra:
        quoted = ", ".join(f"'{w}'" for w in s.words if not any(ch.isdigit() for ch in w))
        if s.kind == VALUE_UNUSED:
            out.append(f"질문의 조건({quoted})을 표의 값에서 골라 반영하지 못했을 수 있습니다." if quoted
                       else "질문의 조건을 표의 값에서 골라 반영하지 못했을 수 있습니다.")
        elif s.kind == GROUP_RATE:
            out.append("질문의 비율을 연령 묶음 안의 비중이 아니라 두 연령 값의 배수로 읽었을 수 있습니다.")
    return out


__all__ = ["GROUP_RATE", "VALUE_UNUSED", "doubts", "group_rate", "hints", "merged", "signals", "value_unused"]
