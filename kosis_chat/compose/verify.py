"""Checks on the model's answer parts before they are shown (T1-10). An empty list means the parts pass.

- every cited fact exists (V1) and every main fact is cited;
- connecting text has no numbers of its own: only a fact's period ('2023년') or a digit inside a fact's labels ('1인');
- a change over time cited as a fact is described in the right direction (늘었다 / 줄었다).
eval/grade.py allows periods only, so a label digit passes here but counts there; grade_run reports both.
"""

from __future__ import annotations

import re

from kosis_chat.compute import Computed
from kosis_chat.shared.numbers import direction, is_change
from kosis_chat.shared.labels import item_label
from kosis_chat.shared.patterns import FACT_ID, NUMBER  # T1-28 S2b: NUMBER was defined here (the same text)
from kosis_chat.shared.rank_n import place_keys, rank_n_on

from kosis_ai.schemas import FactPart, TextPart  # isort: skip

# NUMBER: the grader's pattern (eval/grade.py), kosis_chat.shared.patterns.NUMBER = kosis_ai.schemas.NUMBER.
_UP = re.compile(r"늘|증가|많아|커졌|높아|상승")
_DOWN = re.compile(r"줄|감소|적어|작아|낮아|하락")


def allowed_numbers(computed: Computed) -> tuple[set[str], set[str]]:
    """(periods, digits in labels) that connecting text may contain."""
    periods: set[str] = set()
    labels: set[str] = set()
    for f in computed.result.facts:
        if f.period:
            periods |= {f.period, f.period[:4]}
            if len(f.period) == 6:  # a monthly period is written '2024년 6월' or '2024년 2분기'
                periods |= {str(int(f.period[4:])), str((int(f.period[4:]) - 1) // 3 + 1)}
        for label in (f.dims or {}).values():
            labels |= set(NUMBER.findall(label))
    return periods, labels


def label_digits(parts: list, computed: Computed) -> int:
    """Numbers in text that only a label explains (passes here, counts in eval/grade.py)."""
    periods, labels = allowed_numbers(computed)
    found = [n for p in parts if isinstance(p, TextPart) for n in NUMBER.findall(p.text)]
    return sum(n not in periods and n in labels for n in found)


def _over_time(fact, by_id: dict) -> bool:
    """A difference or growth rate between two periods of one series (a compare can be worded either way round)."""
    if not is_change(fact):
        return False
    a, b = (by_id.get(i) for i in FACT_ID.findall(fact.derivation)[:2])
    return a is not None and b is not None and a.dims == b.dims and a.period != b.period


_SIDO_TAIL = re.compile(r"(?:특별자치시|특별자치도|특별시|광역시)$")


def place_names(computed: Computed) -> dict[str, str]:
    """T3-109 S2b: fact id of each ranked place -> the name that tells it apart from another place (the label they
    differ on; a share ranking's derived fact takes its part cell's labels). Empty for fewer than two places."""
    by_id = {f.id: f for f in computed.result.facts}
    keys = [k for k in place_keys(computed.picked) if computed.picked[k] in by_id]

    def cell(fact):
        if fact.source_ref or not fact.derivation:
            return fact
        return by_id.get(FACT_ID.findall(fact.derivation)[0], fact)

    cells = {k: cell(by_id[computed.picked[k]]) for k in keys}
    names: dict[str, str] = {}
    for k in keys if len(keys) >= 2 else []:
        other = cells[keys[1] if k == keys[0] else keys[0]]
        label = next((v for n, v in (cells[k].dims or {}).items() if (other.dims or {}).get(n) != v), None)
        if label:
            names[computed.picked[k]] = item_label(label)
    return names


def unnamed_places(parts: list, computed: Computed) -> list[str]:
    """T3-109 S2b (PlanPolicy.rank_n): ranked places the text cites without saying whose value it is."""
    text = "".join(p.text for p in parts if isinstance(p, TextPart))
    cited = {p.fact_id for p in parts if isinstance(p, FactPart)}
    return [f"{{{i}}}({name})" for i, name in place_names(computed).items()
            if i in cited and name not in text and _SIDO_TAIL.sub("", name) not in text]


def verify(parts: list, computed: Computed, cite_ids: list[str] | None = None) -> list[str]:
    """cite_ids (T3-117, PlanPolicy.answer_pick "on"): the facts that must be cited; None: every main fact."""
    problems: list[str] = []
    by_id = {f.id: f for f in computed.result.facts}
    cited = [p.fact_id for p in parts if isinstance(p, FactPart)]
    unknown = [i for i in cited if i not in by_id]
    if unknown:
        problems.append(f"없는 사실 번호: {', '.join(unknown)}")
    missing = [i for i in (computed.main if cite_ids is None else cite_ids) if i not in cited]
    if missing:
        problems.append(f"빠진 사실: {', '.join('{' + i + '}' for i in missing)}")
    periods, labels = allowed_numbers(computed)
    text = "".join(p.text for p in parts if isinstance(p, TextPart))
    stray = [n for n in NUMBER.findall(text) if n not in periods and n not in labels]
    if stray:
        problems.append(f"문장에 직접 쓴 숫자: {', '.join(dict.fromkeys(stray))} (숫자는 {{f번호}}로만)")
    if not cited:
        problems.append("인용한 사실이 없음")
    for i in dict.fromkeys(cited):
        fact = by_id.get(i)
        if fact is None or not _over_time(fact, by_id):
            continue
        way = direction(fact)
        if way == "증가" and _DOWN.search(text) and not _UP.search(text):
            problems.append(f"{{{i}}}는 증가인데 감소로 씀")
        if way == "감소" and _UP.search(text) and not _DOWN.search(text):
            problems.append(f"{{{i}}}는 감소인데 증가로 씀")
    if rank_n_on() and (unnamed := unnamed_places(parts, computed)):  # T3-109 S2b: off checks as before
        problems.append(f"순위 사실의 이름이 문장에 없음: {', '.join(unnamed)} (각 곳의 이름을 함께 씁니다)")
    return problems
