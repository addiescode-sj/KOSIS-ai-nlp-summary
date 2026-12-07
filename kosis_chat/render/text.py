"""Numbers in the answer are written by code (T1-11): a FactPart becomes '123,456가구', '12.3%', '1.5배' or a symbol.

render_parts joins the parts; final_text adds the lines code always writes (default conditions, notes, source).
Those code lines are not parts: parts are what the model chose and what the grader checks for unsupported numbers.

T1-28 S2b: the number, period and label helpers moved to kosis_chat/shared/{numbers,periods,labels}.py and josa to
kosis_chat/shared/texts.py; every old name is re-exported here (the same objects).
T1-28 S3a: moved here from answer/render.py (a re-export shim now).
"""

from __future__ import annotations

import re

from kosis_chat.shared import defaults
from kosis_chat.shared.labels import _HOUSEHOLD, fact_label, item_label  # noqa: F401
from kosis_chat.shared.numbers import (  # noqa: F401
    _AVG,
    _CHANGE,
    _KIND_WORDS,
    _SUM,
    SYMBOL_MEANING,
    _number,
    derived_kind,
    direction,
    format_fact,
    format_number,
    is_change,
    unit_label_on,
)
from kosis_chat.shared.patterns import UNIT_PAREN
from kosis_chat.shared.periods import period_text, span_text  # noqa: F401
from kosis_chat.shared.texts import josa  # noqa: F401  (was messages.josa: the same function)

from kosis_ai.schemas import Fact, FactPart, Source, StatResult, TextPart  # noqa: F401  # isort: skip

_UNIT_SUFFIX = UNIT_PAREN  # old name of the trailing '(...)' pattern


def render_parts(parts: list, result: StatResult) -> str:
    out = []
    for part in parts:
        if isinstance(part, FactPart):
            out.append(format_fact(result.get(part.fact_id)))
        elif isinstance(part, TextPart):
            out.append(_without_repeated_unit(out[-1] if out else "", part.text))
    return "".join(out).strip()


def _without_repeated_unit(before: str, text: str) -> str:
    """T3-110 R5: the model wrote a unit again right after a number code wrote with it ("{f1}명으로", f1 = '47천명'):
    the repeated unit is dropped ('47천명으로', not '47천명명으로'). Only the unit's last word, only at the start."""
    if not unit_label_on():  # PlanPolicy.unit_label off: as before
        return text
    word = before.rstrip(")").split()[-1] if before.rstrip(")").split() else ""
    if not re.search(r"\d", word):  # only a number's unit ('47천명'), not a word that ends like one
        return text
    tail = next((t for t in ("명", "건", "가구", "개", "원", "세", "년", "%", "배", "호") if word.endswith(t)), None)
    rest = text[len(tail):] if tail and text.startswith(tail) else None
    return rest if rest is not None and _AFTER_UNIT.match(rest) else text


# what follows a unit in a sentence: a particle or an ending, a mark, a space or the end ("명으로", "명입니다", "명,")
_AFTER_UNIT = re.compile(r"$|[\s,.?!)]|으?로|이|가|은|는|을|를|입|였|에|의|과|와|보다|까지|부터|씩|이다|으며|이며|이고|이었")


def _span(first_last: str) -> str:
    """T3-107: '2020~2024' -> '2020~2024년' (as before); months -> '2026년 1월~9월' (span_text)."""
    first, _, last = first_last.partition("~")
    if len(first) == 4 and len(last) == 4:
        return f"{first_last}년"
    return span_text(first, last or first)


def default_sentence(applied: dict[str, str]) -> str:
    """The conditions the rules chose, in one sentence written by code."""
    out = []
    for key, value in applied.items():
        parsed = defaults.parse_period(value) if key == defaults.PERIOD_KEY else None
        if parsed is not None and parsed[0] == "previous":
            out.append(f"질문에 시점이 없어 가장 최근 시점인 {period_text(parsed[1][0])}을 그 직전 시점 "
                       f"{period_text(parsed[1][1])}과 비교합니다.")  # T3-107: a month as '2026년 9월'
        elif parsed is not None and parsed[0] == "latest":
            out.append(f"질문에 시점이 없어 가장 최근 시점인 {period_text(parsed[1][0])} 기준으로 답합니다.")
        elif parsed is not None and parsed[0] == "recent":
            out.append(f"질문에 시점이 없어 최근 {parsed[1][0]}개 시점({_span(parsed[1][1])})으로 답합니다.")
        else:
            out.append(f"질문에 없는 조건은 {defaults.DEFAULT_KEYS.get(key, key)} {value} 기준으로 답합니다.")
    return " ".join(out)


def final_text(body: str, source: Source | None, applied: dict[str, str] | None = None, notes: list[str] | None = None) -> str:
    """The default sentence, the body, one '참고:' line per note (S6: the caveats' texts), then the source."""
    lines = [s for s in (default_sentence(applied or {}), body) if s]
    lines += [f"참고: {n}" for n in dict.fromkeys(notes or []) if n]
    text = "\n".join(lines)
    return f"{text}\n\n출처: {source.citation()}" if source else text


def final_text_multi(body: str, sources: list[Source], notes: list[str] | None = None) -> str:
    """final_text for an answer read from two or three tables (T1-30): one '출처:' line naming every table."""
    text = final_text(body, None, None, notes)
    return f"{text}\n\n출처: " + "; ".join(s.citation() for s in sources) if sources else text

