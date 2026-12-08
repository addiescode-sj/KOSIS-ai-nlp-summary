"""Numbers in the answer are written by code (T1-11): a FactPart becomes '123,456가구', '12.3%', '1.5배' or a symbol.

render_parts joins the parts; final_text adds the lines code always writes (default conditions, notes, source).
Those code lines are not parts: parts are what the model chose and what the grader checks for unsupported numbers.

T1-28 S2b: the number, period and label helpers moved to kosis_chat/shared/{numbers,periods,labels}.py and josa to
kosis_chat/shared/texts.py; every old name is re-exported here (the same objects).
T1-28 S3a: moved here from answer/render.py (a re-export shim now).
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date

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


# T3-120 P2 (PlanPolicy.proj_note), set for one question by the pipeline: a scenario chosen for the question is only on a
# projection table, so its open period is a projected value, not "the latest period" of what was counted
_PROJ_NOTE: ContextVar[int | None] = ContextVar("kosis_proj_note", default=None)  # this year when on
_SCENARIO_KEY = re.compile(r"가정|시나리오|추계")  # as judge/question.py SCENARIO_AXIS (not imported: render stays below judge)


@contextmanager
def proj_note(on: bool, year: int | None = None):
    """T3-120 P2: say a projection's open period as a projected value while the block runs (on), or as before (off).
    year: this year (PlanPolicy.today, else today): only a latest period after it is a projection."""
    token = _PROJ_NOTE.set((year or date.today().year) if on else None)
    try:
        yield
    finally:
        _PROJ_NOTE.reset(token)


def _projection(applied: dict[str, str]) -> tuple[str, str, str] | None:
    """T3-120 P2: (scenario category, what to call the value "중위 추계", the period) of a projection whose scenario and
    latest period were both chosen and whose period is after this year; None otherwise (or with proj_note off)."""
    year = _PROJ_NOTE.get()
    if year is None or not applied:
        return None
    scenario = next(((k, v) for k, v in applied.items() if k != defaults.PERIOD_KEY and _SCENARIO_KEY.search(k)), None)
    parsed = defaults.parse_period(applied.get(defaults.PERIOD_KEY, ""))
    if scenario is None or parsed is None or parsed[0] != "latest" or not parsed[1][0][:4].isdigit():
        return None
    if int(parsed[1][0][:4]) <= year:  # a period not after this year is what was counted, said as before
        return None
    said = scenario[1] if "추계" in scenario[1] else f"{scenario[1]} 추계"  # "중위 추계" is not said twice
    return scenario[0], said, parsed[1][0]


def _projection_sentence(applied: dict[str, str]) -> str | None:
    """T3-120 P2: the one sentence of a projection whose scenario and latest period were both chosen; None otherwise."""
    found = _projection(applied)
    if found is None:
        return None
    key, said, period = found
    rest = {k: v for k, v in applied.items() if k not in (defaults.PERIOD_KEY, key)}
    head = (f"질문에 시점과 {defaults.DEFAULT_KEYS.get(key, key)}이(가) 없어 "
            f"{period_text(period)} {said}값으로 답합니다.")
    return " ".join(s for s in (head, default_sentence(rest) if rest else "") if s)


def projection_caution(applied: dict[str, str]) -> str | None:
    """T3-120 P2: the line the answer model gets under [주의] for the same projection, so its sentence says the value as
    the code's sentence does ("2072년 중위 추계값"), not as the latest counted value. None: nothing added (as before)."""
    found = _projection(applied)
    if found is None:
        return None
    _, said, period = found
    return (f"{period_text(period)} 값은 집계값이 아니라 {said}값입니다. '가장 최근'이라고 쓰지 말고 "
            f"'{period_text(period)} {said}값'으로 씁니다.")


def default_sentence(applied: dict[str, str]) -> str:
    """The conditions the rules chose, in one sentence written by code."""
    if (projected := _projection_sentence(applied)) is not None:
        return projected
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

