"""T3-130 (PlanPolicy.rate_gate): a rate asked and a count answered.

A question that asks a share or a rate (SHARE_ASKED: 비율, 비중, 구성비, 퍼센트, %, 몇 프로) and an answer whose main
facts give none is refused by the one-table graph (graph/rate_gate.py) instead of saying the count as the rate. When in
doubt the answer passes: a refused right answer is the failure to avoid. An answer passes when

- a main fact gives a rate: a rate unit (%, ‰, 백분율, 천분율, 천분비, …율, …률, …당, a unit with "/", a multiple 배), a
  division by another fact code computed (a share, a percent, a ratio, a change rate), measure_kind ratio / index /
  average, or its own name is a rate (a label ending in 율 or 률, or saying 비율, 비중, 구성비, 성비, 부양비, 지수, 밀도,
  …당; what brackets say is not the name). A fact code derived from other facts (a difference, a sum, a mean) gives a
  rate when one of the facts it is made from does (its derivation is followed);
- a main fact's unit is unknown (none, "-" or ".");
- the question asks a count as well (수, 인원, 몇 명: "취업자 수와 비중 둘 다");
- the main facts are two counts or more of one measure split by one category the question did not leave to a default
  ("남녀 비율은?" answered with the two counts): the reader sees the ratio from them. A split by a category code filled in
  (a scenario the question did not name) does not count.

A rate word followed by 말고, 아니라, 아닌 or 대신 ("비율 말고 인원수로") is not asked.

verdict() is pure (plain dicts: unit, labels, axes, period, derivation, measure kind) so that a replay of logged answers
(scripts/replay_t3_130.py) reads with the same rule as the graph. asked_words() is the graph's reading of the question
(confidence._rate_words: not a word inside a name the table or the question's matched labels give, not a bound said
with a number); cue_words() is the replay's, from the question alone (no table). Nothing here knows a table, a region or
a question by name.
"""

from __future__ import annotations

import re
from typing import Any

from kosis_chat.shared.patterns import SHARE_ASKED

# a unit that is a rate or a ratio already (confidence._RATE_UNIT, a multiple, the Korean names of a rate)
RATE_UNIT = re.compile(r"%|퍼센트|‰|퍼밀|당|/|배|백분율|천분율|천분비|분비|율|률")
# a name that is a rate: a word ending in 율 or 률 (출산율, 조출생률), a share's word, a ratio's or an index's name
RATE_NAME = re.compile(r"비율|비중|구성비|퍼센트|성비|부양비|지수|밀도|당|[율률](?![가-힣])")
RATE_KINDS = ("ratio", "index", "average")
# a division by a fact (or by a bracket holding one): a share, a percent, a ratio, a change rate; not "/ 2" (an average)
DIVIDES_BY_FACT = re.compile(r"/\s*\(*\s*[A-Za-z_]")
FACT_NAME = re.compile(r"[A-Za-z_]\w*")
UNKNOWN_UNITS = ("", "-", ".")
# a rate word said away: "비율 말고", "비중이 아니라", "비율 대신"
NEGATED = re.compile(r"^\s*(?:[이가은는을를도]\s*)?(?:말고|아니라|아닌|대신)")
# a count asked beside the rate: "취업자 수", "가구수와", "인원", "몇 명"
COUNT_ASKED = re.compile(r"몇\s*명|인원|명\s*수|(?<=[가-힣\s])수(?=$|[\s,?.!와과랑하는를가및])")
_PAREN = re.compile(r"\([^()]*\)")

MESSAGE = "질문이 묻는 비율을 이 표에서 계산하지 못해 답하지 않았습니다. 값의 단위가 비율이 아니고 비율을 내는 계산도 없습니다."
REFUSED, PASSED = "refused", "passed"


def _negated(question: str, end: int) -> bool:
    return bool(NEGATED.match(question[end:]))


def cue_words(question: str) -> list[str]:
    """The words of a share or a rate the question says (SHARE_ASKED), from the question alone: not a bound said with a
    number ("10% 이상"), not 프로그램 / 프로젝트 ("몇 프로그램"), not a word said away ("비율 말고")."""
    out = []
    for m in SHARE_ASKED.finditer(question or ""):
        if re.search(r"\d\s*$", question[:m.start()]) or re.match(r"[그젝]", question[m.end():]):
            continue
        if _negated(question, m.end()):
            continue
        out.append(re.sub(r"\s+", "", m.group(0)))
    return list(dict.fromkeys(out))


def asked_words(question: str, index, plan) -> list[str]:
    """The graph's reading (confidence._rate_words: a rate word not inside a name the table gives), less a word the
    question only says away (every place it is said is followed by 말고 / 아니라 / 아닌 / 대신)."""
    from kosis_chat.analyze import confidence  # the rules' reader: not needed by a replay of logs

    kept = set(cue_words(question))
    return [w for w in dict.fromkeys(confidence._rate_words(question, index, plan)) if w in kept]


def count_asked(question: str) -> bool:
    """Whether the question asks a count too (수, 인원, 몇 명)."""
    return bool(COUNT_ASKED.search(question or ""))


def _bare(label: str) -> str:
    """A label without what its brackets say (a unit, an age span, a scenario's assumptions); an unclosed bracket (a
    cut log line) drops what follows it."""
    text = label or ""
    while True:
        shorter = _PAREN.sub("", text)
        if shorter == text:
            break
        text = shorter
    return text.split("(", 1)[0]


def _unknown_unit(fact: dict[str, Any]) -> bool:
    return (fact.get("unit") or "").strip() in UNKNOWN_UNITS


def gives_rate(fact: dict[str, Any], by_id: dict[str, dict[str, Any]] | None = None, _seen: frozenset = frozenset()) -> bool:
    """Whether one fact answers a rate: its unit, how code computed it, its measure kind or its own name; a derived
    fact also when a fact it is made from does (by_id: the answer's facts by id)."""
    if RATE_UNIT.search(fact.get("unit") or ""):
        return True
    derivation = fact.get("derivation") or ""
    if DIVIDES_BY_FACT.search(derivation):
        return True
    if fact.get("measure_kind") in RATE_KINDS:
        return True
    if any(RATE_NAME.search(_bare(label)) for label in fact.get("labels") or []):
        return True
    for name in FACT_NAME.findall(derivation) if by_id else ():
        source = by_id.get(name)
        if source is not None and name not in _seen and gives_rate(source, by_id, _seen | {fact.get("id"), name}):
            return True
    return False


def split_counts(facts: list[dict[str, Any]], defaulted: set[str] | None = None) -> bool:
    """Two counts or more of one measure (one unit, one period, the same names) that differ in one category only, not a
    category code filled in (defaulted: its names; a fact without axes, as a log has it, cannot tell: any default then
    stops the rule)."""
    plain = [f for f in facts if not f.get("derivation")]
    if len(plain) < 2 or len(plain) != len(facts):
        return False
    labels = [list(f.get("labels") or []) for f in plain]
    if len({len(x) for x in labels}) != 1 or not labels[0]:
        return False
    if len({(f.get("unit") or "").strip() for f in plain}) != 1 or len({f.get("period") for f in plain}) != 1:
        return False
    differ = [i for i in range(len(labels[0])) if len({x[i] for x in labels}) > 1]
    if len(differ) != 1:
        return False
    axes = plain[0].get("axes") or []
    if defaulted:
        axis = axes[differ[0]] if len(axes) == len(labels[0]) else None
        if axis is None or axis in defaulted:
            return False
    return True


def verdict(asked: list[str], facts: list[dict[str, Any]], *, question: str = "", defaulted: set[str] | None = None,
            context: list[dict[str, Any]] | None = None) -> str | None:
    """None when no rate is asked or no main fact has a value; "passed" when the answer gives a rate or may (the module
    docstring); "refused" otherwise. facts: the answer's main facts as {"id", "value", "unit", "labels", "axes",
    "period", "derivation", "measure_kind"}; context: every fact of the answer (the sources of a derived one; facts
    when None); question: for a count asked beside the rate; defaulted: the categories code filled in."""
    if not asked:
        return None
    shown = [f for f in facts if f.get("value") is not None]
    if not shown:
        return None
    by_id = {f.get("id"): f for f in (context if context is not None else facts) if f.get("id")}
    if any(gives_rate(f, by_id) for f in shown) or any(_unknown_unit(f) for f in shown):
        return PASSED
    if count_asked(question) or split_counts(shown, defaulted):
        return PASSED
    return REFUSED


def fact_view(fact) -> dict[str, Any]:
    """A kosis_ai Fact as verdict() reads it: its labels are its categories' names (axes: the categories, in order)."""
    dims = getattr(fact, "dims", None) or {}
    return {"id": fact.id, "value": fact.value, "unit": fact.unit, "labels": [str(v) for v in dims.values()],
            "axes": [str(k) for k in dims], "period": fact.period, "derivation": fact.derivation,
            "measure_kind": fact.measure_kind}


def main_facts(computed) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(the facts the answer cites, Computed.main in order; every fact of the result) as verdict() reads them."""
    views = {f.id: fact_view(f) for f in computed.result.facts}
    return [views[i] for i in computed.main if i in views], list(views.values())
