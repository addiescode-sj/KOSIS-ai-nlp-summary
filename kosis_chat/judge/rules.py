"""Answer, refuse or ask back: rules that look at the question and the whole table before the LLM is called (T1-08).

judge(question, table) runs the rules in order and the first one that fires decides. A final verdict (refused or
clarify) is used as is and the LLM is not called; an answered verdict may carry defaults the answer must state.
The reasons are the shared RefusalReason values (src/kosis_ai/schemas.py) that eval/grade.py checks.
T1-28 S3a: moved here from judge/answerability.py (a re-export shim now); judge/node.py step_judge calls judge().
"""

from __future__ import annotations

import re
from datetime import date
from functools import cached_property

from kosis_chat.judge import texts as messages  # T1-28 S3a: was judge/messages.py
from kosis_chat.prepare.schemas import Cell, TableInput
from kosis_chat.prepare.store import RangeSummary, store_of
from kosis_chat.judge.question import (
    ARITH_WORDS,
    AVG_WORDS,
    CAUSAL_WORDS,
    CHANGE_WORDS,
    COUNT_KINDS,
    ITEM_AXIS,
    OUT_OF_DOMAIN,
    SCENARIO_AXIS,
    SUM_WORDS,
    TOTAL_WORDS,
    TREND_WORDS,
    VAGUE_WORDS,
    VALUE_ASKS,
    Parsed,
    TableIndex,
    build_index,
    in_range,
    is_total,
    normalize,
    parse,
    region_short_on,
    squash,
)

from kosis_ai.schemas import Outcome, Refusal  # isort: skip  (question.py puts src/ on the path)
from kosis_chat.judge.schemas import Resolved, Verdict  # isort: skip  # re-export: moved in T1-28 S1b
from kosis_chat.shared import defaults as default_strings  # isort: skip  # T1-28 S2b: the default_applied strings
from kosis_chat.shared.patterns import ASKS_PERIOD, MOST_RECENT, RANKING, UNIT_PAREN  # isort: skip
from kosis_chat.shared.patterns import (  # isort: skip  # loop 12: a parent named as a target (_named_apart)
    COUNT_WORD, JOIN_AFTER, SUBJECT_AFTER, WITHIN_AFTER, refers_after,
)
from kosis_chat.shared.periods import capped, period_text  # isort: skip
from kosis_chat.judge import subtotal  # isort: skip  # T3-120 R8

_UNIT_SUFFIX = UNIT_PAREN  # old name (T1-28 S2b: one trailing '(...)' pattern)
RECENT_POINTS = 5  # "최근 추이" with no number of years, as in scope.py
# "가장 많았던 해는?": the period is the answer, not something to assume.
_ASKS_PERIOD = re.compile(r"(?:해|연도|년도|시점)(?:는|가|은)?\s*(?:언제|어디|\?|$)|언제")
_DEFAULT_SCENARIO = "중위"
_COUNTRY_WORD = "전국"


def refuse(rule: str, reason: str, available: str | None = None, **fields: str) -> Verdict:
    """A final refusal with the code-written sentence (was the classmethod Verdict.refuse before T1-28 S1b)."""
    message = messages.refusal_message(reason, **fields)
    return Verdict("refused", rule, Refusal(reason=reason, message=message, available=available), final=True)


# T1-14: docs/question_types.md criteria the rules did not implement yet
EVALUATIVE = re.compile(r"(높|많|낮|적)은\s*편")  # "높은 편이야?": no comparison basis -> clarify


# ---------------------------------------------------------------- resolving labels to codes


def resolve(index: TableIndex, parsed: Parsed) -> Resolved:
    """Codes per axis. A label several places share ('중구') takes the parent the question names, else the
    shallowest one ('동부' under 전국), else it is ambiguous. A named parent is dropped when its child is kept."""
    codes: dict[str, set[str]] = {}
    ambiguous: list[tuple[str, list[str]]] = []
    for name, matches in parsed.by_axis().items():
        axis = index.axes[name]
        named = {m.code for m in matches}
        by_label: dict[str, list[str]] = {}
        for m in matches:  # T3-106: a place said without 시/군/구 groups by the word said ('춘천': 춘천시, 춘천군)
            by_label.setdefault(m.form if m.short else squash(m.label), []).append(m.code)
        kept: set[str] = set()
        for group in by_label.values():
            if len(group) == 1:
                kept |= set(group)
                continue
            under_named = [c for c in group if named & set(axis.ancestors(c))]
            if region_short_on():  # T3-106: of the places left (under a named region first), the ones with values
                group = _with_values(index, name, under_named or group, parsed)
                if len(group) == 1:
                    kept |= set(group)
                    continue
                under_named = [c for c in group if named & set(axis.ancestors(c))]
            depths = {c: axis.depth(c) for c in group}
            top = [c for c in group if depths[c] == min(depths.values())]
            if under_named:
                kept |= set(under_named)
            elif len(top) == 1:
                kept |= set(top)
            else:
                label = axis.labels[group[0]]
                options = [f"{axis.labels.get(axis.parents[c] or '', '')} {label}".strip() for c in group]
                ambiguous.append((label, options))
                kept |= set(group)
        held = {a for c in kept for a in axis.ancestors(c)}
        # loop 11: a parent the question also names apart from its children ("취업자와 제조업 취업자", "취업자는 제조업의
        # 몇 배") is a target of its own; it is dropped when every place that names it is joined to a child's name
        # ("서울 종로구", "제조업 취업자", "제조업의 취업자")
        kept -= {a for a in held if not _named_apart(parsed, matches, axis, a, kept)}
        codes[name] = kept
    return Resolved(codes=codes, ambiguous=ambiguous)


def _with_values(index: TableIndex, name: str, group: list[str], parsed: Parsed) -> list[str]:
    """T3-106: of the codes one place name gives, the ones with a numeric value in the asked periods (yearly periods
    for an asked year when the table has them, the asked month for a month); none asked: the ones whose last numeric
    period is the latest of them (a county before it became a city drops out). The group as it is when that leaves
    none."""
    store = store_of(index.table)
    yearly = [p for p in index.periods if len(p) == 4] or list(index.periods)
    months = {s for s in parsed.periods.singles if len(s) == 6}
    years = {s[:4] for s in parsed.periods.singles if len(s) == 4} | {y[:4] for r in parsed.periods.ranges for y in r}
    asked = sorted(months | {p for p in yearly if p[:4] in years})
    have = {c: store.summary({name: [c]}, asked or index.periods).numeric_periods for c in group}
    if asked:
        out = [c for c in group if have[c]]
    else:
        last = {c: max((p for p in have[c] if p in yearly), default="") for c in group}
        top = max(last.values())
        out = [c for c in group if top and last[c] == top]
    return out or group

def _spans(q: str, match) -> list[tuple[int, int]]:
    out = []
    for text in match.parts or (match.form,):
        at = q.find(text) if text else -1
        while at >= 0:
            out.append((at, at + len(text)))
            at = q.find(text, at + 1)
    return out


def _spaced(question: str, squashed_at: int) -> int:
    """The index in the question as written of the squashed index `squashed_at` (the next character that is no space)."""
    seen = 0
    for at, ch in enumerate(question):
        if ch.isspace():
            continue
        if seen == squashed_at:
            return at
        seen += 1
    return len(question)


def _named_apart(parsed: Parsed, matches: list, axis, parent: str, kept: set[str]) -> bool:
    """Whether the question names `parent` as a target of its own beside its kept children, not as where they are.

    Loop 11 kept a parent whenever one place naming it was not joined to a child's name; any other word between
    them ("서울시 종로구", "서울에 있는 종로구", "부산 지역 해운대구") kept it too. Loop 12 reads the other way round: the
    parent is a target only where a place naming it (not joined to a child's name: not inside it, not next to it with
    only other names or a 의 between) is said as one, and is dropped otherwise, as before loop 11:
    - side by side with another name, a joining particle between (shared JOIN_AFTER: "서울과 종로구", "취업자와 제조업");
    - the reference of a comparison (shared refers_after: "서울보다", "서울 대비", "서울의 몇 배");
    - the subject of one, a subject particle after it and a child named as the reference ("서울은 종로구의 몇 배");
    - the group looked inside (shared WITHIN_AFTER: "서울 중", "서울 안에서": a share's whole, a ranking's pool).
    Other names and counting words may come between the parent and the word ("서울 인구는", "서울 인구 대비")."""
    q = squash(parsed.question)
    forms = sorted({t for m in parsed.matches for t in (m.parts or (m.form,)) if t}, key=len, reverse=True)
    own = [s for m in matches if m.code == parent for s in _spans(q, m)]
    children = [s for m in matches if m.code in kept and parent in axis.ancestors(m.code) for s in _spans(q, m)]
    if not own or not children:
        return False
    own = [a for a in own if not any(a[0] < b[1] and b[0] < a[1] for b in children)]  # not inside a child's name

    def past_names(end: int) -> int:
        while True:
            nxt = next((f for f in forms if q.startswith(f, end)), None)
            if nxt is None and (m := COUNT_WORD.match(q[end:])):
                nxt = m.group(0)
            if nxt is None:
                return end
            end += len(nxt)

    def target(a: tuple[int, int]) -> bool:
        if JOIN_AFTER.match(q[a[1]:]) or any(b[1] <= a[0] and JOIN_AFTER.fullmatch(q[b[1]:a[0]]) for b in children):
            return True
        end = past_names(a[1])
        if refers_after(q[end:]) or refers_after(q[a[1]:]):
            return True
        if SUBJECT_AFTER.match(q[end:]) and any(b[0] > a[1] and refers_after(q[past_names(b[1]):]) for b in children):
            return True
        return bool(WITHIN_AFTER.match(parsed.question[_spaced(parsed.question, end):]))

    def joined(text: str) -> bool:
        while text:
            if text.startswith("의"):
                text = text[1:]
                continue
            nxt = next((f for f in forms if text.startswith(f)), None)
            if nxt is None:
                return False
            text = text[len(nxt):]
        return True

    def attached(a: tuple[int, int]) -> bool:
        for b in children:
            if a[0] < b[1] and b[0] < a[1]:  # overlapping: one name inside the other
                return True
            gap = q[a[1]:b[0]] if a[1] <= b[0] else q[b[1]:a[0]]
            if joined(gap):
                return True
        return False

    return any(not attached(a) and target(a) for a in own)


def targets(index: TableIndex, parsed: Parsed, resolved: Resolved) -> list[Cell]:
    """Cells the question points at: named codes on every axis it names, inside the periods it names."""
    return [
        c
        for c in index.table.cells
        if parsed.periods.contains(c.period_raw)
        and all(index.axis_of(c, name) in codes for name, codes in resolved.codes.items())
    ]


class TargetSummary:
    """targets() summarized by the cell store, without listing the cells, asked on first use and then kept: a question
    asks the store at most once, and not at all when no rule needs it (no period named, and defaults() returns before
    the periods). With no period named the summary spans every period, the costliest request of a file store."""

    def __init__(self, index: TableIndex, parsed: Parsed, resolved: Resolved) -> None:
        self.index, self.parsed, self.resolved = index, parsed, resolved

    @cached_property
    def found(self) -> RangeSummary:
        # index.periods holds every period of the table, so asking for those the question contains picks the same
        # cells as parsed.periods.contains per cell
        periods = [p for p in self.index.periods if self.parsed.periods.contains(p)]
        return store_of(self.index.table).summary(self.resolved.codes, periods)


def target_summary(index: TableIndex, parsed: Parsed, resolved: Resolved) -> TargetSummary:
    """The lazy summary of targets() (TargetSummary) that judge() and calc hand to the rules and defaults()."""
    return TargetSummary(index, parsed, resolved)


Targets = list[Cell] | RangeSummary | TargetSummary  # the target cells as the rules and defaults() take them


def _summary(cells: Targets) -> RangeSummary:
    # A list (tests, callers before T1-31), a summary, or the lazy summary (asked of the store here, once).
    if isinstance(cells, TargetSummary):
        return cells.found
    return cells if isinstance(cells, RangeSummary) else RangeSummary.of(cells)


# ---------------------------------------------------------------- measures


def _kind_class(kind: str | None) -> str | None:
    return None if kind is None else ("count" if kind in COUNT_KINDS else "rate")


def _incompatible(a: tuple[str | None, str | None], b: tuple[str | None, str | None]) -> bool:
    ca, cb = _kind_class(a[1]), _kind_class(b[1])
    if ca and cb and ca != cb:
        return True
    return bool(a[0] and b[0] and a[0] != b[0])


def named_measures(index: TableIndex, resolved: Resolved) -> dict[str, tuple[str | None, str | None]]:
    """Label -> (unit, measure_kind) for named labels that hold exactly one measure (items like '조출생률')."""
    out = {}
    for name, codes in resolved.codes.items():
        for code in sorted(codes):  # sorted: codes is a set, and set order changes per process (T1-28 S0 parity)
            measure = index.measure_of(name, code)
            if measure is not None and len(_distinct_measures(index, name)) > 1:
                out[index.axes[name].labels[code]] = measure
    return out


def _distinct_measures(index: TableIndex, axis: str) -> set:
    return {m for code in index.axes[axis].labels if (m := index.measure_of(axis, code)) is not None}


def _show(label: str) -> str:
    """'조이혼율(천명당)' -> "'조이혼율'": the label without its unit suffix, quoted."""
    return f"'{_UNIT_SUFFIX.sub('', label.strip().lstrip('-').strip())}'"


def _measure_text(measure: tuple[str | None, str | None]) -> str:
    unit, kind = measure
    return unit if _kind_class(kind) != "rate" else f"{unit or '단위 미상'}, 비율·평균"


def _named_text(index: TableIndex, resolved: Resolved, periods: tuple[str, ...]) -> str:
    labels = [_show(index.axes[n].labels[c]) for n, codes in resolved.codes.items() for c in sorted(codes)]
    return " ".join([*(_period_text(s) for s in periods), ", ".join(labels)]).strip() or "질문하신 조건"


# ---------------------------------------------------------------- rules


def _causal(p: Parsed, **_) -> Verdict | None:
    if CAUSAL_WORDS.search(p.question) and not VALUE_ASKS.search(p.question):
        return refuse("causal", "causal")
    return None


def _out_of_scope(p: Parsed, **_) -> Verdict | None:
    if not p.matches and OUT_OF_DOMAIN.search(p.question):
        return refuse("out_of_scope", "out_of_scope")
    return None


def _available(index: TableIndex) -> str:
    years = sorted({y[:4] for y in index.periods})
    return f"이 표의 시점: {years[0]}~{years[-1]}년"


def _no_period(p: Parsed, index: TableIndex, **_) -> Verdict | None:
    missing = [_period_text(s) for s in p.periods.singles if not index.period_ok(s)]
    missing += [_range_text(a, b) for a, b in p.periods.ranges if not any(in_range(y, a, b) for y in index.periods)]
    if not missing:
        return None
    return refuse("no_period", "no_period", available=_available(index), asked=", ".join(missing))


def _sums_or_averages(p: Parsed) -> bool:
    """The question aggregates several periods into one number (v2 ops avg / sum / pavg / psum / vsa)."""
    return bool(AVG_WORDS.search(p.rest) or SUM_WORDS.search(p.rest) or TOTAL_WORDS.search(p.rest))


def _partial_range(p: Parsed, index: TableIndex, **_) -> Verdict | None:
    """An average or sum over "2010년부터 2024년까지" when the table starts in 2015: the number would be wrong, not
    just incomplete, so it is refused (a plain trend over the same range is answered with a note)."""
    if not _sums_or_averages(p):
        return None
    years = {y[:4] for y in index.periods}
    missing = [y for a, b in p.periods.ranges if b != "9999" and len(a) == 4 for y in (a, b) if y not in years]
    if not missing:
        return None
    asked = ", ".join(_period_text(y) for y in dict.fromkeys(missing))
    return refuse("partial_range", "no_period", available=_available(index), asked=asked)


_period_text = period_text  # the same body as answer/render.period_text, now kosis_chat/shared/periods.py (T1-28 S2b)


def _range_text(start: str, end: str) -> str:
    return f"{_period_text(start)}~{_period_text(end)}" if end != "9999" else f"{_period_text(start)} 이후"


def _same_name(p: Parsed, resolved: Resolved, **_) -> Verdict | None:
    if not resolved.ambiguous:
        return None
    label, options = resolved.ambiguous[0]
    question = messages.with_josa(messages.CLARIFY_LABEL.format(label=label))
    return Verdict("clarify", "same_name", clarify_question=question, clarify_options=tuple(options), final=True)


def _vague_item(p: Parsed, index: TableIndex, resolved: Resolved, **_) -> Verdict | None:
    """'부산 출생 통계 알려줘': a vague ask whose word is in several measures with different units."""
    if not VAGUE_WORDS.search(p.question) or named_measures(index, resolved):
        return None
    words = {w for w in p.words if not VAGUE_WORDS.search(w)}
    for name, axis in index.axes.items():
        if len(_distinct_measures(index, name)) < 2:
            continue
        hits = {
            code: label
            for code, label in axis.labels.items()
            if index.measure_of(name, code) and any(w in label for w in words)
        }
        if len(hits) >= 2 and len({index.measure_of(name, code) for code in hits}) >= 2:
            options = tuple(label.strip() for label in hits.values())
            return Verdict("clarify", "vague_item", clarify_question=messages.CLARIFY_ITEM, clarify_options=options,
                           final=True)
    return None


def _evaluative(p: Parsed, **_) -> Verdict | None:
    """'1990년생 누적 혼인 비율은 높은 편이야?': '편' needs a basis the question does not give (T1-14)."""
    if not (m := EVALUATIVE.search(p.question)):
        return None
    question = messages.CLARIFY_COMPARE.format(word=m.group(0).replace(" ", "")[:-1].strip())
    return Verdict("clarify", "evaluative", clarify_question=question, clarify_options=messages.COMPARE_OPTIONS, final=True)


def _unit_mismatch(p: Parsed, index: TableIndex, resolved: Resolved, **_) -> Verdict | None:
    if not ARITH_WORDS.search(p.rest):
        return None
    named = named_measures(index, resolved)
    if len(named) == 1:
        named.update(_total_twin(p, index, resolved))
    labels = list(named)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            if _incompatible(named[a], named[b]):
                units = " / ".join(f"{_show(x)} {_measure_text(named[x])}" for x in (a, b))
                return refuse("unit_mismatch", "unit_mismatch", what=f"{_show(a)}와(과) {_show(b)}", units=units)
    return None


def _total_twin(p: Parsed, index: TableIndex, resolved: Resolved) -> dict:
    """'외국인주민 수와 외국인주민 세대수를 합하면': the label's head word asked twice, once for the named label
    ('외국인주민 세대수') and once for the category total ('합계', 명). Returns {total label: measure} or {}."""
    for name, codes in resolved.codes.items():
        axis = index.axes[name]
        for code in sorted(codes):  # sorted: the first match wins, so set order must not decide it
            head = axis.labels[code].split()[0]
            total = next((c for c, label in axis.labels.items() if is_total(label)), None)
            if total and total != code and len(head) >= 2 and p.question.count(head) >= 2:
                measure = index.measure_of(name, total)
                return {axis.labels[total]: measure} if measure else {}
    return {}


def _not_aggregatable(p: Parsed, index: TableIndex, resolved: Resolved, **_) -> Verdict | None:
    if not (SUM_WORDS.search(p.rest) or (TOTAL_WORDS.search(p.rest) and p.periods.ranges)):
        return None
    for name, codes in resolved.codes.items():
        axis = index.axes[name]
        scenario = SCENARIO_AXIS.search(name) or any(SCENARIO_AXIS.search(axis.labels[c]) for c in codes)
        if len(codes) >= 2 and not subtotal.has_total(axis) and scenario:
            what = "·".join(_show(axis.labels[c].split("(")[0]) for c in sorted(codes))
            return refuse("not_aggregatable", "not_aggregatable", what=what)
    named = named_measures(index, resolved)
    kinds = {kind for _, kind in named.values()}
    if not named:  # the question names no measure: the table's only measure, if it has one
        kinds = {kind for found in index.measures.values() for _, kind in found}
    if kinds and all(_kind_class(k) == "rate" for k in kinds):
        what = "·".join(_show(label) for label in named) or "이 표의 값"
        return refuse("not_aggregatable", "not_aggregatable", what=what)
    # A stock (가구 수, 인구) summed over several periods counts the same households again (v2, CX-REF-03).
    several = bool(p.periods.ranges) or len(p.periods.singles) >= 2
    if several and kinds and all(k == "count_stock" for k in kinds):
        what = "·".join(_show(label) for label in named) or "이 표의 값"
        return refuse("stock_over_periods", "not_aggregatable", what=what)
    return None


def _no_cell(p: Parsed, index: TableIndex, resolved: Resolved, cells: Targets, **_) -> Verdict | None:
    """Labels and periods each exist but not together (세종 before 2012), or '전국' in a table without it."""
    if _COUNTRY_WORD in p.question and not any(m.form == _COUNTRY_WORD for m in p.matches):
        if any(axis.regional for axis in index.axes.values()):
            return refuse("no_cell", "class_mismatch", what="전국")
    if p.periods.explicit and not _summary(cells).count:
        return refuse("no_cell", "class_mismatch", what=_named_text(index, resolved, p.periods.singles))
    return None


def _symbol(p: Parsed, index: TableIndex, resolved: Resolved, cells: Targets, **_) -> Verdict | None:
    if not p.periods.explicit:  # before the summary: without a named period it is not needed
        return None
    found = _summary(cells)
    if not found.count or "ok" in found.kinds:
        return None
    if found.kinds == {"blank"}:  # the cell exists but nothing was collected for that period
        return refuse("symbol", "class_mismatch", what=_named_text(index, resolved, p.periods.singles))
    cell = found.sample
    meaning = normalize.VALUE_LABELS.get(cell.value_kind) or "수치 아님"
    return refuse("symbol", "missing_value", raw=cell.value_raw.strip(), meaning=meaning)


# Order matters: the first rule that fires decides (a period that is not there beats a label that is shared).
RULES = (
    _causal, _out_of_scope, _no_period, _partial_range, _same_name, _vague_item, _evaluative, _unit_mismatch,
    _not_aggregatable, _no_cell, _symbol,
)  # fmt: skip


# ---------------------------------------------------------------- defaults


def defaults(p: Parsed, index: TableIndex, resolved: Resolved, cells: Targets) -> dict[str, str]:
    """What the answer assumes when the question leaves it open: the period, and the scenario of a projection."""
    out: dict[str, str] = {}
    for name, axis in index.axes.items():
        if name == ITEM_AXIS or name in resolved.codes or subtotal.has_total(axis) or not SCENARIO_AXIS.search(name):
            continue
        base = next((label for label in axis.labels.values() if label.startswith(_DEFAULT_SCENARIO)), None)
        if base:
            out[name] = base.split("(")[0].strip()
    # loop 3: also a ranking of periods asked with a period word and any particle ("가장 많았던 해와 가장 적었던 해의
    # 차이"), as the rules read it (shared/patterns.py ASKS_PERIOD)
    # loop 4: the ranking word read on the question without its labels (p.rest), as the rules read it
    ranked_period = bool(RANKING.search(MOST_RECENT.sub(" ", p.rest)) and ASKS_PERIOD.search(p.question))
    if p.periods.explicit or p.periods.recent_n or _ASKS_PERIOD.search(p.question) or ranked_period:
        return out
    numeric = capped(_summary(cells).numeric_periods)  # T3-107: not after today when PlanPolicy.period_cap is on
    if not numeric:
        return out
    if p.periods.previous:  # "작년 대비": the latest period is this year, the one before it is last year
        latest = numeric[-1]
        before = [x for x in numeric if x < latest and len(x) == len(latest)]
        if before:
            out[default_strings.PERIOD_KEY] = default_strings.make_previous(latest, before[-1])
            return out
    if (p.periods.recent and TREND_WORDS.search(p.question)) or CHANGE_WORDS.search(p.question):
        points = numeric[-RECENT_POINTS:]
        out[default_strings.PERIOD_KEY] = default_strings.make_recent(points)
    else:
        out[default_strings.PERIOD_KEY] = default_strings.make_latest(numeric[-1])
    return out


# ---------------------------------------------------------------- entry point


def judge(question: str, table: TableInput, index: TableIndex | None = None, today: date | None = None) -> Verdict:
    """Run the rules on the whole table (before any scope cut). Pass an index to reuse it across questions. today:
    T3-82 (question.parse)."""
    index = index or build_index(table)
    parsed = parse(index, question, today)
    resolved = resolve(index, parsed)
    cells = target_summary(index, parsed, resolved)
    for rule in RULES:
        verdict = rule(parsed, index=index, resolved=resolved, cells=cells)
        if verdict is not None:
            return verdict
    applied = defaults(parsed, index, resolved, cells)
    return Verdict("answered", "default" if applied else None, default_applied=applied)


def judge_multi(question: str, indexes: list[TableIndex]) -> Verdict:
    """The rules for a question over two or three tables (T1-30): only those about the question itself.

    A causal or evaluative question, a question no table matches that names another domain, and a period no table
    has are decided here, once. What one table lacks (a category, a cell, a symbol) is the other table's business:
    the plan names a table per select and compute refuses a cell that is not there. No default is applied (the plan
    prompt asks for the latest period every table has when the question names none)."""
    parsed = [parse(index, question) for index in indexes]
    first = parsed[0]
    for rule in (_causal, _evaluative):
        if (verdict := rule(first)) is not None:
            return verdict
    if all(_out_of_scope(p) is not None for p in parsed):
        return refuse("out_of_scope", "out_of_scope")
    missing = [_period_text(s) for s in first.periods.singles if not any(ix.period_ok(s) for ix in indexes)]
    missing += [_range_text(a, b) for a, b in first.periods.ranges
                if not any(in_range(y, a, b) for ix in indexes for y in ix.periods)]
    if missing:
        available = "; ".join(f"{ix.table.meta.tbl_nm} {_available(ix).split(': ', 1)[-1]}" for ix in indexes)
        return refuse("no_period", "no_period", available=f"표의 시점: {available}", asked=", ".join(missing))
    return Verdict("answered")

