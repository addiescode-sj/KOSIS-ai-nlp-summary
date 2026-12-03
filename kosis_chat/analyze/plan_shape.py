"""T3-95 (PlanPolicy.plan_shape): whether a plan answers in the shape the question asks for, by code.

Five checks over a plan (the rules' Plan, or the query_plan of a computed model plan) and, for a computed plan, its facts.
None of them reads a cell value; each names a general wording, never a table or a label (plans/T3-95.md, stage 1 measured
them on saved plans: plans/T3-95-stage1.md).

- C1 ranks: a category the question names by its stem is left at its total while another category is ranked.
- C3 ranks: the question names two values or more of the ranked category and no ranking word: a comparison, not a ranking.
- C4 ranks: the question also asks a difference and nothing computes one.
- C5 values: a share or a rate is asked and one value is read, nothing computes a share, and no unit or name is a rate.
- C6 ranks (not run: C6_ENABLED): a condition of the question (a word the grade says no category holds) is left out of the ranking, unless the
  table names that word itself (the table's subject: '전입한' beside 전입지별).

Each problem starts with its code in brackets, so the caller can count them; the rest is said to the model as is.
"""

from __future__ import annotations

import re

from kosis_chat.analyze.confidence import DIFF_ASKED, grade_plan
from kosis_chat.analyze.rules import EXTREME_WORDS, PERIOD_AXIS, Plan, names_whole
from kosis_chat.judge.question import ITEM_AXIS, TableIndex, squash
from kosis_chat.prepare.index import is_total
from kosis_chat.shared.patterns import RANK_WORDS, SHARE_ASKED

CODE = re.compile(r"^\[(C\d)\]")
_TOTAL_WORDS = frozenset({"계", "합계", "총계", "전국", "전체", "소계"})
_RATE_NAME = re.compile(r"[율률]$|비율|비중|구성비|%")
_PARTICLE = re.compile(r"(으로|로|를|을|은|는|이|가|의|에서|에|와|과|랑|이랑|중)$")
# C6 is kept but not run (12/2): on the independent paraphrase set (100 made-up questions, plans/T3-95-paraphrase-result.md)
# it flagged 6 plans that were right, because the grade's "condition" signal holds adnominal verbs ('사는', '있는') and
# ranking words ('최다인'), while the nouns no category holds go to `unexplained`. Turn it on again only once it reads those.
C6_ENABLED = False
# the doubt an answer carries when its plan still fails a check after the one retry (no digit: a caveat names none)
DOUBT = "답의 모양(순위의 기준, 비율, 차이)이 질문과 맞는지 코드가 확인하지 못했습니다."


def codes_of(problems: list[str]) -> list[str]:
    """The check codes of the problems that came from here, in order, once each."""
    return list(dict.fromkeys(m.group(1) for p in problems if (m := CODE.match(p))))


def _whole(label: str | None) -> bool:
    return label is None or names_whole(label) or is_total(label) or label.strip() in _TOTAL_WORDS


def _stem(name: str) -> str:
    stem = squash(re.sub(r"\([^)]*\)", "", name))
    return stem[:-1] if stem.endswith("별") else stem


def _names(index: TableIndex) -> list[str]:
    """The squashed names of the table: its title, its categories and their labels."""
    out = [squash(getattr(index.table.meta, "tbl_nm", "") or "")]
    for name, axis in index.axes.items():
        out.append(squash(name))
        out += [squash(label) for label in axis.labels.values()]
    return [n for n in out if n]


def _rest(question: str, names: list[str]) -> str:
    """The question without its words that sit inside a name of the table (an ordinal in '여가 활동(1순위)')."""
    keep = []
    for token in question.split():
        core = _PARTICLE.sub("", re.sub(r"[^0-9가-힣A-Za-z]", "", token))
        if len(core) >= 2 and any(core in n for n in names):
            continue
        keep.append(token)
    return " ".join(keep)


def _computes(plan: Plan, facts) -> bool:
    """Whether the answer carries a calculation: a derived fact of a computed plan, or the rules' own pattern."""
    if facts is not None:
        return any(getattr(f, "derivation", None) for f in facts)
    return plan.pattern is not None or plan.type in ("share", "compare", "trend")


def _ranked_axis(facts, index: TableIndex) -> str | None:
    """The category a computed ranking ran over when its plan does not say it (a model plan that ranks named cells with
    no map: query_plan then reads the axis as the periods): the one category whose values differ among the cells read,
    when the cells share one period. None when no category or several differ (left unchecked, as before)."""
    cells = [f for f in facts if getattr(f, "source_ref", None)]
    if len({getattr(f, "period", None) for f in cells}) > 1:
        return None  # periods ranked, or several periods read: not a ranking over a category
    differ = [name for name in index.axes if name != ITEM_AXIS
              and len({(getattr(f, "dims", None) or {}).get(name) for f in cells}) > 1]
    return differ[0] if len(differ) == 1 else None


def shape_problems(question: str, index: TableIndex, plan: Plan, facts=None) -> list[str]:
    """The checks `plan` fails as an answer to `question`, each a sentence the model can act on ([] when none).
    facts: the facts of the computed plan (a model plan); None for the rules' plan, which is not computed yet."""
    out: list[str] = []
    q = squash(question)
    names = _names(index)
    over = plan.over if plan.over and plan.over != PERIOD_AXIS and plan.over in index.axes else None
    if plan.type == "extreme" and over is None and facts is not None:  # 12/2 wiring: a rank with no map
        over = _ranked_axis(facts, index)
    if plan.type == "extreme" and over:
        for name, axis in index.axes.items():
            if name in (over, ITEM_AXIS):
                continue
            stem = _stem(name)
            read = [axis.labels.get(c) for c in plan.codes.get(name, [])] or [None]
            if len(stem) >= 2 and stem in q and all(_whole(label) for label in read):
                out.append(f"[C1] 질문이 '{name}' 분류를 말했는데 그 분류는 합계로 두고 '{over}'(으)로 순위를 매겼습니다. "
                           "순위는 질문이 묻는 분류의 값들 사이에서 매깁니다.")
                break
        said = [label for label in index.axes[over].labels.values() if len(squash(label)) >= 2 and squash(label) in q]
        rest = _rest(question, names)
        if len(said) >= 2 and not EXTREME_WORDS.search(rest) and not RANK_WORDS.search(rest):
            shown = ", ".join(f"'{s}'" for s in said[:3])
            out.append(f"[C3] 질문은 이름을 댄 대상({shown})을 비교합니다. 전체 순위가 아니라 그 대상들만 읽어 비교(compare)합니다.")
        if DIFF_ASKED.search(question) and not _computes(plan, facts if facts is not None else None):
            out.append("[C4] 질문이 순위와 함께 차이도 묻습니다. 순위로 고른 값들의 차이를 combine(diff)으로 계산해 show에 넣습니다.")
        graded = grade_plan(question, index, plan) if C6_ENABLED else None
        words = [w for s in graded.signals if s.kind == "condition" for w in s.words] if graded is not None else []
        left = [w for w in words if len(squash(w)) >= 2
                and not any(squash(w)[:k] in n for k in (len(squash(w)), 2) for n in names)]
        if left:
            shown = ", ".join(f"'{w}'" for w in left[:3])
            out.append(f"[C6] 질문의 조건({shown})을 반영하지 않은 채 순위를 매겼습니다. 그 조건에 맞는 분류 값을 고른 뒤 "
                       "순위를 매깁니다.")
    if plan.type in ("value", None) and SHARE_ASKED.search(question) and not _computes(plan, facts):
        units = [getattr(f, "unit", None) or "" for f in facts] if facts is not None else list(index.units)
        labels = [index.axes[n].labels.get(c, "") for n, cs in plan.codes.items() if n in index.axes for c in cs]
        if facts is not None:
            labels += [str(v) for f in facts for v in (getattr(f, "dims", None) or {}).values()]
        if not any("%" in u for u in units) and not any(_RATE_NAME.search(label or "") for label in labels):
            out.append("[C5] 질문이 비율을 묻는데 값 하나만 읽었습니다. 분모(전체) 칸도 읽어 share로 계산해 show에 넣습니다.")
    return out
