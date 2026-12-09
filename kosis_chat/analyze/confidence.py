"""How far a rules' plan can be trusted (T1-34 P1): signals read by code, a grade from them.

The rules fill what a question leaves open with a default (a category's total, the latest period) and the plan then
looks complete. When the question did say something about that category or period and the rules could not read it,
the answer is a wrong number said with no word of care. grade_plan() looks for the traces of that:

  S1  a condition word of a kind of category (a region, a sex, an age) that no label of the table matched, while the
      plan left that kind of category at its total, or the table has no such category
        kinds: region_defaulted / region_absent / region_unmatched, sex_..., age_defaulted / age_absent
  S2  something the question says that the plan did not use
        exclude_unused   a word that leaves a part out (제외, 빼고) and the plan is not the rest of a category
        bound_unused     a bound over numbered names (N 이상 / 이하 / 미만 / 초과) no rule turned into codes
        condition        a describing clause ("아파트에 사는", "첫 결혼인") whose words nothing accounts for
  S3  a period read without a base, or one the table lacks
        relative_year    올해, 작년, ... read as the table's latest period (no "작년 대비" comparison was read)
        years_before     "N년 전" with no year to count back from
        two_digit_year   "23년": a year said with two digits
        missing_period   an asked year the table does not have (grade "failed")

Every check reads the question, the table's index and the plan; none knows a table or a question by name. The words
come from closed lists of this module (the names of the 17 시도 and their groups, the sexes, age words) and from the
table itself (its labels, its title's words). A signal says what is in doubt (axis, words) so a later step can ask
about that part alone (a model picking from the table's labels, or the user).

The grade: "failed" when a failed signal fired, else "suspect" when any signal fired, else "confirmed". Signals are
not weighed or summed: a threshold would be one more thing fitted to the questions at hand.

`unexplained` lists the question's other content words nothing accounted for. They do not change the grade (their
precision is not measured yet); an evaluation reads them to see what the checks miss.
"""

from __future__ import annotations

import re

from kosis_chat.analyze import rules
from kosis_chat.analyze.schemas import Confidence, Grade, Plan, Signal
from kosis_chat.judge.question import ITEM_AXIS, TableIndex, name_spans, parse
from kosis_chat.judge.schemas import Parsed
from kosis_chat.prepare.store import store_of
from kosis_chat.shared.labels import interval_bounds, squash
from kosis_chat.shared.patterns import EXCLUDE, PREVIOUS_MONTH, PREVIOUS_SAME_MONTH, PREVIOUS_YEAR, SHARE_ASKED

Span = tuple[int, int]

# ---------------------------------------------------------------- S1: kinds of category and their words

# The 17 시도 as people say them, and the groups of them people name. Closed lists: every table shares them.
_SIDO = ("서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남",
         "경북", "경남", "제주", "충청북도", "충청남도", "전라북도", "전라남도", "경상북도", "경상남도")
_REGION_GROUPS = ("수도권", "비수도권", "영남", "호남", "영동", "영서", "충청", "전라", "경상", "동남권", "대경권", "중부권",
                  "광역시", "특별시")
_REGION_WORD = re.compile("|".join(sorted((*_SIDO, *_REGION_GROUPS), key=len, reverse=True)))
_SEX_WORD = re.compile(r"남자|여자|남성|여성|남아|여아")
# An age said with a number ("20대", "65세", "30살"; not a decade of years "2010년대", not "10대 도시") or a word.
_AGE_WORD = re.compile(r"(?<![\d.년])\d{1,3}(?:대(?!\s*(?:도시|기업|그룹|품목|산업|업종|국|강|범죄|은행))|세(?!대)|살)"
                       r"|청년|노인|고령|청소년|미성년|영유아|유아|아동|중장년|장년|노년")

_REGION_AXIS = re.compile(r"행정구역|시도|시군구|지역|권역")
_SEX_AXIS = re.compile(r"성별|(?<![가-힣])성$")
_AGE_AXIS = re.compile(r"연령|나이")
_SEX_LABELS = frozenset({"남자", "여자", "남성", "여성"})
_AGE_LABEL = re.compile(r"\d+\s*세")

KINDS = ("region", "sex", "age")
_KIND_WORD = {"region": _REGION_WORD, "sex": _SEX_WORD, "age": _AGE_WORD}


def axis_kinds(index: TableIndex) -> dict[str, list[str]]:
    """kind -> the categories of that kind (the item column included: a table may hold the sexes as items), by the
    category's name or by what its labels are (two names of 시도, the names of the sexes, ages in 세)."""
    out: dict[str, list[str]] = {kind: [] for kind in KINDS}
    for name, axis in index.axes.items():
        labels = [squash(label) for label in axis.labels.values()]
        item = name == ITEM_AXIS
        if (not item and _REGION_AXIS.search(name)) or sum(any(label.startswith(s) for s in _SIDO) for label in labels) >= 2:
            out["region"].append(name)
        if (not item and _SEX_AXIS.search(name)) or sum(label in _SEX_LABELS for label in labels) >= 2:
            out["sex"].append(name)
        if (not item and _AGE_AXIS.search(name)) or sum(
                bool(interval_bounds(label) and interval_bounds(label)[2] == "세") or bool(_AGE_LABEL.match(label))
                for label in labels) >= 2:
            out["age"].append(name)
    return out


# ---------------------------------------------------------------- where the question is accounted for


def covered_spans(index: TableIndex, parsed: Parsed) -> list[Span]:
    """Where the squashed question says a label the parser matched (its form, or the parts it was said by) or a word
    of the survey's or the table's name (judge.question.name_spans)."""
    q = squash(parsed.question)
    spans = list(name_spans(index, parsed.question))
    forms = {f for m in parsed.matches for f in ((m.form,) if m.form in q or not m.parts else m.parts)}
    for form in forms:
        if not form:
            continue
        at = q.find(form)
        while at >= 0:
            spans.append((at, at + len(form)))
            at = q.find(form, at + 1)
    return spans


def _free(span: Span, covered: list[Span]) -> bool:
    return not any(a < span[1] and span[0] < b for a, b in covered)


def _at(question: str, start: int) -> int:
    """The place in the squashed question of a place in the question."""
    return len(squash(question[:start]))


def _hits(pattern: re.Pattern, question: str, covered: list[Span]) -> list[str]:
    """The pattern's words the question says outside the covered places, each once, in question order."""
    out = []
    for m in pattern.finditer(question):
        word = squash(m.group(0))
        if word and _free((_at(question, m.start()), _at(question, m.start()) + len(word)), covered):
            out.append(word)
    return list(dict.fromkeys(out))


def _named(plan: Plan, name: str) -> bool:
    """The plan reads this category from the question: named codes, the ranked category, or a side of two flows."""
    return bool(plan.codes.get(name)) or plan.over == name or any(name in pair for pair in plan.pairs)


def default_conflicts(question: str, index: TableIndex, plan: Plan, covered: list[Span]) -> list[Signal]:
    """S1. A word of a kind the question says and no label matched:
    - the table has no category of that kind: <kind>_absent (the table cannot tell that condition apart);
    - the plan left every category of that kind at its total: <kind>_defaulted;
    - a region or a sex beside a named one ("서울과 수도권"): <kind>_unmatched. An age word beside named ages is the
      rules' own reading of a bound or a group ("65세 이상", "20대"), so it is not a signal."""
    out = []
    kinds = axis_kinds(index)
    for kind in KINDS:
        words = _hits(_KIND_WORD[kind], question, covered)
        if not words:
            continue
        axes = kinds[kind]
        if not axes:
            out.append(Signal(code="S1", kind=f"{kind}_absent", grade="suspect", words=tuple(words)))
        elif not any(_named(plan, name) for name in axes):
            out.append(Signal(code="S1", kind=f"{kind}_defaulted", grade="suspect", axis=axes[0], words=tuple(words)))
        elif kind != "age":
            out.append(Signal(code="S1", kind=f"{kind}_unmatched", grade="suspect", axis=axes[0], words=tuple(words)))
    return out


# ---------------------------------------------------------------- S2: what the plan did not use

# A bound over numbered names, as the rules read one (analyze/rules.py _NUM_RANGE, _COUNTED_RANGE).
_BOUND = re.compile(r"(?<![가-힣\d])(\d[\d,.]*|하나|둘|셋|넷|다섯|두|세|네)(?:\s*[가-힣]{1,2}){0,2}?\s*(이상|이하|미만|초과)")
_WORD = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL = re.compile(r"[가-힣]{2,}")
_PARTICLE = re.compile(r"(?<=[가-힣]{2})(?:으로부터|로부터|에서는|에서의|에서|에게|으로|까지|부터|이랑|하고|보다|처럼|마다|"
                       r"은|는|이|가|을|를|의|에|도|만|와|과|랑|로)$")
# A describing clause's last word: a verb form that hangs a condition on the noun after it ("아파트에 사는 가구").
_DESCRIBES = re.compile(r"(?:사는|거주하는|거주한|다니는|일하는|근무하는|종사하는|속한|속하는|해당하는|가진|갖는|있는|없는|아닌|"
                        r"받는|받은|낳은|마친|이용하는|사용하는|쓰는|참여하는|참여한|경험한|응답한|않는|않은|하는|되는|된|한|인)$")
# Words a question is asked with: what to do (추이, 비교, 평균), how to ask (알려줘, 얼마), periods, counting words. A
# word that starts with one of these says nothing about which cell is meant.
_FUNCTION = re.compile(
    r"^(?:알려|보여|말해|가르쳐|궁금|얼마|어느|어디|언제|무엇|어떻|어떤|어때|가장|제일|최고|최저|최대|최소|최댓|최솟|꼴찌"
    r"|추이|변화|변했|변동|흐름|추세|비교|차이|격차|비중|차지|구성비|비율|퍼센트|프로|평균|합계|합산|총합|도합|통틀어|모두|전부"
    r"|전체|더하|더한|더해|합하|합한|합해|합치|합친|합쳐|나누|나눈|나눠|증가|감소|증감|늘어|늘었|줄어|줄었|올랐|오르|내리|내려|떨어"
    r"|달라|바뀌|바뀐|많|적은|적었|적게|높|낮|크게|작은|작았|넘는|넘은|넘었|이상|이하|미만|초과|사이|순위|상위|하위|각각|각자"
    r"|따로|가운데|중에|대비|비해|기준|최근|요즘|근래|현재|당시|올해|금년|작년|재작년|내년|전년|지난|이후|이전|동안|연도|년도"
    r"|해마다|매년|매해|월별|매월|매달|분기|반기|상반기|하반기|시점|기간|통계|현황|자료|정보|수치|데이터|결과|알고|싶어|싶은"
    r"|주세요|줄래|해줘|해주|대해|대한|관련|관한|따르면|그리고|또는|같은|같이|함께|정도|대략|얼마나|몇몇|인지|인가|일까"
    r"|될까|되나|됐|였|이었|있어|있나|있는지|없어|어느정도|합쳐서|중에서|중에는|사이에|동안에|때문|이유|원인|총"
    r"|제외|빼고|빼면|말고|나머지)")
_FUNCTION_EXACT = frozenset({"것", "수", "때", "명", "건", "가구", "개", "곳", "원", "위", "등", "배", "년간", "개월", "년대",
                             "어느", "무슨", "모든", "각", "및", "약", "더", "덜", "총"})


def _table_words(index: TableIndex) -> list[str]:
    """Words the table itself gives a question (its title's and its survey's words, its categories' names, its items'
    names without a counting word): rules._table_words and the survey's name."""
    words = set(rules._table_words(index))
    survey = getattr(index.table.meta, "survey_nm", "") or ""
    words |= {squash(w) for w in re.split(r"[\s,·()/]+", survey) if len(squash(w)) >= 2}
    return sorted(words)


def unexplained_words(question: str, index: TableIndex, covered: list[Span]) -> list[tuple[str, int]]:
    """(word, its place among the question's words) for each content word nothing accounts for: not on a covered
    place, not a word a question is asked with, not a word of the table's own names, not a kind word (S1 reads those),
    not a number. Particles are cut off."""
    table = _table_words(index)
    out = []
    for i, m in enumerate(_WORD.finditer(question)):
        token = m.group(0)
        at = _at(question, m.start())
        if not _free((at, at + len(token)), covered):
            continue
        word = _PARTICLE.sub("", "".join(_HANGUL.findall(token)))
        if len(word) < 2 or word in _FUNCTION_EXACT or _FUNCTION.match(word):
            continue
        if any(pattern.search(token) for pattern in _KIND_WORD.values()):
            continue
        if any(t in word or word in t for t in table):
            continue
        out.append((word, i))
    return out


def unused(question: str, index: TableIndex, plan: Plan, covered: list[Span],
           leftover: list[tuple[str, int]]) -> list[Signal]:
    """S2: what the question says and the plan did not use (see the module's kinds)."""
    out = []
    # "A에서 B를 뺀 값" is a difference the compare plan computes, not a part left out of a whole
    subtracts = plan.type == "compare" and (m := EXCLUDE.search(question)) is not None and m.group(0).startswith(("뺀", "빼면"))
    if (m := EXCLUDE.search(question)) and plan.pattern != "excl" and not subtracts:
        out.append(Signal(code="S2", kind="exclude_unused", grade="suspect", words=(squash(m.group(0)),)))
    bounds = [squash(m.group(0)) for m in _BOUND.finditer(question)
              if _free((_at(question, m.start()), _at(question, m.start()) + len(squash(m.group(0)))), covered)]
    if bounds and rules._number_range(question, index) is None:
        out.append(Signal(code="S2", kind="bound_unused", grade="suspect", words=tuple(dict.fromkeys(bounds))))
    tokens = [m.group(0) for m in _WORD.finditer(question)]
    open_at = {i: word for word, i in leftover}
    said: list[str] = []
    for i, token in enumerate(tokens[:-1]):  # a describing word stands before the noun it describes
        if not _DESCRIBES.search(token):
            continue
        # the clause's own word is unaccounted for ("결혼한 부부"), or its object is ("아파트에 사는 가구")
        if i in open_at or (i - 1 in open_at and _FUNCTION.match(token) is None):
            said += [open_at[j] for j in (i - 1, i) if j in open_at] or [token]
            if i not in open_at:
                said.append(token)
    if said:
        out.append(Signal(code="S2", kind="condition", grade="suspect", words=tuple(dict.fromkeys(said))))
    return out


# ---------------------------------------------------------------- S3: periods

_THIS_OR_NEXT_YEAR = re.compile(r"올해|금년|재작년|내년|이번\s*해")
_YEARS_BEFORE = re.compile(r"(?<!\d)(\d{1,2})\s*년\s*전")
# A year said with two digits ("23년 인구"): not a length of time ("10년 전", "5년간", "20년 넘게"), not an age or a
# rank, not the end of a four-digit year or of a range.
_TWO_DIGIT_YEAR = re.compile(r"(?<![\d~\-.])(?<!최근)(?<!최근\s)(?<!지난)(?<!지난\s)(\d{2})\s*년"
                             r"(?!\s*(?:전|간|동안|째|대|생|차|치|마다|이상|이하|미만|초과|만에|뒤|후|넘|이내|내에|가까이|정도|새|사이|남짓|씩|단위|간격|주기))")


def period_doubts(question: str, parsed: Parsed, plan: Plan, covered: list[Span]) -> list[Signal]:
    """S3: a period the rules read without a base, or one the table lacks."""
    out = []
    p = parsed.periods
    if plan.missing_years:
        out.append(Signal(code="S3", kind="missing_period", grade="failed", words=tuple(plan.missing_years)))
    if plan.dated:  # T3-82: the years said from today were read from a date, and the table holds them
        return out
    relative = [squash(m.group(0)) for m in _THIS_OR_NEXT_YEAR.finditer(question)]
    compared = p.previous or len(p.singles) >= 2 or PREVIOUS_SAME_MONTH.search(question) or PREVIOUS_MONTH.search(question)
    if not compared and (m := PREVIOUS_YEAR.search(question)):
        relative.append(squash(m.group(0)))  # "작년 출생아 수": last year, read as the table's latest period
    if relative:
        out.append(Signal(code="S3", kind="relative_year", grade="suspect", words=tuple(dict.fromkeys(relative))))
    if (m := _YEARS_BEFORE.search(question)) and p.before is None and len(p.singles) < 2:
        out.append(Signal(code="S3", kind="years_before", grade="suspect", words=(squash(m.group(0)),)))
    short = [squash(m.group(0)) for m in _TWO_DIGIT_YEAR.finditer(question)
             if _free((_at(question, m.start()), _at(question, m.start()) + len(squash(m.group(0)))), covered)]
    if short:
        out.append(Signal(code="S3", kind="two_digit_year", grade="suspect", words=tuple(dict.fromkeys(short))))
    return out


# ---------------------------------------------------------------- the grade


def grade_of(signals: list[Signal]) -> Grade:
    if any(s.grade == "failed" for s in signals):
        return "failed"
    return "suspect" if signals else "confirmed"


def grade_plan(question: str, index: TableIndex, plan: Plan) -> Confidence:
    """The confidence of `plan` as an answer to `question` on the table of `index` (one table)."""
    parsed = parse(index, question)
    covered = covered_spans(index, parsed)
    q = squash(question)  # T3-79: the words the plan read a code from beyond the parser's matches (Plan.said)
    covered += [(m.start(), m.end()) for words in plan.said.values() for w in words for m in re.finditer(re.escape(w), q)]
    leftover = unexplained_words(question, index, covered)
    signals = [*default_conflicts(question, index, plan, covered),
               *unused(question, index, plan, covered, leftover),
               *period_doubts(question, parsed, plan, covered)]
    flagged = {w for s in signals for w in s.words}
    return Confidence(grade=grade_of(signals), signals=tuple(signals),
                      unexplained=tuple(dict.fromkeys(w for w, _ in leftover if w not in flagged)))


# ---------------------------------------------------------------- what a suspect plan says (T1-34 P1-b)

_KIND_NAME = {"region": "지역", "sex": "성별", "age": "연령"}
_DIGIT = re.compile(r"\d")


def _said(words: tuple[str, ...], digits: bool = False) -> str:
    """The signal's words in quotes; a word with a digit is left out unless `digits` (a caveat names no number)."""
    return ", ".join(f"'{w}'" for w in words if digits or not _DIGIT.search(w))


def doubt_texts(graded: Confidence) -> list[str]:
    """One sentence of care per signal of a suspect plan, for the answer's '참고:' lines (a Caveat's text).

    The sentences name no number (StatAnswer refuses a caveat that does): a word or a category name with a digit is
    left out, so "20대" is said as "질문의 연령 조건". missing_period is not said here: the rules' own note on missing
    years already is (compose/caveats.py)."""
    out = []
    for s in graded.signals:
        said = _said(s.words)
        quoted = f"({said})" if said else ""
        axis = s.axis if s.axis and not _DIGIT.search(s.axis) else None
        if s.code == "S1":
            kind, _, what = s.kind.partition("_")
            name = _KIND_NAME.get(kind, "분류")
            if what == "absent":
                out.append(f"이 표에는 {name} 구분이 없어 질문의 {name} 조건{quoted}은 반영하지 못했습니다.")
            elif what == "defaulted":
                out.append(f"질문의 {name} 조건{quoted}을 표의 분류에서 찾지 못해 {axis or name} 전체 기준으로 답했습니다.")
            else:
                out.append(f"질문의 {name} 조건{quoted} 가운데 표의 분류에서 찾지 못한 것은 반영하지 못했습니다.")
        elif s.kind == "exclude_unused":
            out.append(f"질문의 제외 조건{quoted}은 반영하지 못했습니다.")
        elif s.kind == "bound_unused":
            out.append("질문의 범위 조건은 반영하지 못했습니다.")
        elif s.kind == "condition":
            out.append(f"질문의 조건{quoted}은 표의 분류에서 찾지 못해 반영하지 못했습니다.")
        elif s.kind == "relative_year":
            out.append(f"질문의 상대 시점{quoted}은 표의 가장 최근 시점으로 읽었습니다.")
        elif s.kind == "years_before":
            out.append("질문의 상대 시점은 기준 연도를 정하지 못해 다르게 읽혔을 수 있습니다.")
        elif s.kind == "two_digit_year":
            out.append("두 자리로 쓴 연도는 다르게 읽혔을 수 있습니다.")
    return [t for t in dict.fromkeys(out) if not _DIGIT.search(t)]


def hints(graded: Confidence) -> list[str]:
    """What the rules could not read, said to the model that writes its own plan (analyze/write.py user_prompt): the
    S1 and S2 signals only. A period in doubt (S3) is not a hint: the model has no date to count from either."""
    out = []
    for s in graded.signals:
        said = _said(s.words, digits=True)
        if not said or s.code not in ("S1", "S2"):
            continue
        if s.code == "S1":
            kind, _, what = s.kind.partition("_")
            name = _KIND_NAME.get(kind, "분류")
            if what == "absent":
                out.append(f"{said}: {name} 조건. 이 표에는 {name} 분류가 따로 없습니다. 항목이나 다른 분류의 이름에 있으면 그것을 고릅니다.")
            else:
                out.append(f"{said}: {name} 조건." + (f" 분류 '{s.axis}'에서 맞는 코드를 고릅니다." if s.axis else ""))
        elif s.kind == "exclude_unused":
            out.append(f"{said}: 제외 조건. 제외할 것을 뺀 나머지를 계산합니다.")
        elif s.kind == "bound_unused":
            out.append(f"{said}: 범위 조건. 범위에 드는 코드를 모두 고릅니다.")
        else:
            out.append(f"{said}: 질문의 조건. 맞는 항목이나 분류 코드가 있으면 고릅니다.")
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- what no signal covers (T1-36, policy "model_wide")

# A difference asked in words ("차이", "격차", "얼마나 더", "몇 명 더 많은").
DIFF_ASKED = re.compile(r"차이|격차|얼마나\s*더|몇\s*\S{0,6}\s*더\s*(?:많|적|높|낮|크|작|길|짧)")


# T3-87 (PlanPolicy.ask_kind "full"): the calculations that give a percent, and the units of values that are rates already
PERCENT_FNS = frozenset({"share", "per", "index", "pct_change", "cagr", "pp_diff"})
_RATE_UNIT = re.compile(r"%|퍼센트|‰|퍼밀|당|/")
RATE_HINT = "질문이 비율을 묻는데"


def _steps(built) -> list:
    """The blocks of a Built's plan, those inside a map too."""
    steps = list(getattr(getattr(built, "plan", None), "steps", None) or [])
    return steps + [b for s in steps for b in (getattr(s, "body", None) or [])]


def _rate_words(question: str, index: TableIndex, plan: Plan) -> list[str]:
    """The words of a share or a rate the question asks with (SHARE_ASKED): not in a name it says (a label, the survey's or
    the table's, a category's, an item's), not a bound said with a number ("10% 이상")."""
    q = squash(question)
    covered = covered_spans(index, parse(index, question))
    said = getattr(plan, "said", None) or {}  # T3-130: a model's plan (the rate gate reads it) may hold none
    covered += [(m.start(), m.end()) for words in said.values() for w in words for m in re.finditer(re.escape(w), q)]
    table = _table_words(index)
    out = []
    for m in SHARE_ASKED.finditer(question):
        word, at = squash(m.group(0)), _at(question, m.start())
        if not _free((at, at + len(word)), covered) or any(word in t for t in table) or re.search(r"\d\s*$", question[:m.start()]):
            continue
        if re.match(r"[그젝]", question[m.end():]):  # 몇 프로그램, 몇 프로젝트
            continue
        out.append(word)
    return out


def _units_read(index: TableIndex, built) -> list[str]:
    """The known units of the cells the blocks read (index.measure_of, of the item first), each once."""
    refs = list(dict.fromkeys(ref for s in _steps(built) for ref in (getattr(s, "cells", None) or [])))
    out = []
    for cell in store_of(index.table).by_refs(refs).values() if refs else ():
        measures = (index.measure_of(name, index.axis_of(cell, name)) for name in index.axes)
        out += [unit for unit in [next((m[0] for m in measures if m and m[0]), None)] if unit]
    return list(dict.fromkeys(out))


def rate_hint(question: str, index: TableIndex, plan: Plan, built) -> str | None:
    """T3-87: what the model's plan is told when the question asks a rate (_rate_words) of values in a known unit that is no
    rate (no %, nor per so many) and the plan of the rules, or of the fill, computes none (PERCENT_FNS; a multiple answers
    "비율", not a percent). None otherwise, and for a ranking."""
    steps = _steps(built)
    if not steps or plan.type == "extreme" or any(getattr(s, "op", None) == "rank" for s in steps):
        return None
    asked = _rate_words(question, index, plan)
    fns = {s.fn for s in steps if getattr(s, "op", None) == "combine"}
    if not asked or fns & PERCENT_FNS or ("ratio" in fns and set(asked) == {"비율"}):
        return None
    units = _units_read(index, built)
    if not units or any(_RATE_UNIT.search(u) for u in units):
        return None
    return (f"{RATE_HINT} 값의 단위는 {', '.join(units)}이고 %를 내는 계산이 없습니다. 무엇에 대한 비율인지 질문에서 읽어 전체에 대한 "
            "비중은 share(부분 칸들 / 전체 칸 하나), 다른 값에 대한 %는 index, 증감률은 pct_change로 계산해 show에 넣습니다.")


def open_hints(question: str, index: TableIndex, plan: Plan, graded: Confidence, built=None, *, wide: bool = True,
               rate: bool = False) -> list[str]:
    """What the model's plan is asked to look at when no signal fired but the rules' plan may still be short (wide: the
    first two, PlanPolicy.confidence "model_wide"; rate: the last, T3-87 PlanPolicy.ask_kind "full"):

    - words of the question nothing accounts for (graded.unexplained) while the plan left a category at its total: the
      words may be a condition on that category said in other words than its labels;
    - a difference the question asks (DIFF_ASKED, not a word of the table's own names) that the rules' blocks do not
      compute (built: the rules' Built; no combine step in its plan);
    - a rate the question asks that the rules' blocks do not give (rate_hint).
    None knows a table or a question by name. The model may still answer that no code fits (it then leaves the total)."""
    out = []
    left = [n for n in index.axes if n != ITEM_AXIS and not _named(plan, n)]
    if wide and graded.unexplained and left:
        said = ", ".join(f"'{w}'" for w in graded.unexplained)
        out.append(f"{said}: 규칙이 읽지 못한 말. 전체로 둔 분류({', '.join(left)})나 항목에 뜻이 맞는 코드가 있으면 고릅니다. "
                   "뜻이 맞는 코드가 없으면 전체로 둡니다.")
    if wide and built is not None and not any(getattr(s, "op", None) == "combine" for s in _steps(built)):
        table = _table_words(index)
        asked = [squash(m.group(0)) for m in DIFF_ASKED.finditer(question)]
        if any(not any(w in t for t in table) for w in asked):
            out.append("질문이 차이를 묻습니다. 비교할 값들을 읽고 그 차이를 combine으로 계산해 show에 넣습니다(단위가 %인 값은 pp_diff).")
    if rate and (hint := rate_hint(question, index, plan, built)) is not None:
        out.append(hint)
    return out


__all__ = ["DIFF_ASKED", "KINDS", "PERCENT_FNS", "RATE_HINT", "axis_kinds", "covered_spans", "default_conflicts", "doubt_texts", "grade_of", "grade_plan", "hints", "open_hints",
           "period_doubts", "rate_hint", "unexplained_words", "unused"]
