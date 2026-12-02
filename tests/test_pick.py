"""T3-83, T3-86 (analyze/pick.py): the question's words the rules could not read, paired with names of the table.

The tables are made up (가상 데이터), held in memory, and the model is a mock. What must hold whatever the model says:
what the rules settled is not changed, a name on the other side of a negation is not written, one of several values is
not taken for all of them, a reply of the wrong form leaves the plan as it was after one call, and a word without a
pair stays among the unread ones.
"""

from __future__ import annotations

from itertools import product

import pytest

from kosis_chat.analyze import confidence, pick, rules
from kosis_chat.analyze.schemas import Confidence, Plan, Signal
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_TIMEOUT, LLMResult, MockClient
from kosis_chat.prepare.index import index_of
from kosis_chat.prepare.schemas import Cell, TableInput, TableMeta
from kosis_chat.schemas.resources import LLMKeyMissing


def labels(*names):
    return tuple((f"{i:02d}", name) for i, name in enumerate(names))


JOB = ("직업별", labels("합계", "의복제조공,재봉공,가구내장공", "요리사", "배관공", "수의사", "기타 기능원"))
TRADE = ("희망직종별", labels("합계", "재봉공", "요리사", "수의사"))
SEARCH = ("활동상태별", labels("합계", "일하였음", "일자리를 찾아보았음", "일자리를 찾아보지 않았음", "쉬었음"))
EXPORT = ("수출액규모별", labels("합계", "1백만 미만", "1백만 이상", "수출액 없음"))
CERT = ("인증유무별", labels("계", "있음", "없음"))
WED = ("혼인상태별", labels("계", "미혼", "유배우", "사별"))
EMPLOYED = ("고용형태별", labels("계", "임금근로자", "비임금근로자"))
REGION = ("시도별", labels("전국", "서울특별시", "부산광역시", "강원도"))
AGE = ("연령별", labels("계", "20 - 24세", "25 - 29세", "30 - 34세"))
MOVE = ("이동규모별", labels("계", "1인 이동", "2인 이동", "3인 이상 이동"))
STAY = ("체류자격별", labels("합계", "유학", "방문취업", "영주"))
CRAFTS = ("업종별", labels("전체", *(f"가상업종{chr(0xAC00 + 28 * i)}" for i in range(64)), "조각공", "목각공"))
ITEM = (("T1", "응답자 수"),)
MOVES = (("A1", "등록 건수"), ("A2", "전출 건수"), ("A3", "전입 건수"))


def table(*axes, items=ITEM, units=None):
    """A table in memory: a cell per item, label of every category and year."""
    names = [n for n, _ in axes]
    cells = []
    for year, (item, name), *row in product(("2030", "2031"), items, *(ls for _, ls in axes)):
        value = float(100 + len(cells))
        cells.append(Cell(
            name, {n: label for n, (_, label) in zip(names, row)}, year, str(value), (units or {}).get(item, "명"),
            "|".join((item, *(code for code, _ in row), year)), {n: code for n, (code, _) in zip(names, row)}, item,
            "ok", value, value, "ok"))
    meta = TableMeta("FAKE83", "가상 조사표", "가상 조사", "가상 기관", "Y", "https://example.invalid/t", "2031-01-01",
                     "parquet", "0")
    return TableInput(meta, tuple(cells))


def asked(question, *axes, **kw):
    """(table, index, the rules' plan with what they could not place, the words left over) of a question."""
    t = table(*axes, **kw)
    index = index_of(t)
    plan = rules.rule_plan(question, index)
    try:
        rules.build_plan(plan, index, t)
    except rules.Unresolved as exc:
        plan = plan.model_copy(update={"unresolved": exc.what})
    return t, index, plan, pick.leftover_of(confidence.grade_plan(question, index, plan), index, plan)


def found(question, *axes, **kw):
    _, index, plan, left = asked(question, *axes, **kw)
    return pick.candidates(question, index, plan, left)


def picked(question, *axes, reply="{}", **kw):
    """pick_values with one reply: text, or a dict of word -> the name offered it is paired with ("": 0)."""
    t, index, plan, left = asked(question, *axes, **kw)
    if isinstance(reply, dict):
        offered = pick.candidates(question, index, plan, left)
        sections = {key: section for key, section in offered.items() if key not in pick.sure(offered)}
        numbers = {choice.label: n for n, (_, choice) in pick.numbered(sections).items()}
        reply = "{" + ", ".join(f'"{w}": {numbers[name] if name else 0}' for w, name in reply.items()) + "}"
    client = MockClient([reply])
    before = plan.model_dump()
    out = pick.pick_values(question, index, plan, left, ModelAccess(lambda: client, lambda: "mock"))
    assert plan.model_dump() == before  # the plan given is never changed
    if out.route == "picked":
        rules.build_plan(out.plan, index, t)  # it can be computed
    return out, client


def chosen(out):
    return {p.axis: (p.label, p.by) for p in out.picked}


def unread(out):
    return [w for s in out.signals for w in s.words]


NOTHING = Confidence(grade="confirmed")

# ---------------------------------------------------------------- stems and negation


@pytest.mark.parametrize("a, b", [
    ("찾아본", "찾아보았음"), ("찾아보지", "찾아봤음"), ("재봉사는", "재봉공"), ("경험한", "경험하였음"), ("참여하는", "참여함"),
])
def test_forms_of_one_word_share_a_root(a, b):
    assert pick.root(a) == pick.root(b) != ""


@pytest.mark.parametrize("text, negated", [
    ("일자리를 찾아보지 않은 사람", ["찾아보지"]), ("일자리를 안 찾은 사람", ["찾은"]), ("수출을 전혀 안 한 곳", ["수출을", "한"]),
    ("인증이 없는 곳", ["인증이"]), ("참여하지 못한 사람", ["참여하지"]), ("성별에 상관없이", []), ("수출을 한 곳", []),
    ("재봉사가 아닌 사람", ["재봉사가"]),
])
def test_what_a_text_negates(text, negated):
    assert [t.text for t in pick._tokens(text) if t.negated] == negated


@pytest.mark.parametrize("said, label, agrees", [
    ("임금근로자는 몇 명?", "비임금근로자", False), ("비임금근로자는 몇 명?", "임금근로자", False),
    ("임금근로자는 몇 명?", "임금근로자", True), ("미혼인 사람은 몇 명?", "미혼", True), ("결혼을 안 한 사람은?", "미혼", True),
])
def test_a_negating_prefix_is_read_beside_the_word_it_negates(said, label, agrees):
    assert pick._agrees(said, label, (), False) is agrees


# ---------------------------------------------------------------- words that are no condition

SEX = ("성별", labels("계", "남자", "여자"))
PAIR = (("T1", "남편"), ("T2", "아내"))
BOTH_UNITS = {"items": (("T1", "등록"), ("T2", "요금")), "units": {"T1": "건", "T2": "천원"}}


def left_over(question, *axes, **kw):
    return asked(question, *axes, **kw)[3]


@pytest.mark.parametrize("question, axes, kw, left", [
    # a counting word of the one unit, or a part of every item the plan may read
    ("2031년 남편과 아내 건수 비교", (REGION,), {"items": PAIR, "units": {"T1": "건", "T2": "건"}}, []),
    ("2031년 남편과 아내 명수 비교", (REGION,), {"items": PAIR, "units": {"T1": "천명", "T2": "천명"}}, []),
    ("2031년 남편과 아내 건수 비교", (REGION,), {"items": PAIR, "units": {"T1": "명", "T2": "명"}}, ["건수"]),  # of no unit here
    ("2031년 서울 건수는 얼마야?", (REGION,), BOTH_UNITS, ["건수"]),  # tells the items apart
    ("2031년 서울 등록 건수는 얼마야?", (REGION,), BOTH_UNITS, []),  # the unit of the item the plan names
    ("2031년 나간 건수는 얼마야?", (REGION,), {"items": MOVES}, ["나간"]),  # every item says 건수
    # both sexes in one word
    ("2031년 남녀 비교", (REGION, SEX), {}, []),
    ("2031년 남편과 아내 남녀 비교", (REGION,), {"items": PAIR}, ["남녀"]),  # a table with no category of them
    # what is left of a period that is read
    ("서울 2030년부터 2031년까지 추이", (REGION,), {}, []),
    ("서울 2031년은 2030년보다 얼마나 늘었어?", (REGION,), {}, []), ("2030년이랑 2031년 서울 비교", (REGION,), {}, []),
])
def test_a_word_for_what_the_plan_reads_is_not_left_over(question, axes, kw, left):
    assert left_over(question, *axes, **kw) == left


@pytest.mark.parametrize("question, words", [
    ("2031년 대구 남편과 아내 건수 비교", ["대구"]), ("2031년 수도권 남편과 아내 건수 비교", ["수도권"]),
    ("2031년 남편과 아내 이혼 건수 비교", ["이혼"]), ("2031년 초혼 남편과 아내 비교", ["초혼"]),
])
def test_a_condition_the_rules_could_not_read_is_left_over(question, words):
    assert left_over(question, REGION, items=PAIR, units={"T1": "건", "T2": "건"}) == words


def test_without_the_plan_every_word_is_left_over():
    _, index, plan, left = asked("2031년 남편과 아내 건수 비교", REGION, items=PAIR, units={"T1": "건", "T2": "건"})
    assert left == [] and pick.leftover_of(confidence.grade_plan(plan.question, index, plan)) == ["건수"]


# ---------------------------------------------------------------- what is offered


def test_a_small_category_offers_every_label_but_its_total_closest_first():
    got = found("2031년 배관을 고치는 사람은 몇 명이야?", JOB)["직업별"]
    assert got.choices[0].label == "배관공" and len(got.choices) == 5 and got.left == 0
    assert "합계" not in [c.label for c in got.choices]


def test_a_long_category_offers_only_the_labels_that_share_something():
    got = found("2031년 목각하는 사람은 몇 명이야?", CRAFTS)["업종별"]
    assert [c.label for c in got.choices] == ["목각공"] and got.left == 65
    assert found("2031년 도예가는 몇 명이야?", CRAFTS) == {}  # nothing close: no arbitrary list


def test_a_long_list_of_close_labels_is_cut():
    many = ("업종별", labels("전체", *(f"재봉{chr(0xAC00 + 28 * i)}공" for i in range(25)), *(f"가상{i}" for i in range(40))))
    got = found("2031년 재봉사는 몇 명이야?", many)["업종별"]
    assert len(got.choices) == pick.LIMIT and got.left == 65 - pick.LIMIT
    assert pick.sure({"업종별": got}) == {}


@pytest.mark.parametrize("question, words", [
    ("2031년 재봉사의 비중은?", ["재봉사"]),  # a share
    ("2031년 재봉사의 비중이 가장 큰 시도는?", ["재봉사"]),  # a ranking of shares
    ("2031년 요리사를 제외한 재봉사는 몇 명이야?", ["요리사를 제외한", "재봉사"]),  # a part left out
    ("2031년 요리사는 몇 명이야?", []),  # nothing left over: the rules read it
    ("2031년 응답자가 가장 많은 시도는?", []),
])
def test_a_question_that_is_not_touched_keeps_its_unread_words(question, words):
    assert found(question, JOB, REGION) == {}
    out, client = picked(question, JOB, REGION, reply='{"재봉사": 1}')
    assert out.route == "kept" and not client.calls and unread(out) == words
    assert (out.meta == {}) == (not words)


def test_only_categories_left_at_their_total_are_offered():
    question = "2031년 재봉사는 몇 명이야?"
    _, index, plan, _ = asked(question, JOB, CERT)
    settled = plan.model_copy(update={"codes": {"직업별": ["02"]}})
    assert pick.open_axes(settled, index) == {"인증유무별": "00"}
    assert "직업별" not in pick.candidates(question, index, settled, ["재봉사"])


def test_items_with_a_total_are_values_measured_as_it_is():
    items = (("T0", "응답자_계"), ("T1", "재봉공"), ("T2", "재봉공 비율"))
    _, index, plan, _ = asked("2031년 재봉사는 몇 명이야?", CERT, items=items, units={"T2": "%"})
    plan = plan.model_copy(update={"codes": {}, "unresolved": []})
    got = pick.candidates(plan.question, index, plan, ["재봉사"])["항목"]
    assert got.kind == "value" and [c.label for c in got.choices] == ["재봉공"]


def test_a_place_is_offered_only_by_a_name_it_shares():
    assert "시도별" not in found("2031년 수도권 사람은 몇 명이야?", REGION, CERT)


# ---------------------------------------------------------------- sure: decided by code


@pytest.mark.parametrize("question, axes, axis, label", [
    ("2031년 재봉사는 몇 명이야?", (JOB, CERT), "직업별", "의복제조공,재봉공,가구내장공"),
    ("2031년 일자리를 찾아본 사람은 몇 명이야?", (SEARCH,), "활동상태별", "일자리를 찾아보았음"),
    ("2031년 일자리를 찾아보지 않은 사람은 몇 명이야?", (SEARCH,), "활동상태별", "일자리를 찾아보지 않았음"),
    ("2031년 목각사는 몇 명이야?", (CRAFTS,), "업종별", "목각공"),
    ("2031년 재봉사가 가장 많은 시도는?", (JOB, REGION), "직업별", "의복제조공,재봉공,가구내장공"),
])
def test_one_label_of_the_same_root_needs_no_model(question, axes, axis, label):
    out, client = picked(question, *axes)
    assert chosen(out) == {axis: (label, "code")} and not client.calls and out.calls == [] and out.signals == ()
    # the words it was read from are accounted for, so the new plan is not doubted for them
    assert confidence.grade_plan(question, index_of(table(*axes)), out.plan).grade == "confirmed"


@pytest.mark.parametrize("question, axes", [
    ("2031년 배관을 고치는 사람은 몇 명이야?", (JOB,)),  # a root with a suffix beside one without
    ("2031년 재봉사는 몇 명이야?", (JOB, TRADE)),  # two categories
    ("2031년 재봉사와 목수는 몇 명이야?", (JOB,)),  # said beside another word
    ("2031년 재봉사가 아닌 사람은 몇 명이야?", (JOB,)),  # negated
    ("2031년 수출을 전혀 안 한 곳은 몇 곳이야?", (EXPORT,)),  # a part of a word
])
def test_what_code_alone_does_not_decide(question, axes):
    assert pick.sure(found(question, *axes)) == {}


def test_a_label_that_says_more_is_not_sure():
    longer = ("직업별", labels("합계", "재봉공 10년 경력", "요리사", "기타 목각공"))
    assert pick.sure(found("2031년 재봉사는 몇 명이야?", longer)) == {}
    assert pick.sure(found("2031년 목각사는 몇 명이야?", longer)) == {}  # what is left over


# ---------------------------------------------------------------- values the model chose, checked


def test_the_model_pairs_a_word_with_a_number_once_with_a_short_reply():
    out, client = picked("2031년 수출을 전혀 안 한 곳은 몇 곳이야?", EXPORT, reply={"수출을 전혀 안 한": "수출액 없음"})
    assert chosen(out) == {"수출액규모별": ("수출액 없음", "model")} and out.signals == ()
    (system, user), = client.calls
    assert system == pick.SYSTEM_PROMPT and "1=수출액 없음" in user and "'수출을 전혀 안 한'" in user
    assert out.calls[0].name == pick.SPAN and out.calls[0].attributes["picked"] == 1


@pytest.mark.parametrize("question, axes, reply", [
    ("2031년 수출을 전혀 안 한 곳은 몇 곳이야?", (EXPORT,), {"수출을 전혀 안 한": "1백만 미만"}),
    ("2031년 인증을 안 받은 사람은 몇 명이야?", (CERT,), {"안 받은": "있음"}),
    ("2031년 재봉사가 아닌 사람은 몇 명이야?", (JOB,), {"재봉사가 아닌": "요리사"}),
    ("2031년 결혼을 안 한 사람은 몇 명이야?", (WED,), {"결혼을 안 한": "유배우"}),
])
def test_a_label_on_the_other_side_of_a_negation_is_refused(question, axes, reply):
    out, _ = picked(question, *axes, reply=reply)
    assert out.route == "kept" and list(out.refused.values()) == ["negation"] and unread(out) == list(reply)
    assert pick.doubts(out, NOTHING) == [f"질문의 조건('{next(iter(reply))}')은 표의 분류에서 찾지 못해 반영하지 못했습니다."]


def test_a_bare_pair_of_yes_and_no():
    out, _ = picked("2031년 인증을 안 받은 사람은 몇 명이야?", CERT, reply={"안 받은": "없음"})
    assert chosen(out) == {"인증유무별": ("없음", "model")}


def test_several_categories_are_paired_together():
    out, client = picked("2031년 인증을 안 받은 재봉사는 몇 명이야?", JOB, CERT, reply={"안 받은": "없음"})
    assert chosen(out) == {"직업별": ("의복제조공,재봉공,가구내장공", "code"), "인증유무별": ("없음", "model")}
    assert "직업별" not in client.calls[0][1].split("[값]")[1]  # what code decided is not asked


def test_a_word_every_label_shares_decides_nothing_but_another_word_may():
    out, _ = picked("2031년 봉급 받는 근로자는 몇 명이야?", EMPLOYED, reply={"봉급": "임금근로자", "받는": "임금근로자"})
    assert chosen(out) == {"고용형태별": ("임금근로자", "model")} and out.signals == ()  # the label says 근로자 too
    out, _ = picked("2031년 근로자는 몇 명이야?", EMPLOYED, reply={"근로자": "임금근로자"})
    assert out.route == "kept" and out.refused == {"고용형태별": "common"}


@pytest.mark.parametrize("question, axes, reply, reason", [
    ("2031년 재봉사와 목수를 합치면 몇 명이야?", (JOB,), {"재봉사": "의복제조공,재봉공,가구내장공"}, "several"),
    ("2031년 미장이와 목수를 합치면 몇 명이야?", (JOB,), {"목수": "기타 기능원"}, "several"),
    ("2031년 석공 목수 인원은 몇 명이야?", (JOB,), {"석공": "요리사", "목수": "기타 기능원"}, "several"),
    ("2031년 청년은 몇 명이야?", (AGE,), {"청년": "20 - 24세"}, "range"),
    ("2031년 재봉사는 몇 명이야?", (("직업별", labels("합계", "재봉공장 직원", "재봉공방 직원", "요리사", "수의사", "배관공")),),
     {"재봉사": "재봉공장 직원"}, "several"),
    ("2031년 배관을 고치는 사람은 몇 명이야?", (JOB, SEARCH), {"배관": "쉬었음"}, "elsewhere"),
])
def test_a_value_that_does_not_stand(question, axes, reply, reason):
    out, client = picked(question, *axes, reply=reply)
    assert out.route == "kept" and list(out.refused.values()) == [reason] and len(client.calls) == 1
    assert set(reply) <= set(unread(out))


def test_a_word_of_two_categories_is_the_one_the_model_says():
    question = "2031년 재봉사는 몇 명이야?"
    out, _ = picked(question, JOB, TRADE, reply={"재봉사": "재봉공"})
    assert chosen(out) == {"희망직종별": ("재봉공", "model")}


def test_apply_changes_nothing_the_rules_settled():
    question = "2031년 재봉사는 몇 명이야?"
    _, index, plan, left = asked(question, JOB, CERT)
    settled = plan.model_copy(update={"codes": {"직업별": ["02"]}})
    pairs = [pick.Pair(key=k, code=c, words=("재봉사",)) for k, c in
             (("직업별", "01"), ("없는 분류", "01"), ("인증유무별", "77"), (pick.RANK_KEY, "직업별"), ("항목", "T1"))]
    done = pick.apply(settled, pairs, index, left)
    assert done.plan is settled and done.picked == () and done.sentence is None
    assert done.refused == {"직업별": "fixed", "없는 분류": "unknown", "인증유무별": "unknown", pick.RANK_KEY: "fixed",
                            "항목": "fixed"}


# ---------------------------------------------------------------- what is ranked


@pytest.mark.parametrize("question, axes, word, over", [
    ("2031년 이동 규모가 가장 큰 것은?", (REGION, MOVE), "이동 규모", "이동규모별"),  # the category's own words
    ("2031년 어떤 비자로 온 사람이 가장 많아?", (REGION, STAY), "비자", "체류자격별"),  # other words for it
    ("2031년 가장 많은 비자는 뭐야?", (REGION, MOVE, STAY), "비자", "체류자격별"),
    ("2031년 비자는 무엇이 가장 많아?", (REGION, STAY), "비자", "체류자격별"),
])
def test_the_ranked_category_is_changed_to_the_one_the_question_says(question, axes, word, over):
    _, _, plan, _ = asked(question, *axes)
    assert plan.over == "시도별"
    out, client = picked(question, *axes, reply={word: over})
    assert out.plan.over == over and out.plan.codes == plan.codes and out.plan.candidates == []
    assert [(p.kind, p.axis) for p in out.picked] == [("rank", over)] and len(client.calls) == 1
    assert out.left_open == ()
    out, _ = picked(question, *axes, reply={pick.RANK_KEY: over})  # no word stands for it: the rules' choice is not changed
    assert out.route == "kept" and out.refused == {pick.RANK_KEY: "unsupported"} and out.left_open == (pick.RANK_KEY,)


def test_a_ranking_open_for_a_word_that_is_a_value_is_settled():
    question = "2031년 재봉사가 가장 많은 것은?"
    _, index, plan, left = asked(question, TRADE, REGION, STAY)
    assert pick.rank_axes(question, index, plan, left)  # 재봉사 may name another category
    out, _ = picked(question, TRADE, REGION, STAY)
    assert chosen(out) == {"희망직종별": ("재봉공", "code")} and out.plan.over == plan.over and out.left_open == ()


@pytest.mark.parametrize("question", [
    "2031년 응답자가 가장 많은 곳은?", "2031년 응답자가 가장 많은 시도는?", "2031년 응답자가 가장 많은 해는?",
    "2031년 응답자가 가장 많은 체류 자격은?", "2031년 유학과 영주 중 가장 많은 것은?",
])
def test_a_settled_ranking_is_not_asked(question):
    _, index, plan, left = asked(question, REGION, STAY)
    assert pick.rank_axes(question, index, plan, left) == []
    assert pick.RANK_KEY not in pick.candidates(question, index, plan, left)


def test_a_ranking_over_nothing_is_open():
    question = "2031년 비자는 무엇이 가장 많아?"
    _, index, plan, _ = asked(question, REGION, STAY)
    plan = plan.model_copy(update={"over": None, "unresolved": ["over"]})
    assert pick.rank_axes(question, index, plan) == ["시도별", "체류자격별"]
    done = pick.apply(plan, [pick.Pair(key=pick.RANK_KEY, code="체류자격별")], index, ["비자"])
    assert done.plan.over == "체류자격별" and done.plan.unresolved == [] and unread(done) == ["비자"]


def test_a_value_and_the_ranked_category_at_once():
    question = "2031년 배관을 고치는 사람이 가장 많은 비자는?"
    out, _ = picked(question, REGION, JOB, STAY, reply={"배관": "배관공", "비자": "체류자격별", "고치": ""})
    assert out.plan.over == "체류자격별" and out.plan.codes == {"직업별": ["03"]} and unread(out) == ["고치"]


@pytest.mark.parametrize("reply, refused", [
    ({"비자": "방문취업"}, {"체류자격별": "elsewhere"}),  # what is ranked is no value
    ({"배관": "체류자격별"}, {pick.RANK_KEY: "elsewhere"}),  # a condition's word is nothing ranked
    ({"비자": "직업별", "배관": "배관공"}, {"직업별": "fixed"}),  # a value of the category that is ranked
    ({"비자": "체류자격별", pick.RANK_KEY: "직업별"}, {pick.RANK_KEY: "several"}),
])
def test_a_ranking_pair_that_does_not_stand(reply, refused):
    out, _ = picked("2031년 배관을 고치는 사람이 가장 많은 비자는?", REGION, JOB, STAY, reply=reply)
    assert out.refused == refused and "배관" in unread(out)
    assert out.plan.over in ("시도별", "직업별") and "체류자격별" not in out.plan.codes


def test_a_word_two_categories_share_ranks_neither():
    sizes = (REGION, ("이동규모별", labels("계", "가", "나")), ("기업규모별", labels("계", "다", "라")))
    out, _ = picked("2031년 규모가 가장 큰 것은?", *sizes, reply={"규모": "이동규모별"})
    assert out.route == "kept" and out.refused == {pick.RANK_KEY: "several"} and out.left_open == (pick.RANK_KEY,)


def test_a_ranking_left_open_is_said():
    out, _ = picked("2031년 가장 많은 비자는 뭐야?", REGION, STAY, reply={"비자": ""})
    assert out.route == "kept" and out.left_open == (pick.RANK_KEY,) and unread(out) == ["비자"]


# ---------------------------------------------------------------- items


@pytest.mark.parametrize("reply, words", [({"나간": "전출 건수"}, []), ({"항목": "전출 건수"}, ["나간"])])
def test_an_item_left_open_is_chosen(reply, words):
    question = "2031년 다른 데로 나간 건수는 얼마야?"
    assert asked(question, REGION, items=MOVES)[2].unresolved == ["항목"]
    out, client = picked(question, REGION, reply=reply, items=MOVES)
    assert out.plan.codes["항목"] == ["A2"] and out.plan.unresolved == [] and len(client.calls) == 1
    assert unread(out) == words  # the item says 건수 itself


def test_an_item_the_rules_read_is_not_asked():
    assert found("2031년 전출 건수는 얼마야?", REGION, items=MOVES) == {}


@pytest.mark.parametrize("question, reply, reason", [
    ("2031년 나가지 않은 건수는 얼마야?", {"나가지 않은": "전출 건수"}, "negation"),
    ("2031년 나간 것 들어온 것은 얼마야?", {"나간": "전출 건수", "들어온": "전입 건수"}, "several"),
])
def test_an_item_that_does_not_stand(question, reply, reason):
    out, _ = picked(question, REGION, reply=reply, items=MOVES)
    assert out.route == "kept" and out.refused == {"항목": reason} and out.left_open == ("항목",)


def test_items_the_rules_narrowed_are_the_only_ones_offered():
    question = "2031년 건수는 얼마야?"
    _, index, plan, _ = asked(question, REGION, items=MOVES)
    plan = plan.model_copy(update={"codes": {"항목": ["A2", "A3"]}, "unresolved": ["항목: 2개 중 하나"]})
    assert pick.open_items(plan, index) == ["A2", "A3"]
    assert pick.open_items(plan.model_copy(update={"unresolved": []}), index) == []  # two items to compare


def test_an_item_and_the_ranked_category_at_once():
    out, _ = picked("2031년 나간 건수가 가장 많은 비자는?", REGION, STAY, items=MOVES,
                    reply={"나간": "전출 건수", "비자": "체류자격별"})
    assert out.plan.codes == {"항목": ["A2"]} and out.plan.over == "체류자격별" and out.signals == ()


# ---------------------------------------------------------------- the question in the table's names


@pytest.mark.parametrize("question, axes, reply, sentence", [
    ("2031년 재봉사는 몇 명이야?", (TRADE,), {}, "2031년 재봉공는 몇 명이야?"),
    ("2031년 일자리를 찾아본 사람은 몇 명이야?", (SEARCH,), {}, "2031년 일자리를 찾아보았음 사람은 몇 명이야?"),
    ("2031년 일자리를 찾아보지 않은 사람은 몇 명이야?", (SEARCH,), {}, "2031년 일자리를 찾아보지 않았음 사람은 몇 명이야?"),
    ("2031년 수출을 전혀 안 한 곳은 몇 곳이야?", (EXPORT,), {"수출을 전혀 안 한": "수출액 없음"},
     "2031년 수출액 없음 곳은 몇 곳이야?"),
    ("2031년 어떤 비자로 온 사람이 가장 많아?", (REGION, STAY), {"비자": "체류자격별"},
     "2031년 어떤 체류자격별로 온 사람이 가장 많아?"),
    ("2031년 배관을 고치는 사람이 가장 많은 비자는?", (REGION, JOB, STAY), {"배관": "배관공", "비자": "체류자격별"},
     "2031년 배관공을 고치는 사람이 가장 많은 체류자격별는?"),
])
def test_the_sentence_is_read_by_the_rules_as_the_pairs_say(question, axes, reply, sentence):
    out, _ = picked(question, *axes, reply=reply or "{}")
    index = index_of(table(*axes))
    assert out.sentence == sentence == pick.rewrite(question, out.picked, index)
    again = pick.reread(out, rules.rule_plan(sentence, index))
    assert again is not None and again.codes == out.plan.codes and again.over == out.plan.over
    assert again.question == sentence and again.periods == out.plan.periods


def test_a_long_label_or_one_with_a_comma_stays_a_code():
    question = "2031년 인증을 안 받은 재봉사는 몇 명이야?"
    out, _ = picked(question, JOB, CERT, reply={"안 받은": "없음"})
    assert out.sentence == "2031년 인증을 없음 재봉사는 몇 명이야?"
    assert {p.axis: p.written for p in out.picked} == {"직업별": False, "인증유무별": True}
    again = pick.reread(out, rules.rule_plan(out.sentence, index_of(table(JOB, CERT))))
    assert again is not None and again.codes == out.plan.codes  # the code not written is added
    alone, _ = picked("2031년 재봉사는 몇 명이야?", JOB)
    assert alone.sentence is None and alone.route == "picked"
    long = ("직업별", labels("합계", "재봉공" + " 및 관련 종사원" * 5, "요리사"))
    out, _ = picked("2031년 재봉사는 몇 명이야?", long, reply='{"재봉사": 1}')
    assert out.sentence is None and "직업별" in out.plan.codes


def pair(axis, code, label, *phrases, kind="value"):
    return pick.Picked(axis=axis, code=code, label=label, by="model", kind=kind, words=phrases, phrases=phrases)


@pytest.mark.parametrize("question, axes, p", [
    ("2031년 재봉사는 몇 명이야?", (TRADE,), pair("희망직종별", "01", "재봉공", "미장이")),  # not in the question
    ("2031년 재봉사와 재봉사 수는 몇 명이야?", (TRADE,), pair("희망직종별", "01", "재봉공", "재봉사")),  # there twice
    ("2031년 큰재봉사는 몇 명이야?", (TRADE,), pair("희망직종별", "01", "재봉공", "재봉사")),  # inside a word
    ("2031년 재봉사는 몇 명이야?", (TRADE,), pair("희망직종별", "01", "요리사", "재봉사")),  # not the code's label
    ("2031년 재봉사는 몇 명이야?", (TRADE,), pair("없는 분류", "01", "재봉공", "재봉사")),
    ("2031년 혼자 사는 사람은?", (MOVE,), pair("이동규모별", "01", "1인 이동", "혼자")),  # a number the question has not
    ("2031년 결혼을 안 한 사람은?", (WED,), pair("혼인상태별", "01", "미혼", "결혼을 안 한")),  # the negation would go
    ("2031년 수출을 한 곳은?", (EXPORT,), pair("수출액규모별", "03", "수출액 없음", "수출")),  # one would come
    ("2031년 수도권 사람은?", (REGION,), pair("시도별", "01", "서울특별시", "수도권")),  # another place
    ("2031년 재봉사는 몇 명이야?", (TRADE,), pair("희망직종별", "01", "재봉공")),  # no word to write it for
])
def test_a_sentence_that_cannot_be_written(question, axes, p):
    assert pick.rewrite(question, [p], index_of(table(*axes))) is None


def test_a_pair_not_written_still_stands_as_a_code():
    out, _ = picked("2031년 결혼을 안 한 사람은 몇 명이야?", WED, reply={"결혼을 안 한": "미혼"})
    assert out.sentence is None and chosen(out) == {"혼인상태별": ("미혼", "model")}


def test_a_plan_read_otherwise_is_not_taken():
    out, _ = picked("2031년 재봉사는 몇 명이야?", TRADE)
    again = rules.rule_plan(out.sentence, index_of(table(TRADE)))
    assert pick.reread(out, again) is not None
    for change in ({"codes": {}}, {"codes": {"희망직종별": ["02"]}}, {"codes": {**again.codes, "항목": ["T1"]}},
                   {"periods": ["2030"]}, {"type": "trend"}, {"over": "희망직종별"}, {"unresolved": ["항목"]}):
        assert pick.reread(out, again.model_copy(update=change)) is None


# ---------------------------------------------------------------- replies of the wrong form

WHO = "2031년 옷을 만드는 사람은 몇 명이야?"


@pytest.mark.parametrize("reply, status", [
    ("{}", "ok"), ('{"옷을": 0, "만드": 0}', "ok"), ('{"옷을": 99}', "ok"), ('{"옷을": -1}', "ok"), ('{"옷을": true}', "ok"),
    ('{"옷을": null}', "ok"), ('{"옷을": "첫째"}', "ok"), ('{"옷을": 1.0}', "ok"), ('{"없는 말": 1, "이유": "모름"}', "ok"),
    ('{"직업별": 1}', "ok"), ('{"순위": 1}', "ok"), ('{"항목": 1}', "ok"),  # no such word, no such section
    ('{"옷을": [1, 2]}', "ambiguous"), ('{"옷을": 1, "옷을 ": 2}', "ambiguous"), ('{"옷을": {"a": 1, "b": 2}}', "ambiguous"),
    ('{"옷을": 1, "옷을": 2}', "format_error"), ('{"옷을": 1', "format_error"), ("없음", "format_error"),
    ("[1]", "format_error"), ('답은 {"옷을": 1} 입니다', "format_error"), (LLMResult("", STATUS_TIMEOUT), "timeout"),
])
def test_a_reply_of_the_wrong_form_leaves_the_plan(reply, status):
    out, client = picked(WHO, JOB, CERT, reply=reply)
    assert out.route == "kept" and out.picked == () and len(client.calls) == 1  # no format retry
    assert out.meta["pick"]["status"] == status and len(out.calls) == 1
    assert unread(out) == ["옷을", "만드"]  # nothing is dropped in silence


@pytest.mark.parametrize("reply", ['{"옷을": 1}', '{"옷을": "1", "이유": "옷"}', '```json\n{"옷을": 1}\n```', '{"옷을 ": 1, "x": [1, 2]}'])
def test_a_key_beside_the_words_is_ignored(reply):
    out, _ = picked(WHO, JOB, CERT, reply=reply)
    assert chosen(out) == {"직업별": ("의복제조공,재봉공,가구내장공", "model")}
    assert unread(out) == ["만드"]  # a pair for some of the words: the others are still said


def test_two_words_of_one_value_are_one_pair():
    out, _ = picked(WHO, JOB, CERT, reply='{"옷을": 1, "만드": 1}')
    assert out.picked[0].words == ("옷을", "만드") and out.signals == ()
    out, _ = picked(WHO, JOB, CERT, reply='{"옷을": 1, "만드": 2}')
    assert out.route == "kept" and out.refused == {"직업별": "several"}


def test_only_conditions_and_refused_words_are_said():
    said = "질문의 조건({})은 표의 분류에서 찾지 못해 반영하지 못했습니다."
    out, _ = picked(WHO, JOB, CERT, reply="{}")
    assert unread(out) == ["옷을", "만드"] and pick.doubts(out, NOTHING) == []  # words nothing explains: no condition
    question = "2031년 바다에 사는 사람은 몇 명이야?"
    out, _ = picked(question, STAY, CERT, reply="{}")
    graded = confidence.grade_plan(question, index_of(table(STAY, CERT)), out.plan)
    assert pick.doubts(out, graded) == [said.format("'바다', '사는'")]  # a describing clause
    out, _ = picked(WHO, JOB, CERT, reply='{"옷을": 1, "만드": 2}')
    assert out.refused_words == ("옷을", "만드") and pick.doubts(out, NOTHING) == [said.format("'옷을', '만드'")]
    flagged = Confidence(grade="suspect", signals=(Signal(code="S2", kind="condition", grade="suspect", words=("옷을",)),))
    assert pick.doubts(out, flagged) == [said.format("'옷을'"), said.format("'만드'")]  # a word is not said twice


def test_a_negation_without_a_pair_is_said():
    out, _ = picked("2031년 결혼을 안 한 사람은 몇 명이야?", WED, reply="{}")
    assert out.negated == ("결혼을 안 한",)
    assert pick.doubts(out, NOTHING) == ["질문의 조건('결혼을 안 한')은 표의 분류에서 찾지 못해 반영하지 못했습니다."]
    out, _ = picked("2031년 결혼을 안 한 사람은 몇 명이야?", WED, reply={"결혼을 안 한": "미혼"})
    assert out.negated == () and pick.doubts(out, NOTHING) == []  # its pair is in the plan
    out, _ = picked("2031년 재봉사가 아닌 사람은 몇 명이야?", JOB, reply="{}")
    assert out.negated == ("재봉사가 아닌",)
    said = Signal(code="S2", kind="condition", grade="suspect", words=("재봉사", "아닌"))
    assert len(pick.doubts(out, Confidence(grade="suspect", signals=(said,)))) == 1  # not twice
    question = "2031년 우리나라에서 배관을 고치는 사람은 몇 명이야?"
    out, _ = picked(question, JOB, reply={"배관": "배관공"})
    assert out.negated == () and pick.doubts(out, NOTHING) == []  # a word that is no condition is not said


def test_other_signals_are_said_only_when_every_one_is_asked():
    out, _ = picked(WHO, JOB, CERT, reply="{}")
    region = Signal(code="S1", kind="region_defaulted", grade="suspect", axis="시도별", words=("수도권",))
    year = Signal(code="S3", kind="relative_year", grade="suspect", words=("올해",))
    graded = Confidence(grade="suspect", signals=(region, year))
    assert len(pick.doubts(out, graded)) == 1 and "수도권" in pick.doubts(out, graded)[0]
    assert pick.doubts(out, graded, every=True) == confidence.doubt_texts(graded)


def test_what_is_ranked_is_said_as_no_condition():
    out, _ = picked("2031년 가장 많은 비자는 뭐야?", REGION, STAY, reply={"비자": ""})
    graded = Confidence(grade="suspect", signals=(Signal(code="S2", kind="condition", grade="suspect", words=("비자",)),))
    assert "비자" in out.ranked and pick.doubts(out, graded) == pick.doubts(out, graded, every=True) == []


def test_no_key_and_no_model_leave_the_plan():
    _, index, plan, left = asked(WHO, JOB)

    def no_key():
        raise LLMKeyMissing("no key")

    out = pick.pick_values(WHO, index, plan, left, ModelAccess(no_key, lambda: "mock"))
    assert out.route == "kept" and out.calls == [] and out.meta["pick"]["status"] == "no_key"
    assert pick.pick_values(WHO, index, plan, left, None).route == "kept"
    assert unread(out) == ["옷을", "만드"]


def test_a_plan_of_another_question_is_an_error():
    _, index, plan, left = asked(WHO, JOB)
    with pytest.raises(ValueError):
        pick.pick_values("다른 질문", index, plan, left, None)
    assert Plan(WHO, "value", {}, []).question == plan.question


def test_a_label_the_category_has_twice_is_told_apart_by_its_parent():
    nested = ("분야별", (("0", "계"), ("A", "공예"), ("A1", "기타"), ("B", "미술"), ("B1", "기타")))
    _, index, plan, left = asked(WHO, nested)
    got = pick.candidates(WHO, index, plan, left)
    message = pick.user_message(WHO, index, plan, got, left)
    assert "공예 > 기타" in message and "미술 > 기타" in message
