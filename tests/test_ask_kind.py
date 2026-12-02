"""T3-87 (PlanPolicy.ask_kind): an ordinal that is a part of a category's name asks for no ranking and 비율 of two cells in %
for no multiple ("label"), and a rate asked and not computed goes to the model's own plan ("full").

The tables are made up (가상 데이터), held in memory, and the model is a mock. What must hold: off is the behaviour before it;
a ranking stays a ranking; a rate the plan gives, or values that are rates already, cost no call; a model's plan that fails,
asks back or gives no percent leaves the first plan's answer.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from kosis_chat.analyze import confidence, fill, write
from kosis_chat.analyze.node import step_plan_rules
from kosis_chat.analyze.schemas import PlanRulesIn, PlanWriteOut
from kosis_chat.graph import adapters
from kosis_chat.judge.node import step_judge
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.prepare.index import TableIndex
from kosis_chat.schemas.resources import PlanPolicy, load_resources
from kosis_chat.schemas.state import StatState
from kosis_chat.shared import patterns
from test_pick import MOVES, REGION, SEX, labels, table

FIRST = ("희망 직업(1순위)", labels("합계", "교사", "요리사", "조종사"))
SECOND = ("희망 직업(2순위)", labels("합계", "교사", "요리사", "조종사"))
NEED = ("필요 시설(2번째)", labels("합계", "도서관", "수영장", "공연장"))
CAR = ("보유 대수별", labels("합계", "없음", "한 대", "두 대 이상"))
HOME = ("가구 구성별", labels("합계", "부부", "부부와 자녀", "조부모"))
TEACHERS = "2031년 1순위 희망 직업이 교사인 학생은 남자와 여자 중 어느 쪽이 더 많아?"
PERCENT = "2031년 서울 부부 가구는 몇 %야?"
HOMES = {"items": (("T1", "가구 수"),), "units": {"T1": "가구"}}


def select(step, home):
    return {"id": step, "op": "select", "item": {"codes": ["T1"]},
            "dims": {"시도별": {"codes": ["01"]}, "보유 대수별": {"codes": ["00"]}, "가구 구성별": {"codes": [home]}},
            "periods": {"kind": "list", "periods": ["2031"]}}


# a percent of another cell (the made-up values of a category do not add up to its total: no share)
LEVEL = json.dumps({"steps": [select("p", home="01"), select("t", home="00"),
                              {"id": "s", "op": "combine", "a": "p", "b": "t", "fn": "index"}],
                    "show": ["p", "t", "s"], "present": "compare"}, ensure_ascii=False)
VALUE = json.dumps({"steps": [select("p", home="02")], "show": ["p"], "present": "value"}, ensure_ascii=False)


def ask(question, *axes, plan="계획 없음", filled="쓸 수 없는 답", items=None, units=None, **policy):
    def say(system, user):
        if system == write.SYSTEM_PROMPT:
            return plan
        if system == fill.SYSTEM_PROMPT:
            return filled
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    made = table(*axes, units=units, **({"items": items} if items else {}))
    bot = StatPipeline(made, client=client, org_id="101", policy=PlanPolicy(fallback="refuse", **policy))
    return bot.ask(question), client


def planned(question, *axes, ask_kind=True, **kw):
    """The rules' plan and its blocks (None when it stays open)."""
    res = load_resources(table(*axes, **kw))
    default = step_judge(JudgeIn(question=question), res).verdict.default_applied
    out = step_plan_rules(PlanRulesIn(question=question, default_applied=default, ask_kind=ask_kind), res)
    return out.rule, out.built, res


def hint(question, *axes, **kw):
    rule, built, res = planned(question, *axes, **kw)
    assert built is not None
    return confidence.rate_hint(question, res.index, rule, built)


def sent(client, system=write.SYSTEM_PROMPT):
    return [user for s, user in client.calls if s == system]


def route(answer):
    return answer.decision_metadata["route"]


# ---------------------------------------------------------------- the policy and off


def test_the_switch_is_off_by_default_and_recorded():
    assert PlanPolicy().ask_kind == "off" and PlanPolicy(ask_kind="full").record()["ask_kind"] == "full"
    assert PlanRulesIn(question="q").ask_kind is False
    assert write.SHARE_ASKED is patterns.SHARE_ASKED


@pytest.mark.parametrize("question, axes", [(TEACHERS, (FIRST, SEX)), (PERCENT, (HOME, CAR, REGION))])
@pytest.mark.parametrize("conf", ["off", "model_wide"])
def test_off_is_the_default(question, axes, conf):
    before, one = ask(question, *axes, confidence=conf)
    after, two = ask(question, *axes, confidence=conf, ask_kind="off")
    assert before.stat_answer == after.stat_answer and one.calls == two.calls and route(before) == route(after)


def test_off_reads_the_ordinal_as_a_ranking():
    rule, _, _ = planned(TEACHERS, FIRST, SEX, ask_kind=False)
    assert rule.type == "extreme" and rule.ordinals == []


# ---------------------------------------------------------------- label: the ordinal of a name


@pytest.mark.parametrize("text, said", [
    ("1순위로", (1, "순위")), ("희망직업(1순위)", (1, "순위")), ("첫번째시설", (1, "번째")), ("1번째시설", (1, "번째")),
    ("둘째아이", (2, "째")), ("3위업체", (3, "위")), ("10순위", (10, "순위")),
])
def test_an_ordinal_is_its_number_and_its_word(text, said):
    assert [patterns.ordinal_of(m) for m in patterns.ORDINAL.finditer(text)] == [said]


@pytest.mark.parametrize("text", ["순위", "1~3순위", "1순위부터3순위까지", "1+2순위", "1순위+2순위", "1등급", "상위3개", "1·2순위", "열두번째",
                                  "1순위이내", "2031년"])
def test_several_places_or_a_grade_is_no_ordinal(text):
    assert not patterns.ORDINAL.findall(text)


def test_a_compared_pair_is_compared():
    off, _ = ask(TEACHERS, FIRST, SEX)
    on, _ = ask(TEACHERS, FIRST, SEX, ask_kind="label")
    assert off.decision_metadata["type"] == "extreme" and on.decision_metadata["type"] == "compare"
    facts = on.stat_answer.result.facts
    assert [f.dims["성별"] for f in facts if f.source_ref] == ["남자", "여자"]
    assert any(re.fullmatch(r"f\d+ - f\d+", f.derivation or "") for f in facts)


@pytest.mark.parametrize("question, axes, kind", [
    ("2031년 서울에서 1순위로 요리사를 꼽은 학생은 몇 명이야?", (FIRST, SEX, REGION), "value"),
    ("2031년 희망 직업 1순위로 교사를 고른 남자와 여자의 차이는?", (FIRST, SEX), "compare"),
    ("2031년 1순위 희망 직업으로 교사와 요리사를 고른 학생 수를 비교해줘", (FIRST, SEX), "compare"),
    ("1순위 희망 직업이 교사인 학생 수는 2030년에서 2031년까지 어떻게 변했어?", (FIRST, SEX, REGION), "trend"),
    ("2031년 남자와 여자 중 1순위 응답이 더 많은 쪽은?", (FIRST, SEX), "compare"),  # no value named: compared targets
    ("2031년 필요 시설 2번째로 도서관을 고른 사람은 몇 명이야?", (NEED, SEX), "value"),
    ("2031년 두 번째 필요 시설이 수영장인 남자와 여자를 비교해줘", (NEED, SEX), "compare"),
])
def test_an_ordinal_of_a_name_ranks_nothing(question, axes, kind):
    assert planned(question, *axes, ask_kind=False)[0].type == "extreme"
    rule, built, _ = planned(question, *axes)
    assert rule.type == kind and rule.ordinals and built is not None


@pytest.mark.parametrize("question, axes", [
    ("2031년 1순위 희망 직업은 무엇이 가장 많아?", (FIRST, SEX, REGION)),
    ("2031년 학생들의 희망 직업 1순위는 뭐야?", (FIRST, SEX)),
    ("2031년 어느 희망 직업이 1순위야?", (FIRST, SEX)),
    ("2031년 교사, 요리사, 조종사 중 1순위는?", (FIRST, SEX)),
    ("2031년 1순위 희망 직업 상위 2개는?", (FIRST, SEX)),
    ("2031년 희망 직업 순위 알려줘", (FIRST, SEX)),  # the word 순위 alone is no ordinal
    ("2031년 교사를 고른 학생이 많은 시도 순위는?", (FIRST, REGION)),
    ("2031년 교사를 1순위로 가장 많이 고른 시도는?", (FIRST, REGION)),
    ("2031년 교사가 1순위인 시도는 어디야?", (FIRST, REGION)),
    ("2031년 1순위 희망 직업 알려줘", (FIRST, SEX)),
    ("2031년 2순위 희망 직업이 교사인 학생은 몇 명이야?", (FIRST, SEX, REGION)),  # the number is not the name's
    ("2031년 첫 번째 희망 직업이 교사인 학생은 몇 명이야?", (FIRST, SEX, REGION)),  # nor the word
    ("2031년 1순위부터 2순위까지 교사를 고른 학생은?", (FIRST, SEX, REGION)),
    ("2031년 1순위가 교사인 남자는 몇 명이야?", (FIRST, SECOND, SEX)),  # 교사 is named in both
    ("2031년 도서관을 고른 사람이 2번째로 많은 시도는?", (NEED, REGION)),
    ("2031년 교사인 학생이 가장 많은 시도는?", (FIRST, REGION)),
])
def test_a_ranking_is_read_as_before(question, axes):
    (off, before, _), (on, after, _) = planned(question, *axes, ask_kind=False), planned(question, *axes)
    assert on.model_copy(update={"ask_kind": False}) == off and before == after
    assert on.type == "extreme" and on.ordinals == []


def test_a_ranking_word_beside_the_name_still_ranks():
    question = "2031년 1순위 희망 직업이 교사인 학생이 가장 많은 시도는?"
    off, on = (ask(question, FIRST, REGION, ask_kind=k)[0] for k in ("off", "label"))
    assert on.decision_metadata["type"] == "extreme" and on.stat_answer == off.stat_answer


def test_the_place_of_a_ranking_is_not_read_from_the_name():
    """Off: the ordinal of the name is read as the place asked; on: the first place, the name is the name's."""
    question = "2031년 2번째로 도서관을 고른 사람이 가장 많은 시도는?"
    off, on = (planned(question, NEED, REGION, ask_kind=v)[1].plan.steps[-1] for v in (False, True))
    assert (off.report, on.report) == ("place", "first")


def test_a_table_with_no_ordinal_in_a_name_is_not_touched():
    question = "2031년 1순위 응답이 남자와 여자 중 더 많은 쪽은?"
    off, on = (planned(question, SEX, REGION, ask_kind=v) for v in (False, True))
    assert on[0].type == off[0].type == "extreme" and on[0].ordinals == [] and on[1] == off[1]


# ---------------------------------------------------------------- label: 비율 of two cells in %

SHARES = {"items": (("T1", "응답"),), "units": {"T1": "%"}}
COUNTS = {"items": (("T1", "응답"),), "units": {"T1": "명"}}


def formulas(question, *axes, ask_kind=True, **kw):
    built = planned(question, *axes, ask_kind=ask_kind, **kw)[1]
    return [s.fn for s in built.plan.steps if s.op == "combine"]


@pytest.mark.parametrize("question", [
    "2031년 1순위로 교사를 고른 비율은 남자가 여자보다 얼마나 더 높아?",
    "2031년 1순위로 교사를 고른 비율은 남자와 여자 중 어느 쪽이 더 높아?",
    "2031년 1순위로 교사를 고른 비율의 남자와 여자 차이는?",
    "2031년 교사를 고른 비율을 남자와 여자로 비교해줘",
    "2031년 교사를 고른 비율은 남자 대비 여자가 얼마나 더 높아?",
])
def test_the_difference_of_two_percents_is_answered(question):
    assert formulas(question, FIRST, SEX, **SHARES)[0] == "diff"


@pytest.mark.parametrize("kind", ["label", "full"])
def test_two_percents_compared_are_answered_in_points(kind):
    question = "2031년 1순위로 교사를 고른 비율은 남자가 여자보다 얼마나 더 높아?"
    answer, _ = ask(question, FIRST, SEX, ask_kind=kind, **SHARES)
    units = [f.unit for f in answer.stat_answer.result.facts]
    assert units[:3] == ["%", "%", "%p"]


def test_two_percents_listed_are_their_values():
    question = "2031년 교사를 고른 남자와 여자의 비율은 각각 몇 %야?"
    assert formulas(question, FIRST, SEX, ask_kind=False, **SHARES) == ["ratio"]
    assert formulas(question, FIRST, SEX, **SHARES) == []


@pytest.mark.parametrize("question, kw", [
    ("2031년 교사를 고른 비율은 남자가 여자의 몇 배야?", SHARES), ("2031년 교사를 고른 비율은 여자가 남자보다 몇 배 높아?", SHARES),
    ("2031년 교사를 고른 남자와 여자 비율의 배수는?", SHARES),
    ("2031년 남자 대비 여자의 교사 응답 비율은?", SHARES), ("2031년 교사 응답에서 여자는 남자의 몇 퍼센트 비율이야?", SHARES),
    ("2031년 교사를 고른 남자와 여자의 비율은?", COUNTS), ("2031년 교사를 고른 비율은 남자가 여자보다 더 높아?", COUNTS),
    ("2031년 교사를 고른 응답은 남자가 여자보다 얼마나 더 높아?", SHARES),
])
def test_another_ratio_or_another_unit_is_read_as_before(question, kw):
    assert formulas(question, FIRST, SEX, **kw) == formulas(question, FIRST, SEX, ask_kind=False, **kw)


# ---------------------------------------------------------------- full: a rate asked and not computed


@pytest.mark.parametrize("question", [
    PERCENT, "2031년 부부 가구가 한 대를 보유한 비율은?", "2031년 서울 부부 가구는 몇 프로야?",
    "2031년 서울 부부와 부산 부부 가구의 비율은 몇 %야?",  # a multiple is no percent
    "2031년 부부와 조부모 가구의 격차는 몇 %야?",
])
def test_a_rate_not_computed_is_hinted(question):
    said = hint(question, HOME, CAR, REGION, **HOMES)
    assert said.startswith(confidence.RATE_HINT) and "가구" in said


@pytest.mark.parametrize("question", [
    "2031년 서울 부부 가구는 몇 가구야?",  # none asked
    "2031년 차가 한 대인 가구 중 부부의 비율은?",  # a share
    "2031년 한 대 보유 가구의 비중은 얼마야?",
    "2031년 서울은 부산의 몇 퍼센트야?",  # a level
    "2031년 서울은 부산보다 몇 % 많아?",  # a relative difference
    "2030년에서 2031년까지 부부 가구는 몇 % 늘었어?", "부부 가구 증가율은 2030년 대비 2031년에 얼마야?",
    "2031년 부부 가구 비율이 가장 높은 시도는?",  # a ranking
    "2031년 부부 가구는 조부모 가구의 몇 배야?",
    "2031년 서울과 부산의 부부 가구 비율은?",  # the ratio asked by its noun
    "2031년 10% 이상 줄어든 서울 부부 가구 수는?",  # a bound
    "2031년 서울 부부 가구는 몇 프로그램이야?",
])
def test_no_rate_asked_or_one_computed_is_not_hinted(question):
    assert hint(question, HOME, CAR, REGION, **HOMES) is None


@pytest.mark.parametrize("unit, hinted", [("%", False), ("퍼센트", False), ("명/인구 천명당", False), ("백명당 명", False),
                                          ("‰", False), ("천명", True), ("건", True)])
def test_values_that_are_rates_are_not_hinted(unit, hinted):
    said = hint("2031년 서울 응답은 몇 %야?", REGION, SEX, items=(("T1", "응답"),), units={"T1": unit})
    assert (said is not None) == hinted


def test_an_unknown_unit_is_not_hinted(monkeypatch):
    monkeypatch.setattr(TableIndex, "measure_of", lambda self, axis, code: None)
    assert hint(PERCENT, HOME, CAR, REGION, **HOMES) is None


def test_a_word_of_a_name_asks_nothing():
    """비율 in an item's name; a percent asked beside it is asked."""
    items = {"items": (("T1", "이용자 수"), ("T2", "이용 비율")), "units": {"T1": "명", "T2": "%"}}
    assert hint("2031년 서울 이용 비율은?", REGION, SEX, **items) is None
    assert hint("2031년 서울 이용자 수는 몇 %야?", REGION, SEX, **items) is not None


@pytest.mark.parametrize("conf", ["model", "model_wide"])
def test_the_model_s_percent_answers(conf):
    answer, client = ask(PERCENT, HOME, CAR, REGION, plan=LEVEL, confidence=conf, ask_kind="full", **HOMES)
    assert confidence.RATE_HINT in sent(client)[0] and route(answer) == "llm_plan"
    assert any(f.unit == "%" for f in answer.stat_answer.result.facts)


@pytest.mark.parametrize("plan", ["계획 없음", VALUE])
@pytest.mark.parametrize("layout", ["v1", "v4"])
def test_a_model_s_plan_with_no_percent_leaves_the_first_answer(plan, layout):
    off, _ = ask(PERCENT, HOME, CAR, REGION, confidence="model", plan_layout=layout, **HOMES)
    on, client = ask(PERCENT, HOME, CAR, REGION, plan=plan, confidence="model", ask_kind="full", plan_layout=layout, **HOMES)
    assert sent(client) and route(on) == adapters.RATE_ROUTE and on.stat_answer == off.stat_answer


@pytest.mark.parametrize("handed, step_route", [(adapters.RATE_ROUTE, "rules"), (adapters.RATE_FILL_ROUTE, "rules"),
                                                ("rules+open", "clarify")])
def test_a_plan_handed_over_for_its_rate_alone_asks_nothing_back(handed, step_route):
    rule, built, res = planned(PERCENT, HOME, CAR, REGION, **HOMES)
    node = adapters.plan_write_llm_node(lambda inp, res, *, llm: PlanWriteOut(route="clarify", meta={"route": "llm_plan"}), res)
    state = StatState(question=PERCENT, rule=rule, plan=rule, built=built, step_route="suspect", meta={"route": handed})
    out = node(state, SimpleNamespace(context=adapters.StatContext(llm=None)))
    assert out["step_route"] == step_route and "plan" not in out
    assert out["meta"]["route"] == (handed if step_route == "rules" else "llm_plan+clarify")


@pytest.mark.parametrize("conf", ["off", "note"])
@pytest.mark.parametrize("question, axes", [(PERCENT, (HOME, CAR, REGION)), (TEACHERS, (FIRST, SEX))])
def test_without_a_policy_that_asks_the_model_full_is_label(question, axes, conf):
    label, one = ask(question, *axes, confidence=conf, ask_kind="label", **HOMES)
    full, two = ask(question, *axes, confidence=conf, ask_kind="full", **HOMES)
    assert full.stat_answer == label.stat_answer and route(full) == route(label) and one.calls == two.calls
    assert not sent(two)


@pytest.mark.parametrize("cond", ["off", "values", "full"])
def test_label_hands_no_rate_over(cond):
    answer, client = ask(PERCENT, HOME, CAR, REGION, plan=LEVEL, confidence="model", ask_kind="label", cond_fill=cond, **HOMES)
    assert not sent(client) and route(answer) == "rules"


@pytest.mark.parametrize("cond", ["values", "full"])
def test_the_check_runs_after_the_pick_too(cond):
    answer, client = ask(PERCENT, HOME, CAR, REGION, plan=LEVEL, confidence="model", ask_kind="full", cond_fill=cond, **HOMES)
    assert confidence.RATE_HINT in sent(client)[0] and route(answer) == "llm_plan"


# ---------------------------------------------------------------- full: the fill's plan

LEFT = "2031년 서울에서 빠져나간 건수는 몇 %야?"  # the rules cannot say which item
FILLED = json.dumps({"codes": {"항목": ["A2"]}})
FLOW = json.dumps({"steps": [
    {"id": s, "op": "select", "item": {"codes": ["A2"]}, "dims": {"시도별": {"codes": [c]}},
     "periods": {"kind": "list", "periods": ["2031"]}} for s, c in (("p", "01"), ("t", "00"))]
    + [{"id": "s", "op": "combine", "a": "p", "b": "t", "fn": "index"}], "show": ["p", "t", "s"], "present": "compare"},
    ensure_ascii=False)


def test_the_fill_s_plan_goes_to_the_model_s_too():
    off, before = ask(LEFT, REGION, items=MOVES, filled=FILLED, plan=FLOW, confidence="model")
    assert route(off) == "llm_fill" and not sent(before)
    on, client = ask(LEFT, REGION, items=MOVES, filled=FILLED, plan=FLOW, confidence="model", ask_kind="full")
    assert confidence.RATE_HINT in sent(client)[0] and route(on) == "llm_plan"
    assert any(f.unit == "%" for f in on.stat_answer.result.facts)


def test_the_fill_s_plan_answers_when_the_model_s_fails():
    off, _ = ask(LEFT, REGION, items=MOVES, filled=FILLED, confidence="model")
    on, client = ask(LEFT, REGION, items=MOVES, filled=FILLED, confidence="model", ask_kind="full")
    assert sent(client) and route(on) == adapters.RATE_FILL_ROUTE and on.stat_answer == off.stat_answer


@pytest.mark.parametrize("conf", ["off", "note"])
def test_the_fill_s_plan_is_not_checked_without_such_a_policy(conf):
    on, client = ask(LEFT, REGION, items=MOVES, filled=FILLED, plan=FLOW, confidence=conf, ask_kind="full")
    assert route(on) == "llm_fill" and not sent(client)


def test_a_fault_in_the_check_costs_no_answer(monkeypatch):
    def broken(*args, **kw):
        raise ValueError("broken")

    off, _ = ask(LEFT, REGION, items=MOVES, filled=FILLED, confidence="model")
    monkeypatch.setattr(confidence, "rate_hint", broken)
    on, _ = ask(LEFT, REGION, items=MOVES, filled=FILLED, confidence="model", ask_kind="full")
    assert route(on) == "llm_fill" and on.stat_answer == off.stat_answer
    rule, _ = ask(PERCENT, HOME, CAR, REGION, confidence="model", ask_kind="full", **HOMES)
    assert rule.stat_answer.outcome == "answered" and route(rule) == "rules"
