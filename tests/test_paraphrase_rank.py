"""T3-84 (PlanPolicy.rank_totals): a ranking question never answers a total of the category it ranks ("전국", "계"), however
it is worded, however the table writes the total and whoever wrote the plan (the rules or the model).

The tables are made up (가상 데이터) and the model is a mock. In every table the total is the largest value and 서울 is
the largest of the places, so a total that is ranked wins. Off is the behaviour before T3-84.
"""

from __future__ import annotations

import json
from itertools import product

import pytest

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze import write
from kosis_chat.analyze.node import step_plan_fill_llm, step_plan_rules
from kosis_chat.analyze.rules import names_whole, without_totals
from kosis_chat.analyze.schemas import PlanFillIn, PlanRulesIn
from kosis_chat.compute.node import step_compute
from kosis_chat.compute.schemas import ComputeIn
from kosis_chat.judge.node import step_judge
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import PlanPolicy, load_resources

PLACES = (("11", "서울특별시", 500), ("26", "부산광역시", 300), ("41", "경기도", 400), ("50", "제주특별자치도", 100))
# how a table may write the total of its places
TOTALS = ("전국", "계", "합계", "전 국", "소계", "총수", "전국계", "전 체", "TOTAL", "Total", "A00 전국", "00.합계", "[총계]")
HOMES = (("0", "합계", 1), ("1", "단독", 5), ("2", "공동", 7), ("3", "기타", 2))
AREAS = (("00", "전국", 1300), ("11", "서울특별시", 500), ("11010", "종로구", 90), ("11020", "중구", 80),
         ("26", "부산광역시", 300), ("26010", "영도구", 60), ("41", "경기도", 400))
ONLY = (("00", "전국", 1300),)


def axis_rows(name, places, item=("T1", "인구"), years=("2021", "2022"), more=((None, None, 1),), more_name=None):
    out = []
    for n, (year, (code, label, v), (c2, l2, k)) in enumerate(product(years, places, more)):
        value = v * k + years.index(year)
        row = {"period": year, "item_id": item[0], "item_name": item[1], "unit": "명", "dim1_name": name, "dim1_code": code,
               "dim1_label": label, "value_raw": str(value), "value": value}
        if more_name:
            row |= {"dim2_name": more_name, "dim2_code": c2, "dim2_label": l2}
        out.append(row)
    return out


def with_total(label):
    return (("00", label, 1300), *PLACES)


# places that are no 시도 (the rules keep only the provinces of a category that has some, so an odd total is left out there)
ZONES = (("1", "북부권", 500), ("2", "남부권", 300), ("3", "동부권", 400))

SPECS = {f"FAKE84_T{n}": lambda label=label: axis_rows("시도별", with_total(label)) for n, label in enumerate(TOTALS)}
SPECS |= {f"FAKE84_Z{n}": lambda label=label: axis_rows("지역별", (("0", label, 1300), *ZONES)) for n, label in enumerate(TOTALS)}
SPECS |= {
    "FAKE84_AREAS": lambda: axis_rows("행정구역별", AREAS),
    "FAKE84_ONLY": lambda: axis_rows("시도별", ONLY, more=HOMES, more_name="주거형태별"),
    "FAKE84_ONE": lambda: axis_rows("시도별", ONLY),
    "FAKE84_HOMES": lambda: axis_rows("시도별", with_total("전국"), more=HOMES, more_name="주거형태별"),
}


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rank") / "data"
    return {tbl: load_table(write_table(folder, tbl, make(), {
        "survey_name": "가상 조사", "organization": "가상 기관", "table_name": "가상 지역별 인구", "period": "년",
        "url": "https://example.invalid/t"})) for tbl, make in SPECS.items()}


@pytest.fixture(scope="module")
def res(tables):
    return {tbl: load_resources(table, "101") for tbl, table in tables.items()}


def ruled(r, question, on=True):
    judged = step_judge(JudgeIn(question=question), r)
    assert judged.route == "plan", judged.verdict
    return step_plan_rules(PlanRulesIn(question=question, default_applied=judged.verdict.default_applied, rank_totals=on), r)


def winner(r, out):
    """The labels of the cells the rules' answer cites, in order (None: left to the model)."""
    if out.route != "built":
        return None
    done = step_compute(ComputeIn(plan=out.rule, built=out.built, default_applied=out.rule.default_applied), r)
    facts = {f.id: f for f in done.computed.result.facts}
    return [list(facts[i].dims.values()) for i in done.computed.main if facts[i].source_ref]


def has_total(cells):
    return any(names_whole(label) for label in cells[0])


# ---------------------------------------------------------------- what a total's name is


@pytest.mark.parametrize("label", [*TOTALS, "계(명)", "전국 (명)", "합 계", "<계>", "00 전국", "grand total", "Sub-total", "총합계"])
def test_a_total_by_its_name(label):
    assert names_whole(label)


@pytest.mark.parametrize("label", ["서울특별시", "계룡시", "전국체전", "합계출산율", "총인구", "통계청", "기계", "관계", "총리",
                                   "15세 이상", "1인 가구", "전체 가구주", "임금근로자-계", "", "동부", "소계곡"])
def test_not_a_total_by_its_name(label):
    assert not names_whole(label)


# ---------------------------------------------------------------- the rules: wordings


WORDINGS = [  # (question, the label that wins)
    ("2022년 인구가 가장 많은 시도는?", "서울특별시"), ("2022년 인구가 제일 많은 시도는?", "서울특별시"),
    ("2022년 인구가 가장 많은 지역은 어디야?", "서울특별시"), ("2022년 인구가 가장 많은 곳은?", "서울특별시"),
    ("2022년 인구 1위 시도는?", "서울특별시"), ("2022년 인구가 최고인 시도는?", "서울특별시"),
    ("2022년 인구가 두 번째로 많은 시도는?", "경기도"), ("2022년 인구 2위 지역은?", "경기도"),
    ("2022년 인구가 가장 적은 시도는?", "제주특별자치도"), ("2022년 인구가 제일 적은 지역은?", "제주특별자치도"),
    ("어느 시도가 2022년에 인구가 가장 많아?", "서울특별시"), ("2022년 인구가 가장 많은 시도와 그 인구는?", "서울특별시"),
    ("2022년 서울, 부산, 전국 중 인구가 가장 많은 곳은?", "서울특별시"),
]


@pytest.mark.parametrize("question, label", WORDINGS, ids=[q for q, _ in WORDINGS])
def test_a_ranking_answers_a_place(res, question, label):
    r = res["FAKE84_T0"]
    cells = winner(r, ruled(r, question))
    assert cells is not None and cells[0][0] == label


@pytest.mark.parametrize("n, total", list(enumerate(TOTALS)), ids=TOTALS)
def test_however_the_table_writes_its_total(res, n, total):
    for tbl, name, first, second in ((f"FAKE84_T{n}", "시도", "서울특별시", "경기도"), (f"FAKE84_Z{n}", "지역", "북부권", "동부권")):
        r = res[tbl]
        for question, label in ((f"2022년 인구가 가장 많은 {name}은?", first), (f"2022년 인구가 두 번째로 많은 {name}은?", second)):
            cells = winner(r, ruled(r, question))
            assert cells is not None and cells[0][0] == label
        labels = r.index.axes[f"{name}별"].labels
        assert total not in [labels[c] for c in without_totals(r.index, f"{name}별", list(labels))]


def test_off_ranks_the_totals_is_total_does_not_know(res):
    """What T3-84 fixes: without the switch these totals win."""
    won = {total for n, total in enumerate(TOTALS)
           if (cells := winner(res[f"FAKE84_Z{n}"], ruled(res[f"FAKE84_Z{n}"], "2022년 인구가 가장 많은 지역은?", on=False)))
           and cells[0][0] == total}
    assert won == set(TOTALS) - {"전국", "계", "합계"}


def test_provinces_and_districts_in_one_category(res):
    r = res["FAKE84_AREAS"]
    assert winner(r, ruled(r, "2022년 인구가 가장 많은 시도는?"))[0][0] == "서울특별시"
    assert winner(r, ruled(r, "2022년 서울 안에서 인구가 가장 많은 구는?"))[0][0] == "종로구"


def test_a_table_with_the_whole_country_only_is_not_ranked_over_it(res):
    one = ruled(res["FAKE84_ONE"], "2022년 인구가 가장 많은 시도는?")
    assert one.route == "unresolved"
    cells = winner(res["FAKE84_ONLY"], ruled(res["FAKE84_ONLY"], "2022년 인구가 가장 많은 주거형태는?"))
    # 전국 is where the kinds of home are ranked, not what is ranked; the fact also names its item ('인구': a table
    # whose item has a name, index.item_named), which says nothing of the ranking
    assert cells[0][:2] == ["전국", "공동"] and cells[0][2:] == ["인구"]


@pytest.mark.parametrize("question", [
    "2022년 전국 인구는?", "2022년 전국 합계 인구는 몇 명이야?", "2022년 서울 인구는?", "2022년 서울과 부산 인구 비교",
    "서울 인구 추이", "2022년 서울 인구 비중은?", "2022년 전국에서 서울을 제외한 인구는?", "서울 인구가 가장 많았던 해는?",
])
def test_a_question_that_ranks_no_place_is_read_as_before(res, question):
    r = res["FAKE84_T0"]
    on, off = ruled(r, question), ruled(r, question, on=False)
    assert on.route == off.route and on.built == off.built
    assert on.rule.model_copy(update={"rank_totals": False}) == off.rule


# wordings of a ranking with no ranking word: read as a value today (a joint proposal decides them later, T3-84 where_most)
@pytest.mark.parametrize("question", [
    "2022년 인구가 많은 지역은 어디야?", "2022년 어느 지역이 인구가 많아?", "2022년 인구가 많은 곳은?", "2022년 인구 최다 지역은?",
    "2022년 인구가 적은 시도는 어디야?",
])
@pytest.mark.xfail(strict=False, reason="read as a value, not as a ranking (T3-84 where_most is not built)")
def test_a_ranking_without_a_ranking_word(res, question):
    cells = winner(res["FAKE84_T0"], ruled(res["FAKE84_T0"], question))
    assert cells is None or not has_total(cells)


# wordings that are no ranking: a comparison, a condition of another value, an opinion
@pytest.mark.parametrize("question", ["2022년 서울과 부산 중 어디가 인구가 더 많아?", "2022년 서울 인구는 많은 편이야?"])
def test_not_a_ranking(res, question):
    judged = step_judge(JudgeIn(question=question), res["FAKE84_T0"])
    assert judged.route == "final" or ruled(res["FAKE84_T0"], question).rule.type != "extreme"


# ---------------------------------------------------------------- the fill


def filled(r, out, reply, **kw):
    client = MockClient([json.dumps(reply, ensure_ascii=False)] * 2)
    return step_plan_fill_llm(PlanFillIn(rule=out.rule, unresolved=out.unresolved or [], **kw), r,
                              llm=ModelAccess(client=lambda: client, model_name=lambda: "mock"))


def test_a_ranking_is_not_filled_as_a_value(res):
    """The rules read a ranking they cannot build; the model calls it a value: the value of the total is not answered."""
    r, question = res["FAKE84_ONE"], "2022년 인구가 가장 많은 시도는?"
    reply = {"type": "value", "codes": {}}
    assert filled(r, ruled(r, question, on=False), reply).route == "built"  # 전국, as before
    assert filled(r, ruled(r, question), reply).route == "unplaced"


# ---------------------------------------------------------------- the model's plan


def select(step_id, codes, **more):
    return {"id": step_id, "op": "select", "item": {"codes": ["T1"]}, "dims": {"시도별": {"codes": codes}, **more},
            "periods": {"kind": "list", "periods": ["2022"]}}


def map_plan(codes, pick="max"):
    return {"steps": [{"id": "m", "op": "map", "axis": "시도별", "codes": codes, "body": [select("v", ["*"])], "result": "v"},
                      {"id": "k", "op": "rank", "of": "m", "pick": pick}], "show": ["k"], "present": "extreme"}


def picked_plan(codes):
    return {"steps": [select("s", codes), {"id": "a", "op": "aggregate", "of": "s", "fn": "max"}], "show": ["a"],
            "present": "value"}


def value_plan(code):
    return {"steps": [select("v", [code])], "show": ["v"], "present": "value"}


def placed(r, plan, on=True, ranked="시도별"):
    from kosis_ai.schemas import PlanV3

    return write.place("2022년 인구가 가장 많은 시도는?", PlanV3.model_validate(plan), r.table, r.index, rank_totals=on,
                       ranked=ranked)


def cited(out):
    facts = {f.id: f for f in out.computed.result.facts}
    return [facts[i].dims.get("시도별") for i in out.computed.main if facts[i].dims]


@pytest.mark.parametrize("n, total", list(enumerate(TOTALS)), ids=TOTALS)
def test_the_model_s_ranking_leaves_the_total_out(res, n, total):
    r = res[f"FAKE84_T{n}"]
    codes = ["00", "11", "26", "41"]
    assert total in cited(placed(r, map_plan(codes), on=False))  # as before
    out = placed(r, map_plan(codes))
    assert out.problems == [] and cited(out)[0] == "서울특별시" and total not in cited(out)
    low = placed(r, map_plan(["00", "11", "26", "41"], pick="min"))
    assert cited(low)[0] == "부산광역시"


def test_fewer_than_two_candidates_is_a_problem(res):
    r = res["FAKE84_T0"]
    assert placed(r, map_plan(["00", "11"])).problems and placed(r, map_plan(["00", "11"])).computed is None
    assert placed(r, map_plan(["11", "26"])).problems == []


@pytest.mark.parametrize("plan", [picked_plan(["00", "11", "26"]), value_plan("00")], ids=["the largest", "no ranking"])
def test_a_total_that_answers_a_ranking_is_a_problem(res, plan):
    r = res["FAKE84_T0"]
    assert placed(r, plan, on=False).problems == []
    out = placed(r, plan)
    assert out.computed is None and "전국" in out.problems[0]


def test_what_is_not_a_ranking_over_the_total_is_left(res):
    r = res["FAKE84_T0"]
    assert placed(r, picked_plan(["11", "26"])).problems == [] and placed(r, value_plan("11")).problems == []
    assert placed(r, value_plan("00"), ranked=None).problems == []  # the question ranks nothing
    assert placed(r, value_plan("00"), ranked="").problems and placed(r, value_plan("11"), ranked="").problems == []
    homes = res["FAKE84_HOMES"]  # 전국 is fixed, the kinds of home are ranked
    plan = {"steps": [{"id": "m", "op": "map", "axis": "주거형태별", "codes": ["0", "1", "2"], "result": "v",
                       "body": [select("v", ["00"], 주거형태별={"codes": ["*"]})]},
                      {"id": "k", "op": "rank", "of": "m", "pick": "max"}], "show": ["k"], "present": "extreme"}
    out = placed(homes, plan)
    assert out.problems == [] and cited(out)[0] == "전국"
    periods = {"steps": [{"id": "s", "op": "select", "item": {"codes": ["T1"]}, "dims": {"시도별": {"codes": ["00"]}},
                          "periods": {"kind": "list", "periods": ["2021", "2022"]}},
                         {"id": "a", "op": "aggregate", "of": "s", "fn": "max"}], "show": ["a"], "present": "value"}
    assert placed(r, periods).problems == []  # periods are ranked
    shown = {"steps": [select("a", ["11"]), select("b", ["00"])], "show": ["a", "b"], "present": "value"}
    assert placed(r, shown).problems == []  # 전국 beside a place


def test_a_group_marked_as_a_total_is_ranked_unless_it_holds_another(res):
    rows = [("0", "계", 100), ("1", "농가-계", 60), ("2", "비농가-계", 40)]
    r = load_resources_of(rows)
    assert without_totals(r.index, "가구별", ["0", "1", "2"]) == ["1", "2"]


def load_resources_of(rows):
    from kosis_chat.prepare.schemas import Cell, TableInput, TableMeta

    cells = tuple(Cell(item="가구", dims={"가구별": label}, period_raw="2022", value_raw=str(v), unit="가구",
                       source_ref=f"FAKE84_M|T1|{code}|2022", dim_codes={"가구별": code}, item_code="T1", value_kind="ok",
                       source_value=float(v)) for code, label, v in rows)
    return load_resources(TableInput(TableMeta("FAKE84_M", "가상 가구", "가상 조사", "가상 기관", "Y", "https://example.invalid",
                                               "2026-01-01", "parquet", "x"), cells), "101")


# ---------------------------------------------------------------- the graph


def ask(table, question, reply, **policy):
    client = MockClient(lambda system, user: json.dumps(reply, ensure_ascii=False) if system == write.SYSTEM_PROMPT else "x")
    return StatPipeline(table, client=client, org_id="101", policy=PlanPolicy(fallback="refuse", **policy)).ask(question), client


def test_the_graph_refuses_rather_than_answer_the_total(tables):
    """The rules cannot rank (only 전국 in the table); the model's plan answers 전국 twice: refused, and said back once."""
    question = "2022년 인구가 가장 많은 시도는?"
    off, _ = ask(tables["FAKE84_ONE"], question, value_plan("00"))
    assert off.stat_answer.outcome == "answered"
    on, client = ask(tables["FAKE84_ONE"], question, value_plan("00"), rank_totals="on")
    assert on.stat_answer.outcome == "refused" and sum(s == write.SYSTEM_PROMPT for s, _ in client.calls) == 2


def test_the_rules_answer_when_the_model_s_ranking_is_a_total(tables):
    """A suspect ranking goes to the model's plan; its total is not taken, the rules' place is."""
    question = "2022년 인구가 가장 많은 시도는? 아파트에 사는 가구만"
    on, client = ask(tables["FAKE84_T3"], question, value_plan("00"), rank_totals="on", confidence="model_wide")
    assert any(s == write.SYSTEM_PROMPT for s, _ in client.calls)
    facts = {f.id: f for f in on.stat_answer.result.facts}
    assert "서울특별시" in [label for f in facts.values() for label in (f.dims or {}).values()]
    assert "전 국" not in on.stat_answer.text
