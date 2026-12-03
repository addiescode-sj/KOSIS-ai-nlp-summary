"""T3-95 (PlanPolicy.plan_shape): the shape checks of analyze/plan_shape.py, on made-up tables (가상 데이터).

Each check is shown failing and passing on the same table; with the switch off nothing changes (the policy's default,
its record, and the rules' route)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze import plan_shape
from kosis_chat.analyze.schemas import Plan
from kosis_chat.graph import adapters
from kosis_chat.schemas.resources import PlanPolicy, load_resources

PLACES = (("00", "전국", 900), ("11", "서울특별시", 500), ("26", "부산광역시", 300), ("41", "경기도", 400))
KINDS = (("0", "합계", 10), ("1", "관광", 6), ("2", "방문", 3), ("3", "취업", 1))


def rows(places=PLACES, kinds=None, item=("T1", "인구"), unit="명"):
    out = []
    for code, label, v in places:
        for k_code, k_label, k in kinds or ((None, None, 1),):
            row = {"period": "2022", "item_id": item[0], "item_name": item[1], "unit": unit, "dim1_name": "시도별",
                   "dim1_code": code, "dim1_label": label, "value_raw": str(v * k), "value": v * k}
            if kinds:
                row |= {"dim2_name": "체류자격별", "dim2_code": k_code, "dim2_label": k_label}
            out.append(row)
    return out


SPECS = {
    "SHAPE_ONE": lambda: rows(),
    "SHAPE_TWO": lambda: rows(kinds=KINDS),
    "SHAPE_PCT": lambda: rows(item=("T2", "고용률"), unit="%"),
}


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shape") / "data"
    return {tbl: load_resources(load_table(write_table(folder, tbl, make(), {
        "survey_name": "가상 조사", "organization": "가상 기관", "table_name": "가상 시도별 인구", "period": "년",
        "url": "https://example.invalid/t"})), "101") for tbl, make in SPECS.items()}


def plan(question, kind, over=None, codes=None, pattern=None):
    return Plan(question=question, type=kind, codes=codes or {}, periods=["2022"], over=over, pattern=pattern)


def codes(r, question, p, facts=None):
    return plan_shape.codes_of(plan_shape.shape_problems(question, r.index, p, facts))


# ---------------------------------------------------------------- C1: a category the question names, left at its total


def test_a_category_named_and_left_at_its_total_is_not_what_is_ranked(res):
    r = res["SHAPE_TWO"]
    q = "2022년 체류자격별 인원이 가장 많은 유형은?"
    assert "C1" in codes(r, q, plan(q, "extreme", over="시도별"))
    assert "C1" not in codes(r, q, plan(q, "extreme", over="체류자격별"))
    q2 = "2022년 인구가 가장 많은 시도는?"  # the other category is not named: nothing to say
    assert codes(r, q2, plan(q2, "extreme", over="시도별")) == []


# ---------------------------------------------------------------- C3: a comparison read as a ranking


def test_two_named_targets_without_a_ranking_word_are_a_comparison(res):
    r = res["SHAPE_ONE"]
    q = "2022년 서울특별시와 부산광역시 중 어디가 인구가 더 많아?"
    assert "C3" in codes(r, q, plan(q, "extreme", over="시도별"))
    q2 = "2022년 서울특별시와 부산광역시 중 인구가 가장 많은 곳은?"  # a ranking word: a ranking among the two
    assert "C3" not in codes(r, q2, plan(q2, "extreme", over="시도별"))


# ---------------------------------------------------------------- C4: a difference asked beside a ranking


def test_a_ranking_that_also_asks_a_difference_computes_it(res):
    r = res["SHAPE_ONE"]
    q = "2022년 인구가 가장 많은 시도와 두 번째 시도의 차이는?"
    p = plan(q, "extreme", over="시도별")
    assert "C4" in codes(r, q, p)
    derived = [SimpleNamespace(derivation="f1 - f2", unit="명", dims={})]
    assert "C4" not in codes(r, q, p, derived)  # the model's plan computed it


# ---------------------------------------------------------------- C5: a share asked, one value read


def test_a_share_asked_of_one_value_needs_its_whole(res):
    q = "2022년 서울특별시 인구의 비율은?"
    one = res["SHAPE_ONE"]
    assert "C5" in codes(one, q, plan(q, "value", codes={"시도별": ["11"]}))
    assert "C5" not in codes(one, q, plan(q, "share", codes={"시도별": ["11"]}))  # the rules compute a share
    pct = res["SHAPE_PCT"]  # the value is a rate itself
    assert "C5" not in codes(pct, "2022년 서울특별시 고용률은 몇 %야?", plan("q", "value", codes={"시도별": ["11"]}))


def test_a_plain_value_is_left_alone(res):
    r = res["SHAPE_ONE"]
    q = "2022년 서울특별시 인구는?"
    assert codes(r, q, plan(q, "value", codes={"시도별": ["11"]})) == []


# ---------------------------------------------------------------- codes and the doubt


def test_every_problem_starts_with_its_code_and_the_doubt_names_no_number():
    assert plan_shape.codes_of(["[C1] a", "[C5] b", "[C1] c", "plan_checks의 문장"]) == ["C1", "C5"]
    assert not any(ch.isdigit() for ch in plan_shape.DOUBT)


# ---------------------------------------------------------------- the switch


def test_off_is_the_behaviour_before(res):
    assert PlanPolicy().plan_shape == "off" and PlanPolicy().record()["plan_shape"] == "off"
    r = res["SHAPE_ONE"]
    q = "2022년 서울특별시와 부산광역시 중 어디가 인구가 더 많아?"
    out = {"plan": plan(q, "extreme", over="시도별"), "step_route": "built", "records": []}
    assert adapters._shaped(q, out["plan"], r, PlanPolicy(confidence="model_wide"), out) is out


def test_on_hands_a_failing_rules_plan_to_the_model_only_when_the_policy_hands_over(res):
    r = res["SHAPE_ONE"]
    q = "2022년 서울특별시와 부산광역시 중 어디가 인구가 더 많아?"
    p = plan(q, "extreme", over="시도별")
    out = {"plan": p, "step_route": "built", "records": []}
    handed = adapters._shaped(q, p, r, PlanPolicy(confidence="model_wide", plan_shape="on"), out)
    assert handed["step_route"] == "suspect" and handed["meta"]["route"] == "rules+shape"
    assert any(h.startswith("[C3]") for h in handed["hints"])
    kept = adapters._shaped(q, p, r, PlanPolicy(confidence="note", plan_shape="on"), out)
    assert kept.get("step_route") == "built" and "hints" not in kept  # no refusal, no route change
    passing = {"plan": plan("2022년 인구가 가장 많은 시도는?", "extreme", over="시도별"), "step_route": "built"}
    assert adapters._shaped("2022년 인구가 가장 많은 시도는?", passing["plan"], r,
                            PlanPolicy(confidence="model_wide", plan_shape="on"), passing) is passing


# ---------------------------------------------------------------- the model's own plan (write.place)


def test_the_model_s_plan_gets_the_shape_problems_only_with_the_switch(res):
    from kosis_ai.schemas import PlanV3

    from kosis_chat.analyze import write

    r = res["SHAPE_ONE"]
    q = "2022년 서울특별시와 부산광역시 중 어디가 인구가 더 많아?"
    ranked = PlanV3.model_validate({"steps": [
        {"id": "m", "op": "map", "axis": "시도별", "codes": ["11", "26", "41"], "result": "v",
         "body": [{"id": "v", "op": "select", "item": {"codes": ["T1"]}, "dims": {"시도별": {"codes": ["*"]}},
                   "periods": {"kind": "list", "periods": ["2022"]}}]},
        {"id": "k", "op": "rank", "of": "m", "pick": "max"}], "show": ["k"], "present": "extreme"})
    off = write.place(q, ranked, r.table, r.index)
    on = write.place(q, ranked, r.table, r.index, shape=True)
    assert off.computed is not None and on.computed is not None  # answered either way: no check refuses
    assert plan_shape.codes_of(off.problems) == [] and "C3" in plan_shape.codes_of(on.problems)


def test_c6_is_not_run():
    """12/2: C6 is kept but off (plans/T3-95-paraphrase-result.md: 6 right plans flagged on made-up questions)."""
    assert plan_shape.C6_ENABLED is False


# ---------------------------------------------------------------- 12/2 wiring: a rank with no map, the fill's plan


def test_a_ranking_with_no_map_is_read_over_the_category_its_cells_differ_in(res):
    """A model plan that ranks named cells with no map: query_plan reads its axis as the periods; the checks read the
    category the computed cells differ in (one only, one period)."""
    from kosis_chat.analyze.rules import PERIOD_AXIS

    r = res["SHAPE_ONE"]
    q = "2022년 서울특별시와 부산광역시 중 어디가 인구가 더 많아?"
    p = plan(q, "extreme", over=PERIOD_AXIS)
    cells = [SimpleNamespace(source_ref=f"r{c}", period="2022", dims={"시도별": label, "항목": "인구"}, unit="명",
                             derivation=None) for c, label in (("11", "서울특별시"), ("26", "부산광역시"))]
    assert "C3" in codes(r, q, p, cells)
    years = [SimpleNamespace(source_ref=f"y{y}", period=y, dims={"시도별": "서울특별시", "항목": "인구"}, unit="명",
                             derivation=None) for y in ("2021", "2022")]
    assert codes(r, q, p, years) == []  # periods ranked: no category to check


def test_the_fill_s_plan_is_checked_on_its_own_span(res):
    from kosis_chat.schemas.state import StepSpan

    r = res["SHAPE_ONE"]
    q = "2022년 서울특별시 인구의 비율은?"
    p = plan(q, "value", codes={"시도별": ["11"]})
    fill = StepSpan(name="analyze.llm_fill", started=0.0, ended=1.0, status="ok", attributes={})
    out = {"plan": p, "step_route": "built", "records": [fill]}
    handed = adapters._shaped(q, p, r, PlanPolicy(confidence="model_wide", plan_shape="on"), out,
                              route="llm_fill+shape", span="analyze.llm_fill")
    assert handed["step_route"] == "suspect" and handed["meta"]["route"] == "llm_fill+shape"
    assert handed["records"][0].attributes["plan_shape"] == "C5"
    kept = adapters._shaped(q, p, r, PlanPolicy(confidence="off", plan_shape="on"), out,
                            route="llm_fill+shape", span="analyze.llm_fill")
    assert kept["step_route"] == "built" and kept["records"][0].attributes["plan_shape"] == "C5"
