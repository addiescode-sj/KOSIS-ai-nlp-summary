"""T3-127: a caveat about a category whose name holds a number ('모의 연령(5세계급)별') failed the whole answer at render.

Option B (compose/caveats.py): a default or alternative caveat says such a name without its parentheses. Option C
(render/node.py): a caveat the contract would still refuse is left out and recorded instead of failing the answer, on
the one-table and the multi-table render. Option A (loosening the kosis_ai contract) was left out by the user's choice
(12/9): kosis_ai is in the index key (INDEX_CODE), so it would make every built table index stale. Made-up tables
(tests/conftest.py)."""

import pytest
from conftest import write_table
from pydantic import ValidationError

from kosis_chat.analyze.schemas import Built
from kosis_chat.compose.caveats import _axis_said, _from_caution, caveats_of
from kosis_chat.compute import compute
from kosis_chat.compute.schemas import Alternatives
from kosis_chat.data.loader import load_table
from kosis_chat.data.preprocessing import clean
from kosis_chat.render.node import fitting_caveats, step_render
from kosis_chat.render.schemas import RenderIn
from kosis_chat.render.source import to_source
from kosis_chat.shared import cautions

from kosis_ai.schemas import Caveat, Fact, FactPart, PlanV3, Source, StatAnswer, StatQuery, StatResult, _caveat_numbers  # isort: skip

SOURCE = Source(org_id="101", tbl_id="FAKE", survey_nm="가상", tbl_nm="가상")
AGE = "모의 연령(5세계급)별"
DIMS = {"시도별": "가상시", AGE: "계", "출산순위별": "총계"}


def facts() -> StatResult:
    return StatResult(facts=[Fact(id="f1", value=30, unit="명", period="2025", dims=DIMS, source_ref="T|1|36|2025"),
                             Fact(id="f2", value=20, unit="명", period="2015", dims=DIMS, source_ref="T|1|36|2015"),
                             Fact(id="f3", value=1.5, unit="배", derivation="f1 / f2", round=2)])


def answered(caveats) -> StatAnswer:
    return StatAnswer(outcome="answered", result=facts(), parts=[FactPart(fact_id="f3")], source=SOURCE,
                      numbers_origin="code", caveats=caveats)


# ---------------------------------------------------------------- the contract: unchanged (option A left out)


def test_the_contract_still_refuses_the_number_of_a_category_name():
    """The words before T3-127 still fail the contract: B and C, not the contract, keep the answer."""
    text = f"질문에 없는 {AGE}은(는) '계' 기준입니다."
    assert _caveat_numbers(text, facts()) == ["5"]
    with pytest.raises(ValidationError, match="caveat text names numbers"):
        answered([Caveat(kind="default_applied", text=text)])


def test_the_contract_still_refuses_a_number_no_fact_names():
    with pytest.raises(ValidationError, match="caveat text names numbers"):
        answered([Caveat(kind="default_applied", text="30세 이상만 집계했습니다.")])
    no_dims = StatResult(facts=[Fact(id="f1", value=1, unit="명", period="2025", source_ref="T|1|2025")])
    assert _caveat_numbers(f"질문에 없는 {AGE}은(는) '계' 기준입니다.", no_dims) == ["5"]  # the name is not a fact's


# ---------------------------------------------------------------- option B: the default caveat's words


@pytest.mark.parametrize("axis, said", [
    ("모의 연령(5세계급)별", "모의 연령별"), ("부의 연령(5세계급)별", "부의 연령별"), ("연령(5세)별", "연령별"),
    ("연령(5세각세)별", "연령별"), ("여가 활동(1순위)", "여가 활동"), ("5세별", "분류"), ("1인가구사유별", "분류"),
    ("출산순위별", "출산순위별"), ("행정구역(시도)별", "행정구역(시도)별"),  # no digit: as before
])
def test_a_category_name_with_a_number_is_said_without_it(axis, said):
    assert _axis_said(axis) == said
    caveat = _from_caution(cautions.default_applied(axis, "계"))
    assert caveat.text == f"질문에 없는 {said}은(는) '계' 기준입니다."
    no_dims = StatResult(facts=[Fact(id="f1", value=1, unit="명", period="2025", source_ref="T|1|2025")])
    assert _caveat_numbers(caveat.text, no_dims) == []  # passes the contract as it is


def test_an_alternative_caveat_says_the_name_without_its_number(births):
    from kosis_chat.compute import build

    computed = compute(births, build.value("FAKE_BIRTH|T1|36|0|2025"))
    ref = computed.result.facts[0].source_ref
    alt = Alternatives(axis=AGE, chosen="계(전체)", refs=[ref])
    texts = [c.text for c in caveats_of(computed, births, alternatives=[alt]) if c.kind == "alternative"]
    assert texts == ["모의 연령별은(는) 질문에 없어 '계' 기준으로 답했습니다. 다른 가정의 값도 함께 보여 줍니다."]
    assert _caveat_numbers(texts[0], computed.result) == []


# ---------------------------------------------------------------- option C: render never fails on a caveat


def test_render_leaves_out_a_caveat_the_contract_would_refuse(pop_path):
    from kosis_chat.compute import build

    table = clean(load_table(pop_path))
    computed = compute(table, build.value("FAKE_TBL_001|T1|1|2023"))
    bad = Caveat(kind="default_applied", text="30세 이상만 집계했습니다.")
    stray = Caveat(kind="provisional", text="잠정치입니다.", fact_ids=["f9"])
    good = Caveat(kind="missing_years", text="2019년은(는) 표에 없습니다.")
    kept, dropped = fitting_caveats([bad, stray, good], computed.result)
    assert kept == [good] and dropped == [bad.text, stray.text]
    source = to_source(table.meta, org_id="101")
    out = step_render(RenderIn(question="q", query=StatQuery(question="q"), computed=computed,
                               parts=[FactPart(fact_id=computed.main[0])], verified=True, source=source,
                               caveats=[bad, good], shown=[bad.text, good.text]), None)
    assert out.stat.outcome == "answered" and out.stat.caveats == [good] and out.dropped == [bad.text]
    assert bad.text not in out.stat.text and good.text in out.stat.text


# ---------------------------------------------------------------- end to end: a plan that leaves the age out


@pytest.fixture
def births(tmp_path):
    ages = [("0", "계"), ("15", "15-19세"), ("20", "20-24세")]
    rows = [{"period": p, "item_id": "T1", "item_name": "출생아수", "unit": "명",
             "dim1_name": "시도별", "dim1_code": "36", "dim1_label": "가상시",
             "dim2_name": AGE, "dim2_code": code, "dim2_label": label,
             "value_raw": str(v), "value": float(v)}
            for p, base in (("2015", 20), ("2025", 30)) for (code, label), v in zip(ages, (base, base // 4, base // 2))]
    catalog = {"survey_name": "가상 동향", "organization": "가상", "table_name": f"시도/{AGE[:-1]}별 출생",
               "period": "년", "url": "https://example.invalid/b"}
    return clean(load_table(write_table(tmp_path / "data", "FAKE_BIRTH", rows, catalog)))


def test_a_ratio_whose_plan_leaves_the_age_out_is_answered(births):
    sel = {"op": "select", "item": {"codes": ["T1"]}, "dims": {"시도별": {"codes": ["36"]}}}
    plan = PlanV3(steps=[{"id": "a", **sel, "periods": {"kind": "list", "periods": ["2025"]}},
                         {"id": "b", **sel, "periods": {"kind": "list", "periods": ["2015"]}},
                         {"id": "r", "op": "combine", "a": "a", "b": "b", "fn": "ratio"}], show=["a", "b", "r"],
                  present="compare")
    computed = compute(births, Built(plan=plan, pattern="plan"))
    assert cautions.default_applied(AGE, "계") in computed.cautions  # the age was set to its total by code
    caveats = caveats_of(computed, births)
    assert [c.text for c in caveats] == ["질문에 없는 모의 연령별은(는) '계' 기준입니다."]
    ratio = next(f for f in computed.result.facts if f.derivation)
    out = step_render(RenderIn(question="2025년 가상시 출생아 수는 2015년의 몇 배야?", query=StatQuery(question="q"),
                               computed=computed, parts=[FactPart(fact_id=ratio.id)], verified=True,
                               source=to_source(births.meta, org_id="101"), caveats=caveats,
                               shown=[c.text for c in caveats]), None)
    assert out.stat.outcome == "answered" and out.dropped == [] and ratio.value == 1.5
    old = Caveat(kind="default_applied", text=f"질문에 없는 {AGE}은(는) '계' 기준입니다.")  # the words before T3-127
    assert fitting_caveats([old], computed.result) == ([], [old.text])  # C leaves them out


def test_the_multi_table_render_leaves_out_a_caveat_the_contract_would_refuse(births):
    from types import SimpleNamespace

    from kosis_chat.compute import build
    from kosis_chat.graph.multi import render_node

    computed = compute(births, build.value("FAKE_BIRTH|T1|36|0|2025"))
    bad = Caveat(kind="default_applied", text=f"질문에 없는 {AGE}은(는) '계' 기준입니다.")
    good = Caveat(kind="missing_years", text="2019년은(는) 표에 없습니다.")
    state = SimpleNamespace(chart_out=None, question="q", query=StatQuery(question="q"), computed=computed,
                            parts=[FactPart(fact_id=computed.main[0])], verified=True,
                            source=to_source(births.meta, org_id="101"), caveats_out=[bad, good],
                            shown=[bad.text, good.text], context_ids=[])
    res = SimpleNamespace(tables=[SimpleNamespace(table=births, org_id="101")])
    out = render_node(res)(state)
    assert out["stat"].outcome == "answered" and out["stat"].caveats == [good]
    assert out["meta"]["caveats_dropped"] == [bad.text] and out["meta"]["caveats"] == ["missing_years"]
