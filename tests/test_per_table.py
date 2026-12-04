"""T3-99 D3 (PlanPolicy.multi_mode "per_table", analyze/per_table.py) on made-up tables (가상 데이터): every table
answers its own sub-question through the one-table pipeline and code computes the linking formula."""

import json

import pytest

from conftest import write_table
from kosis_chat.analyze import per_table
from kosis_chat.data.loader import load_table
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import MultiStatPipeline
from kosis_chat.schemas.resources import PlanPolicy

from kosis_ai.schemas import Fact  # isort: skip
from test_multi_compute import CATALOG, rows  # isort: skip


def facts(**kw):
    return {k: Fact(id=k.split(".")[1], value=v, unit=u, source_ref=f"T|T1|{k.replace('.', '')}|2024") for k, (v, u) in kw.items()}


@pytest.mark.parametrize("formula, value, unit", [
    ("A.f1 - B.f1", 100.0, "명"),
    ("A.f1 / B.f1", 1.25, "배"),
    ("(B.f1 / A.f1) * 100", 80.0, "%"),
    ("(A.f1 / B.f1 - 1) * 100", 25.0, "%"),
    ("(A.f1 - B.f1) - (A.f2 - B.f2)", 50.0, "명"),
    ("C.f1 - C.f2", 1.5, "%p"),
    ("A.f1 / D.f1 * 1000", 10.0, "배"),
])
def test_formula_value(formula, value, unit):
    got = facts(**{"A.f1": (500, "명"), "B.f1": (400, "명"), "A.f2": (300, "명"), "B.f2": (250, "명"),
                   "C.f1": (10.5, "%"), "C.f2": (9.0, "%"), "D.f1": (50, "천명")})
    v, u = per_table.formula_value(formula, got)
    assert (round(v, 6), u) == (round(value, 6) if formula != "A.f1 / D.f1 * 1000" else 10.0, unit)


@pytest.mark.parametrize("formula", ["A.f1 + B.f1 + __import__('os')", "A.f9 - B.f1", "A.f1 - C.f1", "A.f1 / 0",
                                     "100 * 2", "A.f1 ** 2", "A.f1 * B.f1"])
def test_formula_refuses(formula):
    with pytest.raises(per_table.FormulaError):
        per_table.formula_value(formula, facts(**{"A.f1": (500, "명"), "B.f1": (400, "명"), "C.f1": (10.0, "%")}))


@pytest.mark.parametrize("formula, written, value", [
    ("gap(A.f1, B.f1 + B.f2)", "B.f1 + B.f2 - A.f1", 150.0),  # the larger side first, whichever way it was written
    ("gap(B.f1 + B.f2, A.f1)", "B.f1 + B.f2 - A.f1", 150.0),
    ("A.f1 - B.f1", "A.f1 - B.f1", 100.0),  # a direction the question gave stays
    ("gap(A.f1, B.f2) / A.f1 * 100", "(A.f1 - B.f2) / A.f1 * 100", 50.0),
])
def test_oriented_gap(formula, written, value):
    got = facts(**{"A.f1": (500, "명"), "B.f1": (400, "명"), "B.f2": (250, "명")})
    assert per_table.oriented(formula, got) == written
    assert per_table.formula_value(per_table.oriented(formula, got), got)[0] == value


@pytest.mark.parametrize("formula", ["max(A.f1, B.f1)", "gap(A.f1)", "gap(A.f1, B.f9)", "gap(A.f1, x=B.f1)"])
def test_oriented_refuses(formula):
    with pytest.raises(per_table.FormulaError):
        per_table.oriented(formula, facts(**{"A.f1": (500, "명"), "B.f1": (400, "명")}))


def test_parts_check_needs_every_table_and_no_new_number():
    P = per_table.PartQ
    ok = per_table.parts_check("2024년 서울 출생아와 사망자 차이", [P(table="A", question="2024년 서울 출생아"),
                                                         P(table="표 B", question="2024년 서울 사망자")], ["A", "B"])
    assert [p.table for p in ok] == ["A", "B"]
    assert per_table.parts_check("2024년 서울", [P(table="A", question="2024년 서울")], ["A", "B"]) is None
    assert per_table.parts_check("2024년 서울", [P(table="A", question="2023년 서울"), P(table="B", question="x")],
                                 ["A", "B"]) is None


@pytest.fixture
def tables(tmp_path):
    folder = tmp_path / "data"
    specs = {"FAKE_BIRTH": ("T1", "출생아수", "명", 1000), "FAKE_DEATH": ("T1", "사망자수", "명", 900)}
    return {k: load_table(write_table(folder, k, rows(*s), CATALOG | {"table_name": f"가상 {s[1]}"}))
            for k, s in specs.items()}


def client_for(parts, formula):
    def reply(system, user):
        if system == per_table.PARTS_SYSTEM:
            return json.dumps(parts, ensure_ascii=False)
        if system == per_table.FORMULA_SYSTEM:
            return json.dumps(formula, ensure_ascii=False)
        return "no json"
    return MockClient(reply)


PARTS = {"parts": [{"table": "A", "question": "2024년 서울특별시 출생아수"},
                   {"table": "B", "question": "2024년 서울특별시 사망자수"}]}


def pipe(tables, client, mode="per_table"):
    return MultiStatPipeline([tables["FAKE_BIRTH"], tables["FAKE_DEATH"]], client=client, org_ids=["101", "101"],
                             policy=PlanPolicy(multi_mode=mode))


def test_per_table_answers_each_table_and_computes_the_formula_in_code(tables):
    client = client_for(PARTS, {"formula": "A.f1 - B.f1", "note": "자연증가"})
    answer = pipe(tables, client).ask("2024년 서울 출생아에서 사망자를 빼면?")
    stat = answer.stat_answer
    assert stat.outcome == "answered" and answer.decision_metadata["route"] == "per_table"
    values = [f.value for f in stat.result.facts]
    birth, death = values[0], values[1]
    last = stat.result.facts[-1]
    assert last.value == birth - death and last.derivation and last.unit == "명"
    assert "자연증가" in stat.text and f"{int(birth - death):,}" in stat.text
    assert [s.tbl_id for s in stat.sources] == ["FAKE_BIRTH", "FAKE_DEATH"]


def test_a_formula_that_cannot_be_computed_goes_back_to_the_one_plan_path(tables):
    client = client_for(PARTS, {"formula": "A.f1 - Z.f1"})
    answer = pipe(tables, client).ask("2024년 서울 출생아에서 사망자를 빼면?")
    assert answer.decision_metadata["route"] != "per_table"
    assert "formula_error" in answer.decision_metadata["per_table"]["per_table"]


def test_mode_plan_is_as_before(tables):
    client = client_for(PARTS, {"formula": "A.f1 - B.f1"})
    answer = pipe(tables, client, mode="plan").ask("2024년 서울 출생아에서 사망자를 빼면?")
    assert answer.decision_metadata["route"] != "per_table" and "per_table" not in answer.decision_metadata


def test_abs_is_written_out_and_several_formulas_split():
    got = facts(**{"A.f1": (508108, "명"), "A.f2": (577362, "명"), "B.f1": (540909, "명"), "B.f2": (605840, "명")})
    written = per_table.oriented("gap(abs(A.f1 - B.f1), abs(A.f2 - B.f2))", got)
    assert written == "B.f1 - A.f1 - (B.f2 - A.f2)"
    assert per_table.formula_value(written, got) == (4323.0, "명")
    assert per_table.formulas_of("gap(A.f1, B.f1), A.f2 / B.f2 * 100") == ["gap(A.f1, B.f1)", "A.f2 / B.f2 * 100"]
    assert per_table.formulas_of("A.f1 - B.f1") == ["A.f1 - B.f1"]


def test_change_of_a_per_period_result():
    series = [Fact(id="f7", value=1.25, unit="배", period="2023", round=2, derivation="f4 / f1"),
              Fact(id="f9", value=1.09, unit="배", period="2025", round=2, derivation="f6 / f3")]
    change = per_table.change_of(series, "f10")
    assert (change.value, change.unit, change.derivation) == (-0.16, "배", "f9 - f7")
    pct = per_table.change_of([Fact(id="a", value=38.6, unit="%", round=1, derivation="f1 / f2 * 100"), Fact(id="b", value=41.0, unit="%", round=1, derivation="f3 / f4 * 100")], "f3")
    assert (pct.value, pct.unit) == (2.4, "%p")


# ---------------------------------------------------------------- one table (PlanPolicy.single_mode "chain")


def one_client(parts, formula):
    def reply(system, user):
        if system == per_table.PARTS_ONE_SYSTEM:
            return json.dumps(parts, ensure_ascii=False)
        if system == per_table.FORMULA_SYSTEM:
            return json.dumps(formula, ensure_ascii=False)
        return "no json"
    return MockClient(reply)


ONE_PARTS = {"parts": [{"table": "A", "question": "2024년 서울특별시 출생아수"},
                       {"table": "B", "question": "2024년 부산광역시 출생아수"},
                       {"table": "C", "question": "2024년 전국 출생아수"}]}


def one_pipe(tables, client, mode="chain"):
    from kosis_chat.pipeline import StatPipeline
    return StatPipeline(tables["FAKE_BIRTH"], client=client, org_id="101", policy=PlanPolicy(single_mode=mode))


def test_chain_one_reads_each_value_and_computes_the_chain_in_code(tables):
    client = one_client(ONE_PARTS, {"formula": "(A.f1 + B.f1) / C.f1 * 100", "note": "두 시도 비중"})
    answer = one_pipe(tables, client).ask("2024년 서울과 부산 출생아가 전국에서 차지하는 비중은?")
    stat = answer.stat_answer
    assert stat.outcome == "answered" and answer.decision_metadata["route"] == "chain_one"
    seoul, busan, total = (f.value for f in stat.result.facts[:3])
    last = stat.result.facts[-1]
    assert last.unit == "%" and last.value == round((seoul + busan) / total * 100, 2)
    assert last.derivation == "(f1 + f2) / f3 * 100" and stat.sources == []


def test_chain_one_with_one_value_is_the_one_table_path(tables):
    client = one_client({"parts": [{"table": "A", "question": "2024년 서울특별시 출생아수"}]}, {"formula": None})
    answer = one_pipe(tables, client).ask("2024년 서울 출생아수는?")
    assert answer.decision_metadata["route"] != "chain_one" and answer.stat_answer.outcome == "answered"
    assert any(s.get("name") == "per_table" for s in answer.decision_metadata["spans"])


def test_parts_check_one_refuses_a_new_number():
    P = per_table.PartQ
    ok = per_table.parts_check_one("2024년 30대 혼인", [P(table="x", question="2024년 30~34세 혼인"),
                                                   P(table="y", question="2024년 35~39세 혼인")], "30~34세 35~39세 2024")
    assert [p.table for p in ok] == ["A", "B"]
    assert per_table.parts_check_one("2024년 혼인", [P(table="A", question="2023년 혼인"), P(table="B", question="x")],
                                     "2024") is None
    assert per_table.parts_check_one("2024년 혼인", [P(table="A", question="2024년 혼인")], "2024") is None


def test_single_mode_plan_is_as_before(tables):
    answer = one_pipe(tables, one_client(ONE_PARTS, {"formula": "A.f1"}), mode="plan").ask("2024년 서울 출생아수는?")
    assert answer.decision_metadata["route"] != "chain_one" and "per_table" not in answer.decision_metadata


def test_period_problems_keep_the_question_period_words():
    P = per_table.PartQ
    q = "최근 5년 서울 출생아수와 사망자수 차이"
    lost = per_table.period_problems(q, [P(table="A", question="서울 출생아수"), P(table="B", question="서울 사망자수")])
    assert len(lost) == 2 and "최근 5년" in lost[0]
    kept = [P(table="A", question="최근 5년 서울 출생아수"), P(table="B", question="최근 5년 서울 사망자수")]
    assert per_table.period_problems(q, kept) == []
    two = [P(table="A", question="2005년 경기 외국인"), P(table="B", question="작년 경기 외국인")]
    assert per_table.period_problems("2005년이랑 작년 경기 외국인 비교", two) == []  # each period on its own table
    assert per_table.period_problems("서울 출생아수와 사망자수 차이", [P(table="A", question="x")]) == []


def test_parts_lost_a_period_are_asked_once_again(tables):
    lost = {"parts": [{"table": "A", "question": "서울특별시 출생아수"}, {"table": "B", "question": "서울특별시 사망자수"}]}
    calls = []

    def reply(system, user):
        if system == per_table.PARTS_SYSTEM:
            calls.append(user)
            return json.dumps(lost if len(calls) == 1 else PARTS, ensure_ascii=False)
        if system == per_table.FORMULA_SYSTEM:
            return json.dumps({"formula": "A.f1 - B.f1"}, ensure_ascii=False)
        return "no json"

    answer = pipe(tables, MockClient(reply)).ask("2024년 서울 출생아에서 사망자를 빼면?")
    assert len(calls) == 2 and "[고칠 점]" in calls[1]
    assert answer.decision_metadata["per_table"]["parts"] == PARTS["parts"]


def test_parallel_results_are_one_formula_over_different_facts():
    d = [Fact(id=f"f{i}", value=v, unit="배", round=2, derivation=f"f{i - 3} / f{i - 6}")
         for i, v in ((7, 1.25), (8, 1.14), (9, 1.09))]
    assert per_table.parallel_results(d) == d
    assert per_table.change_of(per_table.parallel_results(d), "f10").value == -0.16
    mixed = [d[0], Fact(id="f8", value=3.0, unit="배", round=2, derivation="(f2 - f1) / f1")]
    assert per_table.parallel_results(mixed) == []
    assert per_table.parallel_results(d[:1]) == []


def test_recent_years_are_the_last_n_yearly_periods(tables):
    from kosis_chat.analyze.rules import rule_plan
    from kosis_chat.schemas.resources import load_resources

    index = load_resources(tables["FAKE_BIRTH"], "101").index
    assert rule_plan("최근 2년 서울특별시 출생아수", index, ask_shape=True).periods == ["2023", "2024"]
    assert rule_plan("최근 2년 서울특별시 출생아수", index).periods == []  # off: as before
    assert rule_plan("최근 2년 서울특별시 평균 출생아수", index, ask_shape=True).periods == []  # the average picks its own
    assert rule_plan("최근 9년 서울특별시 출생아수", index, ask_shape=True).periods == []  # fewer years than asked
