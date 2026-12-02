"""T1-35 (plan layout v3): the plan checks of analyze/write.py on made-up plans (no table, no model)."""

from kosis_chat.analyze import write

from kosis_ai.schemas import PlanV3  # isort: skip

PERIOD = {"kind": "list", "periods": ["2020"]}


def select(step_id, dims):
    return {"id": step_id, "op": "select", "item": {"codes": ["T1"]}, "dims": dims, "periods": PERIOD}


def plan(steps, show, present):
    return PlanV3.model_validate({"steps": steps, "show": show, "present": present})


def test_complete_plan_has_no_problem():
    p = plan([select("a", {"성별": {"total": True}, "지역": {"codes": ["A"]}}),
              select("b", {"성별": {"total": True}, "지역": {"codes": ["B"]}}),
              {"id": "d", "op": "combine", "a": "a", "b": "b", "fn": "diff"}], ["a", "b", "d"], "compare")
    assert write.plan_checks("A와 B의 차이", p, ["성별", "지역"]) == []


def test_category_left_out_and_missing_calculation():
    p = plan([select("a", {"지역": {"codes": ["A"]}}), select("b", {"지역": {"codes": ["B"]}})], ["a", "b"], "compare")
    problems = write.plan_checks("A와 B 비교", p, ["성별", "지역"])
    assert len(problems) == 3
    assert "select a: 분류 성별" in problems[0] and "계산 블록이 없습니다" in problems[2]


def test_rate_asked_but_difference_computed():
    steps = [select("a", {}), select("b", {}), {"id": "d", "op": "combine", "a": "a", "b": "b", "fn": "diff"}]
    p = plan(steps, ["d"], "compare")
    assert len(write.plan_checks("A는 B의 몇 배야", p, [], ["명", "명"])) == 1
    assert write.plan_checks("A와 B의 증가율 차이", p, [], ["%", "%"]) == []  # the cells are rates themselves
    assert write.plan_checks("A와 B의 차이", p, [], ["명", "명"]) == []


def test_named_totals_are_left_to_code():
    p = plan([select("a", {"성별": {"total": True}, "지역": {"codes": ["A"]}})], ["a"], "value")
    assert list(write._without_totals(p).steps[0].dims) == ["지역"]


def test_checks_are_said_only_in_layout_v3():
    assert write.checks_block("v2") == ""
    assert write.CHECKS_HEAD in write.checks_block("v3")
    assert write.CHECK_RULES_V4 not in write.checks_block("v3") and write.CHECK_RULES_V4 in write.checks_block("v4")


def test_strict_rate_asked_of_values_that_are_not_rates():
    p = plan([select("a", {})], ["a"], "value")
    assert len(write.plan_checks("A의 비율은", p, [], ["명"], strict=True)) == 1
    assert write.plan_checks("A의 비율은", p, [], ["%"], strict=True) == []  # the cell is a rate itself
    assert write.plan_checks("A의 비율은", p, [], ["명"]) == []  # v3 does not ask this
    steps = [select("a", {}), select("t", {}), {"id": "s", "op": "combine", "a": "a", "b": "t", "fn": "share"}]
    assert write.plan_checks("A의 비율은", plan(steps, ["s"], "share"), [], ["명", "명"], strict=True) == []


def test_strict_change_needs_amount_and_rate():
    steps = [select("a", {}), select("b", {}), {"id": "d", "op": "combine", "a": "b", "b": "a", "fn": "diff"}]
    p = plan(steps, ["a", "b", "d"], "trend")
    assert len(write.plan_checks("A는 얼마나 늘었어", p, [], ["명", "명"], strict=True)) == 1
    assert write.plan_checks("A는 얼마나 늘었어", p, [], ["%", "%"], strict=True) == []
    assert write.plan_checks("A는 몇 명 늘었어", p, [], ["명", "명"], strict=True) == []
    both = [*steps, {"id": "g", "op": "combine", "a": "b", "b": "a", "fn": "pct_change"}]
    assert write.plan_checks("A는 얼마나 늘었어", plan(both, ["a", "b", "d", "g"], "trend"), [], ["명", "명"], strict=True) == []


def test_strict_difference_asked_and_not_computed():
    p = plan([select("a", {}), select("b", {})], ["a", "b"], "value")
    assert len(write.plan_checks("A와 B 중 어디가 더 많고 차이는", p, [], ["명", "명"], strict=True)) == 1
