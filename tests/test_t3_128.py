"""T3-128 (PlanPolicy.check_claims, analyze/check_claims.py, graph/check_handling.claims): a failed check whose reason
claims a place or an order among the answer's ranked candidates is settled by code against the computed ranking.

The names, values and sentences are made up (가상 데이터): what must hold for any of them is that only a reason made of
claims the values contradict passes the check, that anything else in the reason (another fault, a total, a name that
is not a candidate, no direction word, a negated or hedged claim) keeps the failure, and that "off" changes nothing.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from kosis_chat.analyze import check_claims, plan_check, write
from kosis_chat.graph import check_handling
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import PlanPolicy
from test_pick import CERT, TRADE, table


def ranking(*pairs, axis="가상분류"):
    return [{"dims": {axis: name, "항목": "가상 지표"}, "period": "2031", "value": value, "unit": "건"}
            for name, value in pairs]


# best first, most first (as plan_engine leaves a "max" ranking)
MOST = ranking(("가람도", 900.0), ("나래시", 500.0), ("다솜도", 300.0), ("라온시", 200.0))
# fewest first (a "min" ranking)
FEWEST = ranking(("라온시", 200.0), ("다솜도", 300.0), ("나래시", 500.0), ("가람도", 900.0))
WITH_TOTAL = ranking(("전국", 2000.0), ("가람도", 900.0), ("나래시", 500.0))


@pytest.mark.parametrize("reason, ranked, verdict", [
    # a reason made only of claims the values contradict (and of clauses saying again what the answer picked)
    ("3번째로 건수가 많은 곳이 다솜도가 아닌 나래시(또는 다른 상위 지역)인데, 3번째로 다솜도를 선택하여 순위를 잘못 매김.",
     MOST, "refuted"),
    ("가장 많은 곳은 가람도가 아니라 나래시입니다.", MOST, "refuted"),
    ("두 번째로 많은 곳은 나래시가 아니고 가람도입니다.", MOST, "refuted"),
    ("가장 적은 곳은 라온시가 아닌 다솜도입니다.", FEWEST, "refuted"),
    ("나래시가 가람도보다 많습니다.", MOST, "refuted"),
    ("가람도가 라온시보다 적습니다.", FEWEST, "refuted"),
    # a claim that agrees: the failure stands
    ("3번째로 많은 곳은 나래시가 아니라 다솜도입니다.", MOST, "confirmed"),
    ("가람도가 나래시보다 많습니다.", MOST, "confirmed"),
    # claims code does not settle: the failure stands
    ("두 번째로 많은 곳은 나래시가 아닌 마루도입니다.", MOST, "unverified"),  # B is not a candidate
    ("두 번째로 많은 곳은 나래시가 아닌 마루도이며 가람도는 첫 번째입니다.", MOST, "unverified"),  # nor the next name
    ("가장 적은 곳은 라온시가 아닌 다솜도입니다.", MOST, "unverified"),  # a direction the ranking was not made in
    ("2위는 다솜도가 아닌 나래시입니다.", FEWEST, "unverified"),  # no direction word
    ("첫 번째는 가람도가 아닌 라온시입니다.", MOST, "unverified"),
    ("9번째로 많은 곳은 가람도가 아닌 나래시입니다.", MOST, "unverified"),  # a place past the ranking
    ("나래시가 아닌 다솜도를 읽었습니다.", MOST, "unverified"),  # no ordinal: not a place claim
    ("나래시가 가람도보다 많지 않습니다.", MOST, "unverified"),  # a negated order
    ("가장 많은 곳은 전국이 아닌 가람도입니다.", WITH_TOTAL, "unverified"),  # a total
    # another fault beside the claim: the failure stands
    ("이혼 건수를 물었는데 혼인 건수를 읽었고, 3번째로 많은 곳은 다솜도가 아닌 나래시입니다.", MOST, "unverified"),
    ("이혼 건수를 물었는데 혼인 건수를 읽었고 3번째로 많은 곳은 다솜도가 아닌 나래시입니다.", MOST, "unverified"),
    ("인구가 가장 많은 곳은 가람도가 아닌 나래시인데 건수 순위와 혼동했습니다.", MOST, "unverified"),
    ("나래시가 가람도보다 많은데 순위를 반대로 매김.", MOST, "unverified"),
    # no claim on two candidates
    ("다솜도가 아닌지 나래시인지 확인해야 합니다.", MOST, "none"),
    ("질문은 건수를 물었는데 다른 지표로 순위를 매겼습니다.", MOST, "none"),
    ("마루도를 빠뜨리고 순위를 매겼습니다.", MOST, "none"),
    ("차이를 구하는 계산이 빠졌습니다.", MOST, "none"),
])
def test_a_reason_is_settled_by_the_values(reason, ranked, verdict):
    assert check_claims.judge(reason, ranked).verdict == verdict


def test_a_tie_settles_nothing():
    tied = ranking(("가람도", 900.0), ("나래시", 500.0), ("다솜도", 500.0))
    assert check_claims.judge("두 번째로 많은 곳은 나래시가 아닌 다솜도입니다.", tied).verdict == "unverified"


def test_a_name_that_holds_others_settles_nothing():
    """A subtotal (a name the index lists as the parent of others) is never settled, whatever its value."""
    axis = SimpleNamespace(labels={"1": "가람권", "11": "가람도", "12": "나래시"}, parents={"1": None, "11": "1", "12": "1"})
    index = SimpleNamespace(axes={"가상분류": axis})
    ranked = ranking(("가람권", 1400.0), ("가람도", 900.0), ("나래시", 500.0))
    upper = check_claims.uppers(index, ranked)
    assert upper == {"가람권"}
    assert check_claims.judge("가장 많은 곳은 가람권이 아니라 가람도입니다.", ranked, upper).verdict == "unverified"


def test_a_ranking_not_named_by_one_category_settles_nothing():
    mixed = [{"dims": {"가": "a", "나": "x"}, "value": 2.0}, {"dims": {"가": "b", "나": "y"}, "value": 1.0}]
    assert check_claims.candidates(mixed) is None
    assert check_claims.judge("가장 많은 곳은 a가 아닌 b입니다.", mixed).verdict == "none"
    assert check_claims.judge("가장 많은 곳은 가람도가 아닌 나래시입니다.", MOST[:1]).verdict == "none"


def test_a_name_with_its_parentheses_is_read_by_either_form():
    named = ranking(("가람도(본청)", 900.0), ("나래시", 500.0))
    assert check_claims.judge("가장 많은 곳은 가람도가 아닌 나래시입니다.", named).verdict == "refuted"


# ---------------------------------------------------------------- check_handling.claims: when it applies

REFUTED = "가장 많은 곳은 가람도가 아니라 나래시입니다."


def computed(*ranks):
    return SimpleNamespace(ranks=list(ranks))


def failed(kind="cell", reason=REFUTED):
    return plan_check.CheckReply(ok=False, kind=kind, reason=reason)


def test_a_refuted_claim_passes_and_is_recorded():
    reply, meta = check_handling.claims(failed(), {"ok": False, "kind": "cell", "reason": REFUTED}, computed(MOST), "on")
    assert reply.ok and meta["by"] == "claim" and meta["failed_kind"] == "cell" and meta["failed_reason"] == REFUTED
    assert meta["ok"] is True and meta["kind"] is None and meta["reason"] == ""
    assert meta["claim"]["verdict"] == "refuted" and check_handling.passed(meta) == "pass:claim_refuted"


@pytest.mark.parametrize("reply, meta, ranks, mode, lacks", [
    (failed(), {}, [MOST], "off", None),  # the switch off
    (failed(kind="shape"), {}, [MOST], "on", None),  # a kind about what was computed
    (failed(kind="period"), {}, [MOST], "on", None),
    (failed(), {"by": "match"}, [MOST], "on", None),  # a failure code's comparison made
    (failed(), {"match": {"missing": ["rank"]}}, [MOST], "on", None),  # an operation the comparison found missing
    (failed(), {"match": {"metrics_missing": ["가상 지표"]}}, [MOST], "on", None),
    (failed(), {}, [MOST], "on", lambda r, m: ["마루도"]),  # a name code confirms the table lacks: a cell refusal
    (failed(), {}, [], "on", None),  # no ranking
    (failed(), {}, [MOST, FEWEST], "on", None),  # two rankings: which one the claim is about is not known
    (plan_check.CheckReply(ok=True), {}, [MOST], "on", None),  # a check that passed
])
def test_any_other_failure_is_left_as_it_was(reply, meta, ranks, mode, lacks):
    after, out = check_handling.claims(reply, meta, computed(*ranks), mode, lacks=lacks)
    assert after is reply and out.get("by") != "claim"


@pytest.mark.parametrize("reason", ["3번째로 많은 곳은 나래시가 아니라 다솜도입니다.", "두 번째로 많은 곳은 나래시가 아닌 마루도입니다."])
def test_a_claim_that_agrees_or_is_unsettled_keeps_the_failure(reason):
    reply, meta = check_handling.claims(failed(reason=reason), {}, computed(MOST), "on")
    assert not reply.ok and meta["claim"]["verdict"] in ("confirmed", "unverified")
    assert check_handling.passed(meta) == "pass"


def test_the_switch_is_off_by_default_and_recorded():
    assert PlanPolicy().check_claims == "off"
    assert PlanPolicy(check_claims="on").record()["check_claims"] == "on"


def test_the_step_span_keeps_the_verdicts_with_check_log_on():
    policy = PlanPolicy(plan_check="on", check_fail="shadow", check_log="on")
    out = check_handling.attributes(policy, final="adopted", first={"claim": {"verdict": "unverified"}},
                                    again={"replan": "placed", "check": {"claim": {"verdict": "refuted"}}})
    assert "unverified" in out["check.claim"] and "refuted" in out["check.claim_again"]


# ---------------------------------------------------------------- the pipeline: a made-up table and a mock model

QUESTION = "2031년 응답자 수가 가장 많은 희망직종은?"
# every trade (재봉공, 요리사, 수의사; 인증 계) ranked. The made-up table's values grow with the code, so the order is
# 수의사, 요리사, 재봉공
RANK = json.dumps({"steps": [
    {"id": "m", "op": "map", "axis": "희망직종별", "codes": ["01", "02", "03"],
     "body": [{"id": "s", "op": "select", "item": {"codes": ["T1"]},
               "dims": {"희망직종별": {"codes": ["*"]}, "인증유무별": {"codes": ["00"]}},
               "periods": {"kind": "list", "periods": ["2031"]}}], "result": "s"},
    {"id": "k", "op": "rank", "of": "m", "pick": "max", "keep": 1}],
    "show": ["k"], "present": "extreme"}, ensure_ascii=False)


def claim(reason, kind="cell"):
    return json.dumps({"ok": False, "kind": kind, "reason": reason}, ensure_ascii=False)


WRONG_CLAIM = claim("가장 응답자가 많은 직종은 수의사가 아닌 요리사입니다.")
RIGHT_CLAIM = claim("가장 응답자가 많은 직종은 요리사가 아닌 수의사입니다.")


def ask(*checks, **policy):
    replies = list(checks)

    def say(system, user):
        if system in (plan_check.SYSTEM_PROMPT, plan_check.ASKED_PROMPT):
            return replies.pop(0) if len(replies) > 1 else replies[0]
        if system == write.SYSTEM_PROMPT:
            return RANK
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    bot = StatPipeline(table(TRADE, CERT), client=client, org_id="101",
                       policy=PlanPolicy(fallback="refuse", plan_check="on", check_log="on", **policy))
    return bot.ask(QUESTION), client


def final(answer):
    found = [s for s in answer.decision_metadata.get("spans", []) if s["name"] == check_handling.SPAN]
    return found[0]["attributes"] if found else {}


def test_a_ranking_the_checker_misjudged_is_answered():
    answer, client = ask(WRONG_CLAIM, check_fail="on", check_claims="on")
    span = final(answer)
    assert answer.stat_answer.outcome == "answered" and span["check.final"] == "pass:claim_refuted"
    assert plan_check.DOUBT not in [c.text for c in answer.stat_answer.caveats]


def test_off_the_same_failure_is_handled_as_before():
    on, _ = ask(WRONG_CLAIM, WRONG_CLAIM, check_fail="shadow", check_claims="on")
    off, _ = ask(WRONG_CLAIM, WRONG_CLAIM, check_fail="shadow")
    assert final(on)["check.final"] == "pass:claim_refuted"
    assert final(off)["check.final"] != "pass:claim_refuted" and "check.claim" not in final(off)


def test_a_claim_the_values_agree_with_keeps_the_failure():
    answer, _ = ask(RIGHT_CLAIM, RIGHT_CLAIM, check_fail="shadow", check_claims="on")
    span = final(answer)
    assert span["check.final"] != "pass:claim_refuted" and "confirmed" in span.get("check.claim", "")
