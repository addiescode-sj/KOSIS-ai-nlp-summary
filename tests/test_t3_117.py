"""T3-117 (PlanPolicy.answer_pick): the facts the sentence must cite and the key number, picked before compose.

"off" changes nothing (no call, the prompt as before); "on" tags the rest of main [계산 근거] and verify asks only for
the picked facts; "shadow" picks and records only. A pick that fails its checks, or a failed call, leaves main.
"""

from __future__ import annotations

import pytest

from kosis_chat.compose import compose, pick
from kosis_chat.compose.verify import verify
from kosis_chat.compute import Computed
from kosis_chat.data.loader import load_table
from kosis_chat.llm.model import LLMResult, MockClient
from kosis_chat.llm.model import STATUS_API_ERROR
from kosis_chat.pipeline import StatPipeline, _part_policy
from kosis_chat.schemas.resources import PlanPolicy

from kosis_ai.schemas import Fact, FactPart, StatResult, TextPart  # isort: skip

DIFF_Q = "2023년 남자 가상 인구는 2022년보다 얼마나 늘었어?"  # f1 2022, f2 2023, f3 차이, f4 증감률 (main: all four)


def _client(pick_reply, sentence='{"answer": "2023년 남자 가상 인구는 2022년보다 {f3} 늘었습니다."}'):
    def say(system, user):
        if system == pick.SYSTEM_PROMPT:
            return pick_reply
        return sentence
    return MockClient(say)


def _ask(pop_path, mode, client, question=DIFF_Q):
    policy = PlanPolicy(answer_pick=mode) if mode is not None else None
    return StatPipeline(load_table(pop_path), client=client, org_id="101", policy=policy).ask(question)


def _spans(answer, name):
    return [s for s in answer.decision_metadata["spans"] if s["name"] == name]


def _compose_users(client):
    return [u for s, u in client.calls if s == compose.SYSTEM_PROMPT]


# ---------------------------------------------------------------- off: as before


@pytest.mark.parametrize("mode", [None, "off"])
def test_off_makes_no_call_and_cites_every_main_fact(pop_path, mode):
    client = _client('{"answer": [3], "key": 3}')
    answer = _ask(pop_path, mode, client)
    assert not any(s == pick.SYSTEM_PROMPT for s, _ in client.calls)
    assert "answer_pick" not in answer.decision_metadata and not _spans(answer, "answer_pick")
    user = _compose_users(client)[0]
    assert "[계산 근거]" not in user and user.count("[반드시 인용]") == 4
    # the sentence citing only the difference misses main facts: sent back, then the template (as before)
    assert answer.decision_metadata["compose"] == "template"
    assert all("verify.reasons" not in s["attributes"] for s in _spans(answer, "verify"))


# ---------------------------------------------------------------- on


def test_on_cites_the_picked_facts_and_tags_the_rest(pop_path):
    client = _client('{"answer": [3], "key": 3}')
    answer = _ask(pop_path, "on", client)
    user = _compose_users(client)[0]
    assert "{f3} [반드시 인용]" in user
    assert all(f"{{{i}}} [계산 근거]" in user for i in ("f1", "f2", "f4"))
    assert "[계산 근거]\n- [계산 근거] 사실은" in user
    assert answer.decision_metadata["compose"] == "model"  # verify asks only for f3
    meta = answer.decision_metadata["answer_pick"]
    assert meta == {"mode": "on", "by": "llm", "status": "ok", "applied": True, "key": "f3", "cite_ids": ["f3"]}
    (span,) = _spans(answer, "answer_pick")
    assert span["attributes"]["pick.key"] == "f3" and span["attributes"]["pick.applied"] is True
    assert span["attributes"]["pick.answer"] == "f3"
    # the pick call comes first, then the sentence (one compose call)
    names = [s["name"] for s in answer.decision_metadata["spans"]]
    assert names.index("answer_pick") < names.index("compose") and names.count("compose") == 1


def test_on_a_retry_keeps_the_pick_and_the_reasons_are_recorded(pop_path):
    client = _client('{"answer": [3, 4], "key": 3}')  # the sentence cites f3 only: f4 is missing
    answer = _ask(pop_path, "on", client)
    users = _compose_users(client)
    assert len(users) == 2 and "{f4} [반드시 인용]" in users[1] and "{f1} [계산 근거]" in users[1]
    assert sum(s == pick.SYSTEM_PROMPT for s, _ in client.calls) == 1  # picked once per question
    reasons = [s["attributes"].get("verify.reasons") for s in _spans(answer, "verify")]
    assert reasons and all(r and "빠진 사실: {f4}" in r for r in reasons)


def test_shadow_picks_and_records_but_answers_as_off(pop_path):
    client = _client('{"answer": [3], "key": 3}')
    answer = _ask(pop_path, "shadow", client)
    assert "[계산 근거]" not in _compose_users(client)[0]
    meta = answer.decision_metadata["answer_pick"]
    assert meta["applied"] is False and meta["key"] == "f3" and meta["cite_ids"] == ["f3"]
    assert answer.decision_metadata["compose"] == "template"  # as off


@pytest.mark.parametrize(("reply", "status"), [
    ('{"answer": [9], "key": 9}', "out_of_range"),
    ('{"answer": [3], "key": 1}', "key_not_in_answer"),
    ('{"answer": [1, 2], "key": 2}', "no_computed"),  # floor 1: main computed something, the pick says none of it
])
def test_a_pick_that_fails_its_checks_leaves_main(pop_path, reply, status):
    client = _client(reply)
    answer = _ask(pop_path, "on", client)
    assert answer.decision_metadata["answer_pick"]["status"] == status
    assert answer.decision_metadata["answer_pick"]["applied"] is False
    assert "[계산 근거]" not in _compose_users(client)[0]


def test_a_failed_call_leaves_main(pop_path):
    def say(system, user):
        if system == pick.SYSTEM_PROMPT:
            return LLMResult(text="", status=STATUS_API_ERROR, error="down")
        return '{"answer": "{f1} {f2} {f3} {f4}"}'
    answer = _ask(pop_path, "on", MockClient(say))
    meta = answer.decision_metadata["answer_pick"]
    assert meta["applied"] is False and meta["status"] != "ok" and meta["key"] is None
    assert answer.stat_answer.outcome == "answered"


def test_one_fact_with_a_value_is_the_key_without_a_call(pop_path):
    client = _client('{"answer": [1], "key": 1}', sentence='{"answer": "2023년 남자 가상 인구는 {f1}입니다."}')
    answer = _ask(pop_path, "on", client, question="2023년 남자 가상 인구는?")
    assert not any(s == pick.SYSTEM_PROMPT for s, _ in client.calls)
    (span,) = _spans(answer, "answer_pick")
    assert span["attributes"]["pick.by"] == "rule" and span["attributes"]["pick.key"] == "f1"


# ---------------------------------------------------------------- the pick module


def _fact(fid, value, *, period=None, dims=None, derivation=None, unit="명"):
    return Fact(id=fid, value=value, period=period, dims=dims or {}, derivation=derivation, unit=unit, round=1 if derivation else None,
                source_ref=None if derivation else f"T|I|{fid}|{period or '2023'}")


def _computed(facts, main, picked=None):
    return Computed(result=StatResult(facts=facts), main=main, picked=picked or {})


def test_floor_two_adds_every_ranked_place():
    facts = [_fact("f1", 10, period="2023", dims={"지역": "가"}), _fact("f2", 8, period="2023", dims={"지역": "나"}),
             _fact("f3", 6, period="2023", dims={"지역": "다"}), _fact("f4", 2, derivation="f1 - f2")]
    computed = _computed(facts, ["f1", "f2", "f3", "f4"], {"winner": "f1", "runner_up": "f2", "place_3": "f3"})
    got, why = pick.checked(pick.PickReply(answer=[1, 4], key=1), pick.candidates(computed), computed)
    assert why == "" and got.cite_ids == ["f1", "f2", "f3", "f4"] and got.added == ["f2", "f3"] and got.key == "f1"


def test_a_symbol_in_main_is_cited_as_before():
    facts = [_fact("f1", 10, period="2022"), _fact("f2", None, period="2023"), _fact("f3", 5, period="2021"),
             _fact("f4", 5, derivation="f1 - f3")]
    computed = _computed(facts, ["f1", "f2", "f3", "f4"])
    cands = pick.candidates(computed)
    assert [f.id for f in cands] == ["f1", "f3", "f4"]
    got, _ = pick.checked(pick.PickReply(answer=[3], key=3), cands, computed)
    assert got.cite_ids == ["f2", "f4"]


def test_cards_name_inputs_and_do_not_guess_an_unknown_formula():
    facts = [_fact("f1", 10, period="2022", dims={"지역": "가"}), _fact("f2", 12, period="2023", dims={"지역": "가"}),
             _fact("f3", 2, derivation="f2 - f1"), _fact("f4", 7, derivation="f2 - f1 - f3")]
    computed = _computed(facts, ["f3", "f4"])
    lines = pick.cards(pick.candidates(computed), computed)
    assert lines[0].startswith("[1] 차이(2023년 가와 2022년 가)")
    assert lines[1].startswith("[2] 계산한 값(") and "[1]" in lines[1]


def test_needed_only_with_a_computed_fact_and_two_values():
    cell, other, d = _fact("f1", 1, period="2022"), _fact("f2", 2, period="2023"), _fact("f3", 1, derivation="f2 - f1")
    assert pick.needed([cell, other, d]) and not pick.needed([cell, other]) and not pick.needed([d])


def test_compose_and_verify_with_cite_ids():
    facts = [_fact("f1", 10, period="2022"), _fact("f2", 12, period="2023"), _fact("f3", 2, derivation="f2 - f1")]
    computed = _computed(facts, ["f1", "f2", "f3"])
    assert compose.user_prompt("q", computed) == compose.user_prompt("q", computed, cite_ids=None)
    parts = [TextPart(text="늘었습니다 "), FactPart(fact_id="f3")]
    assert any("빠진 사실" in p for p in verify(parts, computed))
    assert not any("빠진 사실" in p for p in verify(parts, computed, ["f3"]))


def test_a_part_of_per_table_picks_nothing():
    assert _part_policy(PlanPolicy(answer_pick="on")).answer_pick == "off"


# ---------------------------------------------------------------- review fixes (Fable 5.2, 12/8)


def test_an_empty_pick_fails_open_without_a_format_retry(pop_path):
    client = _client('{"answer": [], "key": 3}')
    answer = _ask(pop_path, "on", client)
    assert answer.decision_metadata["answer_pick"]["status"] == "empty"
    assert sum(s == pick.SYSTEM_PROMPT for s, _ in client.calls) == 1


def test_too_many_facts_are_left_as_main():
    facts = [_fact(f"f{i}", i, period=str(2000 + i)) for i in range(1, pick.MAX_CARDS + 1)]
    facts.append(_fact("f99", 1, derivation="f2 - f1"))
    assert not pick.needed(facts) and pick.needed(facts[:3] + facts[-1:])


def test_a_raising_check_fails_open(pop_path, monkeypatch):
    def boom(*a, **k):
        raise KeyError("x")
    monkeypatch.setattr(pick, "checked", boom)
    client = _client('{"answer": [3], "key": 3}')
    answer = _ask(pop_path, "on", client)
    assert answer.decision_metadata["answer_pick"]["status"] == "error"
    assert "[계산 근거]" not in _compose_users(client)[0] and answer.stat_answer.outcome == "answered"


def test_cards_without_a_period_and_long_inputs():
    cells = [_fact(f"f{i}", i, dims={"지역": f"곳{i}"}) for i in range(1, 7)]
    total = _fact("f7", 21, derivation=" + ".join(f"f{i}" for i in range(1, 7)))
    computed = _computed([*cells, total], ["f7", "f1"])
    lines = pick.cards(pick.candidates(computed), computed)
    assert lines[0].startswith("[1] 합계(") and "외 2개" in lines[0] and not lines[1].startswith("[2] 년")
