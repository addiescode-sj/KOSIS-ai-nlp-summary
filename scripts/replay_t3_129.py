"""Replay logged "A 대비 B 비율" turns through the rules and the rewrite guard on local data (T3-129).

    python scripts/replay_t3_129.py <cases.json> [--workspace DIR] [--pipeline]

cases.json (e.g. plans/T3-129-cases.json): {"rules": {PlanRulesIn switches}, "cases": [{"id", "table" (a tables.csv
key), "question" (as the calculation module got it), "rewrite" (the logged table rewrite), "expected" (a number)}]}.
The data folder is <KOSIS_WORKSPACE>/data (--workspace sets KOSIS_WORKSPACE). No model is called: the logged rewrite
stands for the model's reply.

For each case, as the one-table graph does with PlanPolicy.table_rewrite "always" (graph/adapters.py rewritten):
  before: ratio_dir "off"; the rewrite's plan is used when the rules place it and table_rewrite.lost finds nothing;
  after:  ratio_dir "level"; the same, and a rewrite whose plan loses the question's reference (reference_lost) is not
          used.
Prints the answer's last cited value and unit of each, whether the rewrite was used, and OK when the after value is
the expected one (to 0.01). Exit 0 when every case is OK, 1 otherwise, 2 for a bad file.

--pipeline: the whole one-table graph (StatPipeline) with the production switches (PRODUCTION below, today = the run's
date), ratio_dir "off" (before) and "level" (after). The model is a mock (MockClient): the table-rewrite prompt gets
the logged rewrite, the checker {"ok": true}, the answer pick an empty reply (main as before), the plan prompts a reply
that places nothing, compose a fixed sentence. Prints, per case and side: the last fact's value and unit, the route,
whether the rewrite was used (and what it lost), and whether the rules place the question as asked (original built).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

TOLERANCE = 0.01
# the production PlanPolicy (12/9) less ratio_dir and today (set per run)
PRODUCTION = {"fallback": "refuse", "plan_check": "on", "check_fail": "shadow", "check_asked": "shadow", "check_log": "on",
              "table_rewrite": "always", "region_short": "on", "period_cap": "on", "rank_n": "on", "rank_totals": "on",
              "unit_label": "on", "group_sum": "chain", "plan_layout": "v4", "proj_note": "on", "ask_shape": "on",
              "answer_pick": "on", "confidence": "model_wide"}


def _answer(res, plan, built, default):
    from kosis_chat.compute.node import step_compute
    from kosis_chat.compute.schemas import ComputeIn

    done = step_compute(ComputeIn(plan=plan, built=built, default_applied=default), res)
    if done.route == "refused":
        return None, f"refused:{done.refusal.reason}"
    facts = {f.id: f for f in done.computed.result.facts}
    last = facts[done.computed.main[-1]]
    return last.value, last.unit


def _route(res, question: str, rewrite: str, flags: dict, level: bool):
    """(value, unit, rewrite used, what was lost) of one question with its logged rewrite."""
    from kosis_chat.analyze import table_rewrite
    from kosis_chat.analyze.node import step_plan_rules
    from kosis_chat.analyze.schemas import PlanRulesIn
    from kosis_chat.judge.node import step_judge
    from kosis_chat.judge.schemas import JudgeIn

    default = step_judge(JudgeIn(question=question), res).verdict.default_applied
    first = step_plan_rules(PlanRulesIn(question=question, default_applied=default, ratio_dir=level, **flags), res)
    again = step_plan_rules(PlanRulesIn(question=rewrite, default_applied=default, ratio_dir=level, **flags), res)
    lost: list[str] = []
    used = again.route == "built"
    if used:
        lost = table_rewrite.lost(first.rule, again.rule, settled=first.route == "built", index=res.index,
                                  question=question)
        if level and table_rewrite.reference_lost(first.built, again.built):
            lost.append("reference")
        used = not lost
    if used:
        value, unit = _answer(res, again.rule.model_copy(update={"question": question}), again.built, default)
    elif first.route == "built":
        value, unit = _answer(res, first.rule, first.built, default)
    else:
        value, unit = None, f"unresolved:{first.unresolved}"
    return value, unit, used, lost


def _mock(rewrite: str):
    from kosis_chat.analyze import fill, plan_check, table_rewrite, table_slots, write
    from kosis_chat.compose import pick
    from kosis_chat.llm.model import MockClient

    checked = json.dumps({"asked": {"ops": [], "answer": "value", "n": None, "whole": None, "needs": []},
                          "ok": True, "kind": None, "reason": ""}, ensure_ascii=False)

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return json.dumps({"question": rewrite}, ensure_ascii=False)
        if system in (plan_check.SYSTEM_PROMPT, plan_check.ASKED_PROMPT):
            return checked
        if system in (pick.SYSTEM_PROMPT, table_slots.SYSTEM_PROMPT):
            return "{}"
        if system in (write.SYSTEM_PROMPT, fill.SYSTEM_PROMPT):
            return "계획 없음"
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    return MockClient(say)


def _pipeline(table, org_id, case: dict, level: bool, today) -> tuple:
    """(value, unit, route, rewrite meta, original built) of one case on the whole one-table graph."""
    from kosis_chat.analyze.node import step_plan_rules
    from kosis_chat.analyze.schemas import PlanRulesIn
    from kosis_chat.judge.node import step_judge
    from kosis_chat.judge.schemas import JudgeIn
    from kosis_chat.pipeline import StatPipeline
    from kosis_chat.schemas.resources import PlanPolicy

    policy = PlanPolicy(**PRODUCTION, today=today, ratio_dir="level" if level else "off")
    bot = StatPipeline(table, client=_mock(case["rewrite"]), org_id=org_id, policy=policy)
    answer = bot.ask(case["question"])
    meta = answer.decision_metadata
    facts = answer.stat_answer.result.facts if answer.stat_answer is not None else []
    value, unit = (facts[-1].value, facts[-1].unit) if facts else (None, answer.status)
    res = bot.resources
    default = step_judge(JudgeIn(question=case["question"]), res).verdict.default_applied
    first = step_plan_rules(PlanRulesIn(question=case["question"], default_applied=default, today=today,
                                        group_sum=True, group_chain=True, ask_shape=True, rank_totals=True,
                                        ratio_dir=level), res)
    return value, unit, meta.get("route"), (meta.get("rewrite") or {}).get("on", {}), first.route == "built"


def main_pipeline(cases: list[dict]) -> int:
    from datetime import date

    from kosis_chat.adapters.parquet import load_table
    from kosis_chat.api import table_path
    from kosis_chat.render.source import org_id_from_table_path

    today = date.today()
    tables: dict = {}
    ok = 0
    for case in cases:
        key = case["table"]
        if key not in tables:
            path = table_path(key)
            tables[key] = (load_table(path), org_id_from_table_path(path))
        table, org_id = tables[key]
        sides = {}
        for level in (False, True):
            value, unit, route, rewrite, built = _pipeline(table, org_id, case, level, today)
            sides[level] = (value, unit)
            print(f"{case['id']} {key} {'level' if level else 'off  '} | {value} {unit} | route {route} | rewrite used "
                  f"{rewrite.get('used')} lost {rewrite.get('lost')} | original built {built}")
        value, unit = sides[True]
        good = value is not None and unit == "%" and abs(value - float(case["expected"])) <= TOLERANCE
        ok += good
        print(f"{case['id']} expected {case['expected']} % | {'OK' if good else 'FAIL'}")
    print(f"pipeline {ok}/{len(cases)} OK")
    return 0 if ok == len(cases) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--workspace", help="sets KOSIS_WORKSPACE (the folder that holds data/)")
    parser.add_argument("--pipeline", action="store_true", help="the whole one-table graph with production switches")
    args = parser.parse_args(argv)
    if args.workspace:
        os.environ["KOSIS_WORKSPACE"] = args.workspace
    try:
        spec = json.loads(args.cases.read_text(encoding="utf-8"))
        cases, flags = spec["cases"], dict(spec.get("rules") or {})
    except (OSError, ValueError, KeyError) as exc:
        print(f"bad cases file: {exc}", file=sys.stderr)
        return 2
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.pipeline:
        return main_pipeline(cases)

    from kosis_chat.adapters.parquet import load_table
    from kosis_chat.api import table_path
    from kosis_chat.schemas.resources import load_resources

    loaded: dict = {}
    ok = 0
    for case in cases:
        key = case["table"]
        if key not in loaded:
            loaded[key] = load_resources(load_table(table_path(key)))
        res = loaded[key]
        b_value, b_unit, b_used, _ = _route(res, case["question"], case["rewrite"], flags, level=False)
        a_value, a_unit, a_used, a_lost = _route(res, case["question"], case["rewrite"], flags, level=True)
        good = a_value is not None and a_unit == "%" and abs(a_value - float(case["expected"])) <= TOLERANCE
        ok += good
        print(f"{case['id']} {key} | before {b_value} {b_unit} (rewrite used {b_used}) | after {a_value} {a_unit} "
              f"(rewrite used {a_used}, lost {a_lost}) | expected {case['expected']} % | {'OK' if good else 'FAIL'}")
    print(f"{ok}/{len(cases)} OK")
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
