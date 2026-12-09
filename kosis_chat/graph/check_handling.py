"""T3-120: what the plan_check nodes (graph/adapters.py one table, graph/multi.py several) do with a check, shared.

- R2/R7 (PlanPolicy.check_asked): combined(): what the checker says was asked, compared with the plan by code
  (analyze/asked_match.py); with "on" a missing operation or a share of a cell over itself fails the check even when
  the checker passed it.
- R1 (PlanPolicy.check_fail): a failed check is handled by its kind. refusal(): the refusal code writes for it, in the
  reasons of kosis_ai.schemas.RefusalReason (no new reason): cell confirmed -> no_item, another cell -> out_of_scope
  (READ_MESSAGE), period -> no_period, a calculation not made -> out_of_scope with the main repo's calculation message ("'…'는 아직 계산하지 못해 답하지
  않았습니다.", as its T3-109 S2 refusals, so it ends the turn there without searching again).
- R0 (PlanPolicy.check_log): attributes(): the step span "plan_check.result". check.final is kept whenever check_fail is not
  "off" (the main repo reads it), the rest only with check_log "on".
- T3-128 (PlanPolicy.check_claims): claims(): a failed check whose reason claims a place or an order among the answer's
  ranked candidates is settled by code against the ranking (analyze/check_claims.py); refuted, it passes (check.final
  "pass:claim_refuted", passed()).
"""

from __future__ import annotations

from kosis_chat.analyze import asked_match, check_claims, plan_check

from kosis_ai.schemas import Refusal  # isort: skip

# the step span of the node (T3-120). Not "plan_check": the main repo keeps no step record named as a live graph node
SPAN = "plan_check.result"
# the kinds a failed check is refused for when the model's plan does not mend it (condition, other: as before)
REFUSED_KINDS = frozenset({"cell", "period", "missing_step", "formula", "shape", "ratio_direction"})
# the main repo's calculation refusal (kosis_agent.graph.answer_checks.CALC_REFUSAL): the same words, so that a turn
# refused here is not searched again there
CALC_MESSAGE = "'{what}'는 아직 계산하지 못해 답하지 않았습니다."
CELL_MESSAGE = "질문에 필요한 '{names}' 값이 이 표에 없어 답하지 않았습니다."
PERIOD_MESSAGE = "질문이 묻는 시점을 이 표에서 읽지 못해 답하지 않았습니다."
# a cell the checker found wrong that the replan did not mend (no calculation is missing: the cell read is the fault;
# 12/8 r1: the calculation's words read wrongly there). The main repo ends the turn on the span, not on these words
READ_MESSAGE = "질문이 묻는 값을 이 표에서 맞게 읽지 못해 답하지 않았습니다."


def handling(policy) -> str:
    """check_fail as it applies: only where a failed check is acted on (plan_check "on")."""
    return policy.check_fail if policy.plan_check == "on" else "off"


def combined(reply, meta: dict, question: str, plan, facts, mode: str, names=()):
    """(the verdict, meta) once what was asked is compared with the plan. mode: PlanPolicy.check_asked. names: the
    tables' names, squashed (asked_match.table_names). A check that could not be made (reply None) stays None: it
    passes, as before."""
    if reply is None or mode == "off" or "asked" not in meta:
        return reply, meta
    try:
        found = asked_match.match(question, meta["asked"], plan, facts, names)
    except Exception as exc:  # noqa: BLE001  a comparison that fails changes nothing
        return reply, meta | {"match": {"error": type(exc).__name__}}
    meta = meta | {"match": found.record()}
    if mode == "on" and reply.ok and found.failed:
        kind = "missing_step" if found.missing else ("cell" if found.metrics_missing else "formula")
        reply = plan_check.CheckReply(ok=False, kind=kind, reason=asked_match.reason(found))
        meta = meta | {"ok": False, "kind": kind, "reason": reply.reason, "by": "match"}
    return reply, meta


def claims(reply, meta: dict, computed, mode: str, indexes=(), lacks=None):
    """T3-128: (the verdict, meta) once the claims of a failed check's reason are compared with the computed ranking.
    mode: PlanPolicy.check_claims. Only a failure the checker made (not the comparison's, by "match"), of a kind about
    the values read (check_claims.KINDS), with nothing the comparison found missing, no name code confirms the table
    lacks (lacks(reply, meta): the node's own lacking(), checked first so that a cell refusal stays one), and an
    answer with exactly one ranking. indexes: the tables' indexes, or a function giving them (a name that is a total or holds others is never
    settled). A refuted claim passes the check (meta by "claim", the checker's kind and reason kept as failed_kind /
    failed_reason); any other verdict leaves it failed and is recorded (meta "claim")."""
    if mode != "on" or reply is None or reply.ok or reply.kind not in check_claims.KINDS or meta.get("by") == "match":
        return reply, meta
    found = meta.get("match") or {}
    if isinstance(found, dict) and (found.get("missing") or found.get("metrics_missing")):
        return reply, meta
    try:
        if lacks is not None and lacks(reply, meta):
            return reply, meta
    except Exception:  # noqa: BLE001  not confirmed either way: left as it was
        return reply, meta
    ranks = [r for r in (getattr(computed, "ranks", None) or []) if len(r) >= 2]
    if len(ranks) != 1:
        return reply, meta | {"claim": {"verdict": check_claims.NONE, "claims": 0, "why": f"ranks:{len(ranks)}"}}
    try:
        indexes = indexes() if callable(indexes) else indexes  # read only once the switch is on
        upper = frozenset().union(*(check_claims.uppers(index, ranks[0]) for index in indexes))
        verdict = check_claims.judge(reply.reason, ranks[0], upper)
    except Exception as exc:  # noqa: BLE001  a judgement that fails changes nothing
        return reply, meta | {"claim": {"verdict": "error", "why": type(exc).__name__}}
    meta = meta | {"claim": verdict.record()}
    if verdict.verdict != check_claims.REFUTED:
        return reply, meta
    passed_reply = plan_check.CheckReply(ok=True, kind=None, reason="")
    return passed_reply, meta | {"ok": True, "kind": None, "reason": "", "by": "claim", "failed_kind": reply.kind,
                                 "failed_reason": reply.reason[:300]}


def passed(meta: dict) -> str:
    """check.final of a check that passed: "pass:claim_refuted" when code refuted the failure's claim (T3-128)."""
    return "pass:claim_refuted" if meta.get("by") == "claim" else "pass"


def hints(reply, meta: dict, mode: str = "off") -> list[str]:
    """The replan's hints: the check's reason, and with check_asked "on" what the comparison found missing (T3-120;
    "shadow" leaves the replan's prompt as before)."""
    out = [plan_check.hint(reply)]
    found = meta.get("match") or {}
    missing = [asked_match.OP_NAMES.get(op, op) for op in found.get("missing") or []]
    missing += [f"지표 '{m}' 읽기" for m in found.get("metrics_missing") or []]
    if missing and mode == "on":
        out.append(plan_check.match_hint(missing))
    return out


def lacking(reply, meta: dict, index, table_name: str) -> list[str]:
    """R1 cell: the names the answer needs that the table does not hold, when code confirms a failed check of kind cell
    ([] when it does not: the check goes to the model's plan as any other)."""
    if reply is None or reply.ok:
        return []
    try:
        return asked_match.cell_confirmed(reply.kind, meta.get("asked"), index, table_name)
    except Exception:  # noqa: BLE001  not confirmed
        return []


def refusal(kind: str | None, meta: dict, index, names: list[str] = ()) -> Refusal | None:
    """The refusal of a failed check of this kind that the model's plan did not mend; None: as before (the first answer
    with plan_check.DOUBT)."""
    if names:
        return Refusal(reason="no_item", message=CELL_MESSAGE.format(names=", ".join(names)))
    if kind not in REFUSED_KINDS:
        return None
    if kind == "cell":
        return Refusal(reason="out_of_scope", message=READ_MESSAGE)
    if kind == "period":
        periods = list(getattr(index, "periods", []) or [])
        return Refusal(reason="no_period", message=PERIOD_MESSAGE,
                       available=f"{periods[0]}~{periods[-1]}" if periods else None)
    missing = (meta.get("match") or {}).get("missing") or []
    asked = [op for op in ((meta.get("asked") or {}).get("ops") or []) if op in asked_match.OP_NAMES]
    ops = missing or asked
    what = ", ".join(asked_match.OP_NAMES[op] for op in ops) if ops else "질문이 묻는 계산"
    return Refusal(reason="out_of_scope", message=CALC_MESSAGE.format(what=what))


def model_failed(written) -> bool:
    """The replan's model call itself failed (a timeout, an API error, a reply out of format: meta *_status, written only
    when the call is not OK). Then nothing was mended or not: the first answer with DOUBT stands, as before."""
    return any(k.endswith("_status") for k in (getattr(written, "meta", None) or {}))


def refusable(again: dict) -> bool:
    """R1: a failed check is refused only when the model's own plan was written and did not mend it (placed and failing
    its check or its compute, or written and not placed); not when the replan raised or its call failed."""
    return again.get("replan") not in ("error", None) and not again.get("model_failed")


def attributes(policy, *, final: str, first: dict | None = None, again: dict | None = None) -> dict:
    """The step span's attributes: check.final always (it is made only when check_log is "on" or check_fail is not
    "off"); the rest with check_log "on". final: pass | pass:claim_refuted (T3-128) | failed (plan_check "shadow") | unchecked | adopted | kept_doubt |
    refused:<kind> | would_refuse:<kind> (check_fail "shadow") | refused:calculation (the T3-112 replan of a rules'
    plan the calculation refused, as before). <kind>: a check kind, or cell_lacking (a cell code confirmed lacking)."""
    out: dict = {"check.final": final}
    if policy.check_log != "on":
        return out
    first, again = first or {}, again or {}
    if "match" in first:
        out["check.match"] = str(first["match"])[:300]
    if "claim" in first:  # T3-128
        out["check.claim"] = str(first["claim"])[:200]
    second = (again or {}).get("check") or {}
    if isinstance(second, dict) and "claim" in second:  # T3-128: the check of the model's own plan
        out["check.claim_again"] = str(second["claim"])[:200]
    if again:
        out["replan.route"] = str(again.get("replan", ""))
        out["replan.adopted"] = final == "adopted"
        out["replan.why"] = _why(final, again)
    return out


def _why(final: str, again: dict) -> str:
    if final == "adopted":
        return "adopted"
    if again.get("replan") == "error":
        return f"error:{again.get('error', '')}"
    if again.get("model_failed"):
        return "model_failed"
    if again.get("replan") == "skipped":
        return "skipped:cell"
    if again.get("replan") != "placed":
        return "not_placed"
    if "compute" in again:
        return f"compute:{again['compute']}"
    return "second_check_failed"


def wanted(policy) -> bool:
    """Is the step span made (T3-120)? Not with check_log and check_fail both "off": the spans are as before."""
    return policy.check_log == "on" or policy.check_fail != "off"


__all__ = ["CALC_MESSAGE", "CELL_MESSAGE", "PERIOD_MESSAGE", "READ_MESSAGE", "REFUSED_KINDS", "SPAN", "attributes", "claims",
           "combined", "handling", "hints", "lacking", "model_failed", "passed", "refusable", "refusal", "wanted"]
