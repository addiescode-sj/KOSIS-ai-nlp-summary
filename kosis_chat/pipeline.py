"""C pipeline: numbers by code, sentences by the model (docs/plans/20261024-c-compute-pipeline/PLAN.md).

judge (rules) -> analyze (rules, the model fills what they leave open) -> compute -> compose (model, {f1} citations)
-> verify (one retry, then a code template) -> render. StatPipeline.ask returns the same Answer as Chatbot.ask, with
the finished StatAnswer in Answer.stat_answer. A question neither the rules nor the fill can place is planned by the
model as v3 blocks (analyze_plan, S5b; code still computes), and only when that fails too goes to the compact-v2
chatbot. A plan that names something several codes could be asks back (outcome clarify).
S6: the answer also records its caveats (shown as '참고:' lines), the facts shown beside it (context_fact_ids: the
other scenarios of a projection the question did not choose, a newer period), a table of targets by periods, and an
ask-back's options with their codes (clarify_choices).
T1-28 S3a/S3b: every step is a stage node (judge/ analyze/ compute/ compose/ chart/ render/ node.py, legacy/fallback.py:
step_<name>(In, StatResources) -> Out). The model steps get a ModelAccess (llm=) and return their calls as LLMCall
records; the Answer and its spans are made from the records (graph/legacy.py, graph/spans.py).
T1-28 S4: ask runs the steps as a LangGraph graph (graph/build.py: node table, conditional edges, the chart branch
beside compose, the compose <-> verify loop); the manual router it replaced is kept only as the reference of
tests/test_graph_parity.py.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import date

import kosis_chat.shared.patterns  # noqa: F401  first: puts src/ on the path when kosis_ai is not installed (S6 removes)
from kosis_chat.analyze.rules import build_plan
from kosis_chat.config import Settings, load_settings, settings_from_llm
from kosis_chat.graph.build import StatContext, build_graph, run
from kosis_chat.graph.legacy import FALLBACK_PROMPT, Chatbot, add_usage, answer_of  # noqa: F401  add_usage: old name
from kosis_chat.graph.spans import llm_attributes
from kosis_chat.judge.question import region_short, year_wide  # T3-120 R3
from kosis_chat.shared.rank_n import rank_n
from kosis_chat.shared.numbers import unit_label  # T3-110 R5
from kosis_chat.shared.periods import period_cap  # T3-107
from kosis_chat.llm import compose  # the old path kept: pipeline.VERSION is kosis_chat.llm.compose.VERSION (Phase 2)
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_API_ERROR, STATUS_INPUT_TOO_LONG, STATUS_TIMEOUT, LLMClient
from kosis_chat.llm.providers import build_client
from kosis_chat.prepare.schemas import TableInput
from kosis_chat.render.node import causal_note
from kosis_chat.judge.subtotal import subtotal_fix  # T3-120 R8
from kosis_chat.render.text import proj_note  # T3-120 P2
from kosis_chat.schemas.answer import Answer
from kosis_chat.schemas.resources import LLMConfig, MultiResources, PlanPolicy, StatResources, load_resources

VERSION = compose.VERSION
# Kept by name for callers of the old pipeline module (T1-28 S3b): FALLBACK_PROMPT is legacy/fallback.py's,
# add_usage graph/legacy.py's, _llm_attributes graph/spans.py llm_attributes.
_llm_attributes = llm_attributes
_causal_note = causal_note  # T1-28 S3a: moved to render/node.py (the same function)


def _plan_access(owner) -> ModelAccess | None:
    """The planning steps' model access when the pipeline's PlanPolicy names a model (T1-34 P1-b), else None (those
    steps then use the pipeline's model). The client is built on first use, as the pipeline's own is."""
    config = owner.policy.plan_llm
    if config is None:
        return None

    def client() -> LLMClient:
        if owner._plan_client is None:
            owner._plan_client = build_client(config)
        return owner._plan_client

    return ModelAccess(client=client, model_name=lambda: config.model, retry_interval=owner.retry_interval,
                       max_input_tokens=config.max_input_tokens)


def _part_policy(policy: PlanPolicy) -> PlanPolicy:
    """T3-112: the policy a part of per_table / chain is read with: no check and no rewrite of every question (one value
    read; the whole answer is checked after its formula, _whole_check). "always" reads as "on": a part the rules leave
    unresolved is still rewritten in the table's names."""
    rewrite = "on" if policy.table_rewrite == "always" else policy.table_rewrite  # parts: unresolved ones only
    # T3-117: no answer pick in a part (one value read; the whole answer's facts are numbered again)
    # T3-130: no rate gate in a part (a part reads a numerator or a denominator on purpose)
    return policy.model_copy(update={"plan_check": "off", "table_rewrite": rewrite, "answer_pick": "off",
                                     "rate_gate": "off"})


def _whole_check(policy: PlanPolicy, model: ModelAccess, table: str):
    """T3-112: the check of a per_table / chain answer (analyze/per_table.py _finish), None with plan_check "off".
    False only with "on" and a failed verdict; a check that could not be made passes."""
    if policy.plan_check == "off":
        return None
    from kosis_chat.analyze import plan_check

    def check(question: str, parts, facts, formula):
        plan = ("부분 질문(값 하나씩 읽음):\n" + "\n".join(f"- {p.table}: {p.question}" for p in parts)
                + f"\n공식(코드가 계산): {formula or '(없음: 읽은 값이 답)'}")
        try:  # a fault while the check's text is made: no check, it passes
            reply, call, meta = plan_check.check(question, plan=plan, facts=plan_check.facts_text(facts), table=table,
                                                 llm=model, today=policy.today, called=True)
        except Exception as exc:  # noqa: BLE001  recorded, never raised
            return True, [], {"status": "error", "error": type(exc).__name__}
        failed = policy.plan_check == "on" and reply is not None and not reply.ok
        return (False if failed else True), ([call] if call is not None else []), meta
    return check


def _with_doubt(answer: Answer) -> Answer:
    """T3-112: a per_table / chain answer whose check failed, given after all (the one-plan path did not answer): with
    plan_check.DOUBT as a caveat and a '참고:' line, as render writes the caveats."""
    from kosis_chat.analyze.plan_check import DOUBT

    from kosis_ai.schemas import Caveat  # isort: skip

    stat = answer.stat_answer
    body, sep, source = stat.text.rpartition("\n\n출처: ")
    text = f"{body if sep else stat.text}\n참고: {DOUBT}" + (f"\n\n출처: {source}" if sep else "")
    stat = stat.model_copy(update={"caveats": [*stat.caveats, Caveat(kind="default_applied", text=DOUBT)], "text": text})
    meta = {**answer.decision_metadata, "route": f"{answer.decision_metadata.get('route')}+check_kept"}
    return replace(answer, stat_answer=stat, text=text, decision_metadata=meta)


def _answered(answer: Answer | None) -> bool:
    stat = getattr(answer, "stat_answer", None)
    return stat is not None and stat.outcome == "answered"


def _check_refused(answer: Answer | None) -> bool:
    """T3-120 (PlanPolicy.check_fail "on"): the graph refused a failed check by its kind. That refusal stands: the
    per_table / chain answer that failed its own check is not given in its place with plan_check.DOUBT."""
    meta = getattr(answer, "decision_metadata", None) or {}
    return "+check_refused" in str(meta.get("route") or "")


class StatPipeline:
    """Answers questions about one table; same attributes run_eval reads from a Chatbot.

    Deprecated as an entry point (T1-28 S6): callers outside kosis_chat use kosis_chat.api.StatModule (a loaded
    table) or summarize_stat / summarize_stat_run (a tables.csv key), which build this class. It stays, with the same
    arguments and attributes, for eval/run_eval.py (decision_metadata, attempts) and api._build (Phase 2); no
    warning is raised. pipeline.VERSION stays."""

    def __init__(
        self,
        table: TableInput,
        client: LLMClient | None = None,
        settings: Settings | None = None,
        org_id: str | None = None,
        retry_interval: float = 0.0,
        fallback_scope: str = "auto",
        llm: LLMConfig | None = None,
        policy: PlanPolicy | None = None,
    ) -> None:
        self.policy = policy or PlanPolicy()  # T1-34 P1-b: the default is the behaviour before it
        self._plan_client: LLMClient | None = None
        # llm (T1-28 S2c): the injected model; a Settings alone is the Phase 2 shim (its key from the shell env).
        self.settings = settings or (settings_from_llm(llm) if llm is not None else load_settings())
        self.llm = llm
        # Built on first use by an LLM step (LLMKeyMissing then, not here): rule-only answers need no key.
        self._client: LLMClient | None = client
        # The cleaned table, its index and lookups (T1-28 S2): the index is the one compute's checks use too.
        self.resources: StatResources = load_resources(table, org_id)
        self.table = self.resources.table
        self.index = self.resources.index
        self.org_id = org_id
        self.retry_interval = retry_interval
        self.prompt_version = VERSION
        self.system_prompt = compose.SYSTEM_PROMPT
        self.answer_model = compose.ComposeOutput
        self.decision_metadata = {"pipeline": "stat", "outcome_origin": "rules", "numbers_origin": "code",
                                  "defaults_origin": "rules"}
        self.fallback_scope = fallback_scope
        self._fallback: Chatbot | None = None
        self._graph = None

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = build_client(self.llm if self.llm is not None else self.settings)
        return self._client

    @client.setter
    def client(self, value: LLMClient) -> None:  # run_eval swaps in its recording client
        self._client = value
        if self._fallback is not None:
            self._fallback.client = value

    @property
    def fallback(self) -> Chatbot:
        """compact-v2 with the same rules, for the questions the analysis cannot place (built on first use)."""
        if self._fallback is None:
            self._fallback = Chatbot(
                self.table, client=self.client, settings=replace(self.settings, prompt_version=FALLBACK_PROMPT),
                prompt_version=FALLBACK_PROMPT, scope_mode=self.fallback_scope, answer_format="json",
                retry_interval=self.retry_interval, judge_mode="rules",
            )
        return self._fallback

    # ------------------------------------------------------------ steps

    @property
    def model_name(self) -> str:
        return self.settings.model_name if self.client.name == "hcx" else self.client.name

    def _model_access(self) -> ModelAccess:
        """How this question's model steps reach the model: the client is read at the first call (built then)."""
        return ModelAccess(client=lambda: self.client, model_name=lambda: self.model_name,
                           retry_interval=self.retry_interval, max_input_tokens=self.settings.max_input_tokens)

    # ------------------------------------------------------------ entry point

    @property
    def graph(self):
        """The compiled stat graph for this table (graph/build.py, built on first use; one per pipeline)."""
        if self._graph is None:
            self._graph = build_graph(self.resources)
        return self._graph

    def ask(self, question: str, golden_scope: dict | None = None) -> Answer:
        """One question through the stat graph (T1-28 S4; the steps and their order are graph/build.py's).

        On a file-backed table (T1-31 S3) a plan the model could not write is refused, not sent to the fallback
        chatbot; a plan call that failed (timeout, API error, input too long) raises RuntimeError there, as
        MultiStatPipeline.ask does (on a table in memory the fallback's failed call ends the same way at api).
        T3-99 D3 (PlanPolicy.single_mode "chain"): a question of several values is first read value by value
        (_chain_one); when that does not answer, the graph answers as before. T3-106 (PlanPolicy.region_short):
        places are read by their names without 시/군/구 for this question when it is on. T3-107 (PlanPolicy.period_cap):
        the period left open is not after today when it is on."""
        with (region_short(self.policy.region_short == "on"), period_cap(self._cap_date(), question),
              rank_n(self.policy.rank_n == "on"),  # T3-109 S2b
              unit_label(self.policy.unit_label == "on"),  # T3-110 R5
              year_wide(self.policy.year_wide == "on"),  # T3-120 R3, P2
              proj_note(self.policy.proj_note == "on", (self.policy.today or date.today()).year),
              subtotal_fix(self.policy.subtotal_fix == "on")):  # T3-120 R8
            return self._ask_policy(question, golden_scope)

    def _cap_date(self) -> date | None:
        """T3-107: the date the open period is capped at: PlanPolicy.today, else today; None when period_cap is off."""
        return (self.policy.today or date.today()) if self.policy.period_cap == "on" else None

    def _ask_policy(self, question: str, golden_scope: dict | None = None) -> Answer:
        """ask under the policy's reading of places (T3-106): single_mode first, then the graph."""
        if self.policy.single_mode == "chain":
            self._chain_first = None
            done = self._chain_one(question, time.perf_counter(), golden_scope)
            if done is not None:
                return done
            first = self._chain_first  # T3-112: the chain's answer that failed its check, kept for when the graph does not answer
            try:
                answer = self._ask(question, golden_scope)
            except RuntimeError:
                if first is None:
                    raise
                return _with_doubt(first)
            if first is not None and not _answered(answer) and not _check_refused(answer):
                return _with_doubt(first)
            record = getattr(self, "_chain_record", ([], None))[1]
            if record is not None:  # why the values were not read one by one, kept as a span
                answer = replace(answer, decision_metadata={**answer.decision_metadata,
                                                            "spans": [*answer.decision_metadata.get("spans", []), record]})
            return answer
        return self._ask(question, golden_scope)

    def _ask(self, question: str, golden_scope: dict | None = None, policy: PlanPolicy | None = None) -> Answer:
        """One question through the stat graph (ask without single_mode). policy (T3-112): a part of a chain is read
        with _part_policy; None: the pipeline's."""
        llm = self._model_access()
        started = time.perf_counter()
        policy = policy or self.policy
        context = StatContext(llm=llm, chatbot=lambda: self.fallback, build=build_plan,  # this module's: tests swap it
                              policy=policy, plan_llm=_plan_access(self))
        state = run(self.graph, question, context=context, meta={**self.decision_metadata, "route": "rules"},
                    started=started, golden_scope=golden_scope)
        if self.table.file_backed or policy.fallback == "refuse":
            failed = [state.meta.get(k) for k in ("plan_status", "plan_retry_status")
                      if state.meta.get(k) in (STATUS_TIMEOUT, STATUS_API_ERROR, STATUS_INPUT_TOO_LONG)]
            if failed and state.meta.get("route") == "llm_plan+failed":
                raise RuntimeError(f"the plan's model call failed: {failed[-1]}")
        return answer_of(state, table_meta=self.table.meta, prompt_version=self.prompt_version,
                         fallback_prompt=FALLBACK_PROMPT)


def _chain_one_of(self: StatPipeline, question: str, started: float, golden_scope: dict | None) -> Answer | None:
    """T3-99 D3 one table (analyze/per_table.py answer_chain_one): every value through this table's graph (_ask), the
    formula by code. None when the question is one value or a step fails; what happened is kept as a span."""
    from kosis_chat.analyze import per_table
    from kosis_chat.graph.legacy import to_answer
    from kosis_chat.judge.schemas import Verdict

    index = self.resources.index
    line = per_table.table_line(index, self.table.meta.tbl_nm)
    allowed = " ".join([*(v for a in index.axes.values() for v in a.labels.values()), *index.periods])
    model = _plan_access(self) or self._model_access()
    parts = _part_policy(self.policy)
    stat, meta = per_table.answer_chain_one(question, line, allowed, lambda q: self._ask(q, golden_scope, parts), model,
                                            _whole_check(self.policy, model, line))
    calls = meta.pop("calls", [])
    part_spans = meta.pop("part_spans", [])
    first = meta.pop("first_stat", None)  # T3-112: failed its check, given only when the graph does not answer
    kept = {k: v for k, v in meta.items() if k != "route"}
    record = {"name": "per_table", "start_ms": 0.0, "duration_ms": 0.0, "status": "ok" if stat is not None else "fallback",
              "attributes": {"per_table": json.dumps(kept, ensure_ascii=False, default=str)[:3000]}}
    self._chain_record = (calls, record if stat is None else None)
    if stat is None and first is None:
        return None
    from kosis_chat.render.text import final_text_multi

    if stat is None:  # T3-112: the answer kept, the graph answers first (StatPipeline._ask_policy)
        stat, kept = first, kept | {"check_failed": True}

    # the sentence with its '출처:' line; one table: the answer's source is that table alone (sources stays empty)
    stat = stat.model_copy(update={"text": final_text_multi(stat.text, stat.sources), "sources": []})
    answer = to_answer(stat, Verdict(outcome="answered", final=False), {**self.decision_metadata, "route": "chain_one",
                                                                       "per_table": kept},
                       list(calls), started, table_meta=self.table.meta, prompt_version=self.prompt_version)
    answer.decision_metadata["spans"] = [*answer.decision_metadata.get("spans", []),
                                         *(s for spans in part_spans for s in spans), record]
    if first is not None:
        self._chain_first = answer
        return None
    return answer


StatPipeline._chain_one = _chain_one_of


class MultiStatPipeline:
    """Answers questions over two or three tables (T1-30): the multi-table graph (graph/multi.py).

    Built from prepared TableInputs (the first table is the answer's `source`) or from the tables' StatResources, so
    a module that has prepared a table for one-table questions reuses its cleaning and index. The model is reached as
    StatPipeline reaches it (client=, llm= or settings=; built on first use, so a question the rules refuse needs no
    key). A plan the model could not write after one retry is answered as a refusal; a failed model call raises
    RuntimeError, as summarize_stat does (a reply in the wrong format is not a failed call: it is refused)."""

    def __init__(self, tables: list[TableInput] | list[StatResources], client: LLMClient | None = None,
                 settings: Settings | None = None, org_ids: list[str | None] | None = None,
                 retry_interval: float = 0.0, llm: LLMConfig | None = None, policy: PlanPolicy | None = None) -> None:
        self.settings = settings or (settings_from_llm(llm) if llm is not None else load_settings())
        self.llm = llm
        self.policy = policy or PlanPolicy()  # T1-34 P1-b: plan_layout and plan_llm apply to the multi-table plan
        self._plan_client: LLMClient | None = None
        self._client: LLMClient | None = client
        org_ids = org_ids or [None] * len(tables)
        prepared = [t if isinstance(t, StatResources) else load_resources(t, o) for t, o in zip(tables, org_ids, strict=True)]
        self.resources = MultiResources(tuple(prepared))
        self.retry_interval = retry_interval
        self.prompt_version = VERSION
        self.decision_metadata = {"pipeline": "stat_multi", "outcome_origin": "rules", "numbers_origin": "code",
                                  "defaults_origin": "rules"}
        self._graph = None

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = build_client(self.llm if self.llm is not None else self.settings)
        return self._client

    @client.setter
    def client(self, value: LLMClient) -> None:
        self._client = value

    @property
    def model_name(self) -> str:
        return self.settings.model_name if self.client.name == "hcx" else self.client.name

    def _model_access(self) -> ModelAccess:
        return ModelAccess(client=lambda: self.client, model_name=lambda: self.model_name,
                           retry_interval=self.retry_interval, max_input_tokens=self.settings.max_input_tokens)

    @property
    def graph(self):
        if self._graph is None:
            from kosis_chat.graph.multi import build_multi_graph

            self._graph = build_multi_graph(self.resources)
        return self._graph

    def ask(self, question: str) -> Answer:
        """One question through the multi-table graph; RuntimeError when the plan's model call failed. T3-106: places
        read as PlanPolicy.region_short says, as in the one-table ask; T3-107: PlanPolicy.period_cap, as there."""
        cap = (self.policy.today or date.today()) if self.policy.period_cap == "on" else None
        with (region_short(self.policy.region_short == "on"), period_cap(cap, question),
              rank_n(self.policy.rank_n == "on"),  # T3-109 S2b
              unit_label(self.policy.unit_label == "on"),  # T3-110 R5
              year_wide(self.policy.year_wide == "on"),  # T3-120 R3, P2
              proj_note(self.policy.proj_note == "on", (self.policy.today or date.today()).year),
              subtotal_fix(self.policy.subtotal_fix == "on")):  # T3-120 R8
            return self._ask_multi(question)

    def _ask_multi(self, question: str) -> Answer:
        from kosis_chat.graph.multi import run_multi

        started = time.perf_counter()
        first = None
        if self.policy.multi_mode == "per_table":  # T3-99 D3: table by table, the linking formula by code
            self._per_table_first = None
            done = self._per_table(question, started)
            if done is not None:
                return done
            first = self._per_table_first  # T3-112: failed its check, given only when the graph does not answer
        context = StatContext(llm=self._model_access(), policy=self.policy, plan_llm=_plan_access(self))
        state = run_multi(self.graph, question, context=context,
                          meta={**self.decision_metadata, "route": "rules"}, started=started)
        # the model could not be reached (not a reply in the wrong format, which is answered as a refusal)
        failed = [state.meta.get(k) for k in ("plan_status", "plan_retry_status")
                  if state.meta.get(k) in (STATUS_TIMEOUT, STATUS_API_ERROR, STATUS_INPUT_TOO_LONG)]
        if failed and first is not None:
            return _with_doubt(first)
        if failed:
            raise RuntimeError(f"the multi-table plan's model call failed: {failed[-1]}")
        answer = answer_of(state, table_meta=self.resources.table.meta, prompt_version=self.prompt_version,
                           fallback_prompt=FALLBACK_PROMPT)
        if self.policy.multi_mode == "per_table" and getattr(self, "_per_table_meta", None):
            record = {"name": "per_table", "start_ms": 0.0, "duration_ms": 0.0, "status": "fallback",
                      "attributes": {"per_table": json.dumps(self._per_table_meta, ensure_ascii=False, default=str)[:3000]}}
            answer = replace(answer, decision_metadata={**answer.decision_metadata, "per_table": self._per_table_meta,
                                                        "spans": [*answer.decision_metadata.get("spans", []), record]})
        if first is not None and not _answered(answer) and not _check_refused(answer):
            return _with_doubt(first)
        return answer

    def _per_table(self, question: str, started: float) -> Answer | None:
        """T3-99 D3 (PlanPolicy.multi_mode "per_table", analyze/per_table.py): every table answers its own sub-question
        through the one-table pipeline and code computes the formula linking them. None (the one-plan graph answers)
        when a part is not answered or the formula cannot be computed; what happened is kept for the metadata."""
        from kosis_chat.analyze import per_table
        from kosis_chat.graph.legacy import to_answer
        from kosis_chat.graph.multi import with_sources
        from kosis_chat.judge.schemas import Verdict

        if not hasattr(self, "_parts"):
            policy = _part_policy(self.policy).model_copy(update={"multi_mode": "plan"})  # T3-112: parts unchecked
            self._parts = [StatPipeline(r.table, client=self.client, settings=self.settings, org_id=r.org_id,
                                        retry_interval=self.retry_interval, llm=self.llm, policy=policy)
                           for r in self.resources.tables]
        lines = []
        for r in self.resources.tables:
            items = list(r.index.axes.get("항목").labels.values())[:12] if "항목" in r.index.axes else []
            dims = [n for n in r.index.axes if n != "항목"]
            lines.append(f"{r.table.meta.tbl_nm} | 항목: {', '.join(items)} | 분류: {', '.join(dims)}"
                         + (f" | 단위: {', '.join(r.index.units[:4])}" if r.index.units else ""))
        model = _plan_access(self) or self._model_access()
        from kosis_chat.graph.multi import tables_text

        stat, meta = per_table.answer_per_table(question, list(zip(lines, self.resources.tables)),
                                                lambda q, i: self._parts[i].ask(q), model,
                                                _whole_check(self.policy, model, tables_text(question, self.resources)))
        calls = meta.pop("calls", [])
        part_spans = meta.pop("part_spans", [])
        first = meta.pop("first_stat", None)  # T3-112: failed its check, given only when the one-plan graph does not answer
        self._per_table_meta = {k: v for k, v in meta.items() if k != "route"}
        if stat is None and first is None:
            return None
        stat = stat if stat is not None else first
        stat = with_sources(stat, self.resources)
        answer = to_answer(stat, Verdict(outcome="answered", final=False), {**self.decision_metadata, "route": "per_table",
                                                                           "per_table": self._per_table_meta},
                           list(calls), started, table_meta=self.resources.table.meta, prompt_version=self.prompt_version)
        record = {"name": "per_table", "start_ms": 0.0, "duration_ms": 0.0, "status": "ok",
                  "attributes": {"per_table": json.dumps(self._per_table_meta, ensure_ascii=False, default=str)[:3000]}}
        answer.decision_metadata["spans"] = [*answer.decision_metadata.get("spans", []),
                                             *(s for spans in part_spans for s in spans), record]
        if first is not None:
            self._per_table_first = answer
            return None
        return answer

