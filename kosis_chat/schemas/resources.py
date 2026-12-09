"""What the stages share for one table (T1-28 S2): the cleaned TableInput, its index and its lookup caches.

StatResources is built once per table (load_resources) and held by StatPipeline. The lookups the compute stage
derives from a table (cells by key, series, the analysis lookup, the index) live in table.caches (LookupCaches), one
per TableInput object, in place of the module-global dicts keyed by id(table) they replaced; resources.caches is the
same object. Concurrency: no lock (see LookupCaches): a table may be prepared twice by two threads, with equal results.
The prepared-pipeline cache by file stays kosis_chat.api._cached (an lru_cache, Phase 2 calls cache_clear()).

LLMConfig (T1-28 S2c, D25): the model a caller injects: key, model, provider and the generation settings that
were the `model` block of the settings file removed in S2c (its values are the field defaults). The module reads no
.env, environment variable or config file for it. The key is not checked when the config is made: a provider other
than "mock" without api_key raises LLMKeyMissing when an LLM step first needs its client (the pipelines build it on
first use, kosis_chat/llm/providers.py build_client), so questions the rules refuse or ask back need no key.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, SecretStr

from kosis_chat.prepare.clean import clean
from kosis_chat.prepare.index import TableIndex, index_of
from kosis_chat.prepare.schemas import LookupCaches, TableInput

if TYPE_CHECKING:  # the Settings shim (Phase 2); only from_settings reads one
    from kosis_chat.config import Settings

# What the settings file (configs/, removed in T1-28 S2c) held; tests/test_llm_config.py keeps its values.
DEFAULT_MODEL = "HCX-DASH-002"
DEFAULT_BASE_URL = "https://clovastudio.stream.ntruss.com"
MOCK_PROVIDER = "mock"  # tests and CI only (N3)
MOCK_RESPONSE = "[mock] 표에 있는 값만으로 답변합니다. 출처: KOSIS"  # the MockClient reply of a mock run


class LLMKeyMissing(RuntimeError, ValueError):
    """A provider that needs a key has none. RuntimeError for summarize_stat callers (a failed model call), and
    ValueError as HCXClient raised for a missing key before T1-28 S2c."""


class LLMConfig(BaseModel):
    """The model a caller injects (D25). Frozen and hashable; the key is a SecretStr (never in repr, logs or dumps)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_key: SecretStr | None = None  # None is allowed here; LLMKeyMissing when an LLM step needs the client
    model: str  # e.g. DEFAULT_MODEL
    provider: str = "hcx"  # kosis_chat.llm.providers.PROVIDERS key: "hcx", "mock" (tests and CI only)
    temperature: float = 0.0
    max_tokens: int = 1024  # HCX-007 counts thinking tokens here; about 5120 when thinking_effort is not none
    max_input_tokens: int | None = None  # input token limit checked before calling; None = not checked
    timeout_seconds: float = 60.0
    base_url: str = DEFAULT_BASE_URL  # CLOVA Studio v3 chat-completions
    thinking_effort: str | None = "none"  # none | low | medium | high, sent to HCX-007 only (Settings.thinking_level)

    def require_key(self) -> str | None:
        """The key as text; None for the mock provider. LLMKeyMissing when another provider has none (or an empty one)."""
        if self.api_key is None or not self.api_key.get_secret_value().strip():  # an empty key is no key
            if self.provider == MOCK_PROVIDER:
                return None
            raise LLMKeyMissing(f"LLMConfig.api_key is required for provider={self.provider!r}")
        return self.api_key.get_secret_value()

    @classmethod
    def from_settings(cls, settings: Settings, api_key: str | SecretStr | None = None) -> LLMConfig:
        """The same model settings from a kosis_chat.config.Settings (Phase 2 shim); the key is passed, never read."""
        return cls(
            api_key=api_key, model=settings.model_name, provider=settings.backend, temperature=settings.temperature,
            max_tokens=settings.max_tokens, max_input_tokens=settings.max_input_tokens,
            timeout_seconds=settings.timeout_seconds, base_url=settings.base_url, thinking_effort=settings.thinking_level,
        )

class PlanPolicy(BaseModel):
    """How a question's plan is chosen (T1-34 P1-b), injected by the caller like LLMConfig. The defaults are the
    pipeline's behaviour before T1-34: nothing changes until a caller passes another value.

    confidence: what the one-table graph does with the grade of the rules' plan (analyze/confidence.py).
      "off"   the plan is not graded;
      "note"  a suspect plan is still computed and the answer says what the rules could not read (a caveat);
      "model" a suspect plan whose doubt is about a condition goes to the model's own plan (plan_write_llm, which sees
              every category and what was not read); when that fails the rules' plan answers with the caveat.
      "model_wide" (T1-36): "model", and a plan with no signal also goes to the model's plan when a word of the
              question is left unexplained while a category was left at its total, or when the question asks a
              difference the rules' plan does not compute (analyze/confidence.py open_hints).
    fallback: what answers when no plan could be placed. "chatbot": the compact-v2 chatbot (numbers written by the
      model); "refuse": a refusal, as a file-backed table already answers.
    plan_layout: the order of the plan prompts' user message. "v1": question, tables, examples last; "v2": the examples
      first under a line that says their names and codes are made up, then the tables, the question last.
      "v3" (T1-35): v2 plus the plan checks of analyze/write.py (every category named in every select, the calculation
      a compare / share / trend needs) for the one-table plan: said in the prompt, checked by code on the first plan
      and said back once; a plan that only fails these checks still answers. The multi-table plan reads v3 as v2.
      "v4" (T1-36): v3 plus three more checks (a rate asked of values that are not rates, a change answered
      with only its amount or only its rate, a difference asked and not computed). The multi-table plan reads v4 as v2.
    plan_llm: the model of the planning steps (plan_fill_llm, plan_write_llm, plan_multi_llm); None = the pipeline's
      model. The sentence (compose) always uses the pipeline's model.

    T3-79 and after, the one-table graph only (plan_rules and plan_fill_llm); each default is the behaviour before it:
    group_sum (T3-99 "chain": "on", and an age group over several targets is each target's sum, then compared, by
      the rules: sum -> sum -> difference): "on": an age the question says ("30대", "삼십대", "30~39세") is read whole over the table's ages (intervals or
      one-year names) or left to the model.
    fill_log: "on": the fill's user message and the model's reply are kept on its spans (an evaluation only: the spans
      are also exported to Jaeger); with cond_fill the pick's too.
    today (T3-82): the date a year said from today is counted from ("올해", "작년", "3년 전": judge/question.py parse),
      when the table holds that year; also said in the plan_write_llm prompt. None: such a word is read as before it
      (the latest period, a suspect plan). An evaluation gives a fixed date, so that a run can be repeated.
    rank_totals (T3-84): "on": a ranking is computed without the totals of the category it ranks, by the rules and by
      the model's plan, and a plan of a ranking question that still answers a total is not an answer.
    cond_fill (T3-86): the question's words the rules could not read are paired with names of the table right after the
      rules (analyze/pick.py: code decides what it can, the model answers a number per word in at most one call, code
      checks every pair), and the plan is graded after that. "values": a value of a category left at its total; "full":
      also the category a ranking is over and the item, and the rules read the question again in the table's names. A
      condition no pair settled (a describing clause, a kind of category left at its total, a negation, a refused pair's
      words) is said with the answer (a caveat, whatever confidence is); an open ranking or item ("full") goes
      to the model's own plan, as does what confidence "model" / "model_wide" still doubt.
    ask_kind (T3-87): what a question asks for is read closer. "label": an ordinal that is a part of a category's name
      ("1순위" on '희망 직업(1순위)') asks for no ranking where the question names a value of that category or compares named
      targets; a ranking word beside it, and an ordinal asked as the answer, rank as before (analyze/rules.py
      _name_ordinals). And 비율 of two compared cells that are in % already is what they are: their difference (%p) is the
      comparison asked, a multiple only by its own word ("몇 배", "배수": rules.py _comparison_of). "full": also, with confidence "model" or "model_wide" only (off and note hand nothing to the model),
      a rate asked of values whose unit is known and no rate, with no calculation that gives a percent, goes to the model's
      own plan, whether the rules or the fill placed it (analyze/confidence.py rate_hint); when no percent comes back, the
      first plan answers as before.
    json_plan (T3-91): what the model's own plan (plan_write_llm) is asked and checked with. "fallback": where that plan is
      asked for today (the rules and the fill could not place the question, or the plan is in doubt) its menu of a long
      category shows the names nearest to the question, and code checks the plan against the question (json_checks,
      analyze/plan_guard.py). "first": the same right after the judge, with nothing of the rules shown; a plan that does
      not pass is refused (no fill, no pick, no rules' answer, no chatbot). "shadow": the answer is as with "off"; the
      "first" plan is made beside it and what came of it is kept on the "analyze.rules" span (its call is no record: not
      in the call count, the spans or the waits; the question's wall time holds it).
    json_checks: "off": json_plan without the checks of plan_guard (to measure the menu alone).
    conf_gate (T3-100 G0): "on": two more doubts on a rules' plan (analyze/conf_gate.py): a question word only labels
      hold that the plan's cells do not carry ("미혼" of 내국인_미혼 left at the total), and a rate asked of one group of
      ages read as several targets ("30대 … 비율" as 30~34세 over 35~39세). Each makes the plan suspect: with confidence
      "model" / "model_wide" it goes to the model's own plan with hints; otherwise its doubt is said with the answer.
      "off": as before T3-100.
    multi_names (T3-99 D1): "on": the multi-table plan (analyze/multi.py) shows every table's long categories with the
      names nearest to the question (write.menu_near, as T3-91 for one table), and a code the model wrote that a table
      does not have is said back with that table's nearest names, for the one rewrite. "off": as before.
    multi_mode (T3-99 D3): "per_table": a question over several tables is answered table by table through the one-table
      pipeline and the formula linking their numbers is computed by code (analyze/per_table.py); when a part is not
      answered or the formula cannot be computed, the one-plan path answers as before. "plan": as before.
    single_mode (T3-99 D3, one table): "chain": a one-table question that needs several values is split into one question
      per value (one model call), each answered by the one-table path, and the formula linking them is computed by code
      (analyze/per_table.py answer_chain_one); a question of one value, a part not answered or a formula that cannot be
      computed is answered by the one-table path as before. "plan": as before.
    ask_shape (T3-99): "on": the rules read two more shapes of a one-table question (analyze/rules.py _asked_shape): "X의
      비율/비중" of a count is X's share of its category, and "A와 B 중 어디가 더 ~" of two named targets is their
      comparison (the difference), not a ranking. T3-110: also "<category>별" of a category the question names none of
      ("시도별 출생아 수") lists every name under the category's total, not the total alone. "off": as before.
    table_rewrite (T3-104): "on": a one-table question the rules leave unresolved is rewritten once in the table's own
      names with its calculation steps spelled out (analyze/table_rewrite.py, one model call), and its rules' plan is used
      when code finds the rewrite sound and the rules place it without doubt; else the route of before. "slot" (1A):
      the model only picks, for every word the rules could not read, names or periods of the table from a numbered list
      and code writes them in (analyze/table_slots.py). "both": slot first, then on when the rules still cannot place it.
      "always" (T3-112): every one-table question is rewritten ("on") before the rules read it; the rewrite's plan is
      used when the rules place it without doubt and it keeps what the rules read of the question (table_rewrite.lost),
      else the question as asked goes the route of before. "off": as before.
    region_short (T3-106): "on": a place below the top level of a regional category is also read by its name without
      시/군/구 ("춘천" for '춘천시', judge/question.py match_labels, the table's own names only), and a place name several
      codes share takes the one under a region the question names, then the ones with values in the asked periods (the
      latest when none is asked), then the shallowest, else it is asked back (judge/rules.py resolve). "off": as before.
    period_cap (T3-107): "on": the period a question leaves open (the latest, the recent points, "최근 N년") is not after
      today (today, else the date the question is asked): a projection table answers 2026 (else 2025), not 2072. A
      period the question names, and a question asking about the future (전망·예상·장래·추계·향후·앞으로·미래), as
      before (shared/periods.py capped). "off": as before.
    rank_n (T3-109 S2b): "on": a question asking for the first N places ("상위 3곳") keeps N places in the model's plan too,
      its sentence names each place with its value (the template lists them; the model's sentence must name them, checked),
      and its ranking chart draws those N bars, not a fixed 10 (shared/rank_n.py). "off": as before.
    unit_label (T3-110 R5): "on": a unit follows its number as shared/numbers.display_unit writes it (a two-item unit
      string such as "명 가임여자 1명당 명" gives the item's own unit; a unit "per" something or of several words goes
      in parentheses, "4.5(천명당)"), and a unit the model wrote again right after a number is dropped ("47천명명"
      -> "47천명", render/text.py). Sentences, templates and charts alike. "off": as before (units glued as they are).
    plan_check (T3-112): "on": every computed answer (the rules', the fill's or the model's plan; one table, several
      tables, and the whole answer of per_table / chain) is checked by one model call (analyze/plan_check.py: the
      question, the rewrite, the plan, the facts read and computed, the table's names) before it is written; one that
      fails gets the model's own plan once with the reason as a hint, which is checked too. When that is not placed or
      fails as well, the first answer is given with a fixed caveat. A rules' plan the calculation refuses for its classes
      or units (not for a missing value) gets the model's plan once too. A failed check call passes. "shadow": the check
      runs and is recorded on its span; the answer is as with "off". "off": as before.
    answer_pick (T3-117): "on": before the sentence is written one model call (the sentence's model) picks, among the
      main facts, the ones the sentence must cite and the one number the question asks for (compose/pick.py); compose
      tags the rest of main [계산 근거] and verify asks only for the picked ones. Asked only when main has a computed fact
      and two or more facts with a value; a pick that fails its checks, or a failed call, leaves main as before. The
      checker, charts, the grid and templates keep main. The pick is recorded on span "answer_pick" (pick.key,
      pick.answer, pick.applied). "shadow": picked and recorded, the answer as with "off". "off": as before.

    T3-120 (each "off" is the behaviour before it; the spans and prompts are then as before):
    check_log: "on": what the checked path decided is kept on the spans: the model's plans as written and their problems
      (analyze.llm_plan, analyze.llm_plan_retry), the check's role and what it asked (analyze.plan_check), a step span
      "plan_check.result" (the replan's route, whether it was used and why, the final handling) and the table rewrite (its
      sentence, periods and what it lost, analyze.llm_rewrite).
    year_wide: "on": a year of four digits followed by 년 ("2100년") is a year the question names even when it is not 19xx
      or 20xx (judge/question.py), so that a year the table lacks is refused (no_period) instead of left for the latest.
    proj_note: "on": an answer whose scenario and latest period were both chosen for the question (only a projection
      table has a scenario category) says them in one sentence as a projected value ("2072년 중위 추계값"), not as
      "the latest period" (render/text.py default_sentence), and the answer model is told to say it so too. The
      scenario's caveat line stays.
    subtotal_fix: "on": a total name 'A(단위): 계(범위)' in a category that holds other 'B(…): …' names is the total of A
      only (judge/subtotal.py): a category the question leaves open is not read at it (the rules leave it to the
      model's plan). Read when the question is asked; the index is unchanged.
    check_fail (with plan_check "on"): "on": a failed check is handled by its kind instead of the first answer with a
      caveat: cell (a name the answer needs the table does not hold, confirmed by code) is refused (no_item) without a
      replan; period, missing_step, formula, shape and ratio_direction get the model's plan once and are refused
      (no_period, or out_of_scope with a calculation message) when that is not placed or fails too; condition and other
      as before. The handling is kept on the step span "plan_check.result" (check.final) whenever this is not "off". "shadow":
      the answer as with "off", what "on" would do is kept (check.final "would_refuse:<kind>").
    check_asked (with plan_check not "off"): the checker first writes what the question asks (operations, the answer's
      shape, the whole of a share, the amounts needed) and code compares it with the blocks that make the answer
      (analyze/asked_match.py). "shadow": both are kept on the span, the verdict is the checker's. "on": an operation
      the question asks for (and its words show) that the plan does not compute fails the check too.
    check_claims (T3-128, with plan_check not "off"): "on": a failed check of kind cell, formula or other whose reason
      claims a place or an order among the answer's ranked candidates ("the third is B, not A", "A is more than B")
      is settled by code against the computed ranking (analyze/check_claims.py, Computed.ranks): when every claim is
      contradicted by the values the check passes (check.final "pass:claim_refuted"); a claim that agrees, or that
      code cannot settle, leaves the failure as before (recorded as check.claim). Never with a failure the comparison
      of check_asked made. "off": as before.

    T3-129 ("off" is the behaviour before it):
    ratio_dir: "level": "A 대비 B 비율" of two counts is B as a percent of A (B / A * 100, %), not a multiple: the rules read
      the reference (A) and the question (its labels aside) says 대비, asks 비율 and no other ratio word (몇 배, 배수,
      나누다), no word of more / less or of a difference (MULTI_DIFF) and no change, and neither cell is in % while both
      are counts (COUNT_KINDS); then the loop 8 level blocks (build.level) are built (analyze/rules.py _ratio_as_level).
      A reference that is a place ("서울 대비 부산 인구 비율") is read the same way, as a percent. And a table rewrite
      (table_rewrite) whose plan no longer has the reference cell the question's own plan had (none, or another) is
      not used (table_rewrite.reference_lost: lost "reference"); the question as asked goes the route of before.

    T3-130:
    rate_gate: "on": a one-table answer to a question that asks a share or a rate (비율, 비중, 구성비, 퍼센트, %, not
      inside a name the table gives, not said away as in "비율 말고"; confidence._rate_words) whose main facts give none
      (no rate unit such as % or "... 당", no fact code computed by dividing by another fact or derived from a rate, no
      ratio / index / average measure, no fact whose own name is a rate such as one ending in 율 / 률) is refused
      (out_of_scope, analyze/rate_gate.py) once plan_check has settled the answer, its replan included
      (graph/rate_gate.py; with plan_check "off" too). It passes when in doubt: a fact of an unknown unit, a count asked
      as well ("수와 비중"), two counts or more of one measure split by one category the question named ("남녀 비율").
      meta and the step span "rate_gate" keep "refused" / "passed". Not read: the parts of per_table / chain (they read a
      numerator on purpose; _part_policy turns it off), the multi-table graph and the per_table whole answer. "off": as
      before."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    confidence: Literal["off", "note", "model", "model_wide"] = "off"
    fallback: Literal["chatbot", "refuse"] = "chatbot"
    plan_layout: Literal["v1", "v2", "v3", "v4"] = "v1"
    plan_llm: LLMConfig | None = None
    group_sum: Literal["off", "on", "chain"] = "off"
    fill_log: Literal["off", "on"] = "off"
    today: date | None = None
    rank_totals: Literal["off", "on"] = "off"
    cond_fill: Literal["off", "values", "full"] = "off"
    ask_kind: Literal["off", "label", "full"] = "off"
    json_plan: Literal["off", "shadow", "fallback", "first"] = "off"
    json_checks: Literal["on", "off"] = "on"
    conf_gate: Literal["off", "on"] = "off"
    multi_names: Literal["off", "on"] = "off"
    multi_mode: Literal["plan", "per_table"] = "plan"
    single_mode: Literal["plan", "chain"] = "plan"
    ask_shape: Literal["off", "on"] = "off"
    table_rewrite: Literal["off", "on", "slot", "both", "always"] = "off"
    region_short: Literal["off", "on"] = "off"
    period_cap: Literal["off", "on"] = "off"
    rank_n: Literal["off", "on"] = "off"
    unit_label: Literal["off", "on"] = "off"
    plan_check: Literal["off", "shadow", "on"] = "off"
    answer_pick: Literal["off", "shadow", "on"] = "off"
    check_log: Literal["off", "on"] = "off"  # T3-120 R0
    year_wide: Literal["off", "on"] = "off"  # T3-120 R3
    proj_note: Literal["off", "on"] = "off"  # T3-120 P2
    check_fail: Literal["off", "shadow", "on"] = "off"  # T3-120 R1
    check_asked: Literal["off", "shadow", "on"] = "off"  # T3-120 R2/R7
    subtotal_fix: Literal["off", "on"] = "off"  # T3-120 R8
    check_claims: Literal["off", "on"] = "off"  # T3-128
    ratio_dir: Literal["off", "level"] = "off"  # T3-129
    rate_gate: Literal["off", "on"] = "off"  # T3-130

    def record(self) -> dict:
        """What a run manifest keeps (no key)."""
        plan = self.plan_llm
        return {"confidence": self.confidence, "fallback": self.fallback, "plan_layout": self.plan_layout,
                "plan_llm": None if plan is None else {"provider": plan.provider, "model": plan.model,
                                                       "base_url": plan.base_url},
                "group_sum": self.group_sum, "fill_log": self.fill_log,
                "today": None if self.today is None else self.today.isoformat(), "rank_totals": self.rank_totals,
                "cond_fill": self.cond_fill, "ask_kind": self.ask_kind,
                "json_plan": self.json_plan, "json_checks": self.json_checks,
                "conf_gate": self.conf_gate, "multi_names": self.multi_names,
                "multi_mode": self.multi_mode, "single_mode": self.single_mode,
                "ask_shape": self.ask_shape, "table_rewrite": self.table_rewrite, "region_short": self.region_short,
                "period_cap": self.period_cap, "rank_n": self.rank_n,
                "unit_label": self.unit_label, "plan_check": self.plan_check,
                "answer_pick": self.answer_pick, "check_log": self.check_log, "year_wide": self.year_wide,
                "proj_note": self.proj_note, "check_fail": self.check_fail, "check_asked": self.check_asked,
                "subtotal_fix": self.subtotal_fix, "check_claims": self.check_claims,
                "ratio_dir": self.ratio_dir, "rate_gate": self.rate_gate}


@dataclass(frozen=True)
class StatResources:
    table: TableInput  # cleaned
    index: TableIndex  # index_of(table): the same object every stage gets
    org_id: str | None = None

    @property
    def caches(self) -> LookupCaches:
        return self.table.caches


MAX_TABLES = 3  # T1-30 (D2): a question reads at most three tables
TABLE_LABELS = "ABC"  # how the multi-table plan prompt names the tables, in input order


@dataclass(frozen=True)
class MultiResources:
    """Two or three tables of one question (T1-30), each prepared as StatResources (cleaned, indexed, cached).

    table, index, org_id and caches are the first table's, so a step that reads one table's resources (render's
    ask-back source, caveats) works unchanged; the steps that need every table read `tables`."""

    tables: tuple[StatResources, ...]

    def __post_init__(self) -> None:
        if not 2 <= len(self.tables) <= MAX_TABLES:
            raise ValueError(f"MultiResources holds 2 to {MAX_TABLES} tables, got {len(self.tables)}")
        ids = [r.table.meta.tbl_id for r in self.tables]
        if len(set(ids)) != len(ids):
            raise ValueError(f"a table is given twice: {ids}")

    @property
    def primary(self) -> StatResources:
        return self.tables[0]

    @property
    def table(self) -> TableInput:
        return self.primary.table

    @property
    def index(self) -> TableIndex:
        return self.primary.index

    @property
    def org_id(self) -> str | None:
        return self.primary.org_id

    @property
    def caches(self) -> LookupCaches:
        return self.primary.caches

    @property
    def by_id(self) -> dict[str, StatResources]:
        return {r.table.meta.tbl_id: r for r in self.tables}

    @property
    def labels(self) -> dict[str, str]:
        """Prompt label ("A", "B", "C") -> tbl_id, in input order."""
        return {label: r.table.meta.tbl_id for label, r in zip(TABLE_LABELS, self.tables)}

    def table_inputs(self) -> dict[str, TableInput]:
        """tbl_id -> cleaned table, for compute(tables=)."""
        return {r.table.meta.tbl_id: r.table for r in self.tables}


def load_resources(table: TableInput, org_id: str | None = None) -> StatResources:
    """Clean the table and index it (the index is kept in the cleaned table's caches)."""
    cleaned = clean(table)
    return StatResources(table=cleaned, index=index_of(cleaned), org_id=org_id)


__all__ = ["DEFAULT_BASE_URL", "DEFAULT_MODEL", "LLMConfig", "LLMKeyMissing", "LookupCaches", "MAX_TABLES", "MOCK_PROVIDER",
           "MOCK_RESPONSE", "MultiResources", "PlanPolicy", "StatResources", "TABLE_LABELS", "load_resources"]
