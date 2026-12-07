"""T3-99 D3 (PlanPolicy.multi_mode "per_table"): a question over two or three tables answered table by table, the
formula that links their numbers computed by code.

The one-plan multi-table path (analyze/multi.py) asks the model for every table's cells and the formula over them at
once; with the right tables given it answered 6 of 37 E2E turns (plans/E1-1202.md). Here the work is split:

1. parts (one model call): for every table, the question that table answers, with the original question's conditions
   (years, regions, sexes, ages) kept as written. Code checks every table has one and no number is new.
2. each part goes through the one-table path (StatPipeline: rules, fill, the model's own plan), the most accurate one.
3. formula (one model call): the model sees every part's facts as references (A.f1, B.f2: labels, period and unit, no
   value) and writes the formula the question's answer is, or none when the parts answer it already. Code evaluates
   it (formula_value: + - * / and brackets over references and plain numbers only) and checks units.
4. the answer: every part's facts (renumbered), the formula's fact (its derivation over those ids), the parts'
   sentences (the caller adds the one 출처 line for every table: render is not imported here).

Nothing here writes a number: values come from the parts' facts and the code's arithmetic. When a part is not
answered or the formula cannot be computed, the caller goes back to the one-plan path (answer None here).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from kosis_chat.compute.scale import scale_of
from kosis_chat.shared.patterns import CHANGE_ASKED
from kosis_chat.llm.model import STATUS_OK

from kosis_ai.schemas import Fact, StatAnswer  # isort: skip

PARTS_SYSTEM = """당신은 통계 질문을 표마다 물을 질문으로 나누는 도우미입니다. 숫자는 쓰지 않고 계산도 하지 않습니다.
질문 하나를 답하려면 [표 A], [표 B](, [표 C])를 모두 읽어야 합니다. 표마다 그 표에서 구할 값을 묻는 질문을 하나씩 씁니다.

규칙
1. 표마다 질문을 하나씩 씁니다. table에는 표 기호(A, B, C)를 씁니다.
2. 원래 질문의 조건(연도·기간, 지역, 성별, 연령, 그 밖의 분류)을 그 표 질문에 그대로 옮겨 적습니다. 원래 질문에 없는 숫자나 조건은 쓰지 않습니다.
3. 표 사이 계산(차이, 비율, 몇 배, 증감률)은 쓰지 않습니다. 그 표에서 읽을 값만 묻습니다. 그 표 안에서 끝나는 계산(그 표의 두 값 차이 등)은 써도 됩니다.
4. 그 표에서 무엇을 읽을지는 [표] 설명의 항목·분류 이름에 가까운 말로 씁니다.
5. '1,000명당', '비율', '대비', '중'처럼 다른 표의 값으로 나누는 말은 표 질문에 쓰지 않습니다. 나누는 값(분모)은 그 값이 있는 표의 질문으로 따로 씁니다.

출력: 설명 없이 JSON 객체 하나 {"parts": [{"table": "A", "question": "..."}, {"table": "B", "question": "..."}]}

[예] [표 A] 섬별 등대지기 수 [표 B] 섬별 등대 수
질문: 2030년 가람섬에서 등대 하나당 등대지기는 몇 명이야?
{"parts": [{"table": "A", "question": "2030년 가람섬 등대지기 수"}, {"table": "B", "question": "2030년 가람섬 등대 수"}]}"""

FORMULA_SYSTEM = """당신은 통계 질문의 최종 답을 구하는 수식을 쓰는 도우미입니다. 숫자 값은 보이지 않고, 계산은 코드가 합니다.
[사실]에는 표마다 이미 읽은 값이 'A.f1: 설명 (시점, 단위)'로 있습니다. 질문이 묻는 최종 값을 이 사실들로 구하는 수식을 씁니다.

규칙
1. 수식에는 사실 이름(A.f1, B.f2 …), 숫자, + - * /, 괄호, gap(…, …)만 씁니다.
2. 비율·비중(%)은 (부분 / 전체) * 100, 증감률(%)은 (나중 / 처음 - 1) * 100, 몇 배는 앞 / 뒤로 씁니다.
   차이: 질문이 'X가 Y보다 많아?', 'X는 Y보다 얼마나 커?'처럼 기준(Y)을 말하면 X - Y로 씁니다. 기준 없이 'X와 Y의 차이', '격차', '얼마나 차이 나'만 물으면 gap(X, Y)로 씁니다(큰 값에서 작은 값을 빼는 순서는 코드가 정합니다).
3. 계산이 여러 단계면 한 수식 안에서 괄호로 이어 씁니다. 예: (A.f2 - B.f2) - (A.f1 - B.f1), gap(A.f1, B.f1 + B.f2)
4. 값을 시점마다 따로 계산해야 하면(매년 차이 등) each_period를 true로 하고, 수식은 한 시점의 사실로 씁니다.
5. 표마다 읽은 값만으로 질문이 끝나면(표 사이 계산이 없으면) formula를 null로 둡니다.
6. 질문이 답을 여러 개 물으면(예: 각각 몇 %p 변했고, 또 몇 %인지) 수식을 쉼표로 나눠 모두 씁니다. 예: gap(A.f1, B.f1), A.f2 / B.f2 * 100
7. each_period로 시점마다 계산한 값이 처음 시점에서 마지막 시점까지 어떻게 변했는지(차이가 어떻게 변했어, 몇 %p 변했어, 어떻게 변했어)도 물으면 change를 true로 둡니다. 그 변화(마지막 - 처음)는 코드가 계산합니다.

출력: 설명 없이 JSON 객체 하나 {"formula": "...", "each_period": false, "change": false, "note": "무엇을 계산하는지 짧게"}"""


class PartQ(BaseModel):
    table: str
    question: str


class PartsReply(BaseModel):
    parts: list[PartQ] = Field(default_factory=list)


class FormulaReply(BaseModel):
    formula: str | None = None
    change: bool = False  # each_period: also the change from the first period's result to the last's
    each_period: bool = False
    note: str | None = None


_NUM = re.compile(r"\d+(?:\.\d+)?")
_REF = re.compile(r"\b([A-H])\.(f\d+)\b")


class FormulaError(ValueError):
    """The formula cannot be computed: an unknown reference, a disallowed operation, a zero denominator, units."""


def formula_value(formula: str, facts: dict[str, Fact]) -> tuple[float, str | None]:
    """(value, unit) of a formula over references like 'A.f1' and plain numbers: + - * / and brackets only.

    Units: + and - need the same unit (two % make %p on -); a / of the same unit is '배'; '배' * 100 is '%'; a number
    keeps the other side's unit. FormulaError otherwise."""
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"formula is not an expression: {formula!r}") from exc

    def walk(node) -> tuple[float, str | None, bool]:  # (value, unit, is a plain number)
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value), None, True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            key = f"{node.value.id}.{node.attr}"
            fact = facts.get(key)
            if fact is None or fact.value is None:
                raise FormulaError(f"unknown or empty fact {key}")
            return float(fact.value), (fact.unit or None), False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v, u, n = walk(node.operand)
            return (-v if isinstance(node.op, ast.USub) else v), u, n
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, ua, na = walk(node.left)
            b, ub, nb = walk(node.right)
            if not (na or nb) and (ua or "") != (ub or ""):
                sa, sb = scale_of(ua), scale_of(ub)
                if sa and sb and sa[0] == sb[0]:  # '천명' and '명': both read in the base unit
                    a, b, ua, ub = a * sa[1], b * sb[1], sa[0], sb[0]
                elif isinstance(node.op, (ast.Add, ast.Sub)):
                    raise FormulaError(f"units differ: {ua} and {ub}")
            if isinstance(node.op, (ast.Add, ast.Sub)):
                unit = ua if not na else ub
                if isinstance(node.op, ast.Sub) and ua == "%" and ub == "%":
                    unit = "%p"
                return (a + b if isinstance(node.op, ast.Add) else a - b), unit, na and nb
            if isinstance(node.op, ast.Mult):
                if na and nb:
                    return a * b, None, True
                if not na and not nb:
                    raise FormulaError("a product of two facts has no unit here")
                unit, k = (ub, a) if na else (ua, b)
                if unit == "배" and k == 100:
                    unit = "%"
                return a * b, unit, False
            if b == 0:
                raise FormulaError("zero denominator")
            if nb:
                return a / b, ua, na
            return a / b, "배", False
        raise FormulaError(f"not allowed in a formula: {type(node).__name__}")

    value, unit, plain = walk(tree)
    if plain:
        raise FormulaError("the formula uses no fact")
    return value, unit


def oriented(formula: str, facts: dict[str, Fact]) -> str:
    """The formula with every gap(x, y) written out as (x - y) or (y - x), the larger value first (T3-99 D3): a
    difference the question gives no direction to. Code decides the order from the values; FormulaError as
    formula_value. The written formula is what the derived fact's derivation shows (the grader can recompute it)."""
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"formula is not an expression: {formula!r}") from exc

    class Gaps(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)  # inner gaps first
            if (isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1 and not node.keywords):
                arg = node.args[0]
                if formula_value(ast.unparse(arg), facts)[0] >= 0:
                    return arg
                if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Sub):
                    return ast.BinOp(left=arg.right, op=ast.Sub(), right=arg.left)
                return ast.UnaryOp(op=ast.USub(), operand=arg)
            if not (isinstance(node.func, ast.Name) and node.func.id == "gap" and len(node.args) == 2 and not node.keywords):
                raise FormulaError("only gap(x, y) and abs(x) may be called in a formula")
            x, y = node.args
            vx, _ = formula_value(ast.unparse(x), facts)
            vy, _ = formula_value(ast.unparse(y), facts)
            a, b = (x, y) if vx >= vy else (y, x)
            return ast.BinOp(left=a, op=ast.Sub(), right=b)

    return ast.unparse(ast.fix_missing_locations(Gaps().visit(tree)))


def formulas_of(formula: str) -> list[str]:
    """The formulas of a reply: one, or several separated by commas (a question that asks several results)."""
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"formula is not an expression: {formula!r}") from exc
    if isinstance(tree.body, ast.Tuple):
        return [ast.unparse(e) for e in tree.body.elts]
    return [formula.strip()]


def change_of(series: list[Fact], fid: str) -> Fact:
    """The change of a per-period result from its first period to its last (last - first; two % make %p)."""
    first, last = series[0], series[-1]
    unit = "%p" if first.unit == "%" else first.unit
    digits = max(first.round or 0, last.round or 0,
                 0 if float(first.value).is_integer() and float(last.value).is_integer() else 2)
    return Fact(id=fid, value=round(last.value - first.value, digits), unit=unit, round=digits,
                derivation=f"{last.id} - {first.id}", note=f"{first.period}→{last.period} 변화" if first.period and last.period else "처음→끝 변화")


def parts_check(question: str, parts: list[PartQ], labels: list[str]) -> list[PartQ] | None:
    """The parts when every table has one and no number is new to the question; None otherwise."""
    by = {}
    for p in parts:
        label = p.table.strip().removeprefix("표").strip().upper()
        if label in labels and label not in by and p.question.strip():
            by[label] = PartQ(table=label, question=p.question.strip())
    if set(by) != set(labels):
        return None
    numbers = set(_NUM.findall(question))
    if any(not set(_NUM.findall(p.question)) <= numbers for p in by.values()):
        return None
    return [by[label] for label in labels]


# The period words a question says (years, relative years, recent spans): a part must not lose them (T3-99 12/3)
_PERIOD_SAID = re.compile(r"(?:19|20)\d{2}\s*년(?:도)?|작년|올해|지난\s*해|전년|금년|최근\s*\d+\s*(?:년|개년)|\d+\s*년\s*(?:간|동안)")


def parallel_results(derived: list[Fact]) -> list[Fact]:
    """The derived facts when there are two or more and they are one formula over different facts ('f4 / f1', 'f5 / f2':
    the same once the fact ids are blanked) with one unit; [] otherwise. Their order is the formula's order."""
    if len(derived) < 2 or len({d.unit for d in derived}) != 1:
        return []
    shapes = {re.sub(r"\bf\d+\b", "f", d.derivation or "") for d in derived}
    return derived if len(shapes) == 1 and "f" in next(iter(shapes)) else []


def period_problems(question: str, parts: list[PartQ]) -> list[str]:
    """What the parts lost of the question's period words: a word no part says, and a part that says none of them.
    Empty when the question says no period (code checks; the model is asked once again with these)."""
    said = [m.group(0) for m in _PERIOD_SAID.finditer(question)]
    if not said:
        return []
    out = []
    lost = [w for w in said if not any(re.sub(r"\s+", "", w) in re.sub(r"\s+", "", p.question) for p in parts)]
    if lost:
        out.append(f"원래 질문의 시점 말 {', '.join(lost)}이(가) 어느 표 질문에도 없습니다. 그 시점을 묻는 표 질문에 그대로 씁니다.")
    bare = [p.table for p in parts if not _PERIOD_SAID.search(p.question)]
    if bare:
        out.append(f"표 {', '.join(bare)}의 질문에 시점이 없습니다. 원래 질문의 시점 말({', '.join(said)}) 중 그 표에 맞는 것을 그대로 씁니다.")
    return out


def _renumbered(answers: list[StatAnswer], labels: str | list[str] = "ABC") -> tuple[list[Fact], dict[str, Fact]]:
    """Every part's facts with ids f1.. over all parts (derivations rewritten), and 'A.f1' -> the renumbered fact."""
    out: list[Fact] = []
    refs: dict[str, Fact] = {}
    for label, answer in zip(labels, answers):
        mapping = {}
        for fact in answer.result.facts:
            mapping[fact.id] = f"f{len(out) + len(mapping) + 1}"
        for fact in answer.result.facts:
            derivation = (re.sub(r"\bf\d+\b", lambda m: mapping.get(m.group(0), m.group(0)), fact.derivation)
                          if fact.derivation else None)
            new = fact.model_copy(update={"id": mapping[fact.id], "derivation": derivation})
            out.append(new)
            refs[f"{label}.{fact.id}"] = new
    return out, refs


def _shown(value: float, unit: str | None) -> str:
    if float(value).is_integer() and unit not in ("%", "%p", "배"):
        return f"{int(value):,}{unit or ''}"
    return f"{value:,.2f}".rstrip("0").rstrip(".") + (unit or "")


def facts_menu(answers: list[StatAnswer], labels: str | list[str] = "ABC") -> str:
    """'A.f1: 서울특별시 출생아수 (2024, 명)' per fact with a value; derived facts say what they derive."""
    lines = []
    for label, answer in zip(labels, answers):
        for f in answer.result.facts:
            if f.value is None:
                continue
            what = " ".join(v for k, v in (f.dims or {}).items()) or (f.note or "")
            if f.derivation:
                what = f"{what} 계산값({f.derivation.replace('f', label + '.f')})".strip()
            lines.append(f"{label}.{f.id}: {what} ({f.period or '-'}, {f.unit or '단위 없음'})")
    return "\n".join(lines)


def answer_per_table(question: str, tables: list[tuple[str, Any]], ask_part: Callable[[str, int], Any],
                     model, check: Callable | None = None) -> tuple[StatAnswer | None, dict]:
    """The question over the tables answered table by table (module docstring). tables: (label line, resources) per
    table; ask_part(sub_question, i) -> the one-table pipeline's Answer; model.ask: ModelAccess.ask. Returns (the
    answer or None when the one-plan path should answer, what happened, for the decision metadata and spans)."""
    meta: dict = {"route": "per_table"}
    calls = []
    labels = list("ABC")[: len(tables)]
    user = "\n".join(f"[표 {label}] {line}" for label, (line, _) in zip(labels, tables)) + f"\n\n[질문]\n{question}"
    result, call = model.ask("analyze.per_table_parts", PARTS_SYSTEM, user, PartsReply, called=False)
    calls.append(call)
    if result.status != STATUS_OK:
        return None, meta | {"per_table": f"parts {result.status}", "calls": calls}
    parts = parts_check(question, result.value.parts, labels)
    if parts is not None and (problems := period_problems(question, parts)):  # once: the period words kept
        meta["parts_first"], meta["parts_problems"] = [p.model_dump() for p in parts], problems
        again = user + "\n\n[고칠 점]\n" + "\n".join(f"- {x}" for x in problems)
        result, call = model.ask("analyze.per_table_parts_retry", PARTS_SYSTEM, again, PartsReply, called=True)
        calls.append(call)
        if result.status != STATUS_OK:
            return None, meta | {"per_table": f"parts {result.status}", "calls": calls}
        retried = parts_check(question, result.value.parts, labels)
        parts = retried if retried is not None and not period_problems(question, retried) else parts
    if parts is None:
        return None, meta | {"per_table": "parts_rejected", "parts_raw": result.value.model_dump(), "calls": calls}
    meta["parts"] = [p.model_dump() for p in parts]
    return _finish(question, labels, parts, lambda part: ask_part(part.question, labels.index(part.table)), model, meta,
                   calls, check)


def _finish(question: str, labels: list[str], parts: list[PartQ], ask: Callable[[PartQ], Any], model, meta: dict,
            calls: list, check: Callable | None = None) -> tuple[StatAnswer | None, dict]:
    """Every part through the one-table path, the formula over their facts (code computes it), the answer.

    check (T3-112, PlanPolicy.plan_check): check(question, parts, facts, formula) -> (False when the answer fails and is
    not to be given, the calls, what happened). A failing answer is not given (None, the one-plan path answers) and is
    kept in meta "first_stat", for the caller to give with a caveat when that path does not answer."""
    answers = []
    for part in parts:
        got = ask(part)
        stat = got.stat_answer if got is not None else None
        meta.setdefault("part_spans", []).append((got.decision_metadata or {}).get("spans", []) if got is not None else [])
        if stat is None or stat.outcome != "answered" or stat.result is None:
            return None, meta | {"per_table": f"part {part.table} {stat.outcome if stat else 'none'}", "calls": calls}
        answers.append(stat)
    facts, refs = _renumbered(answers, labels)
    menu = facts_menu(answers, labels)
    result, call = model.ask("analyze.per_table_formula", FORMULA_SYSTEM, f"[질문]\n{question}\n\n[사실]\n{menu}",
                             FormulaReply, called=True)
    calls.append(call)
    if result.status != STATUS_OK:
        return None, meta | {"per_table": f"formula {result.status}", "calls": calls}
    reply = result.value
    if reply.each_period and not reply.change and CHANGE_ASKED.search(question):  # a change asked of per-period results
        reply = reply.model_copy(update={"change": True})
        meta["change_by_code"] = True
    meta["formula"] = reply.formula
    derived: list[Fact] = []
    if reply.formula:
        try:
            for one in formulas_of(reply.formula):
                start = len(facts) + len(derived)
                if reply.each_period:
                    series = _each_period(one, refs, facts, start)
                    derived += series
                    if reply.change and len(series) >= 2:
                        derived.append(change_of(series, f"f{start + len(series) + 1}"))
                else:
                    formula = oriented(one, refs)
                    value, unit = formula_value(formula, refs)
                    derived.append(_derived(formula, refs, value, unit, f"f{start + 1}", reply.note))
            parallel = parallel_results(derived)
            if not reply.each_period and parallel and CHANGE_ASKED.search(question):
                # the same formula written once per period ("B.f1 / A.f1, B.f2 / A.f2"): the change asked of it
                derived.append(change_of(parallel, f"f{len(facts) + len(derived) + 1}"))
                meta["change_by_code"] = True
            meta["formula_written"] = [d.derivation for d in derived]
        except FormulaError as exc:
            return None, meta | {"per_table": f"formula_error {exc}", "calls": calls}
    bodies = [a.text.rsplit("\n\n출처: ", 1)[0] for a in answers]
    sentence = "\n".join(bodies)
    if derived:
        note = reply.note or "계산"
        shown = ", ".join(f"{d.period + ' ' if d.period else ''}{_shown(d.value, d.unit)}" for d in derived)
        sentence += f"\n{note}: {shown}입니다."
    sources = []
    for a in answers:
        for s in (a.sources or ([a.source] if a.source else [])):
            if s not in sources:
                sources.append(s)
    base = answers[0]
    result_out = base.result.model_copy(update={"facts": [*facts, *derived]})
    stat = base.model_copy(update={"result": result_out, "text": sentence, "sources": sources,
                                   "source": sources[0] if sources else base.source})
    if check is not None:
        ok, checked_calls, verdict = check(question, parts, [*facts, *derived], reply.formula)
        calls.extend(checked_calls)
        meta["plan_check"] = verdict
        if ok is False:
            return None, meta | {"per_table": "check_failed", "first_stat": stat, "calls": calls}
    return stat, meta | {"calls": calls}


PARTS_ONE_SYSTEM = """당신은 통계 질문을 값 하나씩 묻는 질문으로 나누는 도우미입니다. 숫자 값은 쓰지 않고 계산도 하지 않습니다.
[표]는 하나입니다. 질문의 답을 구하려면 이 표에서 값 여러 개를 읽고 그 값들로 계산해야 할 수 있습니다. 읽을 값마다 짧은 질문을 하나씩 씁니다.

규칙
1. 질문 하나는 값 한 가지를 묻습니다(대상 하나, 분류 값 하나, 시점은 원래 질문이 말한 그대로).
2. 여러 분류 값을 묶어야 하면(예: 20대 = 20~24세와 25~29세, 3명 이상 = 3~5명과 6명 이상) 묶을 값마다 따로 묻습니다. 분류 값 이름은 [표]의 분류 목록에 있는 이름으로 씁니다.
3. 비교 대상(남자와 여자, 두 지역 등)마다 따로 묻습니다.
4. 비율·비중·차이·증감률·합 같은 계산은 쓰지 않습니다. 비율이나 비중을 물으면 분자와 분모(전체, 계)를 따로 묻습니다.
5. 원래 질문의 조건(연도·기간, 지역, 성별, 그 밖의 분류)을 질문마다 빠짐없이 옮깁니다. 원래 질문이나 [표]에 없는 숫자는 쓰지 않습니다.
6. 계산 없이 값 하나(또는 한 대상의 시계열 하나)만 읽으면 되는 질문은 parts에 하나만 씁니다.
7. table에는 값 이름 A, B, C … 를 차례로 씁니다(최대 8개).

출력: 설명 없이 JSON 객체 하나 {"parts": [{"table": "A", "question": "..."}, {"table": "B", "question": "..."}]}

[예] [표] 섬·나이별 등대지기 수 | 분류: 섬별: 가람섬, 나루섬 / 나이별: 계, 20~24세, 25~29세, 30~34세
질문: 2030년 20대 등대지기는 가람섬이 나루섬보다 몇 명 많아?
{"parts": [{"table": "A", "question": "2030년 가람섬 20~24세 등대지기 수"}, {"table": "B", "question": "2030년 가람섬 25~29세 등대지기 수"}, {"table": "C", "question": "2030년 나루섬 20~24세 등대지기 수"}, {"table": "D", "question": "2030년 나루섬 25~29세 등대지기 수"}]}"""
ONE_LABELS = list("ABCDEFGH")


def parts_check_one(question: str, parts: list[PartQ], allowed: str) -> list[PartQ] | None:
    """One table: two parts or more, one per label in order (A, B, ...), no number new to the question or the table's
    names and periods (allowed); None otherwise (a question of one value is answered by the one-table path)."""
    if not 2 <= len(parts) <= len(ONE_LABELS):
        return None
    numbers = set(_NUM.findall(question)) | set(_NUM.findall(allowed))
    out = []
    for label, p in zip(ONE_LABELS, parts):
        text = p.question.strip()
        if not text or not set(_NUM.findall(text)) <= numbers:
            return None
        out.append(PartQ(table=label, question=text))
    return out


def table_line(index, name: str, shown: int = 40) -> str:
    """'name | 분류: axis: label, label, ... / ...' with each category's first names, and the periods."""
    axes = " / ".join(f"{axis}: {', '.join(v.strip() for v in list(a.labels.values())[:shown])}"
                      for axis, a in index.axes.items())
    periods = index.periods
    span = f"{periods[0]}~{periods[-1]}" if periods else ""
    return f"{name} | 분류: {axes} | 시점: {span}" + (f" | 단위: {', '.join(index.units[:4])}" if index.units else "")


def answer_chain_one(question: str, line: str, allowed: str, ask_part: Callable[[str], Any],
                     model, check: Callable | None = None) -> tuple[StatAnswer | None, dict]:
    """A one-table question answered value by value (PlanPolicy.single_mode "chain"): parts (one model call), each part
    through the one-table path (ask_part), the formula over their facts computed by code (as answer_per_table).
    (None, what happened) when the question is one value or a step fails: the one-table path then answers as before."""
    meta: dict = {"route": "chain_one"}
    calls = []
    result, call = model.ask("analyze.chain_parts", PARTS_ONE_SYSTEM, f"[표] {line}\n\n[질문]\n{question}", PartsReply,
                             called=False)
    calls.append(call)
    if result.status != STATUS_OK:
        return None, meta | {"per_table": f"parts {result.status}", "calls": calls}
    parts = parts_check_one(question, result.value.parts, allowed)
    if parts is None:
        return None, meta | {"per_table": "one_value_or_rejected", "parts_raw": result.value.model_dump(), "calls": calls}
    meta["parts"] = [p.model_dump() for p in parts]
    labels = [p.table for p in parts]
    stat, meta = _finish(question, labels, parts, lambda part: ask_part(part.question), model, meta, calls, check)
    return stat, meta


def _derived(formula: str, refs: dict[str, Fact], value: float, unit: str | None, fid: str, note: str | None) -> Fact:
    derivation = _REF.sub(lambda m: refs[f"{m.group(1)}.{m.group(2)}"].id, formula)
    digits = 2 if unit in ("%", "%p", "배") or not float(value).is_integer() else 0
    return Fact(id=fid, value=round(value, digits), unit=unit, derivation=derivation, round=digits, note=note)


def _each_period(formula: str, refs: dict[str, Fact], facts: list[Fact], start: int) -> list[Fact]:
    """The formula once per period every referenced part has: each reference is moved to that part's fact of the same
    item and categories at that period."""
    used = {m.group(0) for m in _REF.finditer(formula)}
    periods = None
    for key in used:
        f = refs[key]
        same = {g.period for k, g in refs.items() if k[0] == key[0] and g.dims == f.dims and g.source_ref and g.period}
        periods = same if periods is None else periods & same
    out = []
    for period in sorted(periods or []):
        local = dict(refs)
        for key in used:
            f = refs[key]
            match = next((g for k, g in refs.items() if k[0] == key[0] and g.dims == f.dims and g.period == period
                          and g.source_ref), None)
            if match is None:
                break
            local[key] = match
        else:
            written = oriented(formula, local)
            value, unit = formula_value(written, local)
            d = _derived(written, local, value, unit, f"f{start + len(out) + 1}", None)
            out.append(d.model_copy(update={"period": period}))
    if not out:
        raise FormulaError("no period every reference has")
    return out


__all__ = ["FORMULA_SYSTEM", "FormulaError", "PARTS_SYSTEM", "answer_per_table", "facts_menu", "formula_value",
           "PARTS_ONE_SYSTEM", "answer_chain_one", "change_of", "parallel_results", "formulas_of", "oriented", "parts_check",
           "parts_check_one", "period_problems", "table_line"]
