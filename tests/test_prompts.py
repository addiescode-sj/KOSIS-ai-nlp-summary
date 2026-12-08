"""The prompts moved to .md files in T1-28 S3b (D15) load as the exact text the Python constants held.

The OLD_* strings are the constants as they were in llm/analyze_fill.py, llm/analyze_plan.py, llm/event_lookup.py and
llm/compose.py before the move, copied here character for character (repr). This test belongs to the move only
(plans/T1-28.md S3): delete it, and these copies, once the .md files are the prompts' only home.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from kosis_chat.analyze import event_lookup, fill, prompts as analyze_prompts, write
from kosis_chat.compose import compose, prompts as compose_prompts

ROOT = Path(__file__).resolve().parents[1]

OLD_FILL_SYSTEM = '당신은 통계 질문을 통계표의 칸으로 옮기는 도우미입니다.\n규칙이 정하지 못한 분류만 채웁니다. [채울 분류 목록]에 있는 분류의 코드를 고릅니다.\n\n규칙\n1. codes의 키는 [채울 분류 목록]의 분류 이름만 씁니다. 값은 목록에서 \'=\' 앞의 코드입니다. 이름(라벨)을 쓰지 않습니다.\n2. 목록에 없는 코드·분류는 쓰지 않습니다. 시점(연도·월)은 codes에 넣지 않습니다(코드가 따로 다룹니다).\n3. 질문이 가리키는 것만 넣습니다. 비교 질문이면 비교하는 두 대상의 코드를 같은 분류에 두 개 넣습니다.\n4. type: value(값 하나), trend(시간에 따른 변화), compare(두 대상 비교), share(비중), extreme(가장 높은/낮은 것).\n5. extreme이면 over에 순위를 매길 분류 이름(시점이면 "시점")을, pick에 max 또는 min을 넣습니다.\n\n출력: 설명 없이 JSON 객체 하나\n{"type": "...", "codes": {"<분류 이름>": ["<코드>"]}, "over": null, "pick": null}'
OLD_FILL_RETRY = '[이전 답변의 문제]\n{problems}\n위 문제를 고쳐 같은 형식의 JSON 객체 하나만 다시 출력하세요.'
OLD_PLAN_SYSTEM = '당신은 통계 질문을 계산 순서(블록 계획)로 옮기는 도우미입니다. 숫자는 쓰지 않습니다. 계산은 코드가 합니다.\n\n블록(steps), 위에서 아래 순서, 각 블록은 앞 블록의 id만 씁니다.\n- select: 칸 고르기. {"id": "a", "op": "select", "item": {"codes": ["<항목 코드>"]}, "dims": {"<분류 이름>": {"codes": ["<코드>"]}}, "periods": <시점>}\n  · 대상: {"codes": [...]} 또는 분류 합계 {"total": true} 또는 어떤 코드의 바로 아래 전부 {"children_of": "<코드>"}\n  · 시점: {"kind": "list", "periods": ["2015"]} · {"kind": "range", "start": "2015", "end": "2020"} · {"kind": "recent", "n": 5}\n    · {"kind": "anchor", "event": "<사건 이름>", "offset": -1} (사건 기준 앞뒤, 단위는 표의 시점 단위) · {"kind": "span", "year": "2024", "part": "H1"} (part: year, H1, H2, Q1~Q4)\n- aggregate: 여러 칸을 하나로. {"id": "m", "op": "aggregate", "of": "a", "fn": "avg"} (fn: sum, avg, min, max, first, last)\n- combine: 두 값으로 계산. {"id": "d", "op": "combine", "a": "b", "b": "a", "fn": "diff"}\n  · fn: diff(a-b), pp_diff(%끼리 차이, %p), ratio(a/b 배), pct_change(b 대비 a 증감률 %), share(a 칸들의 합 / b 칸 하나 × 100), index(b=100일 때 a)\n  · a, b는 칸 하나짜리 select나 aggregate·combine 결과여야 합니다(share의 a만 여러 칸 가능).\n  · orient: "larger_first"(큰 값에서 작은 값을 뺌), 기본은 a-b 그대로\n- map + rank: 분류의 여러 코드마다 같은 계산을 하고 순위. {"id": "m", "op": "map", "axis": "<분류 이름>", "codes": [...], "body": [select에서 그 분류를 {"codes": ["*"]}로 쓴 블록들], "result": "<body 블록 id>"}, {"id": "k", "op": "rank", "of": "m", "pick": "max"}\n\n규칙\n1. 코드는 [분류 목록]에서 \'=\' 앞의 값만 씁니다. 분류 이름도 목록 그대로 씁니다. 항목은 item에, 나머지 분류는 dims에 넣습니다.\n2. 질문이 말한 분류는 모두 dims에 적습니다. 적지 않은 분류는 코드가 합계로 채웁니다.\n3. 시점은 [시점]의 형식(연 YYYY, 월 YYYYMM)으로 씁니다. 질문이 말한 연도·월을 빠짐없이 씁니다.\n4. show에는 답에 보여 줄 블록 id를 순서대로 씁니다(비교하는 값과 계산 결과 모두).\n5. present: value(값 하나), trend(시간에 따른 변화), compare(두 대상 비교), share(비중), extreme(가장 높은/낮은 것) 중 하나.\n6. 표에 없는 원인·전망은 계산하지 않습니다. 계산할 수 없으면 가장 가까운 계산을 하지 말고 그대로 적은 계획만 냅니다.\n\n출력: 설명 없이 JSON 객체 하나 {"steps": [...], "show": [...], "present": "..."}'
OLD_PLAN_EXAMPLES = '[예 1] 질문: 2010년보다 2020년에 A도와 B도의 사망자 수 차이가 커졌어?\n{"steps": [{"id": "x1", "op": "select", "item": {"codes": ["T1"]}, "dims": {"지역": {"codes": ["A"]}}, "periods": {"kind": "list", "periods": ["2010"]}},\n {"id": "y1", "op": "select", "item": {"codes": ["T1"]}, "dims": {"지역": {"codes": ["B"]}}, "periods": {"kind": "list", "periods": ["2010"]}},\n {"id": "x2", "op": "select", "item": {"codes": ["T1"]}, "dims": {"지역": {"codes": ["A"]}}, "periods": {"kind": "list", "periods": ["2020"]}},\n {"id": "y2", "op": "select", "item": {"codes": ["T1"]}, "dims": {"지역": {"codes": ["B"]}}, "periods": {"kind": "list", "periods": ["2020"]}},\n {"id": "g1", "op": "combine", "a": "x1", "b": "y1", "fn": "diff", "orient": "larger_first", "note": "2010년 격차"},\n {"id": "g2", "op": "combine", "a": "x2", "b": "y2", "fn": "diff", "orient": "larger_first", "note": "2020년 격차"},\n {"id": "d", "op": "combine", "a": "g2", "b": "g1", "fn": "diff", "note": "격차 변화"}],\n "show": ["x1", "y1", "x2", "y2", "g1", "g2", "d"], "present": "compare"}\n[예 2] 질문: 2023년 전체 출생아 중 3월 출생아의 비중은? (월 표, 연 값 있음)\n{"steps": [{"id": "p", "op": "select", "item": {"codes": ["T1"]}, "periods": {"kind": "list", "periods": ["202303"]}},\n {"id": "t", "op": "select", "item": {"codes": ["T1"]}, "periods": {"kind": "list", "periods": ["2023"]}},\n {"id": "s", "op": "combine", "a": "p", "b": "t", "fn": "share"}],\n "show": ["p", "t", "s"], "present": "share"}'
OLD_PLAN_RETRY = '[이전 계획의 문제]\n{problems}\n위 문제를 고쳐 같은 형식의 JSON 객체 하나만 다시 출력하세요.'
OLD_EVENT_SYSTEM = '당신은 사건이 언제 시작됐는지 답하는 도우미입니다.\n사건이 대한민국에서 처음 시작된(발생한) 연도와 월을 답합니다. 확실하지 않으면 null로 답합니다. 추측하지 않습니다.\n\n출력: 설명 없이 JSON 객체 하나 {"start": "YYYY-MM"} (월을 모르면 "YYYY", 모르면 null)'
OLD_COMPOSE_SYSTEM = '당신은 KOSIS 통계표의 계산 결과를 한국어 답변 문장으로 쓰는 도우미입니다.\n수치는 코드가 이미 계산했습니다. 당신은 [사실 목록]의 사실을 {f번호}로 넣어 문장만 씁니다.\n\n규칙\n1. 숫자는 직접 쓰지 말고 반드시 {f번호}로 넣습니다. 연도(예: 2023년)와 이름 속 숫자(예: 1인 가구)만 그대로 씁니다.\n2. [반드시 인용] 표시가 있는 사실은 모두 넣습니다. [참고] 사실은 도움이 될 때만 넣습니다. [보조] 사실(다른 가정의 값 등)은 필요하면 한 문장으로 덧붙입니다.\n3. {f번호} 자리에는 단위까지 들어갑니다. 뒤에 단위를 다시 쓰지 않습니다.\n4. 차이와 증감률은 부호 없이 표시됩니다. 사실 목록의 (증가)/(감소)에 맞게 \'늘었습니다/줄었습니다\', \'많습니다/적습니다\'로 방향을 씁니다.\n5. 표에 없는 원인, 전망, 평가는 쓰지 않습니다. 출처, 기본 조건 안내, [주의] 내용은 코드가 붙이므로 쓰지 않습니다.\n6. 존댓말로 1~3문장. 질문에 바로 답하는 문장으로 시작합니다.\n\n출력: 설명 없이 JSON 객체 하나 {"answer": "<{f번호}를 넣은 답변 문장>"}'
OLD_COMPOSE_EXAMPLE = '{"answer": "2023년 서울특별시의 1인 가구는 {f1}입니다."}'
OLD_COMPOSE_RETRY = '[이전 답변의 문제]\n{problems}\n위 문제를 고쳐 같은 형식의 JSON 객체 하나만 다시 출력하세요.'

# T3-116 (cagr, avg_change and find told to the model): the lines added to a prompt, by their line number in
# the new file (0-based); every other line is the old text, character for character
PLAN_ADDED = {
    12: '  · 여러 해에 걸친 한 해 평균: cagr(b에서 a까지 연평균 증감률 %), avg_change(b에서 a까지 한 해 평균 증감량). 둘 다 "years"(b와 a 사이의 해 수)를 함께 씁니다. 예: 2012년에서 2018년까지 연평균 증감률 {"id": "g", "op": "combine", "a": "y2", "b": "y1", "fn": "cagr", "years": 6}',
    14: '- find: 여러 시점의 값 가운데 조건에 맞는 시점 찾기. {"id": "f", "op": "find", "of": "s", "cmp": "<", "value": 500, "which": "first"}',
    15: '  · of는 찾을 기간 전체를 고른 select입니다(예: "periods": {"kind": "range", "start": "<표의 첫 시점>", "end": "<표의 마지막 시점>"}).',
    16: '  · cmp: >, >=, <, <=, ==. 기준은 value(질문이 말한 수를 표의 단위로 씀: 표의 단위가 천 명이고 질문이 50만 명이면 500) 또는 ref(칸 하나짜리 블록 id) 중 하나만 씁니다.',
    17: '  · which: first(조건에 처음 맞는 시점, 기본), last(마지막으로 맞는 시점), all(맞는 시점 모두).',
    18: '  · show에 find id를 넣으면 답은 조건에 맞는 시점과 그 값입니다. 이때 present는 value입니다.',
}
MULTI_ADDED = {
    13: '  · 여러 해에 걸친 한 해 평균: cagr(b에서 a까지 연평균 증감률 %), avg_change(b에서 a까지 한 해 평균 증감량). 둘 다 "years"(b와 a 사이의 해 수)를 함께 씁니다. 예: 2012년에서 2018년까지 연평균 증감률 {"id": "g", "op": "combine", "a": "y2", "b": "y1", "fn": "cagr", "years": 6}',
    14: '- find: 한 표의 여러 시점 값 가운데 조건에 맞는 시점 찾기. {"id": "f", "op": "find", "of": "s", "cmp": "<", "value": 500, "which": "first"}',
    15: '  · of는 찾을 기간 전체를 고른 select입니다. cmp: >, >=, <, <=, ==. 기준은 value(질문이 말한 수를 그 표의 단위로 씀) 또는 ref(칸 하나짜리 블록 id) 중 하나만 씁니다.',
    16: '  · which: first(조건에 처음 맞는 시점, 기본), last(마지막으로 맞는 시점), all(맞는 시점 모두). show에 find id를 넣으면 답은 조건에 맞는 시점과 그 값이고, present는 value입니다.',
}
OLD_MULTI_SYSTEM = '당신은 통계 질문을 계산 순서(블록 계획)로 옮기는 도우미입니다. 이 질문은 표 여러 개를 함께 읽어야 풀립니다. 숫자는 쓰지 않습니다. 계산은 코드가 합니다.\n\n블록(steps), 위에서 아래 순서, 각 블록은 앞 블록의 id만 씁니다.\n- select: 한 표에서 칸 고르기. {"id": "a", "op": "select", "table": "<표 기호 A·B·C>", "item": {"codes": ["<항목 코드>"]}, "dims": {"<분류 이름>": {"codes": ["<코드>"]}}, "periods": <시점>}\n  · table은 꼭 씁니다. item·dims의 코드와 분류 이름은 그 표의 [분류 목록]에서만 씁니다.\n  · 대상: {"codes": [...]} 또는 분류 합계 {"total": true} 또는 어떤 코드의 바로 아래 전부 {"children_of": "<코드>"}\n  · 시점: {"kind": "list", "periods": ["2015"]} · {"kind": "range", "start": "2015", "end": "2020"} · {"kind": "recent", "n": 5}\n- aggregate: 여러 칸을 하나로. {"id": "m", "op": "aggregate", "of": "a", "fn": "avg"} (fn: sum, avg, min, max, first, last)\n- combine: 두 값으로 계산. {"id": "d", "op": "combine", "a": "b", "b": "a", "fn": "diff"}\n  · fn: diff(a-b), pp_diff(%끼리 차이, %p), ratio(a/b 배), pct_change(b 대비 a 증감률 %), share(a 칸들의 합 / b 칸 하나 × 100), index(b=100일 때 a), per(a/b × scale, "scale": 1000이면 1,000명당)\n  · a, b는 칸 하나짜리 select나 aggregate·combine 결과여야 합니다(share의 a만 여러 칸 가능).\n  · 두 표의 단위가 천명과 명처럼 배수만 다르면 코드가 맞춰 계산합니다. 단위를 직접 바꾸지 않습니다.\n  · orient: "larger_first"(큰 값에서 작은 값을 뺌), 기본은 a-b 그대로\n\n규칙\n1. 주어진 표마다 select가 하나 이상 있어야 합니다. 질문의 결론(차이, 비율, 1,000명당 값, 증감)은 combine으로 계산합니다.\n2. 질문이 말한 분류는 모두 dims에 적습니다. 적지 않은 분류는 코드가 합계로 채웁니다.\n3. 시점은 각 표의 [시점] 형식(연 YYYY, 월 YYYYMM)으로 씁니다. 질문이 말한 연도·월을 빠짐없이 씁니다. 질문에 시점이 없으면 모든 표에 있는 가장 최근 시점 하나를 고릅니다.\n4. 기간이 나뉜 두 표(옛 표와 새 표)는 각 표에 있는 시점만 그 표에서 고릅니다.\n5. show에는 답에 보여 줄 블록 id를 순서대로 씁니다(읽은 값과 계산 결과 모두).\n6. present: value(값 하나), trend(시간에 따른 변화), compare(두 값 비교), share(비중) 중 하나.\n7. 표에 없는 원인·전망은 계산하지 않습니다.\n\n출력: 설명 없이 JSON 객체 하나 {"steps": [...], "show": [...], "present": "..."}'
OLD_REWRITE_SYSTEM = '당신은 통계 질문을 [표]의 말로 다시 쓰는 도우미입니다. 숫자 값은 쓰지 않고 계산도 하지 않습니다. 다시 쓴 질문은 규칙이 읽어 표에서 값을 찾고 코드가 계산합니다.\n\n규칙\n1. 질문의 낱말이 [표]의 분류 값·항목 이름과 다르면, 뜻이 같은 [표]의 이름으로 바꾸고 작은따옴표로 감쌉니다(예: 남자 → \'남편\', 고령 인구 → \'65세 이상\'). 이름은 [표]에 적힌 글자 그대로 씁니다. 맞는 이름이 없으면 그 낱말은 그대로 둡니다.\n2. 여러 분류 값을 묶는 말(3명 이상, 20대, 65세 이상)은 그대로 둡니다. 규칙이 [표]의 이름으로 나눠 더합니다.\n3. 계산은 아래 꼴 하나로 씁니다. [시점] [대상]의 [값] [계산]\n   - 계산 말은 이것만 씁니다: 합, 차이, 비교, 비율, 비중, 증감률, 순위, 평균, 변화.\n   - 비교할 대상이 둘 이상이면 "A와 B의"처럼 대상을 이어 씁니다(예: \'남편\'과 \'아내\'의 3명 이상 가구 비율 차이).\n   - "더한 값", "그리고" 같은 풀어 쓴 단계는 쓰지 않습니다.\n4. 시점 말(2020년, 작년, 최근 3년, 2015년부터 2020년까지)은 원래 질문에 쓰인 그대로 둡니다. 새 연도나 숫자를 만들지 않습니다.\n5. 원래 질문의 조건(시점, 지역, 대상, 그 밖의 분류)과 측정 말(비율, 비중, 평균, 월 등)을 빠짐없이 옮기고, 없는 조건을 더하지 않습니다.\n6. 이미 [표]의 말로 쓰여 있으면 질문을 그대로 돌려줍니다.\n\n출력: 설명 없이 JSON 객체 하나 {"question": "다시 쓴 질문"}\n\n[예] [표] 섬·가구원수별 등대지기 가구 비율 | 분류: 부부별: 계, 남편, 아내 / 가구원수별: 계, 1~2명, 3~5명, 6명 이상 | 시점: 2010~2030 | 단위: %\n질문: 2030년 3명 이상 가구 비율을 남자 여자로 비교해줘\n{"question": "2030년 \'남편\'과 \'아내\'의 3명 이상 가구 비율 차이"}'
# T3-116: rule 4 of analyze-rewrite-v1.md (a year said from today is written from [오늘]), old -> new
REWRITE_RULE_4 = ('4. 시점 말(2020년, 작년, 최근 3년, 2015년부터 2020년까지)은 원래 질문에 쓰인 그대로 둡니다. 새 연도나 숫자를 만들지 않습니다.',
                  '4. 오늘을 기준으로 한 시점 말(올해, 작년, 재작년, 내년, N년 전)은 [오늘]의 연도에서 센 연도로 바꿔 씁니다(예: [오늘]이 2031-03-02이면 작년 → 2030년, 3년 전 → 2028년). [오늘]이 "정해지지 않음"이면 그대로 둡니다. 비교하는 말("작년 대비", "전년보다", "전년 동월")은 그대로 둡니다. 그 밖의 시점 말(2020년, 최근 3년, 2015년부터 2020년까지)은 원래 질문에 쓰인 그대로 두고, 새 연도나 숫자를 만들지 않습니다.')

# (module, constant, the old text, the prompts module, the .md file)
CASES = [
    (fill, "SYSTEM_PROMPT", OLD_FILL_SYSTEM, analyze_prompts, "analyze-fill-v2.md"),
    (fill, "RETRY", OLD_FILL_RETRY, analyze_prompts, "analyze-fill-v2-retry.md"),
    # analyze-plan-v1.md: the old constant and the lines T3-116 added (test_plan_prompts_are_the_old_text_and_...)
    (write, "EXAMPLES", OLD_PLAN_EXAMPLES, analyze_prompts, "analyze-plan-v1-examples.md"),
    (write, "RETRY", OLD_PLAN_RETRY, analyze_prompts, "analyze-plan-v1-retry.md"),
    (event_lookup, "SYSTEM_PROMPT", OLD_EVENT_SYSTEM, analyze_prompts, "event-lookup-v1.md"),
    (compose, "SYSTEM_PROMPT", OLD_COMPOSE_SYSTEM, compose_prompts, "compose-v2.md"),
    (compose, "EXAMPLE", OLD_COMPOSE_EXAMPLE, compose_prompts, "compose-v2-example.md"),
    (compose, "RETRY", OLD_COMPOSE_RETRY, compose_prompts, "compose-v2-retry.md"),
]


@pytest.mark.parametrize(("module", "name", "old", "loader", "file"), CASES, ids=[c[4] for c in CASES])
def test_md_text_is_the_old_constant(module, name, old, loader, file):
    assert getattr(module, name) == old  # character for character, no trailing newline
    assert loader.load(file) == old
    text = (ROOT / "kosis_chat" / loader.__name__.split(".")[1] / "prompts" / file).read_text(encoding="utf-8")
    assert text == old + "\n"  # the file: the text and one final newline (a CRLF checkout reads the same)


def _with_lines(old: str, added: dict[int, str]) -> str:
    lines = old.split("\n")
    for at in sorted(added):  # ascending final positions: each insert leaves the earlier ones in place
        lines.insert(at, added[at])
    return "\n".join(lines)


def _file_text(file: str) -> str:
    return (ROOT / "kosis_chat" / "analyze" / "prompts" / file).read_text(encoding="utf-8")


@pytest.mark.parametrize(("file", "old", "added"), [("analyze-plan-v1.md", OLD_PLAN_SYSTEM, PLAN_ADDED),
                                                    ("analyze-plan-multi-v1.md", OLD_MULTI_SYSTEM, MULTI_ADDED)])
def test_plan_prompts_are_the_old_text_and_the_t3_116_lines(file, old, added):
    """T3-116 told the model of blocks the engine already had (cagr, avg_change, find): exactly these lines were added."""
    expected = _with_lines(old, added)
    assert analyze_prompts.load(file) == expected
    assert _file_text(file) == expected + "\n"


def test_plan_prompts_load_as_the_writers_prompts():
    from kosis_chat.analyze import multi

    assert write.SYSTEM_PROMPT == _with_lines(OLD_PLAN_SYSTEM, PLAN_ADDED)
    assert multi.SYSTEM_PROMPT == _with_lines(OLD_MULTI_SYSTEM, MULTI_ADDED)


def test_rewrite_prompt_is_the_old_text_with_the_t3_116_rule_4():
    from kosis_chat.analyze import table_rewrite

    old_rule, new_rule = REWRITE_RULE_4
    assert OLD_REWRITE_SYSTEM.count(old_rule) == 1
    expected = OLD_REWRITE_SYSTEM.replace(old_rule, new_rule)
    assert table_rewrite.SYSTEM_PROMPT == analyze_prompts.load("analyze-rewrite-v1.md") == expected
    assert _file_text("analyze-rewrite-v1.md") == expected + "\n"


def test_versions_come_from_the_file_names():
    assert (fill.VERSION, write.VERSION, event_lookup.VERSION, compose.VERSION) == (
        "analyze-fill-v2", "analyze-plan-v1", "event-lookup-v1", "compose-v2")
    from kosis_chat import pipeline
    from kosis_chat.llm import compose as old_compose

    assert pipeline.VERSION is old_compose.VERSION == "compose-v2"  # Phase 2 scripts/stat_baseline.py:53


def test_old_paths_give_the_same_prompts():
    for old, new in (("kosis_chat.llm.analyze_fill", fill), ("kosis_chat.llm.analyze_plan", write),
                     ("kosis_chat.llm.event_lookup", event_lookup), ("kosis_chat.llm.compose", compose)):
        mod = importlib.import_module(old)
        assert mod.SYSTEM_PROMPT is new.SYSTEM_PROMPT and mod.VERSION is new.VERSION


def test_load_is_cached():
    assert analyze_prompts.load("analyze-fill-v2.md") is analyze_prompts.load("analyze-fill-v2.md")


def test_md_files_are_package_data():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    assert data["kosis_chat.analyze"] == ["prompts/*.md"] and data["kosis_chat.compose"] == ["prompts/*.md"]
    listed = {p.name for p in (ROOT / "kosis_chat" / "analyze" / "prompts").glob("*.md")}
    listed |= {p.name for p in (ROOT / "kosis_chat" / "compose" / "prompts").glob("*.md")}
    # T1-30 added the multi-table plan prompt, T3-86 the pick (no old Python constant to compare them with)
    assert listed == {c[4] for c in CASES} | {"analyze-plan-multi-v1.md", "analyze-plan-multi-v1-examples.md",
                                              "analyze-pick-v1.md", "analyze-rewrite-v1.md", "analyze-slots-v1.md",  # T3-104
                                              "analyze-plan-v1.md",  # T3-116
                                              "answer-pick-v1.md"}  # T3-117


def test_prompts_load_from_a_clean_interpreter(tmp_path):
    """Only the folder on sys.path (the Phase 2 PYTHONPATH way): importlib.resources finds the .md files."""
    code = ("import sys; sys.path.insert(0, %r); from kosis_chat.compose import compose; "
            "from kosis_chat.analyze import write; print(compose.VERSION, len(write.SYSTEM_PROMPT))" % str(ROOT))
    done = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["compose-v2", str(len(write.SYSTEM_PROMPT))]
