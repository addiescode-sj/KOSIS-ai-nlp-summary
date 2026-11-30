"""T3-73: which cells an answer states with the unit column text as it is, and what it states after T3-73.

    KOSIS_WORKSPACE=<repo with data/> python scripts/unit_fallback_scan.py

Before T3-73 the engine (kosis_chat/compute/engine.py) fell back to the unit column when the T1-05 rules
(kosis_ai.units.resolve_unit) found no unit, so a cell whose unit column holds text the rules do not know answered
with that text ('명 가임여자 1명당 명', '월세없음'). This scan finds those cells from the Parquet files (read only the
unit column first, so 2,364 tables take a few minutes) and applies today's rules to them: resolve_unit, the
per-item overrides, the table metadata unit when the table passes the T1-05 check (prepare.index.answer_measure).
It prints table counts first: cell counts lean on one table (101_DT_1B26009, 14.4M cells).
"""

from __future__ import annotations

import collections
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from kosis_ai import paths, units

# The rate units T3-73 added; a unit column holding one of them was unknown before, so it fell back (to itself).
ADDED = {"가임여자 1명당 명", "해당 연령 여자인구 1천 명당 명", "해당연령 여자인구 1천명당 명", "만달러"}


def known_before(text: str) -> bool:
    """known_unit as it was before T3-73: no alias, no added unit."""
    text = text.strip()
    return text not in ADDED and (text in units.RESOLVE_KNOWN_UNITS or (text.endswith("당") and len(text) <= 12))


def main() -> None:
    data = paths.data_dir()
    cells, tables = collections.Counter(), collections.defaultdict(set)
    kinds, kind_tables = collections.Counter(), collections.defaultdict(set)
    for path in sorted((data / "values").glob("*.parquet")):
        key = path.stem
        tbl = key.split("_", 1)[1]
        raws = [u for u in pc.unique(pq.read_table(path, columns=["unit"]).column("unit")).to_pylist()
                if isinstance(u, str) and u.strip() and not known_before(u)]
        if not raws:
            continue
        labs = [c for c in pq.ParquetFile(path).schema.names if re.fullmatch(r"dim\d_label", c)]
        df = pq.read_table(path, columns=["unit", "item_name", *labs]).to_pandas()
        df["unit"] = df["unit"].astype(object)
        rows = [(u, item, [x for x in ls if x], n)
                for (u, item, *ls), n in df.fillna("").groupby(["unit", "item_name", *labs]).size().items()]
        meta_file = data / "table_metadata" / f"{key}.json"
        meta = units.known_unit(json.loads(meta_file.read_text(encoding="utf-8")).get("unitNmKor")) if meta_file.exists() else None
        resolved = {units.resolve_unit(u or None, item, ls)[0] for u, item, ls, _ in rows} - {None}
        meta_ok = meta is not None and not resolved - {meta}
        for u, item, ls, n in rows:
            if u not in raws:
                continue
            before = units.resolve_unit(None, item, ls)[0]  # the unit column text was not known: names only
            if before is not None:
                continue  # the names gave a unit: the answer never showed the text
            after = units.resolve_unit(u, item, ls)[0] or units.TABLE_UNIT_OVERRIDES.get((tbl, item))
            if after is None and units.known_unit(u) is None and meta_ok \
                    and not any(units.NOT_COUNT.search(x or "") for x in (item, *ls)):
                after = meta
            state = "unit" if after else "none"
            cells[state] += n
            tables[state].add(key)
            k0, k1 = units.measure_kind(tbl, None, item, ls), units.measure_kind(tbl, after, item, ls)
            if k0 != k1:
                kinds[f"{k0}->{k1}"] += n
                kind_tables[f"{k0}->{k1}"].add(key)
    shown = tables["unit"] | tables["none"]
    print(f"before: {len(shown)} tables, {sum(cells.values()):,} cells answered with the unit column text")
    print(f"after:  0 such cells; a unit for every cell in {len(tables['unit'] - tables['none'])} tables, "
          f"for some in {len(tables['unit'] & tables['none'])}, none in {len(tables['none'] - tables['unit'])}")
    print(f"        cells with a unit {cells['unit']:,}, without {cells['none']:,}")
    print("measure_kind changes:", {k: f"{n:,} cells / {len(kind_tables[k])} tables" for k, n in kinds.items()})
    print("tables without a unit:", sorted(tables["none"] - tables["unit"]))


if __name__ == "__main__":
    main()
