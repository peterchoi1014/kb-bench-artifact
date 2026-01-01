#!/usr/bin/env python3
"""make_worksheet.py — generate BLIND human-labeler worksheets from the committed gold.

Emits one CSV per corpus with (id, class, query) and empty answer columns, so a human can
independently label the answer file for each query WITHOUT seeing the gold. Deterministic,
pure stdlib. The gold itself stays in kb_bench/gold/ and is read by agreement.py at scoring
time (no separate answer-key file -> no drift).

Usage:
    python3 kb_bench/human_eval/make_worksheet.py            # (re)write both worksheets
    python3 kb_bench/human_eval/make_worksheet.py --self-test
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLD = HERE.parent / "gold"
OUT = HERE / "worksheets"

CORPORA = {
    "react": GOLD / "codebase_queries.json",
    "django": GOLD / "codebase_queries_django.json",
}
COLS = ["id", "class", "query", "answer_file_path", "notes"]


def _rows(gold_path: Path) -> list[dict]:
    d = json.loads(gold_path.read_text())
    out = []
    for q in d["queries"]:
        out.append({"id": q["id"], "class": q.get("class", ""),
                    "query": q["query"], "answer_file_path": "", "notes": ""})
    return out


def write_all() -> int:
    OUT.mkdir(exist_ok=True)
    for name, gp in CORPORA.items():
        rows = _rows(gp)
        p = OUT / f"{name}-queries.csv"
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {p}  ({len(rows)} queries, blind)")
    return 0


def self_test() -> int:
    for name, gp in CORPORA.items():
        rows = _rows(gp)
        assert rows, f"{name}: no queries"
        assert all(r["answer_file_path"] == "" for r in rows), "worksheet must be blind"
        assert all(r["id"] and r["query"] for r in rows), "id/query required"
    print("[ok] make_worksheet self-test PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(self_test() if "--self-test" in sys.argv else write_all())
