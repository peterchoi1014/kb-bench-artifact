#!/usr/bin/env python3
"""agreement.py — score human labels for the read-budget gold (author agreement + IAA).

The paper's code gold is single-author. This scores an independent HUMAN labeler's
worksheet against it, and (with two labelers) computes a true inter-annotator Cohen's
kappa. Pure stdlib, deterministic, --self-test. The gold is read from the committed
kb_bench/gold/*.json (no separate answer key).

Two modes:
  * author agreement (one worksheet vs the committed gold):
        python3 agreement.py --corpus react --labeled labelerA-react.csv
    -> exact-match agreement (human pick in the gold relevant set) + per-query disagreements.
  * inter-annotator (two worksheets, e.g. two humans, or human vs author-as-labeler):
        python3 agreement.py --corpus react --labeled A.csv --labeled2 B.csv
    -> Cohen's kappa between the raters' binary (pick-in-gold) judgments, plus raw
       same-file agreement.

Kappa construction matches the LLM-judge kappa in RESULTS-external-gold.md: a binary
agree/disagree judgment per query, chance-corrected via the 2x2 marginals.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLD = HERE.parent / "gold"
CORPORA = {"react": GOLD / "codebase_queries.json",
           "django": GOLD / "codebase_queries_django.json"}


def _norm(p: str) -> str:
    return (p or "").strip().lstrip("/").replace("\\", "/")


def load_gold(corpus: str) -> dict[str, list[str]]:
    d = json.loads(CORPORA[corpus].read_text())
    return {q["id"]: [_norm(g) for g in q["relevant"]] for q in d["queries"]}


def load_labels(path: Path) -> dict[str, str]:
    rows = list(csv.DictReader(path.open()))
    if not rows or "id" not in rows[0] or "answer_file_path" not in rows[0]:
        raise SystemExit(f"{path}: expected columns id, answer_file_path")
    return {r["id"].strip(): _norm(r.get("answer_file_path", "")) for r in rows}


def cohen_kappa_2x2(a: int, b: int, c: int, d: int) -> float:
    """Cohen's kappa from a 2x2 agree/disagree table between two raters.
    a=both correct, b=rater1 only, c=rater2 only, d=both wrong."""
    n = a + b + c + d
    if n == 0:
        return float("nan")
    p_o = (a + d) / n
    p1_yes = (a + b) / n
    p2_yes = (a + c) / n
    p_e = p1_yes * p2_yes + (1 - p1_yes) * (1 - p2_yes)
    if p_e >= 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


def author_agreement(gold: dict[str, list[str]], labels: dict[str, str]) -> dict:
    n = agree = blank = 0
    disagreements = []
    for qid, g in gold.items():
        h = labels.get(qid, "")
        if not h:
            blank += 1
            continue
        n += 1
        if h in g:
            agree += 1
        else:
            disagreements.append((qid, h, g))
    return {"n": n, "blank": blank, "agree": agree,
            "exact_match": (agree / n) if n else float("nan"),
            "disagreements": disagreements}


def inter_annotator(gold: dict[str, list[str]], a: dict[str, str], b: dict[str, str]) -> dict:
    ca = cb = cc = cd = same = n = 0
    for qid, g in gold.items():
        ha, hb = a.get(qid, ""), b.get(qid, "")
        if not ha or not hb:
            continue
        n += 1
        ia, ib = ha in g, hb in g
        if ia and ib:
            ca += 1
        elif ia and not ib:
            cb += 1
        elif ib and not ia:
            cc += 1
        else:
            cd += 1
        if ha == hb:
            same += 1
    return {"n": n, "both_correct": ca, "a_only": cb, "b_only": cc, "both_wrong": cd,
            "same_file_rate": (same / n) if n else float("nan"),
            "kappa": cohen_kappa_2x2(ca, cb, cc, cd)}


def self_test() -> int:
    # perfect agreement -> kappa 1.0; independent 50/50 -> ~0
    assert abs(cohen_kappa_2x2(10, 0, 0, 0) - 1.0) < 1e-9
    assert abs(cohen_kappa_2x2(25, 25, 25, 25) - 0.0) < 1e-9
    g = {"q1": ["a.py"], "q2": ["b.py"], "q3": ["c.py"]}
    la = {"q1": "a.py", "q2": "b.py", "q3": "x.py"}   # 2/3 vs gold
    assert author_agreement(g, la)["agree"] == 2
    lb = {"q1": "a.py", "q2": "z.py", "q3": "c.py"}
    iaa = inter_annotator(g, la, lb)
    assert iaa["both_correct"] == 1 and iaa["n"] == 3  # q1 both hit; q2 a-only; q3 b-only
    print("[ok] agreement self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=list(CORPORA))
    ap.add_argument("--labeled")
    ap.add_argument("--labeled2", help="second labeler's worksheet -> inter-annotator kappa")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.corpus and a.labeled):
        ap.error("--corpus and --labeled are required")
    gold = load_gold(a.corpus)
    la = load_labels(Path(a.labeled))
    r = author_agreement(gold, la)
    print(f"[{a.corpus}] labeler vs author gold: labeled {r['n']} (blank {r['blank']})  "
          f"exact-match {r['agree']}/{r['n']} = {r['exact_match']:.4f}")
    for qid, h, g in r["disagreements"]:
        print(f"    disagree [{qid}] human={h} gold={g}")
    if a.labeled2:
        lb = load_labels(Path(a.labeled2))
        i = inter_annotator(gold, la, lb)
        print(f"\ninter-annotator (n={i['n']}): both-correct {i['both_correct']}, "
              f"a-only {i['a_only']}, b-only {i['b_only']}, both-wrong {i['both_wrong']}")
        print(f"  same-file agreement: {i['same_file_rate']:.4f}   Cohen's kappa: {i['kappa']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
