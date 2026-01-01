#!/usr/bin/env python3
"""vault_ci_compare.py — roadmap #4c (LOCAL): bootstrap 95% CIs on the vault read-cost / recall
claims for the ORIGINAL (n=52) gold vs the EXPANDED (n≈388) gold, and a CI-WIDTH comparison.

Threat defended: "small-n". Reusing the UNCHANGED `stats.bootstrap_ci` (10 000-resample percentile
bootstrap, fixed `random.Random(0)`), this attaches 95% CIs to the read-reduction % and Recall@10,
resampled over queries, for three groups computed from the FROZEN per-query read-cost CSVs that the
UNCHANGED `bench.py --read-cost` emitted:

  * original-all          — the original 52-query gold (all 5 classes)           [context]
  * original-exact+prov   — the original gold's EXACT+PROVENANCE subset (n=16)   [apples-to-apples baseline]
  * expanded-exact+prov   — the deterministically expanded gold (n≈388)          [the small-n fix]

The headline comparison is original-exact+prov (n=16) vs expanded-exact+prov (n≈388): SAME class
composition, so the only thing that changes is n — and the CI WIDTH should shrink.

Statistics (declared; identical machinery to stats.compute_codebase):
  * read-reduction %  = ratio-of-means over resampled queries: (1 − mean(sharded)/mean(mono))·100.
    Reported for BOTH the manifest reads (locate the page) and the total reads (incl. answer page).
  * Recall@10         = mean of the per-query BM25 Recall@10 over resampled queries.

100% LOCAL: reads only the two committed read-cost CSVs (numbers, no vault text). No external calls.
Deterministic: fixed seed; prints a REPORT-DIGEST sha256 over every reported number.

Usage:
  python3 kb_bench/vault_ci_compare.py --self-test
  python3 kb_bench/vault_ci_compare.py \
      --n52-csv kb_bench/data/read-cost-n52-current.csv \
      --expanded-csv kb_bench/data/read-cost-vault-expanded.csv \
      --out kb_bench/data/vault-ci-compare.csv
"""

from __future__ import annotations

import argparse
import csv as _csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from stats import bootstrap_ci, _mean  # noqa: E402  (UNCHANGED stdlib stats; reused verbatim)


def load_per_query(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="") as fh:
        for r in _csv.DictReader(fh):
            if r.get("section") != "per_query":
                continue
            rows.append({
                "qid": r["qid"], "class": r["class"],
                "mono_manifest": float(r["mono_manifest_reads"]),
                "mono_total": float(r["mono_total_reads"]),
                "sharded_manifest": float(r["sharded_manifest_reads"]),
                "sharded_total": float(r["sharded_total_reads"]),
                "recall": float(r["recall_at_k"]),
            })
    return rows


def _reduction(sample: list[dict], mono_key: str, shard_key: str) -> float:
    mo = _mean([r[mono_key] for r in sample])
    sh = _mean([r[shard_key] for r in sample])
    return (1.0 - sh / mo) * 100.0 if mo else float("nan")


def analyze(rows: list[dict]) -> dict:
    n = len(rows)
    man = bootstrap_ci(rows, lambda s: _reduction(s, "mono_manifest", "sharded_manifest"))
    tot = bootstrap_ci(rows, lambda s: _reduction(s, "mono_total", "sharded_total"))
    rec = bootstrap_ci([r["recall"] for r in rows], _mean)
    return {
        "n": n,
        "manifest_reduction": man, "total_reduction": tot, "recall": rec,
    }


def _width(ci: dict) -> float:
    return ci["hi"] - ci["lo"]


def _fmt_ci(ci: dict, nd=2) -> str:
    return f"{ci['point']:.{nd}f}  [{ci['lo']:.{nd}f}, {ci['hi']:.{nd}f}]  (w={_width(ci):.{nd}f})"


GROUPS = [
    ("original-all", lambda rows: rows),
    ("original-exact+prov", lambda rows: [r for r in rows if r["class"] in ("exact", "provenance")]),
]


def build_records(n52_rows: list[dict], expanded_rows: list[dict]) -> list[dict]:
    recs = []
    for name, sel in GROUPS:
        a = analyze(sel(n52_rows))
        recs.append({"group": name, **a})
    recs.append({"group": "expanded-exact+prov", **analyze(expanded_rows)})
    return recs


def print_report(recs: list[dict]) -> None:
    print("Vault read-cost / recall — bootstrap 95% CIs (10 000 resamples, seed=0), resampled over queries:\n")
    print(f"  {'group':<22}{'n':>5}   {'manifest-read reduction %':<34}{'Recall@10':<26}")
    for r in recs:
        print(f"  {r['group']:<22}{r['n']:>5}   {_fmt_ci(r['manifest_reduction']):<34}{_fmt_ci(r['recall'], 3):<26}")
    print(f"\n  {'group':<22}{'n':>5}   {'total-read reduction % (incl. answer page)':<44}")
    for r in recs:
        print(f"  {r['group']:<22}{r['n']:>5}   {_fmt_ci(r['total_reduction']):<44}")

    base = next((r for r in recs if r["group"] == "original-exact+prov"), None)
    exp = next((r for r in recs if r["group"] == "expanded-exact+prov"), None)
    if base and exp:
        print("\nCI-WIDTH comparison (apples-to-apples: SAME exact+provenance classes, n grows):")
        print(f"  {'metric':<26}{'orig n=%d width' % base['n']:>18}{'expanded n=%d width' % exp['n']:>22}{'shrink×':>10}")
        for key, label in [("manifest_reduction", "manifest-read reduction %"),
                           ("total_reduction", "total-read reduction %"),
                           ("recall", "Recall@10")]:
            wb, we = _width(base[key]), _width(exp[key])
            ratio = (wb / we) if we > 1e-12 else float("inf")
            print(f"  {label:<26}{wb:>18.3f}{we:>22.3f}{ratio:>10.1f}")


def write_csv(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = _csv.writer(fh, lineterminator="\n")
        w.writerow(["group", "n", "metric", "point", "ci_lo", "ci_hi", "ci_width"])
        for r in recs:
            for key, label in [("manifest_reduction", "manifest_reduction_pct"),
                               ("total_reduction", "total_reduction_pct"),
                               ("recall", "recall_at_10")]:
                ci = r[key]
                w.writerow([r["group"], r["n"], label, f"{ci['point']:.4f}",
                            f"{ci['lo']:.4f}", f"{ci['hi']:.4f}", f"{_width(ci):.4f}"])


def digest(recs: list[dict]) -> str:
    parts = []
    for r in recs:
        for key in ("manifest_reduction", "total_reduction", "recall"):
            ci = r[key]
            parts.append(f"{r['group']}|{key}|{r['n']}|{ci['point']:.6f}|{ci['lo']:.6f}|{ci['hi']:.6f}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    # Known-answer: 4 rows, mono_manifest all 24, sharded_manifest = [4,4,4,4] -> reduction = 83.333%.
    rows = [{"class": "exact", "mono_manifest": 24.0, "sharded_manifest": 4.0,
             "mono_total": 25.0, "sharded_total": 5.0, "recall": 1.0} for _ in range(4)]
    red = _reduction(rows, "mono_manifest", "sharded_manifest")
    check("reduction = 83.33%", abs(red - (1 - 4 / 24) * 100) < 1e-9)
    a = analyze(rows)
    check("constant data -> zero-width manifest CI", abs(_width(a["manifest_reduction"])) < 1e-9)
    check("constant recall -> point 1.0, zero width", abs(a["recall"]["point"] - 1.0) < 1e-12
          and abs(_width(a["recall"])) < 1e-9)
    # variance -> nonzero width; larger n (same dist) -> narrower width.
    import random as _r
    rng = _r.Random(1)
    small = [{"class": "exact", "mono_manifest": 24.0, "sharded_manifest": rng.choice([3.0, 8.0]),
              "mono_total": 25.0, "sharded_total": 5.0, "recall": rng.choice([0.0, 1.0])} for _ in range(12)]
    big = [{"class": "exact", "mono_manifest": 24.0, "sharded_manifest": rng.choice([3.0, 8.0]),
            "mono_total": 25.0, "sharded_total": 5.0, "recall": rng.choice([0.0, 1.0])} for _ in range(400)]
    ws = _width(analyze(small)["recall"])
    wb = _width(analyze(big)["recall"])
    check("recall CI width shrinks with larger n", wb < ws)
    # determinism
    check("digest deterministic", digest([{"group": "g", "n": 4, **a}]) == digest([{"group": "g", "n": 4, **a}]))
    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description="roadmap #4c — bootstrap CIs + CI-width comparison, "
                                             "original n=52 vs expanded vault gold (LOCAL).")
    ap.add_argument("--n52-csv", default=str(HERE / "data/read-cost-n52-current.csv"))
    ap.add_argument("--expanded-csv", default=str(HERE / "data/read-cost-vault-expanded.csv"))
    ap.add_argument("--out", default=str(HERE / "data/vault-ci-compare.csv"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    n52 = load_per_query(Path(args.n52_csv).expanduser().resolve())
    expanded = load_per_query(Path(args.expanded_csv).expanduser().resolve())
    if not n52 or not expanded:
        raise SystemExit("empty CSV(s) — run bench.py --read-cost --read-csv for both gold sets first.")
    recs = build_records(n52, expanded)
    print_report(recs)
    write_csv(Path(args.out).expanduser().resolve(), recs)
    print(f"\nCI-compare CSV: {args.out}")
    print(f"REPORT-DIGEST sha256={digest(recs)}")
    print("PRIVACY: read-cost CSVs are read-count numbers only; NO vault content; NO external calls.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
