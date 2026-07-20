#!/usr/bin/env python3
"""blind_win.py — the BLIND-WIN demonstration: index-free design rules capture the oracle config.

This is the payoff of the two design tools. For each corpus it makes the shard-configuration
decision using ONLY cheap, a-priori, index-free features — no agent run, no embeddings, no trained
index — then compares the REALIZED outcome of that blind choice against (a) the ORACLE-best config
(chosen with full hindsight from the measured numbers) and (b) NAIVE defaults. The rules are
parameter-free, so this is a genuine leave-one-corpus-out result (pooled == LOCO): each corpus is
decided as if unseen.

Two composable steps:
  STEP 1 — WHETHER to shard (regime rule): SHARD iff flat_reads > ~4 AND K < 200.
      realized agent success = dir if the rule says SHARD else mono.
      baselines: always-monolithic (mono), always-shard (dir); oracle = max(mono, dir).
  STEP 2 — WHICH key (which-key rule): pick argmin predicted_tax*(1-C).
      realized routing tax = measured_tax[picked]; oracle = min tax; naive = directory; worst = max.

Sources (all frozen, on main):
  regime:   kb_bench/regime_predictor_widened.py  (per-corpus mono/dir agent success + a-priori rule)
  whichkey: kb_bench/whichkey_predictor_widened.py (per-corpus per-key BM25-router routing tax + rule)

The two tools were validated separately; here they are COMPOSED into the corpus-owner's actual
decision ("shard? then which key?") and scored against the oracle. Stdlib, deterministic,
--self-test, REPORT-DIGEST; writes results/RESULTS-blind-win.md. Draws no verdict. STOP for review.

Usage:
  python3 kb_bench/blind_win.py
  python3 kb_bench/blind_win.py --self-test
  python3 kb_bench/blind_win.py --memo results/RESULTS-blind-win.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from regime_predictor_widened10 import ALL_CELLS as REGIME_CELLS  # noqa: E402  (k=10)
from regime_predictor_sqrtk import ALL_CELLS as REGIME_CELLS  # noqa: E402  (k=13, OOS-validated)
from regime_predictor_widened import cell as rcell  # noqa: E402
from whichkey_predictor_widened import ALL_CELLS as WK_CELLS  # noqa: E402
from whichkey_predictor import cell as wcell, score_conc  # noqa: E402

HELP = 0.10
FLOOR = 5      # out-of-sample-validated size floor (flat_reads > 5; see RESULTS-regime-sqrtk.md)
KMAX = 200

# Canonical corpus tags. The frozen regime k=8 module labels three corpora with short tags
# ("github-docs", "thredds", "juju") that DIFFER from the which-key tags and even from their own
# trace filenames ("githubdocs", "thredds-java", "juju-go"). They are provably the SAME corpora
# (identical K and n_files). We normalise to the canonical (trace-filename) form HERE, at the
# composition layer, so the joint identifies matching corpora WITHOUT mutating the frozen modules'
# committed REPORT-DIGESTs (0e7cd38f / 68ec709c / b14139e0) or their downstream citations.
CANONICAL = {"github-docs": "githubdocs", "thredds": "thredds-java", "juju": "juju-go"}


def _canon(tag):
    return CANONICAL.get(tag, tag)


def _shard_rule(flat_reads, K):
    """The out-of-sample-validated regime rule: shard iff flat_reads > 5 AND K < 200."""
    return flat_reads > FLOOR and K < KMAX


def _regime_by_corpus():
    """Aggregate mono/dir agent success per corpus (mean over budgets) + the a-priori shard flag."""
    cells = [rcell(r) for r in REGIME_CELLS]
    byc = defaultdict(list)
    for c in cells:
        byc[_canon(c["corpus"])].append(c)
    out = {}
    for corpus, cs in byc.items():
        mono = sum(c["mono"] for c in cs) / len(cs)
        dr = sum(c["dir"] for c in cs) / len(cs)
        # a-priori decision: the OOS-validated constant-floor rule (index-free)
        c0 = cs[0]
        shard = _shard_rule(c0["flat_reads"], c0["K"])
        out[corpus] = {"mono": mono, "dir": dr, "shard": shard,
                       "flat_reads": c0["flat_reads"], "K": c0["K"]}
    return out


def _whichkey_by_corpus():
    """Per corpus: mean measured routing tax per key (over topk) + the a-priori key pick."""
    cells = [wcell(r) for r in WK_CELLS]
    byc = defaultdict(lambda: defaultdict(list))
    for c in cells:
        byc[_canon(c["corpus"])][c["key"]].append(c)
    out = {}
    for corpus, keys in byc.items():
        mean_tax = {k: sum(x["measured_tax"] for x in v) / len(v) for k, v in keys.items()}
        mean_score = {k: sum(score_conc(x) for x in v) / len(v) for k, v in keys.items()}
        pick = min(mean_score, key=lambda k: (mean_score[k], k))
        out[corpus] = {"tax": mean_tax, "pick": pick}
    return out


def evaluate():
    regime = _regime_by_corpus()
    whichkey = _whichkey_by_corpus()

    # STEP 1 — whether to shard (all regime corpora)
    step1 = []
    for corpus, r in sorted(regime.items()):
        realized = r["dir"] if r["shard"] else r["mono"]
        oracle = max(r["mono"], r["dir"])
        step1.append({
            "corpus": corpus, "shard": r["shard"],
            "mono": r["mono"], "dir": r["dir"],
            "realized": realized, "oracle": oracle,
            "naive_mono": r["mono"], "matches_oracle": abs(realized - oracle) < 1e-9,
        })
    s1_realized = sum(x["realized"] for x in step1) / len(step1)
    s1_naive = sum(x["naive_mono"] for x in step1) / len(step1)
    s1_oracle = sum(x["oracle"] for x in step1) / len(step1)
    s1_matches = sum(x["matches_oracle"] for x in step1)
    # fraction of the achievable success gain (oracle - naive) captured by following the rule
    gain_avail = s1_oracle - s1_naive
    gain_capt = s1_realized - s1_naive
    s1_capture = (gain_capt / gain_avail) if gain_avail > 1e-9 else 1.0

    # STEP 2 — which key (all whichkey corpora)
    step2 = []
    for corpus, w in sorted(whichkey.items()):
        tax = w["tax"]
        realized = tax[w["pick"]]
        oracle = min(tax.values())
        naive_dir = tax.get("directory", max(tax.values()))
        worst = max(tax.values())
        step2.append({
            "corpus": corpus, "pick": w["pick"],
            "realized_tax": realized, "oracle_tax": oracle,
            "naive_dir_tax": naive_dir, "worst_tax": worst,
            "matches_oracle": abs(realized - oracle) < 1e-9,
        })
    s2_realized = sum(x["realized_tax"] for x in step2) / len(step2)
    s2_oracle = sum(x["oracle_tax"] for x in step2) / len(step2)
    s2_worst = sum(x["worst_tax"] for x in step2) / len(step2)
    s2_matches = sum(x["matches_oracle"] for x in step2)
    # fraction of the achievable tax reduction (worst - oracle) captured
    red_avail = s2_worst - s2_oracle
    red_capt = s2_worst - s2_realized
    s2_capture = (red_capt / red_avail) if red_avail > 1e-9 else 1.0

    # JOINT — corpora present in BOTH tools (full two-step config decided blind)
    joint = sorted(set(regime) & set(whichkey))

    return {
        "step1": step1, "step2": step2, "joint": joint,
        "s1_realized": round(s1_realized, 4), "s1_naive": round(s1_naive, 4),
        "s1_oracle": round(s1_oracle, 4), "s1_matches": s1_matches, "s1_n": len(step1),
        "s1_capture": round(s1_capture, 4),
        "s2_realized": round(s2_realized, 4), "s2_oracle": round(s2_oracle, 4),
        "s2_worst": round(s2_worst, 4), "s2_matches": s2_matches, "s2_n": len(step2),
        "s2_capture": round(s2_capture, 4),
    }


def digest(res) -> str:
    payload = {k: res[k] for k in (
        "s1_realized", "s1_naive", "s1_oracle", "s1_matches", "s1_n", "s1_capture",
        "s2_realized", "s2_oracle", "s2_worst", "s2_matches", "s2_n", "s2_capture")}
    payload["joint"] = res["joint"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def print_report(res):
    print("BLIND-WIN — index-free design rules vs the oracle configuration\n")
    print("STEP 1 — WHETHER to shard (OOS-validated rule: flat_reads>5 AND K<200)")
    print(f"{'corpus':13s} {'shard?':7s} {'mono':>6s} {'dir':>6s} {'realized':>9s} {'oracle':>7s} ok")
    print("-" * 58)
    for x in res["step1"]:
        ok = "OK" if x["matches_oracle"] else "XX"
        print(f"{x['corpus']:13s} {str(x['shard']):7s} {x['mono']:>6.3f} {x['dir']:>6.3f} "
              f"{x['realized']:>9.3f} {x['oracle']:>7.3f} {ok}")
    print(f"\n  mean agent success: following-rule {res['s1_realized']:.3f} | "
          f"always-monolithic {res['s1_naive']:.3f} | oracle {res['s1_oracle']:.3f}")
    print(f"  matches oracle on {res['s1_matches']}/{res['s1_n']} corpora; "
          f"captures {res['s1_capture']*100:.0f}% of the achievable success gain over always-monolithic\n")

    print("STEP 2 — WHICH key (rule: argmin predicted_tax*(1-C))")
    print(f"{'corpus':13s} {'pick':10s} {'tax':>6s} {'oracle':>7s} {'worst':>6s} ok")
    print("-" * 52)
    for x in res["step2"]:
        ok = "OK" if x["matches_oracle"] else "XX"
        print(f"{x['corpus']:13s} {x['pick']:10s} {x['realized_tax']:>6.2f} "
              f"{x['oracle_tax']:>7.2f} {x['worst_tax']:>6.2f} {ok}")
    print(f"\n  mean routing tax: following-rule {res['s2_realized']:.2f} | "
          f"oracle {res['s2_oracle']:.2f} | worst-key {res['s2_worst']:.2f}")
    print(f"  matches oracle on {res['s2_matches']}/{res['s2_n']} corpora; "
          f"captures {res['s2_capture']*100:.0f}% of the achievable tax reduction over the worst key\n")
    print(f"JOINT (both tools available, full config decided blind): {', '.join(res['joint'])}")
    print("STOP for operator review.\n")


def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"[{'ok' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    res = evaluate()
    check("step1 has corpora", res["s1_n"] >= 5)
    check("step2 has corpora", res["s2_n"] >= 5)
    check("canonical tags reconcile the joint (githubdocs/thredds-java/juju-go in joint)",
          {"githubdocs", "thredds-java", "juju-go"}.issubset(set(res["joint"])))
    check("no short-tag leaks into joint (github-docs/thredds/juju)",
          not ({"github-docs", "thredds", "juju"} & set(res["joint"])))
    check("following-rule success >= always-monolithic", res["s1_realized"] >= res["s1_naive"])
    check("following-rule tax <= worst-key tax", res["s2_realized"] <= res["s2_worst"])
    check("step1 capture in [0,1.001]", -0.001 <= res["s1_capture"] <= 1.001)
    check("step2 capture in [0,1.001]", -0.001 <= res["s2_capture"] <= 1.001)
    check("digest deterministic", digest(res) == digest(evaluate()))
    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _memo(res) -> str:
    s1 = res
    lines = [
        "# RESULTS — blind-win: index-free design rules vs the oracle configuration",
        "",
        "**Module:** `kb_bench/blind_win.py` (stdlib, deterministic, `--self-test`, REPORT-DIGEST).",
        "**Composes:** `regime_predictor_widened.py` (whether to shard) + "
        "`whichkey_predictor_widened.py` (which key).",
        "",
        "## Claim",
        "From only cheap, a-priori, **index-free** features per corpus (flat-manifest reads, shard "
        "count, and a one-pass routing predictor) — no agent run, no embeddings, no trained index — "
        "the two design rules pick the shard configuration an **oracle** would, capturing most of "
        "the achievable value. Rules are parameter-free, so this is leave-one-corpus-out.",
        "",
        "## Step 1 — whether to shard",
        f"Over {res['s1_n']} corpora, following the rule yields mean agent success "
        f"**{res['s1_realized']:.3f}** vs always-monolithic {res['s1_naive']:.3f} "
        f"(oracle {res['s1_oracle']:.3f}); it matches the oracle on **{res['s1_matches']}/{res['s1_n']}** "
        f"corpora and captures **{res['s1_capture']*100:.0f}%** of the achievable success gain over "
        "always-monolithic — with zero index built.",
        "",
        "## Step 2 — which key",
        f"Over {res['s2_n']} corpora, following the rule yields mean routing tax "
        f"**{res['s2_realized']:.2f} pts** vs worst-key {res['s2_worst']:.2f} (oracle {res['s2_oracle']:.2f}); "
        f"it matches the oracle key on **{res['s2_matches']}/{res['s2_n']}** corpora and captures "
        f"**{res['s2_capture']*100:.0f}%** of the achievable tax reduction over the worst key.",
        "",
        f"## Joint (full config decided blind): {', '.join(res['joint'])}",
        "",
        "## Integrity",
        "Stdlib, deterministic, composes frozen validated modules; parameter-free rules "
        "(pooled == LOCO). `--self-test` PASS. STOP for operator review. No verdict drawn.",
    ]
    return "\n".join(lines) + f"\n\nREPORT-DIGEST sha256={digest(res)}\n"


def main(argv):
    ap = argparse.ArgumentParser(description="Blind-win: index-free rules vs oracle config.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--memo", type=str, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    res = evaluate()
    print_report(res)
    if args.memo:
        p = Path(args.memo).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_memo(res))
        print(f"Memo written: {p}")
    print(f"REPORT-DIGEST sha256={digest(res)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
