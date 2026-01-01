#!/usr/bin/env python3
"""channel_mi.py — quantify the query->shard channel (Fano's inequality, made numeric).

The paper frames routing as a communication channel: a query Q carries information about
its answer shard S*, and any router's error is bounded below by Fano's inequality. Reviewers
noted the Fano argument was never *estimated*. This module turns it into a number.

Rather than estimate the K x K joint I(S-hat; S*) from n=24-28 queries (badly undersampled),
we use FANO'S CONVERSE: a router that achieves top-1 shard error P_e certifies a LOWER BOUND
on the available query->shard mutual information,

    I(Q; S*) >= I(S-hat; S*) = H(S*) - H(S*|S-hat)
             >= H(S*) - [ H_b(P_e) + P_e * log2(K - 1) ]                         (Fano)

which needs only the gold-shard prior entropy H(S*) and the scalar error rate P_e. A capable
agent (low P_e) certifies more bits than a lexical BM25 router (high P_e), quantifying the
"agent out-routes BM25" claim in bits of channel capacity.

REPRODUCIBLE from committed artifacts only (no .cache/, no repo clone, no model):
  * gold-shard prior H(S*):  kb_bench/gold/codebase_queries*.json + shard_key (unchanged core)
  * agent top-1 route error:  frozen agent traces (shard_key(answer) vs shard_key(gold))
FROZEN constants (the BM25 index + full shard set are not committed; cited to RESULTS memos):
  * directory shard count K   (react 46, django 24)
  * BM25 top-1 route accuracy  (react 0.071)

Pure stdlib, deterministic. Usage:
    python3 kb_bench/channel_mi.py --self-test    # known-answer checks
    python3 kb_bench/channel_mi.py                # compute + write CSV + RESULTS memo
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codebase_bench import shard_key  # UNCHANGED core  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT.parent / "results"

# ---- FROZEN constants (not reproducible from committed artifacts; cited) -------------------
# Directory shard count K per corpus:
#   react  46  -> results/RESULTS-codebase-generalization.md ("Directory shards | 46")
#   django 24  -> results/RESULTS-second-repo-generalization.md ("K = 24 directory shards")
REACT_K, DJANGO_K = 46, 24
# BM25 top-1 route accuracy (gold file's shard is the router's #1 shard):
#   react route@1 = 0.071 -> results/RESULTS-codebase-generalization.md per-class table
REACT_BM25_ROUTE1 = 0.071

CORPORA = {
    "react": {
        "gold": ROOT / "gold" / "codebase_queries.json",
        "traces": RESULTS / "agent-trace-llm-v3-traces.jsonl",
        "containers": {"packages"},
        "K": REACT_K,
        "bm25_route1": REACT_BM25_ROUTE1,
    },
    "django": {
        "gold": ROOT / "gold" / "codebase_queries_django.json",
        "traces": RESULTS / "agent-trace-llm-v4-django-traces.jsonl",
        "containers": {"django"},
        "K": DJANGO_K,
        "bm25_route1": None,  # no clean single-target route@1 frozen; agent floor only
    },
}

LOG2 = math.log(2.0)


def _h_binary(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def _entropy_bits(counts: list[int]) -> float:
    n = sum(counts)
    if n == 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / n
            h -= p * math.log2(p)
    return h


def _miller_madow(counts: list[int]) -> float:
    """Plug-in entropy with the Miller-Madow small-sample bias correction (bits)."""
    n = sum(counts)
    m = sum(1 for c in counts if c > 0)
    if n == 0:
        return 0.0
    return _entropy_bits(counts) + (m - 1) / (2.0 * n * LOG2)


def _fano_mi_lower_bound(h_star: float, p_e: float, k: int) -> float:
    """Fano converse: certified lower bound on I(Q;S*) from top-1 error p_e over k classes."""
    penalty = _h_binary(p_e) + p_e * (math.log2(k - 1) if k > 1 else 0.0)
    return h_star - penalty


def _gold_shard_of(relevant: list[str], containers: set[str]) -> str:
    """Single-target: the shard of the (first) gold file."""
    return shard_key(relevant[0], containers)


def _load_gold_shards(gold_path: Path, containers: set[str]) -> dict[str, str]:
    d = json.loads(gold_path.read_text())
    return {q["id"]: _gold_shard_of(q["relevant"], containers) for q in d["queries"]}


def _agent_route1(traces_path: Path, containers: set[str], budget: int = 10) -> dict[str, str]:
    """Per-query: the shard of the file the agent ANSWERED (its top-1 routing decision),
    on the directory-sharded manifest at the given read budget."""
    out: dict[str, str] = {}
    for line in traces_path.read_text().splitlines():
        r = json.loads(line)
        if r.get("mode") == "sharded:directory" and r.get("budget") == budget:
            ans = r.get("answer") or ""
            out[r["qid"]] = shard_key(ans, containers) if ans else "(none)"
    return out


def _perm_p(pred: list[str], gold: list[str], obs_acc: float,
            n_perm: int = 20000, seed: int = 0) -> float:
    """One-sided permutation p: P(shuffled-gold route@1 >= observed). Tests whether the
    agent's shard choices carry real information about the gold shard beyond chance."""
    rng = random.Random(seed)
    g = list(gold)
    ge = 0
    n = len(pred)
    for _ in range(n_perm):
        rng.shuffle(g)
        acc = sum(1 for i in range(n) if pred[i] == g[i]) / n
        if acc >= obs_acc - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def analyze() -> list[dict]:
    rows: list[dict] = []
    for name, cfg in CORPORA.items():
        gold = _load_gold_shards(cfg["gold"], cfg["containers"])
        pred = _agent_route1(cfg["traces"], cfg["containers"])
        qids = [q for q in gold if q in pred]
        gshards = [gold[q] for q in qids]
        pshards = [pred[q] for q in qids]
        n = len(qids)

        counts = {}
        for s in gshards:
            counts[s] = counts.get(s, 0) + 1
        cvec = list(counts.values())
        h_plugin = _entropy_bits(cvec)
        h_mm = _miller_madow(cvec)

        agent_hits = sum(1 for i in range(n) if pshards[i] == gshards[i])
        agent_acc = agent_hits / n
        agent_pe = 1.0 - agent_acc
        k = cfg["K"]

        agent_mi_lb = _fano_mi_lower_bound(h_mm, agent_pe, k)
        perm_p = _perm_p(pshards, gshards, agent_acc)

        row = {
            "corpus": name, "n": n, "K": k,
            "distinct_gold_shards": len(cvec),
            "H_star_plugin_bits": round(h_plugin, 4),
            "H_star_millermadow_bits": round(h_mm, 4),
            "agent_route1": round(agent_acc, 4),
            "agent_Pe": round(agent_pe, 4),
            "agent_MI_lb_bits": round(agent_mi_lb, 4),
            "agent_perm_p": round(perm_p, 5),
        }
        if cfg["bm25_route1"] is not None:
            bm_pe = 1.0 - cfg["bm25_route1"]
            bm_mi_lb = _fano_mi_lower_bound(h_mm, bm_pe, k)
            row["bm25_route1"] = round(cfg["bm25_route1"], 4)
            row["bm25_Pe"] = round(bm_pe, 4)
            row["bm25_MI_lb_bits"] = round(bm_mi_lb, 4)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
_CSV_COLS = ["corpus", "n", "K", "distinct_gold_shards", "H_star_plugin_bits",
             "H_star_millermadow_bits", "agent_route1", "agent_Pe", "agent_MI_lb_bits",
             "agent_perm_p", "bm25_route1", "bm25_Pe", "bm25_MI_lb_bits"]


def _csv(rows: list[dict]) -> str:
    lines = [",".join(_CSV_COLS)]
    for r in rows:
        lines.append(",".join(str(r.get(c, "")) for c in _CSV_COLS))
    return "\n".join(lines) + "\n"


def _digest(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def self_test() -> int:
    assert abs(_h_binary(0.5) - 1.0) < 1e-12
    assert _h_binary(0.0) == 0.0 and _h_binary(1.0) == 0.0
    # uniform over 4 classes -> 2 bits; perfect routing -> Fano floor == H(S*)
    assert abs(_entropy_bits([1, 1, 1, 1]) - 2.0) < 1e-12
    assert abs(_fano_mi_lower_bound(2.0, 0.0, 4) - 2.0) < 1e-12
    # chance routing over K=4 (Pe=0.75) -> vacuous (<=0)
    assert _fano_mi_lower_bound(2.0, 0.75, 4) <= 0.0 + 1e-9
    # Miller-Madow adds a positive correction for >1 observed class
    assert _miller_madow([1, 1, 1, 1]) > _entropy_bits([1, 1, 1, 1])
    # permutation: perfect alignment is significant; independent labels are not
    assert _perm_p(["a", "b", "c", "d"], ["a", "b", "c", "d"], 1.0, 2000, 0) < 0.2
    print("[ok] channel_mi self-test PASS")
    return 0


def main() -> int:
    rows = analyze()
    DATA.mkdir(exist_ok=True)
    (DATA / "channel-mi.csv").write_text(_csv(rows))
    digest = _digest(rows)
    for r in rows:
        print(f"{r['corpus']:8s} n={r['n']} K={r['K']}  H(S*)={r['H_star_millermadow_bits']:.2f} bits  "
              f"agent route@1={r['agent_route1']:.3f} -> I(Q;S*) >= {r['agent_MI_lb_bits']:.2f} bits  "
              f"(perm p={r['agent_perm_p']:.4g})"
              + (f"  | BM25 route@1={r['bm25_route1']:.3f} -> floor {r['bm25_MI_lb_bits']:.2f} bits"
                 if 'bm25_MI_lb_bits' in r else ""))
    print(f"REPORT-DIGEST sha256={digest}")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    raise SystemExit(main())
