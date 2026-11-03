"""Build nested corpus tiers (e.g. 100k ⊂ 300k ⊂ full pool) shared by all languages.

A tier is a list of passage IDs. Because IDs are shared, the same tier gives
parallel corpora in every language, so a score difference between languages is not
caused by a different set of passages.

Each tier contains, in this order of priority:
1. must-include: every relevant passage and every original MS MARCO candidate of
   the test queries;
2. hard negatives: top BM25 (and, later, dense) results for the test queries in
   any language, added round-robin by rank until ``core_budget_fraction`` of the
   smallest tier is used;
3. filler: the remaining pool in a seeded random order.

Without (1) and (2) a random 100k sample would make retrieval far too easy and
hide compression damage (Fröbe et al.; CoRECT).
"""
from __future__ import annotations

import logging

import numpy as np
import pyarrow.parquet as pq

from ..io import read_qrels, write_json
from .select import read_test_queries

log = logging.getLogger(__name__)


def _negative_files(paths):
    d = paths.mx / "negatives"
    return sorted(d.glob("*.parquet")) if d.exists() else []


def build(cfg: dict) -> dict:
    paths = cfg["_paths"]
    tcfg = cfg["tiers"]
    sizes = sorted(int(s) for s in tcfg["sizes"])
    test = read_test_queries(paths.test_queries)
    qrels = read_qrels(paths.qrels)

    pool = pq.read_table(paths.corpus("en"), columns=["pid"]).column("pid").to_pylist()
    pool_set = set(pool)

    must: dict[str, None] = {}  # insertion-ordered set
    for qid in test:
        for pid in sorted(qrels.get(qid, ())):
            must.setdefault(pid)
    cand = pq.read_table(paths.candidates).to_pandas()
    cand = cand[cand.qid.isin(test.keys())].sort_values(["qid", "rank"])
    for pid in cand.pid:
        must.setdefault(pid)
    n_must = len(must)

    if n_must > sizes[0]:
        raise ValueError(f"smallest tier ({sizes[0]}) cannot hold the {n_must} must-include passages; "
                         "use fewer test queries or a larger tier")
    budget = int(float(tcfg.get("core_budget_fraction", 0.5)) * sizes[0])
    if n_must > budget:
        log.warning("must-include set (%d) exceeds the hard-negative budget (%d); no hard negatives added", n_must, budget)

    core = dict(must)
    neg_files = _negative_files(paths)
    used_systems = []
    if neg_files:
        lists = []  # one ranked list per (file, query)
        for f in neg_files:
            t = pq.read_table(f, columns=["qid", "pid", "rank"]).to_pandas().sort_values(["qid", "rank"])
            lists.extend(g.pid.tolist() for _, g in t.groupby("qid", sort=True))
            used_systems.append(f.stem)
        depth = max((len(l) for l in lists), default=0)
        for r in range(depth):
            if len(core) >= budget:
                break
            for l in lists:
                if r < len(l):
                    core.setdefault(l[r])
                    if len(core) >= budget:
                        break
    else:
        log.warning("no negatives found; tiers will hold only must-include + random filler")
    missing = [p for p in core if p not in pool_set]
    if missing:
        raise RuntimeError(f"{len(missing)} core passages are not in the pool")
    n_hard = len(core) - n_must

    rng = np.random.default_rng(int(cfg["seed"]))
    rest = [p for p in pool if p not in core]
    rest = [rest[i] for i in rng.permutation(len(rest))]
    ordered = list(core) + rest

    paths.tiers.mkdir(parents=True, exist_ok=True)
    summary = {"must_include": n_must, "hard_negatives": n_hard, "negative_sources": used_systems,
               "pool": len(pool), "tiers": {}}
    def _name(n: int) -> str:
        return f"{n // 1000}k" if n % 1000 == 0 else str(n)

    named = [(_name(s), s) for s in sizes if s < len(pool)] + [("full", len(pool))]
    for name, size in named:
        ids = ordered[:size]
        (paths.tiers / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        summary["tiers"][name] = len(ids)
    write_json(paths.tiers / "summary.json", summary)
    log.info("tiers: %s (must %d, hard %d)", summary["tiers"], n_must, n_hard)
    return summary


def read_tier(paths, name: str) -> list[str]:
    return (paths.tiers / f"{name}.txt").read_text(encoding="utf-8").split()
