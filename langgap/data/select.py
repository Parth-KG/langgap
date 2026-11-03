"""Pick the fixed test queries (and split them into halves A and B).

Only queries with at least one relevant passage are eligible. The sample is drawn
once with a fixed seed, so every language, codec and index is scored on exactly the
same queries. Half A is for tuning (e.g. nprobe / efSearch), half B for reporting.
"""
from __future__ import annotations

import logging

import numpy as np

from ..io import read_qrels

log = logging.getLogger(__name__)


def select(cfg: dict) -> dict:
    paths = cfg["_paths"]
    tq = cfg["test_queries"]
    n = int(tq["n"])
    qrels = read_qrels(paths.qrels)
    eligible = sorted(qrels.keys())
    if n > len(eligible):
        log.warning("asked for %d test queries but only %d are eligible; using all", n, len(eligible))
        n = len(eligible)
    rng = np.random.default_rng(int(cfg["seed"]))
    chosen = sorted(rng.choice(len(eligible), size=n, replace=False).tolist())
    qids = [eligible[i] for i in chosen]
    order = rng.permutation(n)
    split = ["A" if r < n // 2 else "B" for r in np.argsort(order)] if tq.get("halves", True) else ["all"] * n

    paths.test_queries.parent.mkdir(parents=True, exist_ok=True)
    with paths.test_queries.open("w", encoding="utf-8") as fh:
        fh.write("qid\tsplit\n")
        for qid, s in zip(qids, split):
            fh.write(f"{qid}\t{s}\n")
    counts = {s: split.count(s) for s in sorted(set(split))}
    log.info("test queries: %d (%s) from %d eligible", n, counts, len(eligible))
    return {"eligible": len(eligible), "selected": n, "splits": counts}


def read_test_queries(path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            qid, split = line.rstrip("\n").split("\t")
            out[qid] = split
    return out
