"""Headroom-matched comparison (langgap.analysis.conditional) on a synthetic per_query table.

English answers 90% of queries and Hindi 60%; compression knocks the answer out for 5% of English answers
but 25% of Hindi answers. The all-query average loss is then similar, while the matched analysis must
find a large drop-out excess for Hindi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from langgap.analysis import conditional as C

FAMILY = ["flat_bin", "flat_pq64", "flat_rabitq1", "flat_bin_rr10", "hnsw32_f32_ef128", "ivf_f32_np128"]


def synthetic(n=600, seed=5):
    rng = np.random.default_rng(seed)
    qids = [f"q{i}" for i in range(n)]
    half = np.where(np.arange(n) % 2 == 0, "A", "B")
    rows = []
    exact = {}
    for lang, p_ans in (("en", 0.9), ("hi", 0.6)):
        ans = rng.random(n) < p_ans
        rank1 = ans & (rng.random(n) < 0.6)
        nd = np.where(rank1, 1.0, np.where(ans, 0.63, 0.0))
        mrr = np.where(rank1, 1.0, np.where(ans, 0.5, 0.0))
        exact[lang] = (nd, mrr)
        for c in ["flat_f32"] + FAMILY + ["flat_sq8"]:
            if c in ("flat_f32", "flat_bin_rr10", "flat_sq8"):
                v, m = nd.copy(), mrr.copy()
            else:
                drop = ans & (rng.random(n) < (0.05 if lang == "en" else 0.25))
                v, m = np.where(drop, 0.0, nd), np.where(drop, 0.0, mrr)
            for i in range(n):
                rows.append({"model": "bge-m3", "collection": "msmarco", "tier": "full", "lang": lang, "config": c,
                             "qid": qids[i], "half": half[i], "ndcg10": v[i], "mrr10": m[i], "r100": 1.0,
                             "ann_r10": 1.0, "ann_r100": 1.0})
    return pd.DataFrame(rows)


def test_headroom_decomposition_and_joint():
    pq = synthetic()
    head = C.headroom(pq)
    hb = head[head.half == "B"].set_index("lang")
    assert hb.loc["en", "answered"] > hb.loc["hi", "answered"] + 0.2

    dec = C.decomposition(pq)
    d = dec[(dec.half == "B") & (dec.config == "flat_bin")].set_index("lang")
    assert d.loc["hi", "dropout"] > d.loc["en", "dropout"] + 0.1
    assert (dec[dec.config == "flat_bin_rr10"].delta == 0).all()

    joint, r1 = C.joint_and_rank1(pq)
    j = joint[(joint.config == "flat_bin") & (joint.half == "B")].iloc[0]
    assert j.lang == "hi" and j.n > 50
    assert j.dropout_lang > j.dropout_en and j.dropout_lo95 > 0 and j.dropout_p_holm < 0.05
    assert j.delta_gap < 0 and j.delta_hi95 < 0
    # Holm only on the fixed family; the extra setting is descriptive
    assert joint[joint.in_family].dropout_p_holm.notna().all()
    assert joint[~joint.in_family].dropout_p_holm.isna().all()
    assert set(joint[joint.in_family].config) == set(FAMILY)
    # no loss → no difference
    z = joint[joint.config == "flat_bin_rr10"]
    assert (z.dropout_diff == 0).all() and (z.dropout_p == 1).all()
    r = r1[(r1.config == "flat_bin") & (r1.half == "A")].iloc[0]
    assert r.gap < 0


def test_pooled_and_equivalence():
    pq = synthetic()
    pool = C.pooled(pq)
    p = pool[(pool.config == "flat_bin") & (pool.half == "B")].set_index("estimand")
    assert p.loc["dropout", "indian"] > p.loc["dropout", "en"] and p.loc["dropout", "lo95"] > 0
    assert p.loc["rank1", "diff"] < 0
    assert (pool.queries <= pool.pairs).all()

    eq = C.gap_equivalence(pq)
    e = eq[eq.config == "flat_bin_rr10"].iloc[0]
    assert e.gap == 0 and e.equivalent_1pt and e.noninferior_1pt
    assert {"lo90", "hi90", "en_loses_over_1pt"} <= set(eq.columns)


def test_family_resolves_pq_size():
    assert "flat_pq48" in C.family_for(["flat_pq96", "flat_pq48", "flat_pq48_rr10"])
    assert "flat_pq64" in C.family_for(["flat_pq128", "flat_pq64"])


def test_run_writes_outputs(tmp_path):
    pq = synthetic(n=300)
    pq.to_parquet(tmp_path / "per_query.parquet", index=False)
    C.run(str(tmp_path), log=lambda s: None, figures=True)
    out = tmp_path / "conditional"
    for f in ["headroom", "decomposition", "joint", "rank1", "pooled", "gap_equivalence"]:
        assert (out / f"{f}.csv").exists()
    assert (out / "SUMMARY.md").read_text().startswith("# Headroom-matched")
    assert (tmp_path / "figures" / "decomposition_bge-m3_950k.png").exists()
    assert (tmp_path / "figures" / "joint_gap_bge-m3_950k.pdf").exists()
