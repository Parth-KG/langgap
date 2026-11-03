"""Truncation check, label-free measures (RQ3) and the score-margin test on synthetic data with known answers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from langgap.analysis import margins as M
from langgap.analysis import proxies as P
from langgap.analysis import truncation_check as T
from tests.test_conditional import synthetic


# --- truncation check: an identical rerun must change nothing -----------------------------------------------
def test_truncation_identical_rerun_changes_nothing():
    df = synthetic(n=200)
    pat = df[df.config.isin(["flat_f32", "flat_bin", "flat_pq64"])].copy()
    lc = T.loss_compare(df, pat)
    assert len(lc) == 4 and np.allclose(lc.change, 0) and np.allclose(lc.exact_orig, lc.exact_patched)
    sr = T.safe_recheck(df, pat)
    assert (sr[("lo", "original")] == sr[("lo", "patched")]).all()
    gc = T.gap_compare(df, pat).dropna()                     # settings not rerun have no patched value
    assert len(gc) == 2 and np.allclose(gc[("gap", "original")], gc[("gap", "patched")])


# --- RQ3: a measure that tracks the loss exactly must rank and calibrate perfectly --------------------------
def _units(seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for lang in ["en", "hi", "bn", "ta", "te", "ur"]:
        rows.append({"model": "bge-m3", "collection": "msmarco", "tier": "full", "lang": lang, "config": "flat_f32",
                     "ndcg10": 0.5, **{m: 1.0 for m in P.MEASURES}})
        for k in range(12):
            loss = 0.002 * k                                   # half the settings fall in the low-loss band
            row = {"model": "bge-m3", "collection": "msmarco", "tier": "full", "lang": lang, "config": f"c{k}",
                   "ndcg10": 0.5 - loss, "ratio10": 1 - 2 * loss, "tau10": rng.random()}
            row.update({"ann_r10": 1 - 3 * loss, "ann_r100": 1 - loss, "tol_r10": 1 - 1.5 * loss})
            rows.append(row)
    m = pd.DataFrame(rows)
    ex = m[m.config == "flat_f32"][["lang", "ndcg10"]].rename(columns={"ndcg10": "exact"})
    m = m.merge(ex, on="lang")
    m["delta"], m["rel"] = m.ndcg10 - m.exact, (m.ndcg10 - m.exact) / m.exact
    return m[m.config != "flat_f32"]


def test_proxy_perfect_measure():
    m = _units()
    corr = P.correlations(m)
    r = corr[(corr.measure == "ratio10") & (corr.level == "all")]
    assert np.allclose(r.spearman, 1.0)
    noise = corr[(corr.measure == "tau10") & (corr.level == "all")].spearman.abs().median()
    assert noise < 0.9
    lo = P.lolo(m)
    assert lo[(lo.measure == "ratio10") & (lo.target == "delta")].mae.max() < 1e-9


# --- margins: when demotion depends only on the margin, adjusting for it must remove the language effect ----
def _margin_data(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    pq, mg = [], []
    for lang in ["en", "hi"]:
        gap = rng.lognormal(np.log(0.04 if lang == "en" else 0.02), 0.6, n)        # Hindi margins are half as wide
        p_dem = 1 / (1 + np.exp(-(-2.0 - 1.5 * (np.log(gap) - np.log(0.03)))))       # demotion depends on gap only
        dem = rng.random(n) < p_dem
        for i in range(n):
            q = f"q{i}"
            mg.append({"model": "bge-m3", "collection": "msmarco", "tier": "full", "lang": lang, "qid": q, "half": "B",
                       "top1": 0.8, "gap1_2": gap[i], "s10": 0.6, "gap10_11": gap[i] / 4})
            for c, mrr in (("flat_f32", 1.0), ("flat_bin", 0.5 if dem[i] else 1.0)):
                pq.append({"model": "bge-m3", "collection": "msmarco", "tier": "full", "lang": lang, "config": c,
                           "qid": q, "half": "B", "ndcg10": mrr, "mrr10": mrr})
    mg = pd.DataFrame(mg)
    mg["spread"] = mg.top1 - mg.s10
    return pd.DataFrame(pq), mg


def test_margin_explains_synthetic_effect():
    pq, mg = _margin_data()
    mc = M.margin_compare(pq, mg)
    g = mc[mc.measure == "gap1_2"].iloc[0]
    assert 0.4 < g.ratio_geo < 0.6 and g.hi95 < 0                       # Hindi gaps about half of English
    lg, qt = M.explain(pq, mg)
    r = lg[lg.outcome == "demoted_from_rank1"].iloc[0]
    assert r.or_indian > 1.5                                             # raw: Hindi demoted more often
    assert r.or_indian_adj_lo < 1 < r.or_indian_adj_hi                   # adjusted: no language effect left
    assert set(qt.quintile) == {1, 2, 3, 4, 5}
