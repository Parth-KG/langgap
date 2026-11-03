"""RQ3 with every label-free measure, and the exact-search score margins (from notebooks/score.ipynb).

    python -m langgap.analysis.proxies --scores data/results/score_2.zip --results data/results

The Kaggle scorer adds measures that need the vectors: tolerant recall@10 (share of the returned top 10
scoring within 1% of the exact 10th score), score ratio@10 (returned vs exact scores, rank by rank) and
Kendall's τ over the returned top 10, plus per-query exact-search score margins. Its label metrics are
identical to the local scorer's (checked on all 1,636,437 rows).

Which label-free measure predicts the loss? For each unit (model, collection, size, language) on the
reporting half: Spearman correlation between each measure's mean and the mean ΔnDCG@10 across settings
(all 32, and the low-loss settings losing < 2 points, where decisions are made), and leave-one-language-out
calibration (fit on five languages, predict the sixth) on points lost or on share of quality lost.

Writes under {results}/scores/:
    per_query_scores.parquet   tol_r10, ratio10, tau10 per (unit, setting, query)
    margins.parquet            exact-search top-1 score, rank 1-2 gap, rank-10 score, rank 10-11 gap per query
    proxy_all.csv              Spearman per unit, measure and level (all / low-loss) with bootstrap CI over settings
    proxy_lolo_all.csv         leave-one-language-out MAE and bias per measure and calibration target
    SUMMARY.md
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from .conditional import _str
from .stats import SEED

# measure -> how to turn it into "disagreement with exact search" (larger = worse)
MEASURES = {"ann_r10": lambda x: 1 - x, "ann_r100": lambda x: 1 - x, "tol_r10": lambda x: 1 - x,
            "ratio10": lambda x: 1 - x, "tau10": lambda x: 1 - x}
LOWLOSS = 0.02


def read_scores(paths: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pq, mg = [], []
    for p in paths:
        z = zipfile.ZipFile(p)
        for n in z.namelist():
            if n.endswith("/per_query.parquet"):
                pq.append(pd.read_parquet(io.BytesIO(z.read(n))))
            elif n.endswith("/margins.parquet"):
                mg.append(pd.read_parquet(io.BytesIO(z.read(n))))
    keys = ["model", "collection", "tier", "lang", "config", "qid"]
    pq = _str(pd.concat(pq, ignore_index=True)).drop_duplicates(keys, keep="last")
    mg = _str(pd.concat(mg, ignore_index=True)).drop_duplicates(["model", "collection", "tier", "lang", "qid"], keep="last")
    return pq, mg


def unit_means(pq: pd.DataFrame) -> pd.DataFrame:
    rep = pq[(pq.half == "B") | (pq.collection == "miracl")]
    cols = ["ndcg10"] + list(MEASURES)
    m = rep.groupby(["model", "collection", "tier", "lang", "config"])[cols].mean().reset_index()
    ex = m[m.config == "flat_f32"][["model", "collection", "tier", "lang", "ndcg10"]].rename(columns={"ndcg10": "exact"})
    m = m.merge(ex, on=["model", "collection", "tier", "lang"])
    m["delta"] = m["ndcg10"] - m["exact"]
    m["rel"] = m["delta"] / m["exact"]
    return m[m.config != "flat_f32"]


def correlations(m: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (model, coll, tier, lang), g in m.groupby(["model", "collection", "tier", "lang"]):
        for level, h in (("all", g), ("lowloss", g[g["delta"].abs() < LOWLOSS])):
            if len(h) < 5:
                continue
            for meas, f in MEASURES.items():
                x, y = f(h[meas].values), -h["delta"].values          # disagreement vs points lost
                rho = sst.spearmanr(x, y).statistic if np.ptp(x) > 0 else np.nan
                bs = []
                for _ in range(2000):
                    i = rng.integers(0, len(h), len(h))
                    if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
                        bs.append(sst.spearmanr(x[i], y[i]).statistic)
                lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
                rows.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "level": level,
                             "measure": meas, "n": len(h), "spearman": rho, "lo95": lo, "hi95": hi})
    return pd.DataFrame(rows)


def lolo(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, tier), g in m[m.collection == "msmarco"].groupby(["model", "tier"]):
        for held in sorted(set(g.lang)):
            tr, te = g[g.lang != held], g[g.lang == held]
            for meas, f in MEASURES.items():
                for target in ("delta", "rel"):
                    b, a = np.polyfit(f(tr[meas]), tr[target], 1)
                    pred = a + b * f(te[meas])
                    if target == "rel":
                        pred = pred * te["exact"]
                    err = pred - te["delta"]
                    rows.append({"model": model, "tier": tier, "held_out": held, "measure": meas, "target": target,
                                 "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
                                 "mae_lowloss": float(np.mean(np.abs(err[te["delta"].abs() < LOWLOSS])))})
    return pd.DataFrame(rows)


def summary(corr: pd.DataFrame, lo: pd.DataFrame) -> str:
    L = ["# RQ3: which label-free measure predicts the loss?", "",
         "Generated by `python -m langgap.analysis.proxies`. Reporting half B (MIRACL: all queries). Spearman between "
         "each measure's disagreement with exact search and the nDCG@10 points lost, across settings within a unit. "
         "Low-loss = settings losing < 2 points.", "",
         "## 1. Rank correlation across settings (median over units [min, max])", "",
         "| Model | Collection | Level | " + " | ".join(MEASURES) + " |", "|---|---|---|" + "---|" * len(MEASURES)]
    for (model, coll, level), g in corr.groupby(["model", "collection", "level"]):
        cells = []
        for meas in MEASURES:
            v = g[g.measure == meas].spearman
            cells.append(f"{v.median():.2f} [{v.min():.2f}, {v.max():.2f}]")
        L.append(f"| {model} | {coll} | {level} | " + " | ".join(cells) + " |")
    L += ["", "## 2. Leave-one-language-out calibration error (points; mean over held-out languages, worst in brackets)", "",
          "| Model | Size | Target | " + " | ".join(MEASURES) + " |", "|---|---|---|" + "---|" * len(MEASURES)]
    for (model, tier, target), g in lo.groupby(["model", "tier", "target"]):
        cells = []
        for meas in MEASURES:
            v = g[g.measure == meas].mae
            cells.append(f"{v.mean() * 100:.2f} [{v.max() * 100:.2f}]")
        L.append(f"| {model} | {tier} | {target} | " + " | ".join(cells) + " |")
    L += ["", "Low-loss settings only (the region that matters for the 1-point rule):", "",
          "| Model | Size | Target | " + " | ".join(MEASURES) + " |", "|---|---|---|" + "---|" * len(MEASURES)]
    for (model, tier, target), g in lo.groupby(["model", "tier", "target"]):
        cells = [f"{g[g.measure == meas].mae_lowloss.mean() * 100:.2f}" for meas in MEASURES]
        L.append(f"| {model} | {tier} | {target} | " + " | ".join(cells) + " |")
    L.append("")
    return "\n".join(L)


def run(scores: list[str], results: str, log=print):
    res = Path(results)
    out = res / "scores"
    out.mkdir(parents=True, exist_ok=True)
    pq, mg = read_scores(scores)
    pq[["model", "collection", "tier", "lang", "config", "qid", "half", "tol_r10", "ratio10", "tau10"]].to_parquet(
        out / "per_query_scores.parquet", index=False)
    mg.to_parquet(out / "margins.parquet", index=False)
    m = unit_means(pq)
    corr, lo = correlations(m), lolo(m)
    corr.to_csv(out / "proxy_all.csv", index=False)
    lo.to_csv(out / "proxy_lolo_all.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(corr, lo), encoding="utf-8")
    log(f"proxies: {len(corr)} correlation rows, {len(lo)} calibration rows -> {out}")
    return pq, mg, corr, lo


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--results", default="data/results")
    a = p.parse_args(argv)
    run(a.scores, a.results)


if __name__ == "__main__":
    main()
