"""Score-margin test (review item B1): are Indian-language answers held by thinner margins, and does that
explain why compression drops them more often?

    python -m langgap.analysis.margins --results data/results

Inputs: {results}/per_query.parquet (labels, per setting) and {results}/scores/margins.parquet (exact-search
scores per query from notebooks/score.ipynb: top-1 score, gap between ranks 1 and 2, rank-10 score, gap between
ranks 10 and 11). Margins are raw inner products: compression noise is an error in score units, so a raw
gap is what a perturbation has to overcome. The spread of the exact top 10 (top-1 minus rank-10 score) is
reported as a measure of crowding.

1. Margins by language on the same queries (MSMARCO-XI): rank 1-2 gap on queries both languages answer at
   rank 1; rank 10-11 gap and top-10 spread on all queries. Paired by query: median in each language, mean
   log ratio (language / English) with a 95% bootstrap interval, share of queries where the language's margin
   is smaller.
2. Do margins explain the language effect? On each language's own rank-1 queries, a logistic model of
   "answer demoted from rank 1" on an Indian-language indicator, with and without log(rank 1-2 gap); on
   answered queries, "answer dropped from the top 10" with and without log(rank 10-11 gap) and log(exact
   rank). Standard errors clustered by query (the same query appears in six languages). If the Indian
   coefficient shrinks toward zero once the margin enters, thinner margins account for the effect.
   Also: demotion rate by margin quintile (quintiles pooled over languages), English vs Indian.

Writes under {results}/margins/: margin_compare.csv, logit.csv, quintiles.csv, SUMMARY.md, and the figure
{results}/figures/margin_demotion_{model}_{size} (PNG + PDF).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .conditional import _str
from .stats import boot_idx

INDIC = ["hi", "bn", "ta", "te", "ur"]
CONFIGS = ["flat_bin", "flat_pq64", "flat_pq48", "flat_rabitq1", "flat_bin_rr10", "hnsw32_f32_ef128", "ivf_f32_np128"]
EPS = 1e-6


def _load(res: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pq = _str(pd.read_parquet(res / "per_query.parquet"))
    mg = _str(pd.read_parquet(res / "scores" / "margins.parquet"))
    pq, mg = pq[pq.collection == "msmarco"], mg[mg.collection == "msmarco"].copy()
    mg["spread"] = mg["top1"] - mg["s10"]
    return pq, mg


def margin_compare(pq: pd.DataFrame, mg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ex = pq[pq.config == "flat_f32"]
    for (model, tier, half), g in mg.groupby(["model", "tier", "half"]):
        e = ex[(ex.model == model) & (ex.tier == tier) & (ex.half == half)].pivot_table(index="qid", columns="lang", values="mrr10")
        for measure in ("gap1_2", "gap10_11", "spread"):
            w = g.pivot_table(index="qid", columns="lang", values=measure)
            for lang in [l for l in INDIC if l in w.columns]:
                pair = w[["en", lang]].dropna()
                if measure == "gap1_2":                      # the answer must be at rank 1 in both languages
                    r1 = e[["en", lang]].reindex(pair.index)
                    pair = pair[(r1["en"] == 1) & (r1[lang] == 1)]
                lr = np.log(pair[lang].values + EPS) - np.log(pair["en"].values + EPS)
                bm = lr[boot_idx(len(lr))].mean(1)
                lo, hi = np.percentile(bm, [2.5, 97.5])
                rows.append({"model": model, "tier": tier, "half": half, "measure": measure, "lang": lang, "n": len(pair),
                             "median_en": float(pair["en"].median()), "median_lang": float(pair[lang].median()),
                             "mean_log_ratio": float(lr.mean()), "lo95": float(lo), "hi95": float(hi),
                             "ratio_geo": float(np.exp(lr.mean())), "share_smaller": float((pair[lang] < pair["en"]).mean())})
    return pd.DataFrame(rows)


def _logit(y, X, groups):
    import statsmodels.api as sm
    fit = sm.GLM(y, sm.add_constant(X, has_constant="add"), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    return fit


def explain(pq: pd.DataFrame, mg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Logistic models with and without the margin, and demotion by margin quintile."""
    rows, quint = [], []
    ex = pq[pq.config == "flat_f32"][["model", "tier", "lang", "qid", "half", "ndcg10", "mrr10"]].rename(
        columns={"ndcg10": "ex_ndcg", "mrr10": "ex_mrr"})
    for (model, tier, half), m in mg.groupby(["model", "tier", "half"]):
        base = ex[(ex.model == model) & (ex.tier == tier) & (ex.half == half)].merge(
            m[["lang", "qid", "gap1_2", "gap10_11"]], on=["lang", "qid"])
        cfgs = [c for c in CONFIGS if c in set(pq[(pq.model == model) & (pq.tier == tier)].config)]
        for c in cfgs:
            cp = pq[(pq.model == model) & (pq.tier == tier) & (pq.half == half) & (pq.config == c)][["lang", "qid", "ndcg10", "mrr10"]]
            d = base.merge(cp, on=["lang", "qid"])
            d["indian"] = (d.lang != "en").astype(float)
            # (a) demotion from rank 1, on each language's own rank-1 queries
            a = d[d.ex_mrr == 1].copy()
            a["y"] = (a.mrr10 < 1).astype(float)
            a["log_gap"] = np.log(a.gap1_2 + EPS)
            # (b) drop-out from the top 10, on answered queries
            b = d[d.ex_ndcg > 0].copy()
            b["y"] = (b.ndcg10 == 0).astype(float)
            b["log_gap"] = np.log(b.gap10_11 + EPS)
            b["log_rank"] = np.log(1.0 / b.ex_mrr)
            for outcome, df, extra in (("demoted_from_rank1", a, ["log_gap"]), ("dropped_from_top10", b, ["log_gap", "log_rank"])):
                if df.y.sum() < 10 or df.y.mean() > 0.995:
                    continue
                f0 = _logit(df.y.values, df[["indian"]], df.qid.values)
                f1 = _logit(df.y.values, df[["indian"] + extra], df.qid.values)
                rows.append({"model": model, "tier": tier, "half": half, "config": c, "outcome": outcome, "n": len(df),
                             "rate_en": float(df[df.indian == 0].y.mean()), "rate_indian": float(df[df.indian == 1].y.mean()),
                             "or_indian": float(np.exp(f0.params["indian"])),
                             "or_indian_lo": float(np.exp(f0.conf_int().loc["indian", 0])),
                             "or_indian_hi": float(np.exp(f0.conf_int().loc["indian", 1])),
                             "or_indian_adj": float(np.exp(f1.params["indian"])),
                             "or_indian_adj_lo": float(np.exp(f1.conf_int().loc["indian", 0])),
                             "or_indian_adj_hi": float(np.exp(f1.conf_int().loc["indian", 1])),
                             "or_per_log_gap": float(np.exp(f1.params["log_gap"])),
                             "p_indian_adj": float(f1.pvalues["indian"])})
                if outcome == "demoted_from_rank1":
                    df = df.assign(q=pd.qcut(df.log_gap, 5, labels=False, duplicates="drop"))
                    for (q, ind), h in df.groupby(["q", "indian"]):
                        quint.append({"model": model, "tier": tier, "half": half, "config": c, "quintile": int(q) + 1,
                                      "group": "Indian" if ind else "English", "n": len(h), "rate": float(h.y.mean()),
                                      "median_gap": float(np.exp(h.log_gap.median()))})
    return pd.DataFrame(rows), pd.DataFrame(quint)


SHORT = {"flat_bin": "Binary", "flat_pq64": "PQ 64 B", "flat_pq48": "PQ 48 B", "flat_rabitq1": "RaBitQ 1-bit",
         "hnsw32_f32_ef128": "HNSW ef 128", "ivf_f32_np128": "IVF nprobe 128"}


def figure(quint: pd.DataFrame, model: str, tier: str, figdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .conditional_figs import BLUE, GREY, INK, _grid, _pretty, _style
    q = quint[(quint.model == model) & (quint.tier == tier) & (quint.half == "B")]
    cfgs = [c for c in ("flat_bin", "flat_pq64", "flat_pq48", "flat_rabitq1", "hnsw32_f32_ef128", "ivf_f32_np128") if c in set(q.config)]
    if not cfgs:
        return
    _style(plt)
    fig, axes = plt.subplots(1, len(cfgs), figsize=(7.0, 2.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cfgs):
        for grp, col in (("English", BLUE), ("Indian", GREY)):
            h = q[(q.config == c) & (q.group == grp)].sort_values("quintile")
            ax.plot(h.quintile, h.rate * 100, marker="o", ms=4, lw=1.5, color=col, label=f"{grp}" if grp == "English" else "Indian languages")
        ax.set_title(SHORT.get(c, _pretty(c)), loc="left", fontsize=8, color=INK)
        ax.set_xticks([1, 3, 5], ["thin", "mid", "wide"])
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("% of rank-1 answers demoted")
    fig.text(0.5, 0.02, "Exact-search gap between ranks 1 and 2 (quintiles, pooled over languages)", ha="center", fontsize=7.5, color="#52514e")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    from .conditional_figs import SIZE
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"margin_demotion_{model}_{SIZE.get(tier, tier)}.{ext}", dpi=300)
    plt.close(fig)


def summary(mc: pd.DataFrame, lg: pd.DataFrame) -> str:
    L = ["# Score-margin test (review B1)", "",
         "Generated by `python -m langgap.analysis.margins`. MSMARCO-XI. Margins are raw exact-search inner products. "
         "Ratio = geometric mean of (language margin / English margin) over the same queries, with 95% bootstrap CI.", "",
         "## 1. Margins on the same queries (half B)", "",
         "| Model | Size | Margin | " + " | ".join(INDIC) + " |", "|---|---|---|" + "---|" * len(INDIC)]
    for (model, tier, meas), g in mc[mc.half == "B"].groupby(["model", "tier", "measure"]):
        g = g.set_index("lang")
        cells = [f"×{g.loc[l, 'ratio_geo']:.2f} [{np.exp(g.loc[l, 'lo95']):.2f}, {np.exp(g.loc[l, 'hi95']):.2f}]" if l in g.index else "–" for l in INDIC]
        L.append(f"| {model} | {tier} | {meas} | " + " | ".join(cells) + " |")
    L += ["", "## 2. Does the margin explain the language effect? (odds ratio Indian vs English, 95% CI clustered by query)", "",
          "| Model | Size | Half | Setting | Outcome | Rate en → Indian | OR raw | OR adjusted for margin |",
          "|---|---|---|---|---|---|---|---|"]
    for r in lg.sort_values(["model", "tier", "outcome", "config", "half"]).itertuples():
        L.append(f"| {r.model} | {r.tier} | {r.half} | {r.config} | {r.outcome} | {r.rate_en * 100:.1f}% → {r.rate_indian * 100:.1f}% | "
                 f"{r.or_indian:.2f} [{r.or_indian_lo:.2f}, {r.or_indian_hi:.2f}] | {r.or_indian_adj:.2f} [{r.or_indian_adj_lo:.2f}, {r.or_indian_adj_hi:.2f}] |")
    L.append("")
    return "\n".join(L)


def run(results: str, log=print, figures: bool = True):
    res = Path(results)
    out = res / "margins"
    out.mkdir(parents=True, exist_ok=True)
    pq, mg = _load(res)
    mc = margin_compare(pq, mg)
    lg, qt = explain(pq, mg)
    mc.to_csv(out / "margin_compare.csv", index=False)
    lg.to_csv(out / "logit.csv", index=False)
    qt.to_csv(out / "quintiles.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(mc, lg), encoding="utf-8")
    if figures and not qt.empty:
        for model, tier in (("bge-m3", "full"), ("e5-base", "300k")):
            figure(qt, model, tier, res / "figures")
    log(f"margins -> {out}")
    return mc, lg, qt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    run(a.results, figures=not a.no_figures)


if __name__ == "__main__":
    main()
