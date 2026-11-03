"""Headroom-matched language comparison (pre-submission review, item M1).

    python -m langgap.analysis.conditional --results data/results

Why this exists. The pre-planned test compares the mean ΔnDCG@10 over all queries. A query whose relevant
passage is not in the exact-search top 10 has nothing to lose, and exact search misses far more
Indian-language queries than English ones, so equal average loss can hide a larger loss per answered
query. MSMARCO-XI is parallel (the same query and the same relevant passage exist in every language), so
languages can be compared on the same queries. MIRACL is not parallel and is left out.

Definitions
    answered          exact-search nDCG@10 > 0: a relevant passage is in the exact top 10
    drop-out          an answered query whose compressed top 10 holds no relevant passage (nDCG@10 = 0)
    jointly answered  for a pair (English, L): the query is answered in both languages
    rank-1 pair       exact MRR@10 = 1 in both English and L (the answer is ranked first in both)

Statistics. The query is the unit. Paired differences (L minus English) on the same queries; 95%
percentile intervals from 10,000 bootstrap resamples (shared index matrix, seed 13, as in stats.py);
two-sided p from a paired t-test, which keeps its false-positive rate on per-query IR scores (Urbano et
al., SIGIR 2019). Holm correction within (model, corpus size, half, estimand) over the family fixed on
30 Oct 2026: binary, PQ (d/16 bytes), RaBitQ 1-bit, binary + re-rank, HNSW-FP32 efSearch 128 and
IVF-FP32 nprobe 128, times five languages. Half B is confirmatory; half A, used for nothing else here,
is the replication. Every other setting is reported descriptively (in_family = False, no Holm).

Writes under {results}/conditional/:
    headroom.csv         share of queries answered (and ranked first) by exact search
    decomposition.csv    per setting and language: answered share, mean Δ on answered queries, mean gain on
                         unanswered queries, overall Δ, drop-out among the language's own answered queries
    joint.csv            per setting and pair (en, L), jointly answered queries: drop-out in each language
                         and ΔnDCG@10 in each language, paired differences with CI, t-test p, Holm p
    rank1.csv            the same for rank-1 pairs (ΔnDCG@10)
    pooled.csv           pooled over the five languages with a query-cluster bootstrap
    gap_equivalence.csv  the pre-planned all-query gap Δ(L) − Δ(en): 90% and 95% CIs, TOST at ±1 point,
                         one-sided non-inferiority (lower 95% bound above −1 point)
    SUMMARY.md           readable summary
and figures under {results}/figures/: decomposition_{model}_{size} and joint_gap_{model}_{size}
(PNG + PDF) for BGE-M3 at 950k and multilingual-e5 at 300k.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from . import stats as _stats
from .stats import LANG_ORDER, NAMES, boot_idx, holm

INDIC = ["hi", "bn", "ta", "te", "ur"]
FAMILY = ["flat_bin", "flat_pq{m}", "flat_rabitq1", "flat_bin_rr10", "hnsw32_f32_ef128", "ivf_f32_np128"]
MARGIN = 0.01
TIER_ORDER = ["100k", "300k", "full"]
TIER_LABEL = {"100k": "100k", "300k": "300k", "full": "950k"}


def _str(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("model", "collection", "tier", "lang", "config", "half"):
        if c in df:
            df[c] = df[c].astype(str)
    return df


def family_for(configs) -> list[str]:
    """The fixed family, with PQ resolved to the d/16 code size this model uses (64 for BGE-M3, 48 for e5)."""
    pq = sorted(int(m.group(1)) for c in configs if (m := re.fullmatch(r"flat_pq(\d+)", c)))
    m = str(pq[0]) if pq else "64"
    return [f.format(m=m) for f in FAMILY]


def _ci(x: np.ndarray) -> tuple[float, float, float, float]:
    """Mean, 95% percentile interval and paired t-test p (two-sided) for a vector of paired differences."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return np.nan, np.nan, np.nan, np.nan
    m = x[boot_idx(len(x))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    if np.allclose(x, x[0]):
        p = 1.0 if x[0] == 0 else 0.0
    else:
        p = float(sst.ttest_1samp(x, 0.0).pvalue)
    return float(x.mean()), float(lo), float(hi), p


def _wide(g: pd.DataFrame, value: str) -> pd.DataFrame:
    """config × qid rows, one column per language."""
    return g.pivot_table(index=["config", "qid"], columns="lang", values=value, observed=True)


# ------------------------------------------------------------------ tables
def headroom(pq: pd.DataFrame) -> pd.DataFrame:
    ex = pq[(pq.collection == "msmarco") & (pq.config == "flat_f32")]
    rows = []
    for (model, tier, half, lang), g in ex.groupby(["model", "tier", "half", "lang"]):
        rows.append({"model": model, "tier": tier, "half": half, "lang": lang, "n": len(g),
                     "answered": float((g.ndcg10 > 0).mean()), "rank1": float((g.mrr10 == 1).mean()),
                     "exact_ndcg10": float(g.ndcg10.mean())})
    return pd.DataFrame(rows)


def decomposition(pq: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, tier, half), g in pq[pq.collection == "msmarco"].groupby(["model", "tier", "half"]):
        nd = _wide(g, "ndcg10")
        ex = nd.loc["flat_f32"]
        for c in nd.index.get_level_values(0).unique():
            if c == "flat_f32":
                continue
            cm = nd.loc[c]
            for lang in [l for l in LANG_ORDER if l in ex.columns]:
                e, v = ex[lang].dropna(), cm[lang].reindex(ex[lang].dropna().index)
                ans = e > 0
                d = v - e
                rows.append({"model": model, "tier": tier, "half": half, "config": c, "lang": lang, "n": len(e),
                             "answered": float(ans.mean()),
                             "delta_answered": float(d[ans].mean()) if ans.any() else np.nan,
                             "gain_unanswered": float(d[~ans].mean()) if (~ans).any() else np.nan,
                             "delta": float(d.mean()),
                             "dropout": float((v[ans] == 0).mean()) if ans.any() else np.nan})
    return pd.DataFrame(rows)


def joint_and_rank1(pq: pd.DataFrame, langs: list[str] = INDIC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """English vs each language in ``langs`` (default: the five Indian languages of the main study)."""
    joint, r1 = [], []
    for (model, tier, half), g in pq[pq.collection == "msmarco"].groupby(["model", "tier", "half"]):
        nd = _wide(g, "ndcg10")
        mrr = _wide(g[g.config == "flat_f32"], "mrr10").loc["flat_f32"]
        ex = nd.loc["flat_f32"]
        configs = [c for c in nd.index.get_level_values(0).unique() if c != "flat_f32"]
        fam = set(family_for(configs))
        for lang in [l for l in langs if l in ex.columns]:
            pair = ex[["en", lang]].dropna()
            s_joint = pair.index[(pair["en"] > 0) & (pair[lang] > 0)]
            m2 = mrr[["en", lang]].reindex(pair.index)
            s_r1 = pair.index[(m2["en"] == 1) & (m2[lang] == 1)]
            for c in configs:
                cm = nd.loc[c]
                # drop-out and ΔnDCG@10 on jointly answered queries
                j = pd.DataFrame({"ee": ex.loc[s_joint, "en"], "el": ex.loc[s_joint, lang],
                                  "ce": cm["en"].reindex(s_joint), "cl": cm[lang].reindex(s_joint)}).dropna()
                de, dl = (j.ce.values == 0).astype(float), (j.cl.values == 0).astype(float)
                m_do, lo_do, hi_do, p_do = _ci(dl - de)
                xe, xl = (j.ce - j.ee).values, (j.cl - j.el).values
                m_g, lo_g, hi_g, p_g = _ci(xl - xe)
                joint.append({"model": model, "tier": tier, "half": half, "config": c, "lang": lang,
                              "in_family": c in fam, "n": len(j),
                              "dropout_en": float(de.mean()) if len(j) else np.nan,
                              "dropout_lang": float(dl.mean()) if len(j) else np.nan,
                              "dropout_diff": m_do, "dropout_lo95": lo_do, "dropout_hi95": hi_do, "dropout_p": p_do,
                              "delta_en": float(xe.mean()) if len(j) else np.nan,
                              "delta_lang": float(xl.mean()) if len(j) else np.nan,
                              "delta_gap": m_g, "delta_lo95": lo_g, "delta_hi95": hi_g, "delta_p": p_g})
                # ΔnDCG@10 on rank-1 pairs
                r = pd.DataFrame({"ee": ex.loc[s_r1, "en"], "el": ex.loc[s_r1, lang],
                                  "ce": cm["en"].reindex(s_r1), "cl": cm[lang].reindex(s_r1)}).dropna()
                ye, yl = (r.ce - r.ee).values, (r.cl - r.el).values
                m_r, lo_r, hi_r, p_r = _ci(yl - ye)
                r1.append({"model": model, "tier": tier, "half": half, "config": c, "lang": lang,
                           "in_family": c in fam, "n": len(r),
                           "delta_en": float(ye.mean()) if len(r) else np.nan,
                           "delta_lang": float(yl.mean()) if len(r) else np.nan,
                           "gap": m_r, "lo95": lo_r, "hi95": hi_r, "p": p_r})
        _stats._IDX.clear()          # bootstrap matrices are rebuilt deterministically per n; free memory
    joint, r1 = pd.DataFrame(joint), pd.DataFrame(r1)
    for df, cols in ((joint, [("dropout_p", "dropout_p_holm"), ("delta_p", "delta_p_holm")]), (r1, [("p", "p_holm")])):
        for src, dst in cols:
            df[dst] = np.nan
            for _, idx in df[df.in_family].groupby(["model", "tier", "half"]).groups.items():
                df.loc[idx, dst] = holm(df.loc[idx, src].fillna(1.0)).values
    return joint, r1


def pooled(pq: pd.DataFrame, langs_pool: list[str] = INDIC) -> pd.DataFrame:
    """Pooled over the five languages: each (query, language) pair is one observation, and the bootstrap
    resamples queries (clusters), because one query appears once per language."""
    rows = []
    for (model, tier, half), g in pq[pq.collection == "msmarco"].groupby(["model", "tier", "half"]):
        nd = _wide(g, "ndcg10")
        mrr = _wide(g[g.config == "flat_f32"], "mrr10").loc["flat_f32"]
        ex = nd.loc["flat_f32"]
        langs = [l for l in langs_pool if l in ex.columns]
        configs = [c for c in nd.index.get_level_values(0).unique() if c != "flat_f32"]
        fam = set(family_for(configs))
        for c in configs:
            cm = nd.loc[c]
            for estimand in ("dropout", "rank1"):
                obs = []
                for lang in langs:
                    pair = ex[["en", lang]].dropna()
                    if estimand == "dropout":
                        s = pair.index[(pair["en"] > 0) & (pair[lang] > 0)]
                    else:
                        m2 = mrr[["en", lang]].reindex(pair.index)
                        s = pair.index[(m2["en"] == 1) & (m2[lang] == 1)]
                    j = pd.DataFrame({"ee": ex.loc[s, "en"], "el": ex.loc[s, lang],
                                      "ce": cm["en"].reindex(s), "cl": cm[lang].reindex(s)}).dropna()
                    if estimand == "dropout":
                        a, b = (j.ce.values == 0).astype(float), (j.cl.values == 0).astype(float)
                    else:
                        a, b = (j.ce - j.ee).values, (j.cl - j.el).values
                    obs.append(pd.DataFrame({"qid": j.index.values, "en": a, "lang": b}))
                o = pd.concat(obs, ignore_index=True)
                if o.empty:
                    continue
                o["d"] = o["lang"] - o["en"]
                per_q = o.groupby("qid").agg(s=("d", "sum"), k=("d", "size"))
                s_, k_ = per_q["s"].values, per_q["k"].values
                idx = boot_idx(len(per_q))
                bm = s_[idx].sum(1) / k_[idx].sum(1)
                lo, hi = np.percentile(bm, [2.5, 97.5])
                rows.append({"model": model, "tier": tier, "half": half, "config": c, "estimand": estimand,
                             "in_family": c in fam, "pairs": len(o), "queries": len(per_q),
                             "en": float(o["en"].mean()), "indian": float(o["lang"].mean()),
                             "diff": float(o["d"].mean()), "lo95": float(lo), "hi95": float(hi),
                             "ratio": float(o["lang"].mean() / o["en"].mean()) if o["en"].mean() != 0 else np.nan})
        _stats._IDX.clear()
    return pd.DataFrame(rows)


def gap_equivalence(pq: pd.DataFrame) -> pd.DataFrame:
    """The pre-planned all-query gap on the reporting half, with equivalence and non-inferiority verdicts."""
    rows = []
    rep = pq[(pq.collection == "msmarco") & (pq.half == "B")]
    for (model, tier), g in rep.groupby(["model", "tier"]):
        nd = _wide(g, "ndcg10")
        ex = nd.loc["flat_f32"]
        for c in [c for c in nd.index.get_level_values(0).unique() if c != "flat_f32"]:
            d = nd.loc[c] - ex
            for lang in [l for l in INDIC if l in d.columns]:
                x = (d[lang] - d["en"]).dropna().values.astype(np.float64)
                bm = x[boot_idx(len(x))].mean(1)
                lo95, hi95, lo90, hi90 = np.percentile(bm, [2.5, 97.5, 5, 95])
                rows.append({"model": model, "tier": tier, "config": c, "lang": lang, "n": len(x),
                             "delta_en": float(d["en"].mean()), "delta_lang": float(d[lang].mean()),
                             "gap": float(x.mean()), "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90,
                             "equivalent_1pt": bool(lo90 > -MARGIN and hi90 < MARGIN),
                             "noninferior_1pt": bool(lo90 > -MARGIN),
                             "en_loses_over_1pt": bool(d["en"].mean() < -MARGIN)})
        _stats._IDX.clear()
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summary
def _pts(x: float, signed: bool = True) -> str:
    return f"{x * 100:+.1f}" if signed else f"{x * 100:.1f}"


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def summary(head: pd.DataFrame, joint: pd.DataFrame, r1: pd.DataFrame, pool: pd.DataFrame,
            eq: pd.DataFrame, dec: pd.DataFrame) -> str:
    L = ["# Headroom-matched language comparison (review item M1)", "",
         "Generated by `python -m langgap.analysis.conditional`. MSMARCO-XI only. Points = nDCG@10 × 100. "
         "Half B = confirmatory; half A = replication. Intervals: 95% bootstrap (10,000 resamples). "
         "Holm within model × size × half over the fixed family (binary, PQ d/16, RaBitQ 1-bit, "
         "binary + re-rank, HNSW-FP32 ef128, IVF-FP32 np128 × five languages).", ""]

    L += ["## 1. Headroom: share of queries answered by exact search (half B)", "",
          "| Model | Size | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |",
          "|---|---|" + "---|" * len(LANG_ORDER)]
    hb = head[head.half == "B"]
    for (model, tier), g in hb.groupby(["model", "tier"]):
        v = g.set_index("lang")["answered"]
        L.append(f"| {model} | {TIER_LABEL[tier]} | " + " | ".join(_pct(v[l]) if l in v else "–" for l in LANG_ORDER) + " |")

    L += ["", "## 2. Drop-out on jointly answered queries (family settings)", "",
          "English → language: share of jointly answered queries whose answer leaves the top 10. "
          "Difference in points with 95% CI; * = Holm p < 0.05.", ""]
    for (model, tier) in sorted(set(zip(joint.model, joint.tier)), key=lambda t: (t[0], TIER_ORDER.index(t[1]))):
        L += [f"### {model}, {TIER_LABEL[tier]}", "",
              "| Setting | Half | " + " | ".join(NAMES[l] for l in INDIC) + " |",
              "|---|---|" + "---|" * len(INDIC)]
        g = joint[(joint.model == model) & (joint.tier == tier) & joint.in_family]
        for c in family_for(set(g.config)):
            for half in ("B", "A"):
                h = g[(g.config == c) & (g.half == half)].set_index("lang")
                if h.empty:
                    continue
                cells = []
                for l in INDIC:
                    if l not in h.index:
                        cells.append("–")
                        continue
                    r = h.loc[l]
                    star = "*" if r.dropout_p_holm < 0.05 else ""
                    cells.append(f"{_pct(r.dropout_en)}→{_pct(r.dropout_lang)} ({_pts(r.dropout_diff)} "
                                 f"[{_pts(r.dropout_lo95)}, {_pts(r.dropout_hi95)}]){star}")
                L.append(f"| {c} | {half} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## 3. Pooled over the five languages (half B, with half A in brackets)", "",
          "Drop-out: English vs Indian on jointly answered queries. Rank-1: ΔnDCG@10 in points on queries "
          "both languages rank first. Query-cluster bootstrap.", "",
          "| Model | Size | Setting | Drop-out en → Indian (×) | Rank-1 Δ en / Indian, gap [95% CI] |",
          "|---|---|---|---|---|"]
    pf = pool[pool.in_family]
    for (model, tier) in sorted(set(zip(pf.model, pf.tier)), key=lambda t: (t[0], TIER_ORDER.index(t[1]))):
        g = pf[(pf.model == model) & (pf.tier == tier)]
        for c in family_for(set(g.config)):
            def get(est, half):
                h = g[(g.config == c) & (g.estimand == est) & (g.half == half)]
                return None if h.empty else h.iloc[0]
            dB, dA, rB, rA = get("dropout", "B"), get("dropout", "A"), get("rank1", "B"), get("rank1", "A")
            if dB is None:
                continue
            ratio = f"×{dB.ratio:.1f}" if np.isfinite(dB.ratio) else "–"
            do = f"{_pct(dB.en)} → {_pct(dB.indian)} ({ratio})" + (f" [A: {_pct(dA.en)} → {_pct(dA.indian)}]" if dA is not None else "")
            r1s = (f"{_pts(rB.en)} / {_pts(rB.indian)}, {_pts(rB["diff"])} [{_pts(rB.lo95)}, {_pts(rB.hi95)}]"
                   + (f" [A: {_pts(rA["diff"])} [{_pts(rA.lo95)}, {_pts(rA.hi95)}]]" if rA is not None else "")) if rB is not None else "–"
            L.append(f"| {model} | {TIER_LABEL[tier]} | {c} | {do} | {r1s} |")

    L += ["", "## 4. Decomposition (half B): why the all-query average hides the gap", "",
          "Answered share; mean Δ on answered queries; drop-out among the language's own answered queries.", "",
          "| Model | Size | Setting | Language | Answered | Δ answered | Drop-out | Δ all queries |",
          "|---|---|---|---|---|---|---|---|"]
    dd = dec[(dec.half == "B")]
    for (model, tier) in sorted(set(zip(dd.model, dd.tier)), key=lambda t: (t[0], TIER_ORDER.index(t[1]))):
        if tier != ("full" if model == "bge-m3" else "300k"):
            continue
        g = dd[(dd.model == model) & (dd.tier == tier)]
        for c in ("flat_bin", "flat_bin_rr10"):
            for l in LANG_ORDER:
                h = g[(g.config == c) & (g.lang == l)]
                if h.empty:
                    continue
                r = h.iloc[0]
                L.append(f"| {model} | {TIER_LABEL[tier]} | {c} | {NAMES[l]} | {_pct(r.answered)} | "
                         f"{_pts(r.delta_answered)} | {_pct(r.dropout)} | {_pts(r.delta)} |")

    L += ["", "## 5. The pre-planned all-query gap: is equality shown? (half B)", ""]
    for model, g in eq.groupby("model"):
        lossy = g[g.en_loses_over_1pt]
        L.append(f"- **{model}:** of {len(lossy)} comparisons where English loses more than 1 point, "
                 f"{int(lossy.noninferior_1pt.sum())} have a lower 95% bound above −1 point (non-inferior) and "
                 f"{int(lossy.equivalent_1pt.sum())} are equivalent within ±1 point (TOST). "
                 f"95% CI half-width: median {np.median((lossy.hi95 - lossy.lo95) / 2) * 100:.1f}, "
                 f"max {((lossy.hi95 - lossy.lo95) / 2).max() * 100:.1f} points." if len(lossy) else
                 f"- **{model}:** no comparison where English loses more than 1 point.")
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------ driver
def run(results: str, log=print, figures: bool = True):
    res = Path(results)
    out = res / "conditional"
    out.mkdir(parents=True, exist_ok=True)
    pq = _str(pd.read_parquet(res / "per_query.parquet"))
    head = headroom(pq)
    dec = decomposition(pq)
    joint, r1 = joint_and_rank1(pq)
    pool = pooled(pq)
    eq = gap_equivalence(pq)
    for name, df in [("headroom", head), ("decomposition", dec), ("joint", joint), ("rank1", r1),
                     ("pooled", pool), ("gap_equivalence", eq)]:
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(head, joint, r1, pool, eq, dec), encoding="utf-8")
    if figures:
        from .conditional_figs import make_figures
        make_figures(head, dec, pool, res / "figures")
    log(f"conditional: {len(joint)} joint rows, {len(r1)} rank-1 rows, {len(pool)} pooled rows -> {out}")
    return head, dec, joint, r1, pool, eq


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    run(a.results, figures=not a.no_figures)


if __name__ == "__main__":
    main()
