"""Batch 6 (review item B4): does training the compression codec on another language's vectors change the gap?

    python -m langgap.analysis.shared_codec --results data/results --per-query data/results/shared/per_query.parquet

Why. The main runs train every codec (scalar-quantizer ranges, PQ codebooks, RaBitQ centre, IVF centroids) on a
sample of the same language's corpus. A deployed multilingual system usually trains one codec, on English
(an English-first system extended to new languages) or on a mix of languages (one shared index), and uses it
for every language. ``langgap.experiments.shared_codec`` reruns the trained settings with three training
sources, applied to each language's own corpus and queries:

    own    the language's own sample (as in the main runs; rerun in the same session as the reference)
    en     the English sample (for English this is "own", so it is not rerun)
    pool   an equal share of each of the six languages' samples (same total size as "own")

PRE-DECLARED ANALYSIS (fixed 2 Nov 2026, 14:58 IST, before the runner was written or any result existed).
Primary unit: BGE-M3, 950k corpus, MSMARCO-XI. Half B is confirmatory, half A the replication. Definitions as in
``conditional.py``: answered = exact nDCG@10 > 0; drop-out = an answered query whose compressed top 10 holds no
relevant passage; jointly answered (en, L) = answered in English and in L by exact search (flat_f32 of the same
session). Family F: SQ 4-bit, PQ d/16 bytes, RaBitQ 1-bit, IVF-FP32 nprobe 128 (the four trained settings of the
main family; binary sign codes, binary + re-rank and HNSW-FP32 train nothing and are left out).

  H6a (English-trained codec widens the gap; predicted direction: positive). For L in {hi, bn, ta, te, ur} and s
      in F, on L's jointly answered queries: d = dropout_L(s, en) - dropout_L(s, own). English is untouched (its
      "en" codec is its own), so d is also the change in L's per-answer excess over English. Paired mean, 95%
      bootstrap interval (10,000, seed 13), paired t-test p, Holm over the 20 (L, s) tests per half.
      Headline per s: the pooled estimate over the five languages (query-cluster bootstrap).
  H6b (a pooled codec changes the gap; no direction predicted). Same sets, d = [dropout_L(s, pool) -
      dropout_L(s, own)] - [dropout_en(s, pool) - dropout_en(s, own)]. Two-sided; Holm over 20 per half; pooled.
  Reading rule, per setting s: "English-trained codecs widen the gap for s" only if the pooled H6a interval is
      above zero on half B and the half-A estimate is positive; otherwise "no evidence that the training language
      matters for s". "A pooled codec changes the gap for s" only if the pooled H6b interval excludes zero on
      half B and half A has the same sign.

Exploratory (reported, not tested; no Holm): SQ 8-bit, PQ d/8, RaBitQ 4-bit, IVF-FP32 nprobe 32, IVF-PQ d/16
nprobe 128; ΔnDCG@10 versions of H6a/H6b on the same queries; English's own drop-out under the pooled codec;
for IVF, the number of vectors scanned per query under each source (a codec trained elsewhere can change the
list sizes, so an IVF difference may be a cost difference); multilingual-e5-base at 300k (the same estimands,
a replication on a second encoder); identity of the "own" reruns with the main runs' result lists.

Writes under {results}/shared_codec/: h6a.csv, h6b.csv (per language), pooled.csv (both hypotheses, every
setting, both halves, both models), ndis.csv (IVF vectors scanned), SUMMARY.md.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as _stats
from .conditional import INDIC, _ci, _str
from .stats import NAMES, boot_idx, holm

SOURCES = ("own", "en", "pool")
FAMILY = ["flat_sq4", "flat_pq{m16}", "flat_rabitq1", "ivf_f32_np128"]
EXPLORATORY = ["flat_sq8", "flat_pq{m8}", "flat_rabitq4", "ivf_f32_np32", "ivf_pq{m16}_np128"]
PRIMARY = ("bge-m3", "full")
LABEL = {"flat_sq4": "SQ 4-bit", "flat_sq8": "SQ 8-bit", "flat_rabitq1": "RaBitQ 1-bit", "flat_rabitq4": "RaBitQ 4-bit",
         "ivf_f32_np128": "IVF nprobe 128", "ivf_f32_np32": "IVF nprobe 32"}


def split_config(config: str) -> tuple[str, str] | None:
    """'flat_pq64__en' -> ('flat_pq64', 'en'); 'flat_f32' -> None."""
    m = re.fullmatch(r"(.+)__(own|en|pool)", config)
    return (m.group(1), m.group(2)) if m else None


def settings_for(configs, model_dim: int | None = None) -> tuple[list[str], list[str]]:
    """Family and exploratory settings with PQ sizes resolved from the configs present."""
    pq = sorted({int(m.group(1)) for c in configs if (m := re.fullmatch(r"flat_pq(\d+)__\w+", c))})
    m16, m8 = (pq[0], pq[-1]) if pq else (64, 128)
    fam = [x.format(m16=m16, m8=m8) for x in FAMILY]
    return fam, [e for x in EXPLORATORY if (e := x.format(m16=m16, m8=m8)) not in fam]


def label(s: str) -> str:
    if s in LABEL:
        return LABEL[s]
    if m := re.fullmatch(r"flat_pq(\d+)", s):
        return f"PQ {m.group(1)} B"
    if m := re.fullmatch(r"ivf_pq(\d+)_np(\d+)", s):
        return f"IVF-PQ {m.group(1)} B np{m.group(2)}"
    return s


def _wide(g: pd.DataFrame) -> pd.DataFrame:
    return g.pivot_table(index=["config", "qid"], columns="lang", values="ndcg10", observed=True)


def _cfg(nd: pd.DataFrame, setting: str, source: str, lang: str) -> pd.Series | None:
    """nDCG@10 per query of (setting, source) in ``lang``; English's "en" codec is its "own" codec."""
    src = "own" if (source == "en" and lang == "en") else source
    c = f"{setting}__{src}"
    if c not in nd.index.get_level_values(0) or lang not in nd.columns:
        return None
    return nd.loc[c][lang]


def _diffs(nd, ex, setting, hyp, lang, estimand="dropout"):
    """Per-query values on L's jointly answered queries for H6a / H6b.

    estimand "dropout": 1 if the answered query loses every relevant passage from its top 10, else 0;
    estimand "delta": ΔnDCG@10 against exact search."""
    pair = ex[["en", lang]].dropna()
    s = pair.index[(pair["en"] > 0) & (pair[lang] > 0)]
    alt = "en" if hyp == "h6a" else "pool"
    spec = {"lo": ("own", lang), "la": (alt, lang), "eo": ("own", "en"), "ea": (alt, "en")}
    cols = {k: _cfg(nd, setting, src, l) for k, (src, l) in spec.items()}
    if any(v is None for v in cols.values()):
        return None
    j = pd.DataFrame({k: v.reindex(s) for k, v in cols.items()}).dropna()
    val = {}
    for k, (_, l) in spec.items():
        v = j[k].values
        val[k] = (v == 0).astype(float) if estimand == "dropout" else v - ex.loc[j.index, l].values
    d = val["la"] - val["lo"]
    if hyp == "h6b":
        d = d - (val["ea"] - val["eo"])
    return pd.DataFrame({"qid": j.index.values, "d": d, "alt_lang": val["la"], "own_lang": val["lo"]})


def per_language(pq: pd.DataFrame, estimand: str = "dropout") -> pd.DataFrame:
    rows = []
    for (model, tier, half), g in pq.groupby(["model", "tier", "half"]):
        nd = _wide(g)
        if "flat_f32" not in nd.index.get_level_values(0):
            continue
        ex = nd.loc["flat_f32"]
        fam, expl = settings_for(nd.index.get_level_values(0).unique())
        for hyp in ("h6a", "h6b"):
            for s in fam + expl:
                for lang in [l for l in INDIC if l in ex.columns]:
                    o = _diffs(nd, ex, s, hyp, lang, estimand)
                    if o is None or o.empty:
                        continue
                    m, lo, hi, p = _ci(o.d.values)
                    rows.append({"model": model, "tier": tier, "half": half, "hyp": hyp, "estimand": estimand,
                                 "setting": s, "lang": lang, "in_family": s in fam and (model, tier) == PRIMARY,
                                 "n": len(o), "own": float(o.own_lang.mean()), "alt": float(o.alt_lang.mean()),
                                 "diff": m, "lo95": lo, "hi95": hi, "p": p})
        _stats._IDX.clear()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"] = np.nan
    for _, idx in df[df.in_family].groupby(["model", "tier", "half", "hyp", "estimand"]).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"].fillna(1.0)).values
    return df


def pooled(pq: pd.DataFrame, estimand: str = "dropout") -> pd.DataFrame:
    rows = []
    for (model, tier, half), g in pq.groupby(["model", "tier", "half"]):
        nd = _wide(g)
        if "flat_f32" not in nd.index.get_level_values(0):
            continue
        ex = nd.loc["flat_f32"]
        fam, expl = settings_for(nd.index.get_level_values(0).unique())
        for hyp in ("h6a", "h6b"):
            for s in fam + expl:
                parts = [o for lang in INDIC if lang in ex.columns
                         if (o := _diffs(nd, ex, s, hyp, lang, estimand)) is not None and not o.empty]
                if not parts:
                    continue
                o = pd.concat(parts, ignore_index=True)
                per_q = o.groupby("qid").agg(s=("d", "sum"), k=("d", "size"))
                idx = boot_idx(len(per_q))
                bm = per_q["s"].values[idx].sum(1) / per_q["k"].values[idx].sum(1)
                lo, hi = np.percentile(bm, [2.5, 97.5])
                rows.append({"model": model, "tier": tier, "half": half, "hyp": hyp, "estimand": estimand,
                             "setting": s, "in_family": s in fam and (model, tier) == PRIMARY,
                             "pairs": len(o), "queries": len(per_q), "own": float(o.own_lang.mean()),
                             "alt": float(o.alt_lang.mean()), "diff": float(o.d.mean()),
                             "lo95": float(lo), "hi95": float(hi)})
        _stats._IDX.clear()
    return pd.DataFrame(rows)


def english_pool(pq: pd.DataFrame) -> pd.DataFrame:
    """Exploratory: English's own drop-out (its answered queries) under the pooled vs its own codec."""
    rows = []
    for (model, tier, half), g in pq[pq.lang == "en"].groupby(["model", "tier", "half"]):
        nd = _wide(g)
        if "flat_f32" not in nd.index.get_level_values(0):
            continue
        ex = nd.loc["flat_f32"]["en"]
        ans = ex.index[ex > 0]
        fam, expl = settings_for(nd.index.get_level_values(0).unique())
        for s in fam + expl:
            a, b = _cfg(nd, s, "own", "en"), _cfg(nd, s, "pool", "en")
            if a is None or b is None:
                continue
            d = (b.reindex(ans) == 0).astype(float).values - (a.reindex(ans) == 0).astype(float).values
            m, lo, hi, p = _ci(d)
            rows.append({"model": model, "tier": tier, "half": half, "setting": s, "n": len(ans),
                         "own": float((a.reindex(ans) == 0).mean()), "pool": float((b.reindex(ans) == 0).mean()),
                         "diff": m, "lo95": lo, "hi95": hi, "p": p})
        _stats._IDX.clear()
    return pd.DataFrame(rows)


def ndis_table(configs: pd.DataFrame) -> pd.DataFrame:
    """IVF vectors scanned per query, per source, relative to the language's own codec."""
    c = configs[configs.config.str.startswith("ivf_") & configs.config.str.contains("__")].copy()
    if c.empty or "ndis_per_query" not in c:
        return pd.DataFrame()
    sp = c.config.map(split_config)
    c["setting"], c["source"] = sp.str[0], sp.str[1]
    w = c.pivot_table(index=["model", "tier", "lang", "setting"], columns="source", values="ndis_per_query").reset_index()
    for s in ("en", "pool"):
        if s in w and "own" in w:
            w[f"{s}_over_own"] = w[s] / w["own"]
    return w


def decision(pool: pd.DataFrame) -> pd.DataFrame:
    p = pool[(pool.in_family) & (pool.estimand == "dropout")]
    rows = []
    for (hyp, s), g in p.groupby(["hyp", "setting"]):
        b, a = g[g.half == "B"], g[g.half == "A"]
        if b.empty or a.empty:
            continue
        b, a = b.iloc[0], a.iloc[0]
        if hyp == "h6a":
            holds = bool(b.lo95 > 0 and a["diff"] > 0)
        else:
            holds = bool((b.lo95 > 0 or b.hi95 < 0) and np.sign(a["diff"]) == np.sign(b["diff"]) and a["diff"] != 0)
        rows.append({"hyp": hyp, "setting": s, "diff_B": b["diff"], "lo95_B": b.lo95, "hi95_B": b.hi95,
                     "diff_A": a["diff"], "holds": holds})
    return pd.DataFrame(rows)


def _pts(x, signed=True):
    return "n/a" if pd.isna(x) else (f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}")


def summary(t: dict) -> str:
    L = ["# Batch 6: shared-index codecs (review B4)", "",
         "Generated by `python -m langgap.analysis.shared_codec`. Codecs trained on the language's own sample (own), "
         "on English (en) or on an equal mix of the six languages (pool), applied to each language's corpus. "
         "Points = percentage points of drop-out on jointly answered queries. Pre-declared 2 Nov 2026, 14:58 IST "
         "(module docstring).", ""]
    p = t["pooled"]
    for (model, tier), lab in (((PRIMARY), "BGE-M3, 950k (confirmatory)"), (("e5-base", "300k"), "mE5-base, 300k (exploratory)")):
        q = p[(p.model == model) & (p.tier == tier) & (p.estimand == "dropout")] if not p.empty else p
        if q.empty:
            continue
        L += [f"## {lab}: pooled over hi, bn, ta, te, ur", "",
              "| Setting | Half | H6a: en − own, Indian drop-out [95% CI] | H6b: change in excess, pool vs own [95% CI] |",
              "|---|---|---|---|"]
        for s in q.setting.unique():
            for h in ("B", "A"):
                a = q[(q.setting == s) & (q.half == h) & (q.hyp == "h6a")]
                b = q[(q.setting == s) & (q.half == h) & (q.hyp == "h6b")]
                fa = (f"{_pts(a.iloc[0].own, False)}%→{_pts(a.iloc[0].alt, False)}% ({_pts(a.iloc[0]['diff'])} "
                      f"[{_pts(a.iloc[0].lo95)}, {_pts(a.iloc[0].hi95)}])") if len(a) else "n/a"
                fb = f"{_pts(b.iloc[0]['diff'])} [{_pts(b.iloc[0].lo95)}, {_pts(b.iloc[0].hi95)}]" if len(b) else "n/a"
                star = "" if q[q.setting == s].in_family.any() or (model, tier) != PRIMARY else " (expl.)"
                L.append(f"| {label(s)}{star} | {h} | {fa} | {fb} |")
        L.append("")
    d = t["decision"]
    if not d.empty:
        L += ["## Reading rule (pre-declared)", ""]
        for _, r in d.iterrows():
            verdict = ("widens the gap" if r.holds else "no evidence the training language matters") if r.hyp == "h6a" \
                else ("changes the gap" if r.holds else "no evidence a pooled codec changes the gap")
            L.append(f"- {r.hyp.upper()}, {label(r.setting)}: {verdict} (B {_pts(r.diff_B)} [{_pts(r.lo95_B)}, "
                     f"{_pts(r.hi95_B)}], A {_pts(r.diff_A)})")
        L.append("")
    pl = t["per_lang"]
    if not pl.empty:
        f = pl[pl.in_family & (pl.estimand == "dropout")]
        for h in ("B", "A"):
            for hyp in ("h6a", "h6b"):
                g = f[(f.half == h) & (f.hyp == hyp)]
                if len(g):
                    L.append(f"- {hyp.upper()} half {h}: Holm-significant {int((g.p_holm < 0.05).sum())}/{len(g)}; "
                             f"positive {int((g['diff'] > 0).sum())}/{len(g)}")
        L.append("")
    nd = t["ndis"]
    if not nd.empty and "en_over_own" in nd:
        L += ["## IVF: vectors scanned per query, relative to the own codec (exploratory)", "",
              "| Model | Size | Language | Setting | en / own | pool / own |", "|---|---|---|---|---|---|"]
        for _, r in nd.iterrows():
            L.append(f"| {r.model} | {r.tier} | {NAMES.get(r.lang, r.lang)} | {label(r.setting)} | "
                     f"{r.get('en_over_own', np.nan):.2f} | {r.get('pool_over_own', np.nan):.2f} |")
        L.append("")
    return "\n".join(L)


def run(results: str, per_query: str, configs: str | None = None, log=print) -> dict:
    pq = _str(pd.read_parquet(per_query))
    pq = pq[pq.collection == "msmarco"]
    t = {"per_lang": per_language(pq), "pooled": pd.concat([pooled(pq), pooled(pq, "delta")], ignore_index=True),
         "english": english_pool(pq)}
    t["per_lang"] = pd.concat([t["per_lang"], per_language(pq, "delta")], ignore_index=True)
    t["decision"] = decision(t["pooled"]) if not t["pooled"].empty else pd.DataFrame()
    cf = Path(configs) if configs else Path(per_query).with_name("configs.csv")
    t["ndis"] = ndis_table(_str(pd.read_csv(cf))) if cf.exists() else pd.DataFrame()
    out = Path(results) / "shared_codec"
    out.mkdir(parents=True, exist_ok=True)
    for k, name in (("per_lang", "per_language"), ("pooled", "pooled"), ("english", "english_pool"),
                    ("decision", "decision"), ("ndis", "ndis")):
        t[k].to_csv(out / f"{name}.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(t), encoding="utf-8")
    log(f"shared_codec: {len(t['per_lang'])} per-language rows, {len(t['pooled'])} pooled rows -> {out}")
    return t


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    p.add_argument("--per-query", default="data/results/shared/per_query.parquet")
    p.add_argument("--configs", default=None)
    a = p.parse_args(argv)
    run(a.results, a.per_query, a.configs)


if __name__ == "__main__":
    main()
