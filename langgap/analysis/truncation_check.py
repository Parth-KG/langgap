"""Truncation robustness: do the conclusions change when passages over 512 tokens are encoded in full?

    python -m langgap.analysis.score --runs data/results/trunc_1.zip data/results/trunc_2.zip \
        --ids data/results/ids --out data/results/trunc
    python -m langgap.analysis.truncation_check --results data/results

notebooks/truncation.ipynb re-encoded every BGE-M3 passage longer than 512 tokens at up to 8,192 tokens and
reran 12 settings on the full corpora (MSMARCO-XI, six languages; MIRACL hi/bn/te). This compares those
runs ("patched") with the main runs ("original") on the same queries.

Writes under {results}/trunc/:
    patched.csv        passages re-encoded per vector set
    loss_compare.csv   per setting and language: exact nDCG@10 and ΔnDCG@10 (reporting half), original vs
                       patched, and the paired change in Δ with a 95% bootstrap interval
    gap_compare.csv    the all-query language gap Δ(L) − Δ(en) on MSMARCO-XI, original vs patched
    joint_compare.csv  jointly answered drop-out difference (L − en), original vs patched
    rule_compare.csv   one-sided 95% lower bound (1-point rule) per setting, original vs patched
    SUMMARY.md
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import conditional as C
from .stats import boot_idx

INDIC = ["hi", "bn", "ta", "te", "ur"]


def _load(path: Path) -> pd.DataFrame:
    return C._str(pd.read_parquet(path))


def _rep(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df.half == "B") | (df.collection == "miracl")]


def patched_table(zips: list[Path]) -> pd.DataFrame:
    rows = []
    for zp in zips:
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if n.endswith("/patched.json"):
                d = json.loads(z.read(n))
                rows.append({"collection": d["collection"], "lang": d["lang"], "passages": d["n"], "patched": d["patched"],
                             "share": d["share"], "max_tokens": d["max_tokens"], "mean_cos_old_new": d["mean_cos_old_new"]})
    return pd.DataFrame(rows)


def loss_compare(orig: pd.DataFrame, pat: pd.DataFrame) -> pd.DataFrame:
    keys = ["collection", "lang", "qid"]
    rows = []
    o = _rep(orig[(orig.model == "bge-m3") & (orig.tier == "full")])
    p = _rep(pat)
    for (coll, lang), pg in p.groupby(["collection", "lang"]):
        og = o[(o.collection == coll) & (o.lang == lang)]
        ow = og.pivot_table(index="qid", columns="config", values="ndcg10")
        pw = pg.pivot_table(index="qid", columns="config", values="ndcg10")
        q = ow.index.intersection(pw.index)
        ow, pw = ow.loc[q], pw.loc[q]
        for c in [c for c in pw.columns if c != "flat_f32"]:
            do = (ow[c] - ow["flat_f32"]).values
            dp = (pw[c] - pw["flat_f32"]).values
            x = dp - do
            bm = x[boot_idx(len(x))].mean(1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            rows.append({"collection": coll, "lang": lang, "config": c, "n": len(q),
                         "exact_orig": float(ow["flat_f32"].mean()), "exact_patched": float(pw["flat_f32"].mean()),
                         "delta_orig": float(do.mean()), "delta_patched": float(dp.mean()),
                         "change": float(x.mean()), "change_lo95": float(lo), "change_hi95": float(hi)})
    return pd.DataFrame(rows)


def gap_compare(orig: pd.DataFrame, pat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, df in (("original", orig[(orig.model == "bge-m3") & (orig.tier == "full")]), ("patched", pat)):
        g = df[(df.collection == "msmarco") & (df.half == "B")]
        w = g.pivot_table(index=["config", "qid"], columns="lang", values="ndcg10")
        ex = w.loc["flat_f32"]
        for c in [c for c in w.index.get_level_values(0).unique() if c != "flat_f32"]:
            d = w.loc[c] - ex
            for lang in [l for l in INDIC if l in d.columns and "en" in d.columns]:
                x = (d[lang] - d["en"]).dropna().values
                bm = x[boot_idx(len(x))].mean(1)
                lo, hi = np.percentile(bm, [2.5, 97.5])
                rows.append({"version": name, "config": c, "lang": lang, "gap": float(x.mean()), "lo95": lo, "hi95": hi})
    t = pd.DataFrame(rows)
    return t.pivot_table(index=["config", "lang"], columns="version", values=["gap", "lo95", "hi95"]).reset_index()


def joint_compare(orig: pd.DataFrame, pat: pd.DataFrame) -> pd.DataFrame:
    jo, _ = C.joint_and_rank1(orig[(orig.model == "bge-m3") & (orig.tier == "full") & orig.config.isin(set(pat.config))])
    jp, _ = C.joint_and_rank1(pat)
    cols = ["config", "lang", "half", "n", "dropout_en", "dropout_lang", "dropout_diff", "dropout_lo95", "dropout_hi95"]
    return jo[cols].merge(jp[cols], on=["config", "lang", "half"], suffixes=("_orig", "_patched"))


def safe_recheck(orig: pd.DataFrame, pat: pd.DataFrame) -> pd.DataFrame:
    """One-sided 95% lower bound of ΔnDCG@10 (the paper's 1-point rule), original vs patched, rerun settings."""
    rows = []
    for name, df in (("original", orig[(orig.model == "bge-m3") & (orig.tier == "full")]), ("patched", pat)):
        for (coll, lang), g in _rep(df).groupby(["collection", "lang"]):
            w = g.pivot_table(index="qid", columns="config", values="ndcg10")
            for c in [c for c in set(pat.config) if c != "flat_f32" and c in w.columns]:
                x = (w[c] - w["flat_f32"]).values
                lo = float(np.percentile(x[boot_idx(len(x))].mean(1), 5))
                rows.append({"version": name, "collection": coll, "lang": lang, "config": c, "lo": lo, "passes": lo >= -0.01})
    t = pd.DataFrame(rows)
    return t.pivot_table(index=["collection", "lang", "config"], columns="version", values=["lo", "passes"], aggfunc="first").reset_index()


def summary(pt: pd.DataFrame, lc: pd.DataFrame, gc: pd.DataFrame, jc: pd.DataFrame, sr: pd.DataFrame | None = None) -> str:
    L = ["# Truncation robustness (BGE-M3, full corpora)", "",
         "Passages longer than 512 tokens re-encoded at up to 8,192 tokens; 12 settings rerun. Points = nDCG@10 × 100. "
         "Reporting half B for MSMARCO-XI, all queries for MIRACL.", "",
         "## 1. Passages re-encoded", "", "| Collection | Language | Re-encoded | Share | Longest (tokens) | Mean cosine old/new |",
         "|---|---|---|---|---|---|"]
    for r in pt.sort_values(["collection", "share"], ascending=[True, False]).itertuples():
        L.append(f"| {r.collection} | {r.lang} | {r.patched:,} | {r.share * 100:.2f}% | {r.max_tokens:,} | {r.mean_cos_old_new:.3f} |")
    ex = lc.groupby(["collection", "lang"])[["exact_orig", "exact_patched"]].first()
    L += ["", "## 2. Exact-search quality", "", "| Collection | Language | Original | Patched | Change (points) |", "|---|---|---|---|---|"]
    for (c, l), r in ex.iterrows():
        L.append(f"| {c} | {l} | {r.exact_orig:.3f} | {r.exact_patched:.3f} | {(r.exact_patched - r.exact_orig) * 100:+.2f} |")
    big = lc.loc[lc.change.abs().idxmax()]
    sig = lc[(lc.change_lo95 > 0) | (lc.change_hi95 < 0)]
    L += ["", "## 3. Loss under compression: original vs patched", "",
          f"- Largest change in any setting's ΔnDCG@10: {big.change * 100:+.2f} points ({big.collection} {big.lang} {big.config}).",
          f"- Settings × languages whose change has a 95% CI excluding zero: {len(sig)} of {len(lc)}."]
    if len(sig):
        L.append("  " + "; ".join(f"{r.collection} {r.lang} {r.config} {r.change * 100:+.2f}" for r in sig.itertuples()))
    gg = gc.copy()
    gg.columns = ["_".join([c for c in col if c]) if isinstance(col, tuple) else col for col in gg.columns]
    gg = gg.dropna(subset=["gap_patched", "gap_original"])        # only settings rerun with patched vectors
    gg["shift"] = gg["gap_patched"] - gg["gap_original"]
    sig_o = (gg.lo95_original > 0) | (gg.hi95_original < 0)
    sig_p = (gg.lo95_patched > 0) | (gg.hi95_patched < 0)
    flip = gg[sig_o != sig_p]
    L += ["", "## 4. Language gap (all queries, MSMARCO-XI half B)", "",
          f"- Largest shift in any gap: {gg['shift'].abs().max() * 100:.2f} points; mean absolute shift {gg['shift'].abs().mean() * 100:.2f}.",
          f"- Gaps whose significance (95% CI excluding zero) changes: {len(flip)} of {len(gg)}"
          + (": " + "; ".join(f"{r.config} {r.lang} {r.gap_original * 100:+.1f} → {r.gap_patched * 100:+.1f}" for r in flip.itertuples()) if len(flip) else "") + ".",
          "- PQ codebooks (and k-means inside them) are retrained on the patched vectors, so part of any PQ change is "
          "codebook-training variance rather than truncation."]
    jb = jc[jc.half == "B"].copy()
    jb["shift"] = jb.dropout_diff_patched - jb.dropout_diff_orig
    L += ["", "## 5. Jointly answered drop-out difference (L − en), half B", "",
          "| Setting | Language | Original | Patched |", "|---|---|---|---|"]
    for r in jb.sort_values(["config", "lang"]).itertuples():
        if r.config.endswith("rr10"):
            continue
        L.append(f"| {r.config} | {r.lang} | {r.dropout_diff_orig * 100:+.1f} [{r.dropout_lo95_orig * 100:+.1f}, {r.dropout_hi95_orig * 100:+.1f}] | "
                 f"{r.dropout_diff_patched * 100:+.1f} [{r.dropout_lo95_patched * 100:+.1f}, {r.dropout_hi95_patched * 100:+.1f}] |")
    L += ["", f"Largest shift: {jb['shift'].abs().max() * 100:.1f} points.", ""]
    if sr is not None:
        s2 = sr.copy()
        s2.columns = ["_".join([c for c in col if c]) if isinstance(col, tuple) else col for col in s2.columns]
        ch = s2[s2.passes_original != s2.passes_patched]
        L += ["## 6. The 1-point rule (one-sided 95% bound), original vs patched", "",
              f"Pass/fail changes in {len(ch)} of {len(s2)} setting × language cells:"]
        L += [f"- {r.collection} {r.lang} {r.config}: bound {r.lo_original * 100:+.2f} → {r.lo_patched * 100:+.2f} "
              f"({'pass' if r.passes_original else 'fail'} → {'pass' if r.passes_patched else 'fail'})" for r in ch.itertuples()]
        L += ["", "HNSW graphs and PQ codebooks are rebuilt from the patched vectors, so a change at the floor can come from "
              "index-build variance as much as from truncation.", ""]
    return "\n".join(L)


def run(results: str, log=print):
    res = Path(results)
    out = res / "trunc"
    orig, pat = _load(res / "per_query.parquet"), _load(out / "per_query.parquet")
    pt = patched_table([p for p in sorted(res.glob("trunc_*.zip"))])
    lc, gc, jc = loss_compare(orig, pat), gap_compare(orig, pat), joint_compare(orig, pat)
    sr = safe_recheck(orig, pat)
    sr.to_csv(out / "rule_compare.csv", index=False)
    pt.to_csv(out / "patched.csv", index=False)
    lc.to_csv(out / "loss_compare.csv", index=False)
    gc.to_csv(out / "gap_compare.csv", index=False)
    jc.to_csv(out / "joint_compare.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(pt, lc, gc, jc, sr), encoding="utf-8")
    log(f"truncation check -> {out}")
    return pt, lc, gc, jc


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    run(p.parse_args(argv).results)


if __name__ == "__main__":
    main()
