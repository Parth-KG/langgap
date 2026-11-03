"""Statistics on per_query.parquet: per-language loss, language gap, matched-recall tuning, equivalence.

    python -m langgap.analysis.stats --results data/results

Writes, under --results:
    loss.csv        mean ΔnDCG@10 / ΔMRR@10 / ΔRecall@100 of every (unit, config) vs exact search in the
                    same unit, on the reporting half (MS MARCO half B; MIRACL: all queries), with 95%
                    paired bootstrap intervals and a TOST equivalence verdict at ±0.01 nDCG@10
    gap_rel.csv     relative loss gap: share of exact quality lost in a language minus in English
    gap.csv         language gap per (model, tier, config, language): Δ(lang) − Δ(English), paired by
                    query, 95% bootstrap interval, two-sided bootstrap p and Holm-adjusted p (family =
                    every config × language within one model and tier)
    matched.csv     HNSW/IVF settings tuned on half A to reach ANN-Recall@10 of 0.90 / 0.95 / 0.99,
                    reported on half B (search effort chosen per language on that language's half A)
    RESULTS.md      readable summary of the above

Bootstrap: 10,000 resamples of queries with one fixed index matrix (seed 13), so every statistic in
a unit is resampled the same way.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

B, SEED, MARGIN = 10_000, 13, 0.01
TARGETS = [0.90, 0.95, 0.99]
METRICS = {"ndcg10": "nDCG@10", "mrr10": "MRR@10", "r100": "Recall@100"}
LANG_ORDER = ["en", "hi", "bn", "ta", "te", "ur"]
NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "ur": "Urdu"}
_IDX: dict[int, np.ndarray] = {}


def boot_idx(n: int) -> np.ndarray:
    if n not in _IDX:
        _IDX[n] = np.random.default_rng(SEED).integers(0, n, size=(B, n), dtype=np.int32)
    return _IDX[n]


def boot(d: np.ndarray) -> dict:
    """Mean, 95% and 90% percentile intervals, two-sided bootstrap p for mean == 0."""
    d = np.asarray(d, dtype=np.float64)
    m = d[boot_idx(len(d))].mean(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean()) if d.any() else 1.0
    lo95, hi95, lo90, hi90 = np.percentile(m, [2.5, 97.5, 5, 95])
    return {"mean": float(d.mean()), "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90, "p": min(1.0, p)}


def holm(p: pd.Series) -> pd.Series:
    order = np.argsort(p.values)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p.values[i])
        adj[i] = min(1.0, run)
    return pd.Series(adj, index=p.index)


def reporting(df: pd.DataFrame) -> pd.DataFrame:
    """Half B for MS MARCO, every query for MIRACL."""
    return df[(df.half == "B") | (df.collection == "miracl")]


def deltas(pq: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per-query metric(config) − metric(flat_f32) in the same unit."""
    keys = ["model", "collection", "tier", "lang", "qid"]
    exact = pq[pq.config == "flat_f32"][keys + [metric]].rename(columns={metric: "exact"})
    d = pq.merge(exact, on=keys, how="inner")
    d["delta"] = d[metric] - d["exact"]
    return d


def loss_table(pq: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rep = reporting(pq)
    for metric in METRICS:
        d = deltas(rep, metric)
        for (model, coll, tier, lang, cfg), g in d.groupby(["model", "collection", "tier", "lang", "config"], observed=True):
            if cfg == "flat_f32":
                continue
            b = boot(g["delta"].values)
            rows.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "config": cfg, "metric": metric,
                         "exact": float(g["exact"].mean()), "setting": float(g[metric].mean()), "delta": b["mean"],
                         "lo95": b["lo95"], "hi95": b["hi95"], "p": b["p"], "n": len(g),
                         "equivalent": bool(-MARGIN < b["lo90"] and b["hi90"] < MARGIN) if metric == "ndcg10" else None})
    return pd.DataFrame(rows)


def gap_table(pq: pd.DataFrame, metric: str = "ndcg10") -> pd.DataFrame:
    d = deltas(reporting(pq[pq.collection == "msmarco"]), metric)
    rows = []
    for (model, tier, cfg), g in d.groupby(["model", "tier", "config"], observed=True):
        if cfg == "flat_f32":
            continue
        w = g.pivot_table(index="qid", columns="lang", values="delta", observed=True)
        if "en" not in w:
            continue
        for lang in [l for l in LANG_ORDER if l in w and l != "en"]:
            pair = w[["en", lang]].dropna()
            b = boot((pair[lang] - pair["en"]).values)
            rows.append({"model": model, "tier": tier, "config": cfg, "lang": lang, "metric": metric,
                         "delta_en": float(pair["en"].mean()), "delta_lang": float(pair[lang].mean()),
                         "gap": b["mean"], "lo95": b["lo95"], "hi95": b["hi95"], "p": b["p"], "n": len(pair)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby(["model", "tier"], group_keys=False)["p"].apply(holm)
    return out


def rel_gap_table(pq: pd.DataFrame, metric: str = "ndcg10") -> pd.DataFrame:
    """Relative loss gap: (setting/exact − 1) in a language minus the same in English, paired by query.

    Absolute Δ is bounded by how much quality a language has to lose; the relative loss asks what share
    of its own exact-search quality each language gives up. Bootstrap resamples queries jointly."""
    rep = reporting(pq[pq.collection == "msmarco"])
    keys = ["model", "tier", "lang", "qid"]
    exact = rep[rep.config == "flat_f32"][keys + [metric]].rename(columns={metric: "exact"})
    d = rep.merge(exact, on=keys)
    rows = []
    for (model, tier, cfg), g in d.groupby(["model", "tier", "config"], observed=True):
        if cfg == "flat_f32":
            continue
        s = g.pivot_table(index="qid", columns="lang", values=metric, observed=True)
        e = g.pivot_table(index="qid", columns="lang", values="exact", observed=True)
        if "en" not in s:
            continue
        for lang in [l for l in LANG_ORDER if l in s and l != "en"]:
            ok = s[["en", lang]].dropna().index
            se, sl = s.loc[ok, "en"].values, s.loc[ok, lang].values
            ee, el = e.loc[ok, "en"].values, e.loc[ok, lang].values
            idx = boot_idx(len(ok))
            rel = lambda a, b: a.mean(-1) / b.mean(-1) - 1
            bs = rel(sl[idx], el[idx]) - rel(se[idx], ee[idx])
            point = (sl.mean() / el.mean() - 1) - (se.mean() / ee.mean() - 1)
            p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({"model": model, "tier": tier, "config": cfg, "lang": lang,
                         "rel_en": se.mean() / ee.mean() - 1, "rel_lang": sl.mean() / el.mean() - 1,
                         "rel_gap": point, "lo95": lo, "hi95": hi, "p": min(1.0, p), "n": len(ok)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby(["model", "tier"], group_keys=False)["p"].apply(holm)
    return out


_FAM = re.compile(r"^(hnsw32_f32|hnsw32_sq8|ivf_f32|ivf_sq8|ivf_pq\d+)_(ef|np)(\d+)$")


def matched_table(pq: pd.DataFrame, cfg: pd.DataFrame) -> pd.DataFrame:
    ms = pq[pq.collection == "msmarco"]
    means = ms.groupby(["model", "tier", "lang", "config", "half"], observed=True)[["ann_r10", "ndcg10", "mrr10", "r100"]].mean().reset_index()
    exact_b = means[(means.config == "flat_f32") & (means.half == "B")].set_index(["model", "tier", "lang"])["ndcg10"]
    meta = cfg[cfg.collection == "msmarco"].set_index(["model", "tier", "lang", "config"])
    rows = []
    for (model, tier, lang), g in means.groupby(["model", "tier", "lang"]):
        fams: dict[str, list[tuple[int, str]]] = {}
        for c in g.config.unique():
            m = _FAM.match(c)
            if m:
                fams.setdefault(m.group(1), []).append((int(m.group(3)), c))
        for fam, opts in fams.items():
            opts.sort()
            a = g[g.half == "A"].set_index("config")
            bh = g[g.half == "B"].set_index("config")
            for t in TARGETS:
                pick = next((c for _, c in opts if a.loc[c, "ann_r10"] >= t), None)
                row = {"model": model, "tier": tier, "lang": lang, "family": fam, "target": t, "config": pick}
                if pick is not None:
                    mt = meta.loc[(model, tier, lang, pick)]
                    row.update({"ann_r10_A": float(a.loc[pick, "ann_r10"]), "ann_r10_B": float(bh.loc[pick, "ann_r10"]),
                                "ndcg10_B": float(bh.loc[pick, "ndcg10"]),
                                "delta_ndcg10_B": float(bh.loc[pick, "ndcg10"] - exact_b.loc[(model, tier, lang)]),
                                "lat_ms_median": float(mt.get("lat_ms_median", np.nan)), "lat_ms_p95": float(mt.get("lat_ms_p95", np.nan)),
                                "index_mb": float(mt.get("index_bytes", np.nan)) / 2**20})
                rows.append(row)
    return pd.DataFrame(rows)


def report(loss: pd.DataFrame, gap: pd.DataFrame, matched: pd.DataFrame, cfg: pd.DataFrame, relg: pd.DataFrame | None = None) -> str:
    L = ["# Langgap results (generated by langgap.analysis.stats)", ""]
    L.append("Δ = setting − exact FP32 search in the same language and corpus, on the 1,000 reporting queries (half B); "
             "MIRACL uses all its queries. Brackets: 95% paired bootstrap interval. ✓ = equivalent to exact within ±0.01 nDCG@10 (TOST).")
    L.append("")
    nd = loss[(loss.metric == "ndcg10")]
    for (model, coll, tier), g in nd.groupby(["model", "collection", "tier"]):
        langs = [l for l in LANG_ORDER if l in set(g.lang)]
        ex = g.drop_duplicates("lang").set_index("lang")["exact"]
        L.append(f"## ΔnDCG@10, {model}, {coll}, {tier}")
        L.append("")
        L.append("| config | " + " | ".join(f"{NAMES[l]} (exact {ex[l]:.3f})" for l in langs) + " |")
        L.append("|---|" + "---|" * len(langs))
        for c in sorted(g.config.unique()):
            cells = []
            for l in langs:
                r = g[(g.config == c) & (g.lang == l)]
                if len(r):
                    r = r.iloc[0]
                    cells.append(f"{r.delta:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]{' ✓' if r.equivalent else ''}")
                else:
                    cells.append("")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append("")
    if len(gap):
        L.append("## Language gap in ΔnDCG@10 (language − English), Holm-adjusted p")
        L.append("")
        for (model, tier), g in gap.groupby(["model", "tier"]):
            langs = [l for l in LANG_ORDER if l in set(g.lang)]
            L.append(f"### {model}, {tier}")
            L.append("")
            L.append("| config | " + " | ".join(NAMES[l] for l in langs) + " |")
            L.append("|---|" + "---|" * len(langs))
            for c in sorted(g.config.unique()):
                cells = []
                for l in langs:
                    r = g[(g.config == c) & (g.lang == l)]
                    if len(r):
                        r = r.iloc[0]
                        star = " *" if r.p_holm < 0.05 else ""
                        cells.append(f"{r.gap:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]{star}")
                    else:
                        cells.append("")
                L.append(f"| {c} | " + " | ".join(cells) + " |")
            L.append("")
            L.append("\\* Holm-adjusted p < 0.05 within this model and corpus size.")
            L.append("")
    if relg is not None and len(relg):
        L.append("## Relative loss gap (share of exact nDCG@10 lost, language − English), Holm-adjusted p")
        L.append("")
        L.append("Negative = the language gives up a larger share of its own exact-search quality than English.")
        L.append("")
        for (model, tier), g in relg.groupby(["model", "tier"]):
            langs = [l for l in LANG_ORDER if l in set(g.lang)]
            L.append(f"### {model}, {tier}")
            L.append("")
            L.append("| config | English loss | " + " | ".join(NAMES[l] for l in langs) + " |")
            L.append("|---|---|" + "---|" * len(langs))
            for c in sorted(g.config.unique()):
                gg = g[g.config == c]
                cells = []
                for l in langs:
                    r = gg[gg.lang == l]
                    if len(r):
                        r = r.iloc[0]
                        cells.append(f"{100 * r.rel_gap:+.1f} pp [{100 * r.lo95:+.1f}, {100 * r.hi95:+.1f}]{' *' if r.p_holm < 0.05 else ''}")
                    else:
                        cells.append("")
                L.append(f"| {c} | {100 * gg.rel_en.iloc[0]:+.1f}% | " + " | ".join(cells) + " |")
            L.append("")
    if len(matched):
        L.append("## HNSW / IVF at matched ANN-Recall@10 (tuned on half A, reported on half B)")
        L.append("")
        try:
            L.append(matched.round(4).to_markdown(index=False))
        except ImportError:                      # tabulate not installed
            L.append("```\n" + matched.round(4).to_string(index=False) + "\n```")
        L.append("")
    return "\n".join(L)


def run(results: str, log=print, reuse: bool = False):
    res = Path(results)
    pq = pd.read_parquet(res / "per_query.parquet")
    for c in ("model", "collection", "tier", "lang", "config", "half"):
        pq[c] = pq[c].astype(str)
    cfg = pd.read_csv(res / "configs.csv")
    log(f"{len(pq):,} query rows, {cfg[['model', 'collection', 'tier', 'lang']].drop_duplicates().shape[0]} units")
    if reuse and (res / "loss.csv").exists() and (res / "gap.csv").exists():
        loss, gap = pd.read_csv(res / "loss.csv"), pd.read_csv(res / "gap.csv")
    else:
        loss = loss_table(pq)
        loss.to_csv(res / "loss.csv", index=False)
        gap = gap_table(pq)
        gap.to_csv(res / "gap.csv", index=False)
    if reuse and (res / "gap_rel.csv").exists():
        relg = pd.read_csv(res / "gap_rel.csv")
    else:
        relg = rel_gap_table(pq)
        relg.to_csv(res / "gap_rel.csv", index=False)
    matched = matched_table(pq, cfg)
    matched.to_csv(res / "matched.csv", index=False)
    (res / "RESULTS.md").write_text(report(loss, gap, matched, cfg, relg), encoding="utf-8")
    log(f"wrote loss.csv ({len(loss)}), gap.csv ({len(gap)}), gap_rel.csv ({len(relg)}), matched.csv ({len(matched)}), RESULTS.md")
    return loss, gap, matched


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    p.add_argument("--reuse", action="store_true", help="reuse loss.csv and gap.csv if present")
    a = p.parse_args(argv)
    run(a.results, reuse=a.reuse)


if __name__ == "__main__":
    main()
