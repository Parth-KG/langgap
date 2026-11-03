"""Is the per-answer excess a translation artifact? (review item M5, batch 5a)

    python -m langgap.analysis.translation --results data/results --qe data/results/qe \
        --qrels data/processed/msmarco_xi/qrels.tsv [--handcheck docs/Langgap_translation_handcheck.xlsx]

Inputs: the translation-quality scores from ``notebooks/translation_qe.ipynb`` (``qe/queries.parquet``,
``qe/passages.parquet``: LaBSE cosine between each English test query / relevant passage and its translation), the
main runs' ``per_query.parquet`` and, for the 300k encoders, ``batch4/per_query.parquet``.

Translation quality of a (query, language) pair: the mean of two within-language percentile ranks, that of the query's
LaBSE cosine and that of the mean cosine of its relevant passages. Terciles are formed within each language over the
2,000 test queries (both halves together).

PRE-DECLARED ANALYSIS (fixed on 1 Nov 2026, 15:55 IST, before any translation score existed: the scoring notebook had
not been run).

H5a (confirmatory). BGE-M3 at 950k, MSMARCO-XI. Within the TOP tercile of translation quality (per language), the
    jointly answered drop-out difference (language minus English) for the M1 family {binary, PQ d/16, RaBitQ 1-bit,
    binary + re-rank, HNSW-FP32 ef128, IVF-FP32 np128} x {hi, bn, ta, te, ur}; paired t-test, Holm within half
    (30 tests). Half B confirmatory, half A replication. Prediction: positive for binary, PQ, RaBitQ 1-bit and IVF, as
    in the full sample, i.e. the excess is not explained by translation noise. Binary + re-rank is lossless for
    BGE-M3, and HNSW ef128 is noisy, so no prediction for those two.
H5b (secondary, no directional prediction). Top-tercile minus bottom-tercile excess, per setting and language and
    pooled over the five languages (query-level bootstrap within each stratum, independently). If translation noise
    drove the excess, it would be smaller in the top tercile.
AMENDMENT (fixed on 1 Nov 2026, 16:05 IST, still before any score existed; the hand-check has no raters, so a second,
human-trained measure replaces it). A second score, CometKiwi (Unbabel/wmt22-cometkiwi-da: reference-free quality
estimation trained on human direct-assessment ratings), is computed for the same pairs.
H5a-K (robustness, same family, same Holm). H5a with the top tercile defined by CometKiwi instead of LaBSE.
Decision rule, fixed now: the paper says the excess "is not explained by translation quality" only if, under BOTH
    measures, the pooled top-tercile excess is positive with a 95% interval above zero on half B for each of binary,
    PQ, RaBitQ 1-bit and IVF, and replicates in sign on half A; otherwise it reports which part fails.
Agreement (descriptive). Spearman between LaBSE and CometKiwi per language, for queries and for passages, and the
    overlap of their top terciles.
Descriptive. The score distributions per language; the same top-tercile analysis on the 300k encoders (BGE-M3,
    e5-base, e5-large, Qwen3) and on Assamese/Odia when scored; Spearman between each similarity and per-query
    drop-out; and the validation of LaBSE similarity against the hand-check adequacy ratings once the raters have
    filled the sheet. Caveat stated up front: LaBSE cosine is a proxy for adequacy that also tracks length and topic,
    and the top tercile may also hold easier queries, so the answered share is reported per stratum.

Writes under {results}/translation/: scores.csv (per query x language), strata.csv (answered share per stratum),
h5a_joint.csv, h5a_pooled.csv, h5b.csv, encoders_top.csv, correlation.csv, handcheck.csv (when available), SUMMARY.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from . import conditional as C
from . import stats as _stats

INDIC = C.INDIC
EXTRA = ["as", "or"]
NAMES = {**_stats.NAMES, "as": "Assamese", "or": "Odia"}
SET_LABEL = {"flat_bin": "binary", "flat_pq": "PQ d/16", "flat_rabitq1": "RaBitQ 1-bit", "flat_bin_rr10": "binary + re-rank",
             "hnsw32_f32_ef128": "HNSW ef128", "ivf_f32_np128": "IVF np128"}
B_BOOT, SEED = 10_000, 13


def setting_of(c: str):
    import re
    return "flat_pq" if re.fullmatch(r"flat_pq\d+", c) else (c if c in SET_LABEL else None)


# ------------------------------------------------------------------ scores and strata
def read_qrels(path) -> dict[str, set[str]]:
    rel: dict[str, set[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[3].strip() not in ("", "0"):
            rel.setdefault(p[0], set()).add(p[2])
    return rel


def _measure(qe: Path, measure: str) -> tuple[pd.DataFrame, pd.Series]:
    """Query scores (qid, lang, cos) and passage scores indexed by (pid, lang), for LaBSE or CometKiwi.
    (Both are called ``cos`` downstream; for CometKiwi the value is its 0-1 quality score.)"""
    if measure == "labse":
        return pd.read_parquet(qe / "queries.parquet"), pd.read_parquet(qe / "passages.parquet").set_index(["pid", "lang"]).cos
    c = pd.read_parquet(qe / "comet.parquet").rename(columns={"comet": "cos"})
    q = c[c.kind == "query"].rename(columns={"id": "qid"})[["qid", "lang", "cos"]]
    p = c[c.kind == "passage"].rename(columns={"id": "pid"}).set_index(["pid", "lang"]).cos
    return q, p


def scores(qe: Path, rel: dict[str, set[str]], measure: str = "labse") -> pd.DataFrame:
    """Per (query, language): query score, mean relevant-passage score, combined rank and tercile."""
    q, p = _measure(qe, measure)
    rows = []
    for (qid, lang), qc in q.set_index(["qid", "lang"]).cos.items():
        ps = [p.get((x, lang), np.nan) for x in rel.get(qid, ())]
        ps = [x for x in ps if np.isfinite(x)]
        rows.append({"qid": qid, "lang": lang, "q_cos": float(qc), "p_cos": float(np.mean(ps)) if ps else np.nan})
    s = pd.DataFrame(rows).dropna(subset=["p_cos"])
    s["q_rank"] = s.groupby("lang").q_cos.rank(pct=True)
    s["p_rank"] = s.groupby("lang").p_cos.rank(pct=True)
    s["combined"] = (s.q_rank + s.p_rank) / 2
    lo = s.groupby("lang").combined.transform(lambda x: x.quantile(1 / 3))
    hi = s.groupby("lang").combined.transform(lambda x: x.quantile(2 / 3))
    s["tercile"] = np.where(s.combined >= hi, "top", np.where(s.combined <= lo, "bottom", "middle"))
    return s


def restrict(pq_: pd.DataFrame, s: pd.DataFrame, tercile: str) -> pd.DataFrame:
    """Keep English rows for every query and, per other language, only queries in that language's tercile."""
    keep = set(map(tuple, s.loc[s.tercile == tercile, ["qid", "lang"]].values))
    other = pq_.lang != "en"
    mask = ~other | pd.Series([(q, l) in keep for q, l in zip(pq_.qid, pq_.lang)], index=pq_.index)
    return pq_[mask]


def _family(pq_: pd.DataFrame) -> pd.DataFrame:
    return pq_[(pq_.config == "flat_f32") | pq_.config.map(lambda c: setting_of(c) is not None).astype(bool)]


def strata_table(pq_: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    ex = pq_[pq_.config == "flat_f32"].merge(s[["qid", "lang", "tercile"]], on=["qid", "lang"])
    return (ex.groupby(["model", "tier", "half", "lang", "tercile"])
              .agg(n=("qid", "size"), exact_ndcg10=("ndcg10", "mean"), answered=("ndcg10", lambda x: float((x > 0).mean())))
              .reset_index())


# ------------------------------------------------------------------ H5a / H5b
def top_joint(pq_: pd.DataFrame, s: pd.DataFrame, langs=INDIC) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = _family(restrict(pq_, s, "top"))
    joint, _ = C.joint_and_rank1(sub, langs=langs)
    _stats._IDX.clear()
    pooled = C.pooled(sub, langs)
    _stats._IDX.clear()
    return joint, pooled[pooled.estimand == "dropout"].reset_index(drop=True)


def _per_query_excess(pq_: pd.DataFrame, s: pd.DataFrame, tercile: str, lang: str, config: str, half: str) -> pd.Series:
    """Per jointly answered query in this stratum: drop(L) - drop(en)."""
    sub = restrict(pq_[(pq_.half == half) & pq_.config.isin(["flat_f32", config]) & pq_.lang.isin(["en", lang])], s, tercile)
    w = sub.pivot_table(index=["config", "qid"], columns="lang", values="ndcg10", observed=True)
    if lang not in w.columns or "en" not in w.columns:
        return pd.Series(dtype=float)
    ex, cm = w.loc["flat_f32"], w.loc[config]
    pair = ex[["en", lang]].dropna()
    j = pair.index[(pair.en > 0) & (pair[lang] > 0)]
    c = cm.reindex(j)
    ok = c.en.notna() & c[lang].notna()
    return ((c[lang][ok] == 0).astype(float) - (c.en[ok] == 0).astype(float))


def h5b(pq_: pd.DataFrame, s: pd.DataFrame, langs=INDIC) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    configs = sorted({c for c in pq_.config.unique() if setting_of(c)}, key=str)
    fam = set(C.family_for(configs))
    for half in sorted(set(pq_.half) - {"all"}):
        for c in [c for c in configs if c in fam]:
            pooled_t, pooled_b = [], []
            for lang in langs:
                t = _per_query_excess(pq_, s, "top", lang, c, half)
                b = _per_query_excess(pq_, s, "bottom", lang, c, half)
                if len(t) == 0 or len(b) == 0:
                    continue
                pooled_t.append(t.rename(lang)), pooled_b.append(b.rename(lang))
                bt = t.values[rng.integers(0, len(t), (B_BOOT, len(t)))].mean(1)
                bb = b.values[rng.integers(0, len(b), (B_BOOT, len(b)))].mean(1)
                d = bt - bb
                rows.append({"half": half, "config": c, "setting": setting_of(c), "lang": lang, "n_top": len(t), "n_bottom": len(b),
                             "excess_top": float(t.mean()), "excess_bottom": float(b.mean()),
                             "top_minus_bottom": float(t.mean() - b.mean()),
                             "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5))})
            if pooled_t:
                T = pd.concat(pooled_t).groupby(level=0).agg(["sum", "size"])
                Bq = pd.concat(pooled_b).groupby(level=0).agg(["sum", "size"])

                def cl(df):
                    i = rng.integers(0, len(df), (B_BOOT, len(df)))
                    return df["sum"].values[i].sum(1) / df["size"].values[i].sum(1)
                d = cl(T) - cl(Bq)
                mt, mb = T["sum"].sum() / T["size"].sum(), Bq["sum"].sum() / Bq["size"].sum()
                rows.append({"half": half, "config": c, "setting": setting_of(c), "lang": "pooled", "n_top": int(T["size"].sum()),
                             "n_bottom": int(Bq["size"].sum()), "excess_top": float(mt), "excess_bottom": float(mb),
                             "top_minus_bottom": float(mt - mb), "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5))})
    return pd.DataFrame(rows)


def correlation(pq_: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """Spearman between each similarity and the per-query drop-out indicator (answered queries, per language)."""
    rows = []
    ex = pq_[pq_.config == "flat_f32"][["model", "tier", "lang", "qid", "half", "ndcg10"]].rename(columns={"ndcg10": "exact"})
    for c in [c for c in pq_.config.unique() if setting_of(c) and c != "flat_f32"]:
        d = pq_[pq_.config == c].merge(ex, on=["model", "tier", "lang", "qid", "half"]).merge(s, on=["qid", "lang"])
        d = d[d.exact > 0]
        d["drop"] = (d.ndcg10 == 0).astype(float)
        for (model, tier, lang), g in d.groupby(["model", "tier", "lang"]):
            if g["drop"].std() == 0:
                continue
            for k in ("q_cos", "p_cos", "combined"):
                rows.append({"model": model, "tier": tier, "config": c, "lang": lang, "measure": k, "n": len(g),
                             "spearman": float(sst.spearmanr(g[k], g["drop"])[0])})
    return pd.DataFrame(rows)


def agreement(qe: Path, s_l: pd.DataFrame, s_k: pd.DataFrame) -> pd.DataFrame:
    """LaBSE vs CometKiwi per language: Spearman for queries and passages, and the overlap of the top terciles."""
    ql, pl = _measure(qe, "labse")
    qk, pk = _measure(qe, "comet")
    rows = []
    q = ql.merge(qk, on=["qid", "lang"], suffixes=("_l", "_k"))
    p = pl.rename("l").to_frame().join(pk.rename("k"), how="inner").reset_index()
    tl = set(map(tuple, s_l.loc[s_l.tercile == "top", ["qid", "lang"]].values))
    tk = set(map(tuple, s_k.loc[s_k.tercile == "top", ["qid", "lang"]].values))
    for lang in sorted(set(q.lang)):
        a, b = q[q.lang == lang], p[p.lang == lang]
        top_l = {x for x in tl if x[1] == lang}
        top_k = {x for x in tk if x[1] == lang}
        rows.append({"lang": lang, "n_queries": len(a), "spearman_queries": float(sst.spearmanr(a.cos_l, a.cos_k)[0]),
                     "n_passages": len(b), "spearman_passages": float(sst.spearmanr(b.l, b.k)[0]) if len(b) > 2 else np.nan,
                     "top_overlap_jaccard": len(top_l & top_k) / max(1, len(top_l | top_k))})
    return pd.DataFrame(rows)


DECISION = ["flat_bin", "flat_pq", "flat_rabitq1", "ivf_f32_np128"]


def decision(pooled_by_measure: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The pre-declared rule: pooled top-tercile excess with a 95% interval above zero on half B, same sign on half A,
    for binary, PQ, RaBitQ 1-bit and IVF, under every measure."""
    rows = []
    for measure, p in pooled_by_measure.items():
        p = p[p.in_family].assign(setting=lambda d: d.config.map(setting_of))   # PQ at d/16 only, as declared
        for st in DECISION:
            b, a = p[(p.setting == st) & (p.half == "B")], p[(p.setting == st) & (p.half == "A")]
            if b.empty:
                continue
            ok_b = bool(b.iloc[0].lo95 > 0)
            ok_a = bool(len(a) and a.iloc[0]["diff"] > 0)
            rows.append({"measure": measure, "setting": st, "diff_B": float(b.iloc[0]["diff"]), "lo95_B": float(b.iloc[0].lo95),
                         "hi95_B": float(b.iloc[0].hi95), "diff_A": float(a.iloc[0]["diff"]) if len(a) else np.nan,
                         "holds": ok_b and ok_a})
    d = pd.DataFrame(rows)
    if len(d):
        d["rule_met_overall"] = bool(d.holds.all()) and set(d.measure) == set(pooled_by_measure)
    return d


def handcheck(path: str | None, qe: Path) -> pd.DataFrame:
    """Spearman between LaBSE passage cosine and the raters' adequacy, if the sheet has been filled."""
    if not path or not Path(path).exists():
        return pd.DataFrame()
    sheets = pd.read_excel(path, sheet_name=None)
    p = pd.read_parquet(qe / "passages.parquet")
    rows = []
    for name, df in sheets.items():
        cols = {c.lower().strip(): c for c in df.columns}
        pid_c = next((cols[c] for c in cols if c in ("pid", "passage_id", "passage id")), None)
        ad_c = next((cols[c] for c in cols if c.startswith("adequacy")), None)
        lang_c = next((cols[c] for c in cols if c in ("lang", "language")), None)
        if not pid_c or not ad_c:
            continue
        d = df[[pid_c, ad_c] + ([lang_c] if lang_c else [])].dropna(subset=[ad_c])
        d = d.rename(columns={pid_c: "pid", ad_c: "adequacy", **({lang_c: "lang"} if lang_c else {})})
        if "lang" not in d:
            d["lang"] = name.strip().lower()[:2]
        m = d.merge(p, on=["pid", "lang"])
        for lang, g in m.groupby("lang"):
            if len(g) >= 5 and g.adequacy.nunique() > 1:
                rows.append({"sheet": name, "lang": lang, "n": len(g), "spearman_cos_adequacy": float(sst.spearmanr(g.cos, g.adequacy)[0])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summary
def _p(x):
    return "–" if x is None or not np.isfinite(x) else f"{x * 100:+.1f}"


def summary(t: dict) -> str:
    s = t["scores"]
    L = ["# Batch 5a: is the per-answer excess a translation artifact? (review M5)", "",
         "Generated by `python -m langgap.analysis.translation`. LaBSE cosine between each English test query / relevant "
         "passage and its translation; terciles of the combined within-language rank. H5a/H5b fixed on 1 Nov 2026 before "
         "any score existed. Points = percentage points of drop-out.", "",
         "## 1. Similarity to the English source (median [IQR])", "", "| Language | Query | Relevant passage |", "|---|---|---|"]
    for lang, g in s.groupby("lang"):
        q, p = g.q_cos.quantile([.25, .5, .75]).values, g.p_cos.quantile([.25, .5, .75]).values
        L.append(f"| {NAMES.get(lang, lang)} | {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}] | {p[1]:.3f} [{p[0]:.3f}, {p[2]:.3f}] |")
    j = t["h5a_joint"]
    L += ["", "## 2. H5a: drop-out excess within the top tercile (BGE-M3, 950k)", "",
          "English → language on jointly answered queries; * = Holm p < 0.05 within half (30 tests).", "",
          "| Setting | Half | " + " | ".join(NAMES[l] for l in INDIC) + " |", "|---|---|" + "---|" * len(INDIC)]
    jf = j[j.in_family]
    for st in SET_LABEL:
        for half in ("B", "A"):
            h = jf[(jf.config.map(setting_of) == st) & (jf.half == half)].set_index("lang")
            if h.empty:
                continue
            L.append(f"| {SET_LABEL[st]} | {half} | " + " | ".join(
                f"{h.loc[l, 'dropout_en']:.1%}→{h.loc[l, 'dropout_lang']:.1%} ({_p(h.loc[l, 'dropout_diff'])} "
                f"[{_p(h.loc[l, 'dropout_lo95'])}, {_p(h.loc[l, 'dropout_hi95'])}]){'*' if h.loc[l, 'dropout_p_holm'] < 0.05 else ''}"
                if l in h.index else "–" for l in INDIC) + " |")
    L.append("")
    L.append("Holm-significant: " + "; ".join(f"half {h}: {int((g.dropout_p_holm < 0.05).sum())}/{len(g)}"
                                              for h, g in jf.groupby("half")))
    b = t["h5b"]
    L += ["", "## 3. H5b: top minus bottom tercile (pooled over five languages)", "",
          "| Setting | Half | Excess, top | Excess, bottom | Top − bottom [95% CI] |", "|---|---|---|---|---|"]
    for _, r in b[b.lang == "pooled"].sort_values(["setting", "half"], ascending=[True, False]).iterrows():
        L.append(f"| {SET_LABEL[r.setting]} | {r.half} | {_p(r.excess_top)} | {_p(r.excess_bottom)} | "
                 f"{_p(r.top_minus_bottom)} [{_p(r.lo95)}, {_p(r.hi95)}] |")
    st = t["strata"]
    L += ["", "## 4. Answered share per stratum (BGE-M3 950k, half B)", "",
          "| Language | bottom | middle | top |", "|---|---|---|---|"]
    g = st[(st.model == "bge-m3") & (st.tier == "full") & (st.half == "B")]
    for lang, h in g.groupby("lang"):
        h = h.set_index("tercile")
        L.append(f"| {NAMES.get(lang, lang)} | " + " | ".join(f"{h.loc[k, 'answered']:.0%}" if k in h.index else "–"
                                                             for k in ("bottom", "middle", "top")) + " |")
    if "h5ak_pooled" in t:
        L += ["", "## 5. H5a-K: the same with CometKiwi terciles; agreement of the two measures", "",
              "| Setting | Half | Pooled top-tercile excess, LaBSE | Pooled, CometKiwi |", "|---|---|---|---|"]
        a = t["h5a_pooled"][t["h5a_pooled"].in_family].assign(st=lambda d: d.config.map(setting_of))
        k = t["h5ak_pooled"][t["h5ak_pooled"].in_family].assign(st=lambda d: d.config.map(setting_of))
        for st in SET_LABEL:
            for half in ("B", "A"):
                ra, rk = a[(a.st == st) & (a.half == half)], k[(k.st == st) & (k.half == half)]
                if ra.empty:
                    continue
                f = lambda r: f"{_p(r.iloc[0]['diff'])} [{_p(r.iloc[0].lo95)}, {_p(r.iloc[0].hi95)}]" if len(r) else "–"
                L.append(f"| {SET_LABEL[st]} | {half} | {f(ra)} | {f(rk)} |")
        ag = t["agreement"]
        L += ["", "| Language | Spearman, queries | Spearman, passages | Top-tercile overlap (Jaccard) |", "|---|---|---|---|"]
        for _, r in ag.iterrows():
            L.append(f"| {NAMES.get(r.lang, r.lang)} | {r.spearman_queries:+.2f} | {r.spearman_passages:+.2f} | {r.top_overlap_jaccard:.2f} |")
    d = t.get("decision")
    if d is not None and len(d):
        met = bool(d.rule_met_overall.iloc[0])
        L += ["", "## Decision rule (pre-declared)", "",
              f"**{'Met' if met else 'Not met'}:** " + ("under every measure, the pooled top-tercile excess is above zero on half B "
                                                         "and positive on half A for binary, PQ, RaBitQ 1-bit and IVF."
                                                         if met else "see which setting and measure fail: " +
                                                         ", ".join(f"{r.setting} ({r.measure})" for _, r in d[~d.holds].iterrows()) + ".")]
    hc = t.get("handcheck")
    L += ["", "## 6. Validation against the hand-check (not run: no raters; kept in case ratings are added)", ""]
    L += [f"- {r.lang}: Spearman(LaBSE cosine, adequacy) = {r.spearman_cos_adequacy:+.2f} (n = {r.n})" for _, r in hc.iterrows()] \
        if hc is not None and len(hc) else ["- Not yet: the hand-check sheet has no ratings."]
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------ driver
def run(results: str, qe: str, qrels: str, handcheck_path: str | None = None, log=print) -> dict:
    res, qe = Path(results), Path(qe)
    out = res / "translation"
    out.mkdir(parents=True, exist_ok=True)
    rel = read_qrels(qrels)
    s = scores(qe, rel)
    main = C._str(pd.read_parquet(res / "per_query.parquet"))
    m = main[main.collection == "msmarco"]
    t = {"scores": s, "strata": strata_table(m, s)}
    full = m[(m.model == "bge-m3") & (m.tier == "full")]
    t["h5a_joint"], t["h5a_pooled"] = top_joint(full, s)
    t["h5b"] = h5b(full, s)
    pooled_by = {"labse": t["h5a_pooled"]}
    if (qe / "comet.parquet").exists():
        sk = scores(qe, rel, "comet")
        t["scores_comet"] = sk
        t["h5ak_joint"], t["h5ak_pooled"] = top_joint(full, sk)
        t["agreement"] = agreement(qe, s, sk)
        pooled_by["cometkiwi"] = t["h5ak_pooled"]
    t["decision"] = decision(pooled_by)
    enc = [m[m.tier == "300k"]]
    b4 = res / "batch4" / "per_query.parquet"
    if b4.exists():
        enc.append(C._str(pd.read_parquet(b4)))
    p300 = pd.concat(enc, ignore_index=True)
    p300 = p300[p300.tier == "300k"]
    langs = INDIC + [l for l in EXTRA if l in set(s.lang)]
    if len(p300):
        _, t["encoders_top"] = top_joint(p300, s, langs=INDIC)
    if any(l in set(s.lang) for l in EXTRA) and (p300.lang.isin(EXTRA)).any():
        t["extra_top"], _ = top_joint(p300[p300.model == "bge-m3"], s, langs=[l for l in EXTRA if l in set(s.lang)])
    t["correlation"] = correlation(full, s)
    t["handcheck"] = handcheck(handcheck_path, qe)
    for name, df in t.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(t), encoding="utf-8")
    log(f"translation: {len(t)} tables -> {out} ({', '.join(langs)})")
    return t


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    p.add_argument("--qe", default="data/results/qe")
    p.add_argument("--qrels", default="data/processed/msmarco_xi/qrels.tsv")
    p.add_argument("--handcheck", default=None)
    a = p.parse_args(argv)
    run(a.results, a.qe, a.qrels, a.handcheck)


if __name__ == "__main__":
    main()
