"""Batch-2 follow-up analysis: centred binary codes and geometry, extended search grids, build variance,
latency and the cost of equal treatment (pre-submission review items M3/B3, S3/M2, S8, S7, B6).

    python -m langgap.analysis.score --runs data/results/followup.zip --ids data/results/ids \
        --out data/results/followup
    python -m langgap.analysis.followup --results data/results --zip data/results/followup.zip

Inputs
    {results}/followup/per_query.parquet, configs.csv   the follow-up runs scored by langgap.analysis.score
    {results}/per_query.parquet                         the main runs (accuracy of full-scan codecs that the
                                                        follow-up only timed; fixed probed fraction)
    followup.zip (or the extracted folder)              cand/ (overlap of the exact top 10 with the binary
                                                        top 10/100/1,000), geom/, latency/ (with _calibration/)

Definitions as in langgap.analysis.conditional: answered = exact nDCG@10 > 0; drop-out = an answered query
whose top 10 holds no relevant passage; jointly answered = answered in English and in the language L.
"Points" = nDCG@10 × 100. One-sided bound = 5th percentile of 10,000 bootstrap means (seed 13), as in rq.py.

Confirmatory family (M3), fixed on 31 Oct 2026 before any batch-2 outcome was tabulated. For e5-base at 300k
and BGE-M3 at 950k (MSMARCO-XI), per language L in hi, bn, ta, te, ur and per centred variant v in
{pool, mean, med, rot, itq}, both with FP16 re-ranking of the binary top 1,000:
    closure(v, L) = [drop-out(L) − drop-out(en)] under raw sign bits + re-rank
                  − [drop-out(L) − drop-out(en)] under v + re-rank,
on the jointly answered queries, paired by query. Positive = centring narrows the drop-out gap. Two-sided
paired t-test p, Holm within model × size × half over the 25 tests. Half B is confirmatory, half A the
replication. Everything else here (variants without re-rank, ΔnDCG@10 gaps, pooled estimates, grids, build
variance, latency, cost of equal treatment) is descriptive.

Writes under {results}/followup/:
    binary.csv            per unit, half, language and binary variant (± re-rank): Δ vs exact, one-sided bound,
                          ANN-Recall@10/@100, own drop-out, overlap of the exact top 10 at 10/100/1,000, size
    binary_joint.csv      jointly answered drop-out and ΔnDCG@10 gap (L − en) per binary variant
    closure.csv           the confirmatory family above (in_family) and its descriptive variants
    closure_pooled.csv    the same pooled over the five languages (query-cluster bootstrap)
    geometry.csv          per-language corpus geometry (mean norm, pairwise cosine, sign-bit skew, ...)
    effort_curve.csv      ANN-Recall@10 and ΔnDCG@10 per efSearch / nprobe, per language and half
    effort_needed.csv     efSearch / nprobe needed for a target ANN-Recall@10 (log-linear interpolation
                          between grid points) and its ratio to English
    effort_floor.csv      smallest efSearch / nprobe whose one-sided bound clears −1 point (and −0.5)
    pqrr_vs_flat.csv      IVF-PQ + re-rank against IVF-FP32 at the same nprobe
    fixed_fraction.csv    IVF-FP32 at nprobe = nlist / 32 at every corpus size (main runs)
    variance_builds.csv   every HNSW build (corpus order, shuffled seeds 1-3) and k-means seed (13-15)
    variance_summary.csv  spread over builds per language and setting
    variance_gap.csv      the language gap (L − en) over every pairing of builds
    calibration.csv       the per-session timing references and their ratios
    latency.csv           S7 timings; b1_ms_p50_adj rescales by the synthetic reference, which machine_factor
                          shows is not reliable across sessions (kept for transparency, not reported)
    machine_factor.csv    the session difference measured on full scans, whose cost does not depend on the query
    cost_equal.csv        B6: cheapest timed setting per language with half-A bound ≥ −0.5 points, checked on half B
    cost_equal_hnsw.csv   B6 on the fine efSearch grid (all-thread throughput)
    binary_pooled.csv     jointly answered drop-out per binary variant, pooled over the five languages
    SUMMARY.md            readable summary
and figures under {results}/figures/: followup_binary and followup_effort_bge-m3_950k (PNG + PDF).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as _stats
from .conditional import INDIC, _ci, _str, _wide, joint_and_rank1
from .stats import LANG_ORDER, NAMES, boot_idx, holm

MARGIN, SAFE = 0.01, 0.005
VARIANTS = ["flat_bin", "flat_binpool", "flat_binmean", "flat_binmed", "flat_binrot", "flat_binitq"]
CENTRED = VARIANTS[1:]
VLABEL = {"flat_bin": "raw sign", "flat_binpool": "pooled mean", "flat_binmean": "own mean", "flat_binmed": "median",
          "flat_binrot": "own mean + rotation", "flat_binitq": "own mean + ITQ"}
RR = "_rr10"
GRID = re.compile(r"^(hnsw32_f32|hnsw32_sq8|ivf_f32|ivf_sq8|ivf_pq\d+|ivf_pq\d+_rr10)_(ef|np)(\d+)$")
TARGETS = {"hnsw32_f32": [0.95, 0.97, 0.98, 0.99], "ivf_f32": [0.90, 0.95, 0.97, 0.99]}
MATCH_AT = {"hnsw32_f32": 128, "ivf_f32": 128}          # "as much agreement as English gets at this effort"
NLIST = {"100k": 1024, "300k": 2048, "full": 4096}
FIXED_NP = {"100k": 32, "300k": 64, "full": 128}         # nprobe = nlist / 32
S8 = ["en", "te", "ur"]
HNSW_BUILDS = [("corpus order", "hnsw32_f32_ef{e}")] + [(f"shuffled {s}", f"hnsw32_f32_order{s}_ef{{e}}") for s in (1, 2, 3)]
IVF_BUILDS = [("k-means 13", "ivf_f32_np{p}")] + [(f"k-means {s}", f"ivf_f32_seed{s}_np{{p}}") for s in (14, 15)]
TIER_LABEL = {"100k": "100k", "300k": "300k", "full": "950k"}


# ------------------------------------------------------------------ inputs
class FollowupZip:
    """Read cand/, geom/ and latency/ from the follow-up output zip (or an extracted folder)."""

    def __init__(self, path):
        self.path = Path(path)
        self.z = zipfile.ZipFile(self.path) if self.path.suffix == ".zip" else None
        names = self.z.namelist() if self.z else [p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()]
        pre = {n[:("/" + n).index("/res/")] for n in names if "/res/" in "/" + n}
        self.prefix = sorted(pre, key=len)[0] if pre else ""
        self.names = {n[len(self.prefix):] for n in names if n.startswith(self.prefix)}

    def read(self, rel: str) -> bytes:
        full = self.prefix + rel
        return self.z.read(full) if self.z else (self.path / full).read_bytes()

    def json(self, rel: str) -> dict:
        return json.loads(self.read(rel))

    def npy(self, rel: str) -> np.ndarray:
        return np.load(io.BytesIO(self.read(rel)))

    def npz(self, rel: str) -> dict:
        with np.load(io.BytesIO(self.read(rel))) as z:
            return {k: z[k] for k in z.files}

    def glob(self, start: str, end: str) -> list[str]:
        return sorted(n for n in self.names if n.startswith(start) and n.endswith(end))


def _lo(x: np.ndarray) -> float:
    """One-sided 95% lower bound of the mean (5th percentile of the bootstrap means)."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.percentile(x[boot_idx(len(x))].mean(1), 5)) if len(x) else np.nan


def _halves(g: pd.DataFrame) -> list[str]:
    return sorted(set(g.half))


def _deltas(g: pd.DataFrame, config: str) -> pd.DataFrame:
    """Per-query rows of one config within one unit, with the exact-search values alongside."""
    ex = g[g.config == "flat_f32"].set_index("qid")
    c = g[g.config == config].set_index("qid").reindex(ex.index)
    out = pd.DataFrame({"half": ex.half, "exact": ex.ndcg10, "ndcg10": c.ndcg10, "ann_r10": c.ann_r10,
                        "ann_r100": c.ann_r100})
    out["delta"] = out.ndcg10 - out.exact
    return out.dropna(subset=["ndcg10"])


# ------------------------------------------------------------------ M3 / B3: binary codes
def binary_table(fpq: pd.DataFrame, fz: FollowupZip, fcfg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    size = fcfg.set_index(["model", "collection", "tier", "lang", "config"])["index_bytes"]
    for (model, coll, tier, lang), g in fpq.groupby(["model", "collection", "tier", "lang"]):
        qids = fz.json(f"res/{model}/{coll}/{tier}/{lang}/unit.json")["query_ids"]
        for v in VARIANTS:
            cand_rel = f"cand/{model}/{coll}/{tier}/{lang}/{v}.npz"
            ov = None
            if cand_rel in fz.names:
                z = fz.npz(cand_rel)
                ov = pd.DataFrame({k: z[k] for k in ("r10_at10", "r10_at100", "r10_at1000")}, index=qids)
            for rr in ("", RR):
                c = v + rr
                if c not in set(g.config):
                    continue
                d = _deltas(g, c)
                for half in _halves(d):
                    h = d[d.half == half]
                    m, lo95, hi95, _ = _ci(h.delta.values)
                    ans = h.exact > 0
                    r = {"model": model, "collection": coll, "tier": tier, "half": half, "lang": lang, "config": c,
                         "variant": v, "rerank": bool(rr), "n": len(h), "exact_ndcg10": float(h.exact.mean()),
                         "delta": m, "delta_lo95": lo95, "delta_hi95": hi95, "lo_one_sided95": _lo(h.delta.values),
                         "ann_r10": float(h.ann_r10.mean()), "ann_r100": float(h.ann_r100.mean()),
                         "answered": float(ans.mean()), "dropout_own": float((h.ndcg10[ans] == 0).mean()),
                         "index_mb": float(size.get((model, coll, tier, lang, c), np.nan)) / 2**20}
                    if ov is not None:
                        o = ov.reindex(h.index)
                        r.update(ovl_at10=float(o.r10_at10.mean()), ovl_at100=float(o.r10_at100.mean()),
                                 ovl_at1000=float(o.r10_at1000.mean()))
                    rows.append(r)
        _stats._IDX.clear()
    return pd.DataFrame(rows)


def binary_joint(fpq: pd.DataFrame) -> pd.DataFrame:
    keep = {"flat_f32", *[v + s for v in VARIANTS for s in ("", RR)]}
    sub = fpq[(fpq.collection == "msmarco") & fpq.config.isin(keep)]
    joint, _ = joint_and_rank1(sub)
    return joint.drop(columns=[c for c in joint.columns if c == "in_family" or c.endswith("_holm")])


def _cluster_ci(qid: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """Mean of x and a 95% interval that resamples queries (one query contributes once per language)."""
    df = pd.DataFrame({"qid": qid, "x": x}).groupby("qid").x.agg(["sum", "size"])
    s, k = df["sum"].values, df["size"].values
    idx = boot_idx(len(df))
    bm = s[idx].sum(1) / k[idx].sum(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def closure(fpq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, pooled_obs = [], {}
    for (model, tier, half), g in fpq[fpq.collection == "msmarco"].groupby(["model", "tier", "half"]):
        nd = _wide(g, "ndcg10")
        ex = nd.loc["flat_f32"]
        have = set(nd.index.get_level_values(0))
        for lang in [l for l in INDIC if l in ex.columns]:
            pair = ex[["en", lang]].dropna()
            S = pair.index[(pair["en"] > 0) & (pair[lang] > 0)]
            ee, el = pair.loc[S, "en"], pair.loc[S, lang]

            def gaps(c):
                cm = nd.loc[c]
                ce, cl = cm["en"].reindex(S), cm[lang].reindex(S)
                ok = ce.notna() & cl.notna()
                drop = (cl == 0).astype(float) - (ce == 0).astype(float)
                dgap = (cl - el) - (ce - ee)
                return drop[ok], dgap[ok]

            for rr in (RR, ""):
                base = "flat_bin" + rr
                if base not in have:
                    continue
                db, gb = gaps(base)
                for v in CENTRED:
                    c = v + rr
                    if c not in have:
                        continue
                    dv, gv = gaps(c)
                    idx = db.index.intersection(dv.index)
                    x = (db[idx] - dv[idx]).values
                    y = (gv[idx] - gb[idx]).values
                    m, lo, hi, p = _ci(x)
                    my, loy, hiy, py = _ci(y)
                    gap_b, gap_v = float(db[idx].mean()), float(dv[idx].mean())
                    rows.append({"model": model, "tier": tier, "half": half, "lang": lang, "variant": v,
                                 "rerank": bool(rr), "in_family": bool(rr), "n": len(idx),
                                 "dropout_gap_raw": gap_b, "dropout_gap_variant": gap_v,
                                 "closure": m, "closure_lo95": lo, "closure_hi95": hi, "closure_p": p,
                                 "share_closed": m / gap_b if gap_b else np.nan,
                                 "delta_gap_raw": float(gb[idx].mean()), "delta_gap_variant": float(gv[idx].mean()),
                                 "delta_closure": my, "delta_closure_lo95": loy, "delta_closure_hi95": hiy})
                    o = pooled_obs.setdefault((model, tier, half, v, bool(rr)), [])
                    o.append(pd.DataFrame({"qid": idx.values, "x": x, "gb": db[idx].values, "gv": dv[idx].values}))
        _stats._IDX.clear()
    cl = pd.DataFrame(rows)
    cl["closure_p_holm"] = np.nan
    for _, ix in cl[cl.in_family].groupby(["model", "tier", "half"]).groups.items():
        cl.loc[ix, "closure_p_holm"] = holm(cl.loc[ix, "closure_p"].fillna(1.0)).values
    prow = []
    for (model, tier, half, v, rr), obs in pooled_obs.items():
        o = pd.concat(obs, ignore_index=True)
        m, lo, hi = _cluster_ci(o.qid.values, o.x.values)
        prow.append({"model": model, "tier": tier, "half": half, "variant": v, "rerank": rr, "pairs": len(o),
                     "dropout_gap_raw": float(o.gb.mean()), "dropout_gap_variant": float(o.gv.mean()),
                     "closure": m, "lo95": lo, "hi95": hi,
                     "share_closed": m / o.gb.mean() if o.gb.mean() else np.nan})
    _stats._IDX.clear()
    return cl, pd.DataFrame(prow)


def geometry_table(fz: FollowupZip) -> pd.DataFrame:
    rows = []
    for rel in fz.glob("geom/", ".json"):
        g = fz.json(rel)
        base = rel.rsplit("/", 1)[0]
        mu = fz.npy(f"{base}/{g['lang']}_mean.npy").astype(np.float64)
        cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        if f"{base}/en_mean.npy" in fz.names:
            g["cos_mean_vs_en_mean"] = cos(mu, fz.npy(f"{base}/en_mean.npy").astype(np.float64))
        if f"{base}/pooled_mean.npy" in fz.names:
            pm = fz.npy(f"{base}/pooled_mean.npy").astype(np.float64)
            g["cos_mean_vs_pooled_mean"] = cos(mu, pm)
            g["pooled_mean_norm"] = float(np.linalg.norm(pm))
        rows.append(g)
    df = pd.DataFrame(rows)
    order = [l for l in LANG_ORDER if l in set(df.lang)] + sorted(set(df.lang) - set(LANG_ORDER))   # added languages last
    df["lang"] = pd.Categorical(df.lang, order, ordered=True)
    return df.sort_values(["model", "collection", "lang"]).assign(lang=lambda d: d.lang.astype(str)).reset_index(drop=True)


# ------------------------------------------------------------------ S3 / M2: effort curves
def needed(params, values, target):
    """Effort at which the (running-maximum) curve first reaches target, interpolated linearly in log2(effort)
    between grid points. Returns (effort, status): status 'interpolated', 'at_grid_start' (already reached at the
    smallest setting, so the true value may be lower) or 'not_reached' (effort = inf)."""
    p = np.asarray(params, dtype=np.float64)
    y = np.maximum.accumulate(np.asarray(values, dtype=np.float64))
    if y[0] >= target:
        return float(p[0]), "at_grid_start"
    if y[-1] < target:
        return float("inf"), "not_reached"
    i = int(np.argmax(y >= target))
    t = (target - y[i - 1]) / (y[i] - y[i - 1])
    return float(2 ** (np.log2(p[i - 1]) + t * (np.log2(p[i]) - np.log2(p[i - 1])))), "interpolated"


def effort_curve(fpq: pd.DataFrame, fcfg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    bs = fcfg.set_index(["model", "collection", "tier", "lang", "config"])
    for (model, coll, tier, lang), g in fpq[fpq.collection == "msmarco"].groupby(["model", "collection", "tier", "lang"]):
        for c in sorted(set(g.config)):
            mt = GRID.match(c)
            if not mt:
                continue
            d = _deltas(g, c)
            meta = bs.loc[(model, coll, tier, lang, c)]
            for half in _halves(d):
                h = d[d.half == half]
                lo = _lo(h.delta.values)
                rows.append({"model": model, "tier": tier, "lang": lang, "half": half, "family": mt.group(1),
                             "param": int(mt.group(3)), "config": c, "n": len(h),
                             "ann_r10": float(h.ann_r10.mean()), "ann_r100": float(h.ann_r100.mean()),
                             "delta": float(h.delta.mean()), "lo_one_sided95": lo, "passes": lo >= -MARGIN,
                             "batch_ms_per_query": float(meta["batch_s"]) / float(meta["nq"]) * 1000,
                             "index_mb": float(meta["index_bytes"]) / 2**20})
        _stats._IDX.clear()
    return pd.DataFrame(rows).sort_values(["model", "tier", "family", "half", "lang", "param"]).reset_index(drop=True)


def effort_needed(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, tier, fam, half), g in curve.groupby(["model", "tier", "family", "half"]):
        if fam not in TARGETS:
            continue
        en = g[g.lang == "en"].sort_values("param")
        match = en.loc[en.param == MATCH_AT[fam], "ann_r10"]
        targets = [(f"{t:.2f}", t) for t in TARGETS[fam]]
        if len(match):
            targets.append((f"en@{MATCH_AT[fam]}", float(match.iloc[0])))
        for label, t in targets:
            res = {}
            for lang, h in g.groupby("lang"):
                h = h.sort_values("param")
                res[lang] = needed(h.param.values, h.ann_r10.values, t)
            if label.startswith("en@"):
                res["en"] = (float(MATCH_AT[fam]), "reference")
            e_en = res.get("en", (np.nan, ""))[0]
            for lang in [l for l in LANG_ORDER if l in res]:
                e, st = res[lang]
                rows.append({"model": model, "tier": tier, "family": fam, "half": half, "target": label,
                             "target_value": t, "lang": lang, "effort": e, "status": st,
                             "ratio_to_en": e / e_en if np.isfinite(e) and np.isfinite(e_en) else np.nan})
    return pd.DataFrame(rows)


def effort_floor(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, tier, fam, half, lang), g in curve.groupby(["model", "tier", "family", "half", "lang"]):
        g = g.sort_values("param")
        for thr in (MARGIN, SAFE):
            ok = (g.lo_one_sided95 >= -thr).values
            first = g.param.values[ok][0] if ok.any() else np.nan
            # stable = every larger setting on the grid also passes
            stable = bool(ok.any() and ok[int(np.argmax(ok)):].all())
            rows.append({"model": model, "tier": tier, "family": fam, "half": half, "lang": lang, "threshold": -thr,
                         "first_passing": first, "all_larger_pass": stable,
                         "probed_share": first / NLIST[tier] if fam.startswith("ivf") and np.isfinite(first) else np.nan})
    return pd.DataFrame(rows)


def pqrr_vs_flat(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pq = curve[curve.family.str.match(r"^ivf_pq\d+_rr10$")]
    f32 = curve[curve.family == "ivf_f32"].set_index(["model", "tier", "lang", "half", "param"])
    for _, r in pq.iterrows():
        k = (r.model, r.tier, r.lang, r.half, r.param)
        if k not in f32.index:
            continue
        b = f32.loc[k]
        rows.append({"model": r.model, "tier": r.tier, "lang": r.lang, "half": r.half, "nprobe": r.param,
                     "ann_r10_pqrr": r.ann_r10, "ann_r10_ivf_f32": b.ann_r10, "ann_diff": r.ann_r10 - b.ann_r10,
                     "delta_pqrr": r.delta, "delta_ivf_f32": b.delta})
    return pd.DataFrame(rows)


def fixed_fraction(mpq: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sub = mpq[(mpq.model == "bge-m3") & (mpq.collection == "msmarco")]
    for (tier, lang), g in sub.groupby(["tier", "lang"]):
        for np_ in sorted({32, FIXED_NP[tier]}):
            c = f"ivf_f32_np{np_}"
            if c not in set(g.config):
                continue
            d = _deltas(g, c)
            for half in _halves(d):
                h = d[d.half == half]
                rows.append({"tier": tier, "lang": lang, "half": half, "nprobe": np_, "nlist": NLIST[tier],
                             "probed_share": np_ / NLIST[tier], "fixed_fraction": np_ == FIXED_NP[tier],
                             "ann_r10": float(h.ann_r10.mean()), "delta": float(h.delta.mean()),
                             "lo_one_sided95": _lo(h.delta.values)})
        _stats._IDX.clear()
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S8: build variance
def variance(fpq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, perq = [], {}
    sub = fpq[(fpq.model == "bge-m3") & (fpq.collection == "msmarco")]
    specs = [("hnsw", e, HNSW_BUILDS, "e") for e in (128, 256, 512)] + [("ivf", p, IVF_BUILDS, "p") for p in (32, 128, 512)]
    for lang, g in sub.groupby("lang"):
        if lang not in S8:
            continue
        have = set(g.config)
        for struct, param, builds, key in specs:
            for label, pat in builds:
                c = pat.format(**{key: param})
                if c not in have:
                    continue
                d = _deltas(g, c)
                for half in _halves(d):
                    h = d[d.half == half]
                    lo = _lo(h.delta.values)
                    rows.append({"lang": lang, "half": half, "structure": struct, "param": param, "build": label,
                                 "config": c, "n": len(h), "ann_r10": float(h.ann_r10.mean()),
                                 "delta": float(h.delta.mean()), "lo_one_sided95": lo, "passes": lo >= -MARGIN})
                    perq[(lang, half, struct, param, label)] = h
        _stats._IDX.clear()
    b = pd.DataFrame(rows)
    summ = []
    for k, g in b.groupby(["lang", "half", "structure", "param"]):
        summ.append(dict(zip(["lang", "half", "structure", "param"], k), builds=len(g),
                         ann_mean=g.ann_r10.mean(), ann_min=g.ann_r10.min(), ann_max=g.ann_r10.max(),
                         ann_range=g.ann_r10.max() - g.ann_r10.min(), ann_sd=g.ann_r10.std(ddof=1),
                         delta_min=g.delta.min(), delta_max=g.delta.max(), delta_range=g.delta.max() - g.delta.min(),
                         lo_min=g.lo_one_sided95.min(), lo_max=g.lo_one_sided95.max(),
                         passes_all=bool(g.passes.all()), passes_any=bool(g.passes.any())))
    summ = pd.DataFrame(summ)
    gap = []
    for (half, struct, param), g in b.groupby(["half", "structure", "param"]):
        en = g[g.lang == "en"]
        if en.empty:
            continue
        for lang in [l for l in S8 if l != "en" and l in set(g.lang)]:
            L = g[g.lang == lang]
            ga = np.subtract.outer(L.ann_r10.values, en.ann_r10.values).ravel()
            gd = np.subtract.outer(L.delta.values, en.delta.values).ravel()
            sp = summ[(summ.half == half) & (summ.structure == struct) & (summ.param == param)].set_index("lang")
            spread = float(max(sp.loc["en", "ann_range"], sp.loc[lang, "ann_range"]))
            gap.append({"half": half, "structure": struct, "param": param, "lang": lang, "pairings": len(ga),
                        "ann_gap_mean": ga.mean(), "ann_gap_min": ga.min(), "ann_gap_max": ga.max(),
                        "ann_spread_max": spread, "ann_gap_same_sign": bool((ga < 0).all() or (ga > 0).all()),
                        "gap_over_spread": abs(ga.mean()) / spread if spread > 0 else np.inf,
                        "delta_gap_mean": gd.mean(), "delta_gap_min": gd.min(), "delta_gap_max": gd.max()})
    return b, summ, pd.DataFrame(gap)


# ------------------------------------------------------------------ S7: latency
def _family(c: str) -> str:
    return "hnsw" if c.startswith("hnsw") else "ivf" if c.startswith("ivf") else "flat"


def calibration(fz: FollowupZip) -> pd.DataFrame:
    rows = []
    for rel in fz.glob("latency/_calibration/", ".json"):
        c = fz.json(rel)
        rows.append({"session": c["session"], "cpu": c.get("cpu"), "threads": c.get("threads"),
                     "flat_b1_p50": c["flat"]["b1_ms_p50"], "flat_b32_qps": c["flat"]["b32_qps"],
                     "hnsw_ef128_b1_p50": c["hnsw_ef128"]["b1_ms_p50"], "hnsw_ef128_b32_qps": c["hnsw_ef128"]["b32_qps"],
                     "hnsw_build_50k_s": c["hnsw_build_50k_s"], "matmul_gflops": c["matmul_gflops"]})
    df = pd.DataFrame(rows).sort_values("session").reset_index(drop=True)
    for col in ("flat_b1_p50", "hnsw_ef128_b1_p50", "hnsw_build_50k_s", "matmul_gflops"):
        df[col + "_vs_first"] = df[col] / df[col].iloc[0]
    return df


def latency_table(fz: FollowupZip, cal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rel in fz.glob("latency/", ".json"):
        if "/_calibration/" in rel:
            continue
        _, model, coll, tier, lang, _f = rel.split("/")
        t = fz.json(rel)
        rows.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "config": t["config"],
                     "family": _family(t["config"]), "session": t.get("session"),
                     **{k: t[k] for k in ("b1_n", "b1_ms_p50", "b1_ms_p95", "b1_ms_p99", "b1_ms_mean", "b1_qps",
                                          "b32_batches", "b32_ms_p50", "b32_qps", "threads")},
                     "index_mb": (t.get("index_bytes") or np.nan) / 2**20})
    df = pd.DataFrame(rows)
    # reference session = the one that timed English; a timing from another session is rescaled by the ratio of
    # the matching synthetic reference (full scan for flat codecs, HNSW ef128 for graph and IVF search)
    c = cal.set_index("session")
    ref = df.loc[df.lang == "en", "session"].mode()
    ref = ref.iloc[0] if len(ref) else c.index[0]
    f_flat = c.loc[ref, "flat_b1_p50"] / c["flat_b1_p50"]
    f_ann = c.loc[ref, "hnsw_ef128_b1_p50"] / c["hnsw_ef128_b1_p50"]
    df["ref_session"] = ref
    df["scale"] = [float((f_flat if fam == "flat" else f_ann)[s]) for fam, s in zip(df.family, df.session)]
    df["b1_ms_p50_adj"] = df.b1_ms_p50 * df.scale
    en = df[df.lang == "en"].set_index(["model", "collection", "tier", "config"])
    key = list(zip(df.model, df.collection, df.tier, df.config))
    df["p50_vs_en_raw"] = df.b1_ms_p50.values / en.b1_ms_p50.reindex(key).values
    df["p50_vs_en_adj"] = df.b1_ms_p50_adj.values / en.b1_ms_p50_adj.reindex(key).values
    df["same_session_as_en"] = df.session == ref
    return df.sort_values(["model", "config", "lang"]).reset_index(drop=True)


def machine_factor(lat: pd.DataFrame) -> pd.DataFrame:
    """A full scan costs the same for every query, so its latency does not depend on the language: the ratio
    between sessions of the same full-scan codec measures the machine difference for that kernel directly."""
    rows = []
    f = lat[(lat.family == "flat") & (lat.model == "bge-m3")]
    ref = f.ref_session.iloc[0] if len(f) else None
    for c, g in f.groupby("config"):
        a, b = g[g.session == ref], g[g.session != ref]
        if a.empty or b.empty:
            continue
        rows.append({"config": c, "ref_langs": ",".join(a.lang), "other_langs": ",".join(b.lang),
                     "ref_p50_mean": a.b1_ms_p50.mean(), "other_p50_mean": b.b1_ms_p50.mean(),
                     "factor": b.b1_ms_p50.mean() / a.b1_ms_p50.mean(),
                     "within_ref_spread": a.b1_ms_p50.max() / a.b1_ms_p50.min() - 1,
                     "within_other_spread": b.b1_ms_p50.max() / b.b1_ms_p50.min() - 1})
    cols = ["config", "ref_langs", "other_langs", "ref_p50_mean", "other_p50_mean", "factor", "within_ref_spread",
            "within_other_spread"]
    return pd.DataFrame(rows, columns=cols).sort_values("factor").reset_index(drop=True)


# ------------------------------------------------------------------ B6: cost of equal treatment
def cost_equal(mpq: pd.DataFrame, fpq: pd.DataFrame, lat: pd.DataFrame) -> pd.DataFrame:
    key = ("bge-m3", "msmarco", "full")
    L = lat[(lat.model == key[0]) & (lat.collection == key[1]) & (lat.tier == key[2])]
    acc = {}
    for lang, g in L.groupby("lang"):
        fg = fpq[(fpq.model == key[0]) & (fpq.collection == key[1]) & (fpq.tier == key[2]) & (fpq.lang == lang)]
        mg = mpq[(mpq.model == key[0]) & (mpq.collection == key[1]) & (mpq.tier == key[2]) & (mpq.lang == lang)]
        for c in g.config:
            src = fg if c in set(fg.config) else mg
            if c not in set(src.config):
                continue
            d = _deltas(src, c)
            a, b = d[d.half == "A"].delta.values, d[d.half == "B"].delta.values
            acc[(lang, c)] = {"delta_A": float(a.mean()), "lo_A": 0.0 if c == "flat_f32" else _lo(a),
                              "delta_B": float(b.mean()), "lo_B": 0.0 if c == "flat_f32" else _lo(b)}
        _stats._IDX.clear()
    A = pd.DataFrame([{"lang": l, "config": c, **v} for (l, c), v in acc.items()])
    A = A.merge(L[["lang", "config", "b1_ms_p50", "b1_ms_p50_adj", "index_mb", "session"]], on=["lang", "config"])
    A["ok_A"] = A.lo_A >= -SAFE
    A["passes_B"] = A.lo_B >= -MARGIN
    langs = [l for l in LANG_ORDER if l in set(A.lang)]
    rows = []

    def add(pick_kind, lang, r, own=None):
        rows.append({"pick": pick_kind, "lang": lang, "config": r.config, "b1_ms_p50": r.b1_ms_p50,
                     "b1_ms_p50_adj": r.b1_ms_p50_adj, "index_mb": r.index_mb, "session": r.session,
                     "delta_A": r.delta_A, "lo_A": r.lo_A, "delta_B": r.delta_B, "lo_B": r.lo_B, "passes_B": r.passes_B,
                     "vs_own_fastest": r.b1_ms_p50 / own if own else np.nan})

    own_fast = {}
    for lang in langs:
        g = A[(A.lang == lang) & A.ok_A]
        f = g.sort_values(["b1_ms_p50", "index_mb"]).iloc[0]
        own_fast[lang] = f.b1_ms_p50
        add("own_fastest", lang, f, f.b1_ms_p50)
        add("own_smallest", lang, g.sort_values(["index_mb", "b1_ms_p50"]).iloc[0], f.b1_ms_p50)
    ok_all = A.groupby("config").ok_A.agg(lambda s: s.all() and len(s) == len(langs))
    common = [c for c, v in ok_all.items() if v]
    en = A[A.lang == "en"].set_index("config")
    if common:
        pick = en.loc[common].sort_values(["b1_ms_p50", "index_mb"]).index[0]
        for lang in langs:
            add("common_fastest", lang, A[(A.lang == lang) & (A.config == pick)].iloc[0], own_fast[lang])
        pick = en.loc[common].sort_values(["index_mb", "b1_ms_p50"]).index[0]
        for lang in langs:
            add("common_smallest", lang, A[(A.lang == lang) & (A.config == pick)].iloc[0], own_fast[lang])
    en_pick = rows[[i for i, r in enumerate(rows) if r["pick"] == "own_fastest" and r["lang"] == "en"][0]]["config"]
    for lang in langs:
        h = A[(A.lang == lang) & (A.config == en_pick)]
        if len(h):
            add("english_pick", lang, h.iloc[0], own_fast[lang])
    return pd.DataFrame(rows)


def cost_equal_hnsw(curve: pd.DataFrame, lat: pd.DataFrame) -> pd.DataFrame:
    """B6 on the fine efSearch grid, which was not timed one query at a time: the smallest efSearch whose
    half-A bound clears the threshold (and every larger efSearch too), checked on half B, with its all-thread
    throughput cost (batch time over all 2,000 queries, same session as that language's other runs)."""
    rows = []
    c = curve[(curve.model == "bge-m3") & (curve.tier == "full") & (curve.family == "hnsw32_f32")]
    sess = lat[(lat.model == "bge-m3") & (lat.tier == "full")].groupby("lang").session.first()
    for thr in (SAFE, MARGIN):
        for lang, g in c.groupby("lang"):
            a = g[g.half == "A"].sort_values("param")
            b = g[g.half == "B"].set_index("param")
            ok = (a.lo_one_sided95 >= -thr).values
            stable = [i for i in range(len(ok)) if ok[i:].all()]
            if not stable:
                rows.append({"half_a_threshold": -thr, "lang": lang, "efSearch": np.nan})
                continue
            e = int(a.param.values[stable[0]])
            rows.append({"half_a_threshold": -thr, "lang": lang, "efSearch": e, "lo_A": float(a.lo_one_sided95.values[stable[0]]),
                         "lo_B": float(b.loc[e, "lo_one_sided95"]), "passes_B": bool(b.loc[e, "lo_one_sided95"] >= -MARGIN),
                         "batch_ms_per_query": float(b.loc[e, "batch_ms_per_query"]), "session": sess.get(lang)})
    df = pd.DataFrame(rows)
    for thr, g in df.groupby("half_a_threshold"):
        en = g[g.lang == "en"]
        if len(en) and np.isfinite(en.efSearch.iloc[0]):
            df.loc[g.index, "ef_vs_en"] = g.efSearch / en.efSearch.iloc[0]
            df.loc[g.index, "cost_vs_en"] = g.batch_ms_per_query / en.batch_ms_per_query.iloc[0]
            df.loc[g.index, "same_session_as_en"] = g.session == en.session.iloc[0]
    return df


# ------------------------------------------------------------------ summary
def _p(x, signed=True):
    return "–" if not np.isfinite(x) else (f"{x * 100:+.1f}" if signed else f"{x * 100:.1f}")


def _pc(x):
    return "–" if not np.isfinite(x) else f"{x * 100:.1f}%"


def summary(t: dict, mpq: pd.DataFrame) -> str:
    L = ["# Batch 2: centred binary codes, search effort, build variance, latency (review M3/B3, S3/M2, S8, S7, B6)", "",
         "Generated by `python -m langgap.analysis.followup`. MSMARCO-XI unless stated. Points = nDCG@10 × 100. "
         "Half B = confirmatory, half A = replication. Intervals: 95% bootstrap (10,000 resamples, seed 13); "
         "one-sided bound = 5th percentile.", ""]
    # -------- M3
    b, bj, cl, cp, geo = t["binary"], t["binary_joint"], t["closure"], t["closure_pooled"], t["geometry"]
    L += ["## 1. Binary codes (M3/B3)", "",
          "### 1.1 Exact quality at 300k, half B (BGE-M3 vs e5-base)", "",
          "| Model | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|" + "---|" * 6]
    ex = mpq[(mpq.collection == "msmarco") & (mpq.tier == "300k") & (mpq.config == "flat_f32") & (mpq.half == "B")]
    for model, g in ex.groupby("model"):
        v = g.groupby("lang").ndcg10.mean()
        L.append(f"| {model} | " + " | ".join(f"{v[l]:.3f}" for l in LANG_ORDER) + " |")
    for model, tier in (("e5-base", "300k"), ("bge-m3", "full")):
        L += ["", f"### 1.2 {model}, {TIER_LABEL[tier]}, half B: ANN-Recall@10 / jointly answered drop-out (en → L)", "",
              "| Variant | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|" + "---|" * 6]
        bb = b[(b.model == model) & (b.collection == "msmarco") & (b.tier == tier) & (b.half == "B")]
        jj = bj[(bj.model == model) & (bj.tier == tier) & (bj.half == "B")]
        for v in VARIANTS:
            for rr in ("", RR):
                c = v + rr
                h = bb[bb.config == c].set_index("lang")
                if h.empty:
                    continue
                j = jj[jj.config == c].set_index("lang")
                cells = []
                for l in LANG_ORDER:
                    if l not in h.index:
                        cells.append("–")
                        continue
                    s = f"{h.loc[l, 'ann_r10']:.3f}"
                    if l != "en" and l in j.index:
                        s += f" / {_pc(j.loc[l, 'dropout_en'])}→{_pc(j.loc[l, 'dropout_lang'])}"
                    cells.append(s)
                L.append(f"| {VLABEL[v]}{' + re-rank' if rr else ''} | " + " | ".join(cells) + " |")
    L += ["", "### 1.3 Does centring close the drop-out gap? (confirmatory family; + re-rank)", "",
          "Closure = drop-out gap (L − en) under raw signs minus under the variant, in points, on jointly answered "
          "queries; * = Holm p < 0.05 (25 tests per model × half).", ""]
    for model, tier in (("e5-base", "300k"), ("bge-m3", "full")):
        L += [f"**{model}, {TIER_LABEL[tier]}**", "", "| Variant | Half | " + " | ".join(NAMES[l] for l in INDIC) + " | Pooled (share closed) |",
              "|---|---|" + "---|" * 6]
        for v in CENTRED:
            for half in ("B", "A"):
                h = cl[(cl.model == model) & (cl.tier == tier) & (cl.half == half) & (cl.variant == v) & cl.rerank].set_index("lang")
                if h.empty:
                    continue
                cells = []
                for l in INDIC:
                    r = h.loc[l]
                    cells.append(f"{_p(r.dropout_gap_raw)}→{_p(r.dropout_gap_variant)} ({_p(r.closure)} "
                                 f"[{_p(r.closure_lo95)}, {_p(r.closure_hi95)}]){'*' if r.closure_p_holm < 0.05 else ''}")
                pp = cp[(cp.model == model) & (cp.tier == tier) & (cp.half == half) & (cp.variant == v) & cp.rerank]
                pc = (f"{_p(pp.iloc[0].closure)} [{_p(pp.iloc[0].lo95)}, {_p(pp.iloc[0].hi95)}] "
                      f"({pp.iloc[0].share_closed * 100:.0f}%)") if len(pp) else "–"
                L.append(f"| {VLABEL[v]} | {half} | " + " | ".join(cells) + f" | {pc} |")
        L.append("")
    L += ["### 1.4 ΔnDCG@10 in points (one-sided bound) per variant, half B; MIRACL: all queries", ""]
    for model, coll, tier, half, langs in (("e5-base", "msmarco", "300k", "B", LANG_ORDER),
                                           ("bge-m3", "msmarco", "full", "B", LANG_ORDER),
                                           ("bge-m3", "miracl", "full", "all", ["hi", "bn", "te"])):
        bb = b[(b.model == model) & (b.collection == coll) & (b.tier == tier) & (b.half == half)]
        L += [f"**{model}, {coll}, {TIER_LABEL[tier]}**", "", "| Variant | " + " | ".join(NAMES[l] for l in langs) + " |",
              "|---|" + "---|" * len(langs)]
        for v in VARIANTS:
            for rr in ("", RR):
                h = bb[bb.config == v + rr].set_index("lang")
                if h.empty:
                    continue
                L.append(f"| {VLABEL[v]}{' + re-rank' if rr else ''} | " + " | ".join(
                    f"{_p(h.loc[l, 'delta'])} ({_p(h.loc[l, 'lo_one_sided95'])})" for l in langs) + " |")
        L.append("")
    L += ["### 1.5 Geometry", "",
          "| Model | Collection | Lang | |mean| | mean pairwise cos | skewed bits raw → centred | participation ratio | cos(mean, en mean) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in geo.iterrows():
        L.append(f"| {r.model} | {r.collection} | {r.lang} | {r.mean_norm:.3f} | {r.mean_pair_cos_sample:.3f} | "
                 f"{r.bits_skewed_raw:.2f} → {r.bits_skewed_centred:.2f} | {r.participation_ratio:.0f} | "
                 f"{r.get('cos_mean_vs_en_mean', np.nan):.3f} |")
    # -------- S3
    cur, nee, flo, pqr, ff = t["effort_curve"], t["effort_needed"], t["effort_floor"], t["pqrr_vs_flat"], t["fixed_fraction"]
    L += ["", "## 2. Search effort at 950k, BGE-M3 (S3/M2)", "", "### 2.1 ANN-Recall@10 by efSearch (HNSW-FP32, corpus order), half B", "",
          "| efSearch | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|" + "---|" * 6]
    h = cur[(cur.family == "hnsw32_f32") & (cur.half == "B")].pivot(index="param", columns="lang", values="ann_r10")
    for p_, r in h.iterrows():
        L.append(f"| {p_} | " + " | ".join(f"{r[l]:.3f}" for l in LANG_ORDER) + " |")
    L += ["", "### 2.2 ANN-Recall@10 by nprobe (IVF-FP32, nlist 4,096), half B", "",
          "| nprobe (share probed) | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|" + "---|" * 6]
    h = cur[(cur.family == "ivf_f32") & (cur.half == "B")].pivot(index="param", columns="lang", values="ann_r10")
    for p_, r in h.iterrows():
        L.append(f"| {p_} ({p_ / 4096:.1%}) | " + " | ".join(f"{r[l]:.3f}" for l in LANG_ORDER) + " |")
    L += ["", "### 2.3 Effort needed for equal agreement (interpolated in log effort; ratio to English)", "",
          "| Structure | Target | Half | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|---|---|" + "---|" * 6]
    for (fam, tgt, half), g in nee.groupby(["family", "target", "half"], sort=False):
        g = g.set_index("lang")
        cells = []
        for l in LANG_ORDER:
            r = g.loc[l]
            if r.status == "not_reached":
                cells.append("not reached")
            else:
                cells.append(f"{'≤' if r.status == 'at_grid_start' else ''}{r.effort:.0f}"
                             + (f" (×{r.ratio_to_en:.2f})" if l != "en" and np.isfinite(r.ratio_to_en) else ""))
        L.append(f"| {fam} | {tgt} | {half} | " + " | ".join(cells) + " |")
    L += ["", "### 2.4 Smallest effort whose one-sided bound clears −1 point (−0.5 in brackets)", "",
          "| Structure | Half | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|---|" + "---|" * 6]
    for (fam, half), g in flo.groupby(["family", "half"]):
        if fam not in ("hnsw32_f32", "ivf_f32", "ivf_pq64_rr10"):
            continue
        a = g[g.threshold == -MARGIN].set_index("lang")
        s = g[g.threshold == -SAFE].set_index("lang")
        fmt = lambda r: ("none" if not np.isfinite(r.first_passing) else f"{r.first_passing:.0f}") + ("" if r.all_larger_pass or not np.isfinite(r.first_passing) else "†")
        L.append(f"| {fam} | {half} | " + " | ".join(f"{fmt(a.loc[l])} ({fmt(s.loc[l])})" for l in LANG_ORDER) + " |")
    L += ["", "† = a larger setting on the grid fails again (noise at the floor).", "",
          "### 2.5 IVF-PQ + re-rank vs IVF-FP32 at the same nprobe (ANN-Recall@10, half B)", "",
          "| nprobe | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|" + "---|" * 6]
    h = pqr[pqr.half == "B"]
    for p_, g in h.groupby("nprobe"):
        g = g.set_index("lang")
        L.append(f"| {p_} | " + " | ".join(f"{g.loc[l, 'ann_r10_pqrr']:.3f} vs {g.loc[l, 'ann_r10_ivf_f32']:.3f}" for l in LANG_ORDER) + " |")
    L += ["", "### 2.6 Fixed probed fraction (nprobe = nlist/32 = 3.1%), BGE-M3 main runs, half B: Δ points / ANN-R@10", "",
          "| Size | nprobe | " + " | ".join(NAMES[l] for l in LANG_ORDER) + " |", "|---|---|" + "---|" * 6]
    for (tier, np_), g in ff[ff.half == "B"].groupby(["tier", "nprobe"]):
        g = g.set_index("lang")
        L.append(f"| {TIER_LABEL[tier]} | {np_} ({np_ / NLIST[tier]:.1%}) | "
                 + " | ".join(f"{_p(g.loc[l, 'delta'])} / {g.loc[l, 'ann_r10']:.3f}" for l in LANG_ORDER) + " |")
    # -------- S8
    vb, vs, vg = t["variance_builds"], t["variance_summary"], t["variance_gap"]
    L += ["", "## 3. Build variance at 950k, BGE-M3 (S8; en, te, ur)", "",
          "Range of ANN-Recall@10 over builds (HNSW: corpus order + 3 shuffled orders; IVF: k-means seeds 13-15) "
          "against the language gap over every pairing of builds. Half B.", "",
          "| Setting | Lang | ANN-R@10 range | Δ range (points) | bound range (points) | passes −1 pt |",
          "|---|---|---|---|---|---|"]
    for _, r in vs[vs.half == "B"].sort_values(["structure", "param", "lang"]).iterrows():
        L.append(f"| {r.structure} {'ef' if r.structure == 'hnsw' else 'np'}{r.param} | {r.lang} | "
                 f"{r.ann_min:.3f}–{r.ann_max:.3f} | {_p(r.delta_min)} to {_p(r.delta_max)} | "
                 f"{_p(r.lo_min)} to {_p(r.lo_max)} | {'all' if r.passes_all else 'some' if r.passes_any else 'none'} |")
    L += ["", "| Setting | Lang | ANN-R@10 gap (L − en) over pairings | largest within-language range | same sign in every pairing |",
          "|---|---|---|---|---|"]
    for _, r in vg[vg.half == "B"].sort_values(["structure", "param", "lang"]).iterrows():
        L.append(f"| {r.structure} {'ef' if r.structure == 'hnsw' else 'np'}{r.param} | {r.lang} | "
                 f"{r.ann_gap_mean:+.3f} [{r.ann_gap_min:+.3f}, {r.ann_gap_max:+.3f}] | {r.ann_spread_max:.3f} | "
                 f"{'yes' if r.ann_gap_same_sign else 'no'} |")
    # -------- S7
    cal, lat = t["calibration"], t["latency"]
    L += ["", "## 4. Latency at 950k, BGE-M3 (S7)", "", "### 4.1 Per-session timing references", "",
          "| Session | full scan b1 P50 (ms) | HNSW ef128 b1 P50 (ms) | HNSW build 50k (s) | matmul GFLOP/s |", "|---|---|---|---|---|"]
    for _, r in cal.iterrows():
        L.append(f"| {r.session} | {r.flat_b1_p50:.2f} (×{r.flat_b1_p50_vs_first:.3f}) | {r.hnsw_ef128_b1_p50:.3f} "
                 f"(×{r.hnsw_ef128_b1_p50_vs_first:.3f}) | {r.hnsw_build_50k_s:.1f} | {r.matmul_gflops:.0f} |")
    lb = lat[(lat.model == "bge-m3") & (lat.tier == "full")]
    same = lb.groupby("lang").same_session_as_en.first()
    hdr = " | ".join(NAMES[l] + ("" if same.get(l, True) else " †") for l in LANG_ORDER)
    L += ["", "### 4.2 Single-thread batch-1 P50 (ms)", "",
          "† = timed in a different session from English. Compare a column with English only without †.", "",
          "| Setting | MB | " + hdr + " |", "|---|---|" + "---|" * 6]
    order = lb[lb.lang == "en"].sort_values("b1_ms_p50").config
    for c in order:
        g = lb[lb.config == c].set_index("lang")
        L.append(f"| {c} | {g.loc['en', 'index_mb']:.0f} | " + " | ".join(
            f"{g.loc[l, 'b1_ms_p50']:.2f}" if l in g.index else "–" for l in LANG_ORDER) + " |")
    mf = t["machine_factor"]
    L += ["", "### 4.3 Machine difference per full-scan kernel (language-independent cost)", "",
          "Ratio of the mean P50 in the other session to the English session; spread = max/min − 1 within a session.", "",
          "| Setting | factor | spread, English session | spread, other session |", "|---|---|---|---|"]
    for _, r in mf.iterrows():
        L.append(f"| {r.config} | ×{r.factor:.3f} | {r.within_ref_spread:.1%} | {r.within_other_spread:.1%} |")
    rs = cal.set_index("session")
    if len(rs) > 1 and len(mf):
        L += ["", f"The synthetic full-scan reference predicts ×{rs.flat_b1_p50_vs_first.iloc[1]:.3f} for every kernel, and the "
              f"HNSW reference ×{rs.hnsw_ef128_b1_p50_vs_first.iloc[1]:.3f}; the measured kernels range "
              f"×{mf.factor.min():.2f}–×{mf.factor.max():.2f}, so neither reference can rescale across sessions."]
    L += ["", "### 4.4 Graph and IVF search, same session as English: P50 relative to English", "",
          "| Setting | " + " | ".join(NAMES[l] for l in LANG_ORDER if same.get(l, False) and l != "en") + " |",
          "|---|" + "---|" * sum(1 for l in LANG_ORDER if same.get(l, False) and l != "en")]
    for c in order:
        if _family(c) == "flat":
            continue
        g = lb[lb.config == c].set_index("lang")
        L.append(f"| {c} | " + " | ".join(f"×{g.loc[l, 'p50_vs_en_raw']:.2f}" for l in LANG_ORDER
                                          if same.get(l, False) and l != "en") + " |")
    # -------- B6
    ce = t["cost_equal"]
    L += ["", "## 5. Cost of equal treatment (B6), BGE-M3 950k", "",
          "Candidates: the 24 timed settings. Choice on half A (one-sided bound ≥ −0.5 points), check on half B "
          "(bound ≥ −1 point). Latency = single-thread P50 in that language's session.", "",
          "| Pick | Lang | Setting | P50 ms | MB | Δ A / bound A | Δ B / bound B | holds on B | × own fastest |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ce.iterrows():
        L.append(f"| {r.pick} | {r.lang} | {r.config} | {r.b1_ms_p50:.2f} | {r.index_mb:.0f} | {_p(r.delta_A)} / {_p(r.lo_A)} | "
                 f"{_p(r.delta_B)} / {_p(r.lo_B)} | {'yes' if r.passes_B else 'NO'} | "
                 f"{'' if not np.isfinite(r.vs_own_fastest) else f'×{r.vs_own_fastest:.2f}'} |")
    ch = t["cost_equal_hnsw"]
    L += ["", "### 5.1 HNSW-FP32 on the fine efSearch grid", "",
          "Smallest efSearch whose half-A bound clears the threshold and stays above it at every larger efSearch. "
          "The fine grid was not timed one query at a time, and its all-thread batch times (one pass, kept in "
          "cost_equal_hnsw.csv) are not even monotone in efSearch, so only the efSearch ratio is reported.", "",
          "| Half-A threshold | Lang | efSearch | × English | bound A | bound B | holds on B |",
          "|---|---|---|---|---|---|---|"]
    for _, r in ch.sort_values(["half_a_threshold", "lang"], key=lambda s: s.map(
            {l: i for i, l in enumerate(LANG_ORDER)}) if s.name == "lang" else -s).iterrows():
        if not np.isfinite(r.efSearch):
            L.append(f"| {_p(r.half_a_threshold)} | {r.lang} | none on the grid | | | | |")
            continue
        L.append(f"| {_p(r.half_a_threshold)} | {r.lang} | {r.efSearch:.0f} | ×{r.ef_vs_en:.2f} | {_p(r.lo_A)} | "
                 f"{_p(r.lo_B)} | {'yes' if r.passes_B else 'NO'} |")
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------ figures
def binary_pooled(fpq: pd.DataFrame) -> pd.DataFrame:
    """Jointly answered drop-out, Indian minus English, pooled over the five languages, per binary variant."""
    from .conditional import pooled
    keep = {"flat_f32", *[v + s for v in VARIANTS for s in ("", RR)]}
    p = pooled(fpq[(fpq.collection == "msmarco") & fpq.config.isin(keep)])
    return p[p.estimand == "dropout"].drop(columns=["in_family", "estimand"]).reset_index(drop=True)


def make_figures(t: dict, figdir: Path) -> None:
    """followup_binary: pooled drop-out gap per binary variant (e5-base 300k, BGE-M3 950k, ± re-rank), both halves.
    followup_effort_bge-m3_950k: ANN-Recall@10 against efSearch (HNSW) and nprobe (IVF), half B, English in
    blue and the five Indian languages in grey (house style of conditional_figs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .conditional_figs import AXIS, BLUE, GREY, GRID, INK, INK2, ORANGE, _grid, _style

    figdir.mkdir(parents=True, exist_ok=True)
    _style(plt)
    bp = t["binary_pooled"]
    panels = [("e5-base", "300k", False, "e5-base 300k"), ("e5-base", "300k", True, "e5-base 300k + re-rank"),
              ("bge-m3", "full", False, "BGE-M3 950k"), ("bge-m3", "full", True, "BGE-M3 950k + re-rank")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
    y = np.arange(len(VARIANTS))[::-1]
    for ax, (model, tier, rr, title) in zip(axes, panels):
        _grid(ax)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        for half, color, off, filled in (("B", BLUE, 0.13, True), ("A", ORANGE, -0.13, False)):
            for yi, v in zip(y, VARIANTS):
                h = bp[(bp.model == model) & (bp.tier == tier) & (bp.half == half) & (bp.config == v + (RR if rr else ""))]
                if h.empty:
                    continue
                r = h.iloc[0]
                ax.plot([r.lo95 * 100, r.hi95 * 100], [yi + off] * 2, color=color, linewidth=1.4, solid_capstyle="round")
                ax.plot(r["diff"] * 100, yi + off, "o", ms=5, color=color, mfc=color if filled else "white", mew=1.4)
        ax.set_title(title, loc="left", fontsize=7.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([VLABEL[v] for v in VARIANTS])
    fig.text(0.56, 0.015, "Extra drop-out in the Indian languages on jointly answered queries (points, pooled, 95% CI)",
             ha="center", fontsize=7.5, color=INK2)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=5, linewidth=1.4, label="Half B (confirmatory)"),
                        Line2D([], [], color=ORANGE, marker="o", ms=5, mfc="white", linewidth=1.4, label="Half A (replication)")],
               loc="upper right", ncol=2, fontsize=7, bbox_to_anchor=(1.0, 1.02))
    fig.tight_layout(rect=(0, 0.05, 1, 0.93), w_pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"followup_binary.{ext}", dpi=300)
    plt.close(fig)

    cur = t["effort_curve"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, fam, xl, title in ((axes[0], "hnsw32_f32", "efSearch", "HNSW FP32 (M 32), 950k"),
                               (axes[1], "ivf_f32", "nprobe (of 4,096 lists)", "IVF FP32, 950k")):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.tick_params(length=2, width=0.6)
        g = cur[(cur.model == "bge-m3") & (cur.tier == "full") & (cur.family == fam) & (cur.half == "B")]
        for lang in [l for l in LANG_ORDER if l != "en"] + ["en"]:
            h = g[g.lang == lang].sort_values("param")
            en = lang == "en"
            ax.plot(h.param, h.ann_r10, marker="o", ms=3.2 if not en else 4, lw=1.0 if not en else 2.0,
                    color=BLUE if en else GREY, zorder=3 if en else 2)
        ax.set_xscale("log", base=2)
        ps = sorted(g.param.unique())
        ax.set_xticks(ps)
        ax.set_xticklabels(["" if p in (160, 192) else str(p) for p in ps], fontsize=6.5)
        ax.minorticks_off()
        ax.set_xlabel(xl)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
    axes[0].set_ylabel("ANN-Recall@10 (half B)")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=2.0, marker="o", ms=4, label="English"),
                        Line2D([], [], color=GREY, lw=1.0, marker="o", ms=3.2, label="Hindi, Bengali, Tamil, Telugu, Urdu")],
               loc="upper right", ncol=2, fontsize=7, bbox_to_anchor=(1.0, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"followup_effort_bge-m3_950k.{ext}", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ driver
def run(results: str, zip_path: str, log=print, figures: bool = True) -> dict:
    res = Path(results)
    out = res / "followup"
    fpq = _str(pd.read_parquet(out / "per_query.parquet"))
    fcfg = _str(pd.read_csv(out / "configs.csv"))
    mpq = _str(pd.read_parquet(res / "per_query.parquet"))
    fz = FollowupZip(zip_path)
    t = {}
    t["binary"] = binary_table(fpq, fz, fcfg)
    t["binary_joint"] = binary_joint(fpq)
    t["closure"], t["closure_pooled"] = closure(fpq)
    t["geometry"] = geometry_table(fz)
    t["effort_curve"] = effort_curve(fpq, fcfg)
    t["effort_needed"] = effort_needed(t["effort_curve"])
    t["effort_floor"] = effort_floor(t["effort_curve"])
    t["pqrr_vs_flat"] = pqrr_vs_flat(t["effort_curve"])
    t["fixed_fraction"] = fixed_fraction(mpq)
    t["variance_builds"], t["variance_summary"], t["variance_gap"] = variance(fpq)
    t["calibration"] = calibration(fz)
    t["latency"] = latency_table(fz, t["calibration"])
    t["machine_factor"] = machine_factor(t["latency"])
    t["cost_equal"] = cost_equal(mpq, fpq, t["latency"])
    t["cost_equal_hnsw"] = cost_equal_hnsw(t["effort_curve"], t["latency"])
    t["binary_pooled"] = binary_pooled(fpq)
    for name, df in t.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(t, mpq), encoding="utf-8")
    if figures:
        make_figures(t, res / "figures")
    log(f"followup: {len(t)} tables -> {out}")
    return t


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    p.add_argument("--zip", default="data/results/followup.zip")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    run(a.results, a.zip, figures=not a.no_figures)


if __name__ == "__main__":
    main()
