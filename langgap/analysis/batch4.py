"""Batch-4 analysis: two more encoders and two more languages (pre-submission review items M4 and B2).

    python -m langgap.analysis.batch4 ids --zips data/results/batch4_a.zip data/results/batch4_b.zip --ids data/results/ids
    python -m langgap.analysis.score --runs data/results/batch4_a.zip data/results/batch4_b.zip \
        --ids data/results/ids --out data/results/batch4
    python -m langgap.analysis.batch4 analyse --results data/results --zips data/results/batch4_a.zip data/results/batch4_b.zip

Inputs: the batch-4 runs (``notebooks/batch4_experiments.ipynb``) scored into ``{results}/batch4/``, and the main runs'
``{results}/per_query.parquet`` (BGE-M3 and multilingual-e5-base at 300k; English for the added languages).
Everything here is at 300k passages, MSMARCO-XI. Half B is confirmatory, half A the replication.

PRE-DECLARED ANALYSIS (fixed on 31 Oct 2026, 18:30 IST, before any batch-4 result existed; the runs were still
in progress and nothing from them had been scored or seen).

H1 (M4, two more encoders). For multilingual-e5-large and Qwen3-Embedding-0.6B: the jointly answered drop-out
    difference (language minus English) for the M1 family {binary, PQ (d/16 bytes), RaBitQ 1-bit, binary + re-rank,
    HNSW-FP32 efSearch 128, IVF-FP32 nprobe 128} x {hi, bn, ta, te, ur}; paired t-test, Holm within model x half
    (30 tests). Prediction: positive (more drop-out in the Indian languages), as for BGE-M3 and e5-base.
H2 (B2, two more languages). BGE-M3: Assamese and Odia against English (English from the main runs: same queries,
    same passages), the same six settings x 2 languages, Holm within half (12 tests). Prediction: positive.
H3 (B2, dose-response; exploratory by design). Across the 22 (encoder, language) units at 300k (BGE-M3, e5-base,
    e5-large, Qwen3 x five Indian languages, plus BGE-M3 Assamese and Odia): Spearman correlation between the H1
    statistic (half B) and the exact-quality ratio nDCG@10(language) / nDCG@10(English), per setting. Predicted sign:
    negative for binary, PQ, RaBitQ 1-bit and IVF; none for HNSW ef128 or binary + re-rank. Reported with the
    correlations within each encoder and an OLS slope with encoder fixed effects. The units share queries and
    passages, so the permutation p-value is descriptive, not confirmatory.
Descriptive (no claims beyond description): exact quality and headroom per encoder x language; loss and one-sided
    bound of every setting (which settings stay within one point in every language, per encoder); the batch-2
    centred-binary closure and geometry on the new encoders (``followup.closure``: its family and Holm, applied as a
    replication).

Writes under {results}/batch4/: headroom.csv, h1_joint.csv, h1_pooled.csv, h2_joint.csv, h2_pooled.csv,
dose_units.csv, dose.csv, safe.csv, binary.csv, closure.csv, closure_pooled.csv, geometry.csv, SUMMARY.md;
figure {results}/figures/batch4_dose (PNG + PDF).
"""
from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from . import conditional as C
from . import followup as FA
from . import rq as RQ
from . import stats as _stats

NEW_MODELS = ["e5-large", "qwen3-0.6b"]
ALL_MODELS = ["bge-m3", "e5-base", "e5-large", "qwen3-0.6b"]
MODEL_LABEL = {"bge-m3": "BGE-M3", "e5-base": "mE5-base", "e5-large": "mE5-large", "qwen3-0.6b": "Qwen3-0.6B"}
EXTRA = ["as", "or"]
LANGS = ["en", "hi", "bn", "ta", "te", "ur", "as", "or"]
NAMES = {**_stats.NAMES, "as": "Assamese", "or": "Odia"}
TIER = "300k"
SETTINGS = ["flat_bin", "flat_pq", "flat_rabitq1", "flat_bin_rr10", "hnsw32_f32_ef128", "ivf_f32_np128"]
SET_LABEL = {"flat_bin": "binary", "flat_pq": "PQ d/16", "flat_rabitq1": "RaBitQ 1-bit", "flat_bin_rr10": "binary + re-rank",
             "hnsw32_f32_ef128": "HNSW ef128", "ivf_f32_np128": "IVF np128"}
PREDICTED = {"flat_bin": -1, "flat_pq": -1, "flat_rabitq1": -1, "ivf_f32_np128": -1, "hnsw32_f32_ef128": 0, "flat_bin_rr10": 0}
N_PERM, SEED = 10_000, 13


def setting_of(config: str) -> str | None:
    """Map a config name to its family setting (PQ at d/16 bytes is 'flat_pq' whatever d is)."""
    if re.fullmatch(r"flat_pq\d+", config):
        return "flat_pq"
    return config if config in SETTINGS else None


# ------------------------------------------------------------------ inputs
def copy_ids(zips: list[str], ids_dir: str) -> list[Path]:
    """Copy b4/ids/*.txt (passage order of the added languages) out of the result zips for the scorer."""
    out = []
    Path(ids_dir).mkdir(parents=True, exist_ok=True)
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if re.search(r"(^|/)ids/[^/]+\.txt$", n):
                    dst = Path(ids_dir) / Path(n).name
                    with z.open(n) as src, open(dst, "wb") as f:
                        shutil.copyfileobj(src, f)
                    out.append(dst)
    return out


def panel(main: pd.DataFrame, b4: pd.DataFrame) -> pd.DataFrame:
    """Every 300k MSMARCO-XI unit: BGE-M3 and e5-base from the main runs, the rest from batch 4."""
    m = main[(main.collection == "msmarco") & (main.tier == TIER) & main.model.isin(["bge-m3", "e5-base"])]
    b = b4[(b4.collection == "msmarco") & (b4.tier == TIER)]
    keys = ["model", "lang"]
    clash = set(map(tuple, m[keys].drop_duplicates().values)) & set(map(tuple, b[keys].drop_duplicates().values))
    assert not clash, f"unit in both the main and the batch-4 results: {clash}"
    return pd.concat([m, b], ignore_index=True)


# ------------------------------------------------------------------ tables
def headroom(p: pd.DataFrame) -> pd.DataFrame:
    ex = p[p.config == "flat_f32"]
    rows = []
    for (model, half, lang), g in ex.groupby(["model", "half", "lang"]):
        rows.append({"model": model, "half": half, "lang": lang, "n": len(g), "exact_ndcg10": float(g.ndcg10.mean()),
                     "answered": float((g.ndcg10 > 0).mean())})
    h = pd.DataFrame(rows)
    en = h[h.lang == "en"].set_index(["model", "half"]).exact_ndcg10
    h["ratio_to_en"] = h.exact_ndcg10.values / en.reindex(list(zip(h.model, h.half))).values
    return h


def _family_only(pq: pd.DataFrame) -> pd.DataFrame:
    return pq[(pq.config == "flat_f32") | pq.config.map(lambda c: setting_of(c) is not None).astype(bool)]


def h1(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = _family_only(p[p.model.isin(NEW_MODELS)])
    joint, _ = C.joint_and_rank1(sub)
    _stats._IDX.clear()
    pooled = C.pooled(sub)
    return joint, pooled[pooled.estimand == "dropout"].reset_index(drop=True)


def h2(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = _family_only(p[(p.model == "bge-m3") & p.lang.isin(["en", *EXTRA])])
    joint, _ = C.joint_and_rank1(sub, langs=EXTRA)
    _stats._IDX.clear()
    pooled = C.pooled(sub, EXTRA)
    return joint, pooled[pooled.estimand == "dropout"].reset_index(drop=True)


def dose(p: pd.DataFrame, head: pd.DataFrame, joint_new: pd.DataFrame, joint_extra: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (encoder, language) unit and setting: drop-out excess and exact-quality ratio; correlations per setting."""
    base = _family_only(p[p.model.isin(["bge-m3", "e5-base"])])
    joint_base, _ = C.joint_and_rank1(base)
    _stats._IDX.clear()
    j = pd.concat([joint_base, joint_new, joint_extra], ignore_index=True)
    j = j[j.in_family].copy()                    # the pre-declared family: PQ at d/16 only (not d/8)
    j["setting"] = j.config.map(setting_of)
    hr = head.set_index(["model", "half", "lang"]).ratio_to_en
    j["ratio"] = hr.reindex(list(zip(j.model, j.half, j.lang))).values
    units = j[["model", "half", "lang", "setting", "config", "n", "dropout_en", "dropout_lang", "dropout_diff",
               "dropout_lo95", "dropout_hi95", "ratio"]].rename(columns={"dropout_diff": "excess"})
    rows = []
    rng = np.random.default_rng(SEED)
    for (half, setting), g in units.groupby(["half", "setting"]):
        g = g.dropna(subset=["excess", "ratio"])
        if len(g) < 3:
            continue
        rho = _spearman(g.ratio.values, g.excess.values)
        # permutation null: shuffle the ratio ranks across units (vectorised Spearman = Pearson on ranks)
        rx, ry = sst.rankdata(g.ratio.values), sst.rankdata(g.excess.values)
        P = rng.permuted(np.tile(rx, (N_PERM, 1)), axis=1)
        P = P - P.mean(1, keepdims=True)
        yc = ry - ry.mean()
        den = np.sqrt((P ** 2).sum(1) * (yc ** 2).sum())
        perm = np.divide(P @ yc, den, out=np.full(N_PERM, np.nan), where=den > 0)
        within = {}
        for m, gm in g.groupby("model"):
            within[m] = _spearman(gm.ratio.values, gm.excess.values) if len(gm) >= 3 else np.nan
        X = np.column_stack([g.ratio.values] + [(g.model == m).astype(float).values for m in sorted(set(g.model))])
        slope = float(np.linalg.lstsq(X, g.excess.values, rcond=None)[0][0])
        pred = PREDICTED[setting]
        rows.append({"half": half, "setting": setting, "units": len(g), "spearman": rho,
                     "perm_p_two_sided": float((np.abs(perm) >= abs(rho) - 1e-12).mean()) if np.isfinite(rho) else np.nan,
                     **{f"spearman_within_{m}": within.get(m, np.nan) for m in ALL_MODELS},
                     "slope_encoder_fe": slope, "predicted_sign": pred,
                     "sign_as_predicted": (np.sign(rho) == pred) if pred else np.nan})
    return units.reset_index(drop=True), pd.DataFrame(rows)


def _spearman(x, y) -> float:
    """Spearman correlation, NaN (no warning) when either input is constant."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(sst.spearmanr(x, y)[0])


def safe(p: pd.DataFrame) -> pd.DataFrame:
    d = RQ.per_query_delta(p)
    ni = RQ.noninferiority(d)
    _stats._IDX.clear()
    return ni


def binary_parts(b4: pd.DataFrame, zips: list[str], cfg: pd.DataFrame):
    """Centred-binary tables of followup.py on the batch-4 units (each unit read from the zip that holds it)."""
    bins, geos = [], []
    for zp in zips:
        fz = FA.FollowupZip(zp)
        have = {tuple(n.split("/")[1:5]) for n in fz.names if n.startswith("res/") and n.endswith("/unit.json")}
        sub = b4[[(m, c, t, l) in have for m, c, t, l in zip(b4.model, b4.collection, b4.tier, b4.lang)]]
        if len(sub):
            bins.append(FA.binary_table(sub, fz, cfg))
        if any(n.startswith("geom/") and n.endswith(".json") for n in fz.names):
            geos.append(FA.geometry_table(fz))
    binary = pd.concat(bins, ignore_index=True) if bins else pd.DataFrame()
    geom = pd.concat(geos, ignore_index=True) if geos else pd.DataFrame()
    if b4.config.isin([v + "_rr10" for v in FA.CENTRED]).any():
        cl, cp = FA.closure(b4)
    else:
        cl, cp = pd.DataFrame(), pd.DataFrame()
    return binary, cl, cp, geom


# ------------------------------------------------------------------ summary
def _p(x, signed=True):
    return "–" if x is None or not np.isfinite(x) else (f"{x * 100:+.1f}" if signed else f"{x * 100:.1f}")


def summary(t: dict) -> str:
    L = ["# Batch 4: two more encoders and two more languages (review M4, B2)", "",
         "Generated by `python -m langgap.analysis.batch4`. MSMARCO-XI, 300k passages. Points = nDCG@10 × 100. "
         "Half B confirmatory, half A replication. The hypotheses (H1–H3) were fixed in the module docstring on "
         "31 Oct 2026 before any batch-4 result existed.", ""]
    h = t["headroom"]
    langs = [l for l in LANGS if l in set(h.lang)]
    L += ["## 1. Exact nDCG@10 and share answered (half B)", "",
          "| Encoder | " + " | ".join(NAMES[l] for l in langs) + " |", "|---|" + "---|" * len(langs)]
    for m in [m for m in ALL_MODELS if m in set(h.model)]:
        g = h[(h.model == m) & (h.half == "B")].set_index("lang")
        L.append(f"| {MODEL_LABEL[m]} | " + " | ".join(
            f"{g.loc[l, 'exact_ndcg10']:.3f} ({g.loc[l, 'answered']:.0%})" if l in g.index else "–" for l in langs) + " |")
    for key, title, cols in (("h1_joint", "## 2. H1: jointly answered drop-out, English → language (new encoders)", C.INDIC),
                             ("h2_joint", "## 3. H2: Assamese and Odia (BGE-M3)", EXTRA)):
        j = t[key]
        L += ["", title, "", "Difference in points with 95% CI; * = Holm p < 0.05 within model × half.", ""]
        for m in [m for m in ALL_MODELS if m in set(j.model)]:
            L += [f"**{MODEL_LABEL[m]}**", "", "| Setting | Half | " + " | ".join(NAMES[l] for l in cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
            g = j[(j.model == m) & j.in_family]
            for s in SETTINGS:
                for half in ("B", "A"):
                    hh = g[(g.config.map(setting_of) == s) & (g.half == half)].set_index("lang")
                    if hh.empty:
                        continue
                    cells = []
                    for l in cols:
                        if l not in hh.index:
                            cells.append("–")
                            continue
                        r = hh.loc[l]
                        cells.append(f"{r.dropout_en:.1%}→{r.dropout_lang:.1%} ({_p(r.dropout_diff)} [{_p(r.dropout_lo95)}, "
                                     f"{_p(r.dropout_hi95)}]){'*' if r.dropout_p_holm < 0.05 else ''}")
                    L.append(f"| {SET_LABEL[s]} | {half} | " + " | ".join(cells) + " |")
            L.append("")
        n_sig = j[j.in_family].groupby(["model", "half"]).apply(lambda g: f"{int((g.dropout_p_holm < 0.05).sum())}/{len(g)}")
        L.append("Holm-significant: " + "; ".join(f"{MODEL_LABEL[m]} half {h_}: {v}" for (m, h_), v in n_sig.items()))
    d = t["dose"]
    L += ["", "## 4. H3: dose-response across encoder × language units (exploratory)", "",
          "Spearman between drop-out excess and exact-quality ratio (language / English), half B; within-encoder "
          "correlations; OLS slope with encoder fixed effects (points of excess per unit of ratio).", "",
          "| Setting | Half | Units | ρ (perm. p) | predicted | " + " | ".join(MODEL_LABEL[m] for m in ALL_MODELS) + " | slope |",
          "|---|---|---|---|---|" + "---|" * len(ALL_MODELS) + "---|"]
    for _, r in d.sort_values(["setting", "half"], ascending=[True, False]).iterrows():
        pred = {-1: "negative", 0: "none"}[r.predicted_sign]
        L.append(f"| {SET_LABEL[r.setting]} | {r.half} | {r.units} | {r.spearman:+.2f} ({r.perm_p_two_sided:.3f}) | {pred} | "
                 + " | ".join("–" if not np.isfinite(r[f"spearman_within_{m}"]) else f"{r[f'spearman_within_{m}']:+.2f}"
                              for m in ALL_MODELS) + f" | {r.slope_encoder_fe * 100:+.1f} |")
    s = t["safe"]
    L += ["", "## 5. Settings within one point in every language (one-sided 95% bound ≥ −1 point, half B)", ""]
    for m in [m for m in ALL_MODELS if m in set(s.model)]:
        g = s[s.model == m]
        ok = g.groupby("config").passes.all()
        L.append(f"- **{MODEL_LABEL[m]}** ({g.lang.nunique()} languages): " + ", ".join(sorted(ok[ok].index)))
    L.append("")
    return "\n".join(L)


def make_figure(units: pd.DataFrame, figdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .conditional_figs import AXIS, GRID, INK, INK2, _style
    _style(plt)
    figdir.mkdir(parents=True, exist_ok=True)
    shown = ["flat_bin", "flat_pq", "flat_rabitq1", "ivf_f32_np128", "hnsw32_f32_ef128"]
    marks = {"bge-m3": "o", "e5-base": "s", "e5-large": "^", "qwen3-0.6b": "D"}
    fig, axes = plt.subplots(1, len(shown), figsize=(7.0, 2.2), sharey=False)
    u = units[units.half == "B"]
    for ax, s in zip(axes, shown):
        g = u[u.setting == s]
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=0.6)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        for m, gm in g.groupby("model"):
            extra = gm.lang.isin(EXTRA)
            ax.plot(gm.ratio[~extra], gm.excess[~extra] * 100, marks[m], ms=4, color=INK, mfc=INK, linestyle="none")
            ax.plot(gm.ratio[extra], gm.excess[extra] * 100, marks[m], ms=4.5, color=INK, mfc="white", linestyle="none")
        ax.set_title(SET_LABEL[s], loc="left", fontsize=7.5, color=INK)
        ax.tick_params(labelsize=6.5, length=2)
    axes[0].set_ylabel("Extra drop-out (points)")
    fig.text(0.5, 0.02, "Exact nDCG@10, language / English (300k, half B)", ha="center", fontsize=7.5, color=INK2)
    fig.legend(handles=[Line2D([], [], marker=marks[m], color=INK, linestyle="none", ms=4, label=MODEL_LABEL[m]) for m in ALL_MODELS]
               + [Line2D([], [], marker="o", color=INK, mfc="white", linestyle="none", ms=4.5, label="Assamese, Odia")],
               loc="upper right", ncol=5, fontsize=6.5, bbox_to_anchor=(1.0, 1.03))
    fig.tight_layout(rect=(0, 0.06, 1, 0.9), w_pad=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"batch4_dose.{ext}", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ driver
def analyse(results: str, zips: list[str], log=print, figures: bool = True) -> dict:
    res = Path(results)
    out = res / "batch4"
    b4 = C._str(pd.read_parquet(out / "per_query.parquet"))
    cfg = C._str(pd.read_csv(out / "configs.csv"))
    main = C._str(pd.read_parquet(res / "per_query.parquet"))
    p = panel(main, b4)
    t = {"headroom": headroom(p)}
    t["h1_joint"], t["h1_pooled"] = h1(p)
    t["h2_joint"], t["h2_pooled"] = h2(p)
    t["dose_units"], t["dose"] = dose(p, t["headroom"], t["h1_joint"], t["h2_joint"])
    t["safe"] = safe(p)
    t["binary"], t["closure"], t["closure_pooled"], t["geometry"] = binary_parts(b4, zips, cfg)
    for name, df in t.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "SUMMARY.md").write_text(summary(t), encoding="utf-8")
    if figures:
        make_figure(t["dose_units"], res / "figures")
    log(f"batch4: {len(t)} tables -> {out}")
    return t


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ids", help="copy the added languages' passage order out of the zips (run before scoring)")
    a.add_argument("--zips", nargs="+", required=True)
    a.add_argument("--ids", default="data/results/ids")
    b = sub.add_parser("analyse")
    b.add_argument("--results", default="data/results")
    b.add_argument("--zips", nargs="+", required=True)
    b.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "ids":
        for f in copy_ids(args.zips, args.ids):
            print("wrote", f)
    else:
        analyse(args.results, args.zips, figures=not args.no_figures)


if __name__ == "__main__":
    main()
