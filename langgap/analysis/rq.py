"""RQ2–RQ4 analyses, the selection rule, and figures, from per_query.parquet and configs.csv.

    python -m langgap.analysis.rq --results data/results

The mixed model of the first version was removed (pre-submission review, S2): it included a reference
cell that is zero by construction and contrasted only 8-bit with FP32, so its likelihood-ratio test was
uninformative. The bootstrap interaction contrasts carry RQ2.

Writes under {results}/rq/:
    interaction.csv     RQ2: does a codec hurt more inside HNSW/IVF than in a flat scan? Per-query
                        interaction contrast with 95% bootstrap interval, per language and corpus size;
                        p_holm = Holm within (model, collection, contrast) over sizes × languages
    proxy.csv           RQ3: Spearman correlation between each label-free measure and ΔnDCG@10, per
                        language: across all settings ("settings", with a bootstrap interval over
                        settings), across settings losing < 2 points ("settings_lowloss"), and per query
    proxy_lolo.csv      RQ3: leave-one-language-out error when predicting ΔnDCG@10 from 1 − ANN-Recall,
                        calibrated either on points lost or on share of exact quality lost
    proxy_lolo_summary.csv  mean and worst-language error of the two calibrations
    cost.csv            RQ4: index size, build time, batch throughput, single-thread latency per setting
    noninferiority.csv  one-sided 95% lower bound of ΔnDCG@10 per (unit, setting) on the reporting half:
                        passes if ≥ −0.01; for MS MARCO also the same bound on half A (lo_A, delta_A)
    rule.csv            the selection rule on the reporting half (in-sample): smallest / fastest setting
                        within a memory budget that passes in every language, and the English-only choice
                        with the languages it fails
    rule_heldout.csv    the same rules chosen on half A (with a safety margin: half-A bound ≥ −0.01,
                        −0.0075 or −0.005) and checked on half B at −0.01
    rule_relative.csv   the in-sample rule with a relative floor: one-sided bound ÷ exact nDCG@10 ≥ −2% / −3%
    effort.csv          ANN-Recall@10 (halves A and B) and ΔnDCG@10 (half B) per HNSW/IVF search setting
    RULES.md            readable summary of the three rule tables
    scale.csv           ΔnDCG@10 and relative loss by corpus size for selected settings
and figures under {results}/figures/ (PNG + PDF).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from .stats import B, LANG_ORDER, NAMES, SEED, boot, boot_idx, holm, reporting

MARGIN = 0.01
LOWLOSS = 0.02                      # "low-loss" settings for the RQ3 check: |ΔnDCG@10| < 2 points
SAFETY = [0.01, 0.0075, 0.005]      # half-A thresholds for the held-out rule
REL_FLOORS = [0.02, 0.03]
BUDGETS_MB = [128, 256, 512, 1024, 2048, 4096]
INDIC = ["hi", "bn", "ta", "te", "ur"]


def _str(df):
    for c in ("model", "collection", "tier", "lang", "config", "half"):
        if c in df:
            df[c] = df[c].astype(str)
    return df


def per_query_delta(pq: pd.DataFrame, metric: str = "ndcg10") -> pd.DataFrame:
    keys = ["model", "collection", "tier", "lang", "qid"]
    ex = pq[pq.config == "flat_f32"][keys + [metric]].rename(columns={metric: "exact"})
    d = pq.merge(ex, on=keys)
    d["delta"] = d[metric] - d["exact"]
    return d


# ------------------------------------------------------------------ RQ2
CONTRASTS = {  # name: (codec setting inside structure, f32 setting inside structure, flat codec setting)
    "sq8 x HNSW (ef512)": ("hnsw32_sq8_ef512", "hnsw32_f32_ef512", "flat_sq8"),
    "sq8 x HNSW (ef128)": ("hnsw32_sq8_ef128", "hnsw32_f32_ef128", "flat_sq8"),
    "sq8 x IVF (np128)": ("ivf_sq8_np128", "ivf_f32_np128", "flat_sq8"),
    "sq8 x IVF (np32)": ("ivf_sq8_np32", "ivf_f32_np32", "flat_sq8"),
    "PQ x IVF (np128)": ("ivf_pq{m}_np128", "ivf_f32_np128", "flat_pq{m}"),
    "PQ x IVF (np32)": ("ivf_pq{m}_np32", "ivf_f32_np32", "flat_pq{m}"),
}


def interaction(d: pd.DataFrame) -> pd.DataFrame:
    """Contrast = Δ(codec in structure) − Δ(f32 in structure) − Δ(codec in flat scan).
    0 = effects add up; < 0 = the codec hurts more inside the structure than in a flat scan."""
    rows = []
    for (model, coll, tier, lang), g in d.groupby(["model", "collection", "tier", "lang"]):
        w = g.pivot_table(index="qid", columns="config", values="delta")
        ivfpq = [re.match(r"ivf_pq(\d+)_np", c) for c in w.columns]
        m = next((x.group(1) for x in ivfpq if x), "64")   # PQ code size used inside IVF (d/16)
        for name, (a, b, c) in CONTRASTS.items():
            a, c = a.format(m=m), c.format(m=m)
            if not {a, b, c} <= set(w.columns):
                continue
            x = (w[a] - w[b] - w[c]).dropna().values
            r = boot(x)
            rows.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "contrast": name,
                         "delta_combined": float(w[a].mean()), "delta_structure": float(w[b].mean()),
                         "delta_codec_flat": float(w[c].mean()), "interaction": r["mean"],
                         "lo95": r["lo95"], "hi95": r["hi95"], "p": r["p"], "n": len(x)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = np.nan
        for _, idx in out.groupby(["model", "collection", "contrast"]).groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"]).values
    return out


# ------------------------------------------------------------------ RQ3
def proxy(pq: pd.DataFrame, d: pd.DataFrame, cfg: pd.DataFrame):
    rep = reporting(cfg_means(pq))
    rows = []
    rng = np.random.default_rng(SEED)
    for (model, coll, tier, lang), g in rep.groupby(["model", "collection", "tier", "lang"]):
        g = g[g.config != "flat_f32"]
        for level, h in (("settings", g), ("settings_lowloss", g[g["delta"].abs() < LOWLOSS])):
            if len(h) < 5:
                continue
            for p in ["ann_r10", "ann_r100"]:
                rho, pv = sst.spearmanr(h[p], h["delta"])
                x, y = h[p].values, h["delta"].values
                bs = []
                for _ in range(2000):                      # bootstrap over settings
                    i = rng.integers(0, len(h), len(h))
                    if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
                        bs.append(sst.spearmanr(x[i], y[i]).statistic)
                lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
                rows.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "proxy": p, "level": level,
                             "spearman": rho, "lo95": lo, "hi95": hi, "p": pv, "n": len(h)})
    dq = reporting(d)
    dq = dq[dq.config != "flat_f32"]
    for (model, coll, tier, lang), g in dq.groupby(["model", "collection", "tier", "lang"]):
        for p in ["ann_r10", "ann_r100"]:
            rho, pv = sst.spearmanr(g[p], g["delta"])
            rows.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "proxy": p, "level": "queries",
                         "spearman": rho, "lo95": np.nan, "hi95": np.nan, "p": pv, "n": len(g)})
    corr = pd.DataFrame(rows)
    lolo = []
    for (model, tier), g in rep[(rep.collection == "msmarco") & (rep.config != "flat_f32")].groupby(["model", "tier"]):
        for held in sorted(set(g.lang)):
            tr, te = g[g.lang != held], g[g.lang == held]
            for p in ["ann_r10", "ann_r100"]:
                for target in ["delta", "rel"]:     # predict points lost, or share of exact quality lost
                    b, a = np.polyfit(1 - tr[p], tr[target], 1)
                    pred = a + b * (1 - te[p])
                    if target == "rel":
                        pred = pred * te["exact"]      # back to nDCG points, using the language's exact score
                    lolo.append({"model": model, "tier": tier, "held_out": held, "proxy": p, "target": target,
                                 "mae": float(np.mean(np.abs(pred - te["delta"]))), "bias": float(np.mean(pred - te["delta"])),
                                 "slope": b, "intercept": a})
    return corr, pd.DataFrame(lolo)


def lolo_summary(lolo: pd.DataFrame) -> pd.DataFrame:
    g = lolo.groupby(["model", "tier", "proxy", "target"])
    return g.agg(mae_mean=("mae", "mean"), mae_worst=("mae", "max"), bias_abs_mean=("bias", lambda b: float(np.mean(np.abs(b))))).reset_index()


def cfg_means(pq: pd.DataFrame) -> pd.DataFrame:
    rep = reporting(pq)
    m = rep.groupby(["model", "collection", "tier", "lang", "config"])[["ndcg10", "mrr10", "r100", "ann_r10", "ann_r100"]].mean().reset_index()
    ex = m[m.config == "flat_f32"][["model", "collection", "tier", "lang", "ndcg10"]].rename(columns={"ndcg10": "exact"})
    m = m.merge(ex, on=["model", "collection", "tier", "lang"])
    m["delta"] = m["ndcg10"] - m["exact"]
    m["rel"] = m["delta"] / m["exact"]
    m["half"] = np.where(m.collection == "miracl", "all", "B")
    return m


# ------------------------------------------------------------------ RQ4 + rule
def noninferiority(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, coll, tier, lang, c), g in reporting(d).groupby(["model", "collection", "tier", "lang", "config"]):
        x = g["delta"].values
        if c == "flat_f32":
            lo = 0.0
        else:
            lo = float(np.percentile(x[boot_idx(len(x))].mean(1), 5))
        rows.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "config": c,
                     "delta": float(x.mean()), "lo_one_sided95": lo, "passes": lo >= -MARGIN})
    ni = pd.DataFrame(rows)
    a = []
    for (model, coll, tier, lang, c), g in d[(d.collection == "msmarco") & (d.half == "A")].groupby(
            ["model", "collection", "tier", "lang", "config"]):
        x = g["delta"].values
        lo = 0.0 if c == "flat_f32" else float(np.percentile(x[boot_idx(len(x))].mean(1), 5))
        a.append({"model": model, "collection": coll, "tier": tier, "lang": lang, "config": c,
                  "delta_A": float(x.mean()), "lo_A": lo})
    if a:
        ni = ni.merge(pd.DataFrame(a), on=["model", "collection", "tier", "lang", "config"], how="left")
    return ni


def _budget_pick(fits, ok, size, lat, kind):
    cand = [x for x in fits if ok.get(x, False)]
    if not cand:
        return None
    key = (lambda x: (size[x], lat.get(x, np.inf))) if kind == "smallest" else (lambda x: (lat.get(x, np.inf), size[x]))
    return sorted(cand, key=key)[0]


def heldout_rule(ni: pd.DataFrame, cfg: pd.DataFrame) -> pd.DataFrame:
    """Choose on half A (English only, or every language), check on half B at the 1-point floor.
    A stricter half-A threshold (safety margin) trades speed or memory for a choice that holds."""
    rows = []
    for (model, tier), g in ni[(ni.collection == "msmarco") & ni.lo_A.notna()].groupby(["model", "tier"]):
        c = cfg[(cfg.model == model) & (cfg.collection == "msmarco") & (cfg.tier == tier)]
        size = c.groupby("config")["index_bytes"].max() / 2**20
        lat = c[c.lang == "en"].set_index("config")["lat_ms_median"]
        langs = [l for l in LANG_ORDER if l in set(g.lang)]
        loA = g.pivot(index="config", columns="lang", values="lo_A")
        passB = g.pivot(index="config", columns="lang", values="passes")
        for thr in SAFETY:
            okA = loA >= -thr
            rules = {"all_languages": okA[langs].all(axis=1).to_dict(), "english_only": okA["en"].to_dict()}
            for budget in BUDGETS_MB:
                fits = [x for x in size.index if size[x] <= budget and x in loA.index]
                for kind in ("smallest", "fastest"):
                    for rule, ok in rules.items():
                        pick = _budget_pick(fits, ok, size, lat, kind)
                        fails = [l for l in langs if pick is not None and not passB.loc[pick, l]]
                        rows.append({"model": model, "tier": tier, "half_a_threshold": -thr, "budget_mb": budget,
                                     "kind": kind, "rule": rule, "config": pick,
                                     "mb": float(size[pick]) if pick else np.nan,
                                     "lat_ms": float(lat.get(pick, np.nan)) if pick else np.nan,
                                     "fails_on_B": ",".join(fails), "holds_on_B": pick is not None and not fails})
    return pd.DataFrame(rows)


def relative_rule(ni: pd.DataFrame, m: pd.DataFrame, cfg: pd.DataFrame) -> pd.DataFrame:
    """In-sample rule (reporting half) with a relative floor: one-sided bound ÷ exact nDCG@10 ≥ −floor."""
    ex = m[["model", "collection", "tier", "lang", "config", "exact"]]
    z = ni.merge(ex, on=["model", "collection", "tier", "lang", "config"])
    z = z[z.collection == "msmarco"].copy()
    z["rel_lo"] = z["lo_one_sided95"] / z["exact"]
    rows = []
    for floor in REL_FLOORS:
        zz = z.assign(passes=z["rel_lo"] >= -floor)
        r = selection_rule(zz, cfg)
        r.insert(2, "relative_floor", -floor)
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


_SEARCH = re.compile(r"^(hnsw32_f32|hnsw32_sq8|ivf_f32|ivf_sq8|ivf_pq\d+)_(ef|np)(\d+)$")


def effort_table(pq: pd.DataFrame, cfg: pd.DataFrame) -> pd.DataFrame:
    """ANN-Recall@10 on both halves and ΔnDCG@10 on half B, per HNSW/IVF search setting (effort curves)."""
    q = pq[pq.collection == "msmarco"]
    q = q[q.config.str.match(_SEARCH.pattern)]
    a = q.groupby(["model", "tier", "lang", "config", "half"])["ann_r10"].mean().unstack("half").reset_index()
    d = per_query_delta(pq[pq.collection == "msmarco"])
    dB = d[d.half == "B"].groupby(["model", "tier", "lang", "config"])["delta"].mean().rename("delta_B").reset_index()
    t = a.merge(dB, on=["model", "tier", "lang", "config"], how="left")
    mm = t.config.str.extract(_SEARCH.pattern)
    t["family"], t["param"] = mm[0], mm[2].astype(int)
    lat = cfg[cfg.collection == "msmarco"][["model", "tier", "lang", "config", "lat_ms_median"]]
    t = t.merge(lat, on=["model", "tier", "lang", "config"], how="left")
    return t.rename(columns={"A": "ann_r10_A", "B": "ann_r10_B"}).sort_values(["model", "tier", "family", "lang", "param"])


def selection_rule(ni: pd.DataFrame, cfg: pd.DataFrame) -> pd.DataFrame:
    """Within each memory budget, the smallest and the fastest setting that keep every language within
    0.01 nDCG@10 (one-sided 95% bound), and the same two choices made on English alone, with the
    languages where the English-only choice fails. Latency = single-thread median in English's run."""
    rows = []
    for (model, tier), g in ni[ni.collection == "msmarco"].groupby(["model", "tier"]):
        c = cfg[(cfg.model == model) & (cfg.collection == "msmarco") & (cfg.tier == tier)]
        size = c.groupby("config")["index_bytes"].max() / 2**20
        lat = c[c.lang == "en"].set_index("config")["lat_ms_median"]
        passall = g.groupby("config")["passes"].all()
        pass_en = g[g.lang == "en"].set_index("config")["passes"]
        langs = [l for l in LANG_ORDER if l in set(g.lang)]
        for budget in BUDGETS_MB:
            fits = size[size <= budget].index
            def pick(ok):
                cand = [x for x in fits if ok.get(x, False)]
                if not cand:
                    return None
                return sorted(cand, key=lambda x: (size[x], lat.get(x, np.inf)))[0]
            def fastest(ok):
                cand = [x for x in fits if ok.get(x, False)]
                return sorted(cand, key=lambda x: (lat.get(x, np.inf), size[x]))[0] if cand else None
            def fails_of(c):
                return ",".join(l for l in langs if not g[(g.config == c) & (g.lang == l)]["passes"].iloc[0]) if c else ""
            both, en = pick(passall), pick(pass_en)
            fb, fe = fastest(passall), fastest(pass_en)
            rows.append({"model": model, "tier": tier, "budget_mb": budget,
                         "smallest_all": both, "smallest_all_mb": float(size[both]) if both else np.nan,
                         "smallest_all_lat_ms": float(lat.get(both, np.nan)) if both else np.nan,
                         "smallest_en_only": en, "smallest_en_only_fails_in": fails_of(en),
                         "fastest_all": fb, "fastest_all_mb": float(size[fb]) if fb else np.nan,
                         "fastest_all_lat_ms": float(lat.get(fb, np.nan)) if fb else np.nan,
                         "fastest_en_only": fe, "fastest_en_only_fails_in": fails_of(fe)})
    return pd.DataFrame(rows)


def rules_summary(rule: pd.DataFrame, held: pd.DataFrame, rel: pd.DataFrame) -> str:
    L = ["# Selection rule: in-sample, held-out, and relative floors", "",
         "Generated by `python -m langgap.analysis.rq`. Floor: one-sided 95% lower bound of ΔnDCG@10 ≥ −0.01 "
         "(1 point) in every language. Latency = single-thread median on the English machine.", "",
         "## 1. In-sample (chosen and checked on half B)", ""]
    has = rule.fastest_en_only.notna()
    fails = rule.fastest_en_only_fails_in.fillna("").astype(str) != ""
    distinct = rule[has & fails][["model", "tier", "fastest_en_only", "fastest_en_only_fails_in"]].drop_duplicates()
    L.append(f"- Fastest English-only pick fails another language in {int((has & fails).sum())} of {int(has.sum())} "
             f"budget × size × model cases = {len(distinct)} distinct choices: "
             + "; ".join(f"{r.model} {r.tier} {r.fastest_en_only} ({r.fastest_en_only_fails_in})" for r in distinct.itertuples()) + ".")
    sm = rule.smallest_en_only_fails_in.fillna("").astype(str) != ""
    L.append(f"- Smallest English-only pick fails another language in {int(sm.sum())} cases.")
    L += ["", "## 2. Held-out (chosen on half A with a safety margin, checked on half B at −0.01)", "",
          "| Half-A threshold | Kind | Rule | Picks | Fail on half B | Failing picks |", "|---|---|---|---|---|---|"]
    for (thr, kind, r), g in held[held.config.notna()].groupby(["half_a_threshold", "kind", "rule"], sort=False):
        bad = g[~g.holds_on_B][["model", "tier", "config", "fails_on_B"]].drop_duplicates()
        L.append(f"| {thr:+.4f} | {kind} | {r} | {len(g)} | {int((~g.holds_on_B).sum())} | "
                 + ("; ".join(f"{b.model} {b.tier} {b.config} ({b.fails_on_B})" for b in bad.itertuples()) or "–") + " |")
    L += ["", "## 3. Relative floor (in-sample): one-sided bound ÷ exact nDCG@10 ≥ −floor", ""]
    for f, g in rel.groupby("relative_floor"):
        sm = g.smallest_en_only_fails_in.fillna("").astype(str) != ""
        bad = g[sm][["model", "tier", "smallest_en_only", "smallest_en_only_fails_in"]].drop_duplicates()
        L.append(f"- Floor {abs(f):.0%}: smallest English-only pick fails in {int(sm.sum())} cases"
                 + (": " + "; ".join(f"{b.model} {b.tier} {b.smallest_en_only} ({b.smallest_en_only_fails_in})" for b in bad.itertuples()) if len(bad) else "") + ".")
    L.append("")
    return "\n".join(L)


def cost_table(cfg: pd.DataFrame) -> pd.DataFrame:
    c = cfg[cfg.collection == "msmarco"].copy()
    c["index_mb"] = c["index_bytes"] / 2**20
    c["bytes_per_vector"] = c["index_bytes"] / c["n"]
    keep = ["model", "tier", "lang", "config", "run", "cpu", "index_mb", "bytes_per_vector", "build_s", "qps_batch",
            "lat_ms_median", "lat_ms_p95", "lat_n"]
    return c[keep].sort_values(["model", "tier", "lang", "index_mb"])


SCALE_CFGS = ["flat_sq8", "flat_sq4", "flat_bin", "flat_pq64", "flat_rabitq1", "hnsw32_f32_ef128", "hnsw32_f32_ef512",
              "ivf_f32_np32", "ivf_f32_np128"]


def scale_table(m: pd.DataFrame) -> pd.DataFrame:
    s = m[(m.model == "bge-m3") & (m.collection == "msmarco") & m.config.isin(SCALE_CFGS)]
    return s[["config", "tier", "lang", "exact", "ndcg10", "delta", "rel"]].sort_values(["config", "lang", "tier"])


# ------------------------------------------------------------------ figures
def figures(m: pd.DataFrame, cfg: pd.DataFrame, figdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    col = {"en": "#000000", "hi": "#8C8C8C", "bn": "#5E5E5E", "ta": "#E4002B", "te": "#B0B0B0", "ur": "#3A3A3A"}
    full = m[(m.model == "bge-m3") & (m.collection == "msmarco") & (m.tier == "full")]
    langs = [l for l in LANG_ORDER if l in set(full.lang)]
    sel = ["flat_bin", "flat_pq64", "flat_rabitq1", "hnsw32_f32_ef128", "ivf_f32_np32", "ivf_pq64_np32"]
    lab = {"flat_bin": "Binary", "flat_pq64": "PQ 64 B", "flat_rabitq1": "RaBitQ 1-bit", "hnsw32_f32_ef128": "HNSW ef128",
           "ivf_f32_np32": "IVF np32", "ivf_pq64_np32": "IVF-PQ np32"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, val, title in [(axes[0], "delta", "Absolute: ΔnDCG@10"), (axes[1], "rel", "Relative: share of exact nDCG@10 lost")]:
        x = np.arange(len(sel))
        wdt = 0.13
        sel = [c for c in sel if c in set(full.config)]
        x = np.arange(len(sel))
        for i, l in enumerate(langs):
            v = [full[(full.config == c) & (full.lang == l)][val].iloc[0] * (100 if val == "rel" else 1) for c in sel]
            ax.bar(x + (i - 2.5) * wdt, v, wdt, color=col[l], label=NAMES[l])
        ax.set_xticks(x, [lab[c] for c in sel], rotation=30, ha="right")
        ax.set_title(title, fontsize=9)
        ax.axhline(0, color="black", lw=0.6)
        if val == "rel":
            ax.set_ylabel("%")
    axes[0].legend(ncol=3, fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"abs_vs_rel_950k.{ext}", dpi=200)
    plt.close(fig)

    # memory vs loss, 950k
    c = cfg[(cfg.model == "bge-m3") & (cfg.collection == "msmarco") & (cfg.tier == "full")]
    size = c.groupby("config")["index_bytes"].max() / 2**20
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    best = full[full.config.str.startswith("flat") | full.config.str.endswith(("ef512", "np128"))]
    for l in langs:
        g = best[best.lang == l]
        ax.scatter([size[x] for x in g.config], g["delta"], s=9, color=col[l], label=NAMES[l], alpha=0.85)
    ax.set_xscale("log")
    ax.axhline(-MARGIN, color="#E4002B", lw=0.8, ls="--")
    ax.set_xlabel("Index size at 950k passages (MB, log)\nflat scans, HNSW ef512, IVF nprobe 128", fontsize=8)
    ax.set_ylabel("ΔnDCG@10 vs exact")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"memory_vs_loss_950k.{ext}", dpi=200)
    plt.close(fig)

    # scale
    tiers = [t for t in ["100k", "300k", "full"] if t in set(m.tier)]
    xs = [{"100k": 100_000, "300k": 300_000, "full": 950_627}[t] for t in tiers]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=False)
    for ax, cname in zip(axes, ["flat_bin", "hnsw32_f32_ef128", "ivf_f32_np32"]):
        g = m[(m.model == "bge-m3") & (m.collection == "msmarco") & (m.config == cname)]
        for l in langs:
            v = [g[(g.tier == t) & (g.lang == l)]["rel"].iloc[0] * 100 for t in tiers]
            ax.plot(xs, v, marker="o", ms=3, color=col[l], lw=1.2 if l in ("en", "ta") else 0.8, label=NAMES[l])
        ax.set_xscale("log")
        ax.set_title(lab.get(cname, cname), fontsize=9)
        ax.set_xticks(xs, [t.replace("full", "950k") for t in tiers])
        ax.axhline(0, color="black", lw=0.5)
    axes[0].set_ylabel("Share of exact nDCG@10 lost (%)")
    axes[-1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"scale_relative_loss.{ext}", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ driver
def run(results: str, log=print):
    res = Path(results)
    out = res / "rq"
    out.mkdir(parents=True, exist_ok=True)
    pq = _str(pd.read_parquet(res / "per_query.parquet"))
    cfg = pd.read_csv(res / "configs.csv")
    d = per_query_delta(pq)
    m = cfg_means(pq)
    inter = interaction(reporting(d))
    inter.to_csv(out / "interaction.csv", index=False)
    log(f"interaction: {len(inter)} rows")
    old = out / "mixed_model.txt"
    if old.exists():
        old.unlink()                     # removed analysis (review S2); don't leave a stale file behind
    corr, lolo = proxy(pq, d, cfg)
    corr.to_csv(out / "proxy.csv", index=False)
    lolo.to_csv(out / "proxy_lolo.csv", index=False)
    lolo_summary(lolo).to_csv(out / "proxy_lolo_summary.csv", index=False)
    ni = noninferiority(d)
    ni.to_csv(out / "noninferiority.csv", index=False)
    rule = selection_rule(ni, cfg)
    rule.to_csv(out / "rule.csv", index=False)
    held = heldout_rule(ni, cfg)
    held.to_csv(out / "rule_heldout.csv", index=False)
    rel = relative_rule(ni, m, cfg)
    rel.to_csv(out / "rule_relative.csv", index=False)
    (out / "RULES.md").write_text(rules_summary(rule, held, rel), encoding="utf-8")
    effort_table(pq, cfg).to_csv(out / "effort.csv", index=False)
    cost_table(cfg).to_csv(out / "cost.csv", index=False)
    scale_table(m).to_csv(out / "scale.csv", index=False)
    m.to_csv(out / "means.csv", index=False)
    figures(m, cfg, res / "figures")
    log("wrote rq/*.csv and figures/")
    return {"interaction": inter, "proxy": corr, "lolo": lolo, "noninferiority": ni, "rule": rule, "rule_heldout": held}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    run(p.parse_args(argv).results)


if __name__ == "__main__":
    main()
