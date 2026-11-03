"""Langgap configuration recommender, driven by the full experiment results.

    streamlit run app/recommender_app.py

Tell it your languages, collection size and RAM budget; it recommends the vector index and
compression setting that fits and keeps every chosen language within your quality floor.

Evidence (data/results/, produced by langgap.analysis):
  rq/means.csv           mean nDCG@10 of every setting vs exact search, per language, model, corpus size
  rq/noninferiority.csv  one-sided 95% lower bound of the nDCG@10 change (1,000 held-out queries)
  configs.csv            measured index size and single-thread latency of every setting
Measured on MSMARCO-XI (100k / 300k / 950k passages per language), BGE-M3 and multilingual-e5-base,
FAISS 1.15.1 on Kaggle CPUs.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "data" / "results"
LANG_NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "ur": "Urdu"}
TIER_N = {"100k": 100_000, "300k": 300_000, "full": 950_627}
MODELS = {"bge-m3": "BGE-M3 (1,024-d)", "e5-base": "multilingual-e5-base (768-d)"}

st.set_page_config(page_title="Langgap recommender", layout="wide")


def pretty(c: str) -> str:
    m = re.match(r"^(hnsw32|ivf)_(f32|sq8|pq\d+)_(ef|np)(\d+)$", c)
    codec = {"f32": "FP32", "sq8": "8-bit"}
    if m:
        cd = codec.get(m.group(2), m.group(2).replace("pq", "PQ ") + " B")
        return (f"HNSW graph, {cd}, efSearch {m.group(4)}" if m.group(1) == "hnsw32"
                else f"IVF clusters, {cd}, nprobe {m.group(4)}")
    names = {"flat_f32": "Exact FP32, full scan", "flat_fp16": "FP16, full scan", "flat_sq8": "8-bit, full scan",
             "flat_sq4": "4-bit, full scan", "flat_bin": "Binary, full scan", "flat_bin_rr10": "Binary + rerank (FP16 store)",
             "flat_rabitq1": "RaBitQ 1-bit, full scan", "flat_rabitq1_rr10": "RaBitQ 1-bit + rerank (FP16 store)",
             "flat_rabitq4": "RaBitQ 4-bit, full scan"}
    if c in names:
        return names[c]
    m = re.match(r"^flat_pq(\d+)(_rr10)?$", c)
    if m:
        return f"PQ {m.group(1)} B" + (" + rerank (FP16 store)" if m.group(2) else ", full scan")
    return c


def kind(c: str) -> str:
    return "graph" if c.startswith("hnsw") else ("clusters" if c.startswith("ivf") else "full scan")


@st.cache_data(show_spinner=False)
def load():
    means = pd.read_csv(RES / "rq" / "means.csv")
    ni = pd.read_csv(RES / "rq" / "noninferiority.csv")
    cfg = pd.read_csv(RES / "configs.csv")
    means, ni, cfg = (x[x.collection == "msmarco"] for x in (means, ni, cfg))
    ev = means.merge(ni[["model", "tier", "lang", "config", "lo_one_sided95"]], on=["model", "tier", "lang", "config"])
    cfg = cfg.assign(bpv=cfg.index_bytes / cfg.n)
    return ev, cfg


def recommend(ev, cfg, model, tier, langs, n_docs, ram_gb, floor, mode, goal):
    e = ev[(ev.model == model) & (ev.tier == tier) & ev.lang.isin(langs)]
    c = cfg[(cfg.model == model) & (cfg.tier == tier)]
    bpv = c.groupby("config")["bpv"].max()
    lat = (c[c.lang == langs[0]].set_index("config")["lat_ms_median"] if langs[0] in set(c.lang)
           else c.groupby("config")["lat_ms_median"].median())
    rows = []
    for name, g in e.groupby("config"):
        g = g.set_index("lang")
        if mode == "points":
            ok = {l: bool(g.loc[l, "lo_one_sided95"] >= -floor) for l in langs}
        else:
            ok = {l: bool(g.loc[l, "rel"] >= -floor) for l in langs}
        mem = bpv[name] * n_docs
        rows.append({"config": name, "kind": kind(name), "mem": mem, "fits": mem <= ram_gb * 2**30,
                     "lat": float(lat.get(name, np.nan)), "ok": ok, "passes": all(ok.values()),
                     "delta": {l: float(g.loc[l, "delta"]) for l in langs}, "rel": {l: float(g.loc[l, "rel"]) for l in langs},
                     "lo": {l: float(g.loc[l, "lo_one_sided95"]) for l in langs}})
    good = [r for r in rows if r["fits"] and r["passes"]]
    key = (lambda r: (r["mem"], r["lat"])) if goal == "Smallest memory" else (lambda r: (r["lat"], r["mem"]))
    good.sort(key=key)
    return rows, (good[0] if good else None)


def fmt_bytes(b: float) -> str:
    return f"{b / 2**30:.2f} GB" if b >= 2**30 else f"{b / 2**20:.0f} MB"


# ------------------------------------------------------------------ page
st.title("Which index and compression should I use?")
st.caption("Langgap configuration recommender · Parth Krishan Goswami · Jagrit Goel · MSIT")

if not (RES / "rq" / "means.csv").exists():
    st.error("Results not found. Run `python -m langgap.analysis.score`, `... stats` and `... rq` first (see README).")
    st.stop()
EV, CFG = load()

with st.sidebar:
    st.header("Your setup")
    model = st.selectbox("Embedding model", [m for m in MODELS if m in set(EV.model)], format_func=MODELS.get)
    langs = st.multiselect("Languages your users search in", list(LANG_NAMES), default=["hi", "ta"], format_func=LANG_NAMES.get)
    n_docs = st.number_input("Number of documents", min_value=10_000, max_value=50_000_000, value=950_000, step=50_000)
    ram_gb = st.number_input("RAM you can give the index (GB)", min_value=0.05, max_value=256.0, value=1.0, step=0.25)
    mode = st.radio("Quality floor measured as", ["points", "share"], horizontal=True,
                    format_func=lambda x: "nDCG@10 points lost" if x == "points" else "share of quality lost")
    if mode == "points":
        floor = st.slider("Allow at most this much nDCG@10 loss, in every language", 0.0, 0.05, 0.01, 0.005, format="%.3f")
    else:
        floor = st.slider("Allow at most this share of exact-search quality lost, in every language", 0, 20, 2, format="%d%%") / 100
    goal = st.radio("Among the settings that qualify, prefer", ["Smallest memory", "Fastest search"])

if not langs:
    st.warning("Pick at least one language.")
    st.stop()

tiers = sorted(set(EV[EV.model == model].tier), key=TIER_N.get)
tier = min(tiers, key=lambda t: abs(np.log(TIER_N[t]) - np.log(n_docs)))
rows, best = recommend(EV, CFG, model, tier, langs, n_docs, ram_gb, floor, mode, goal)
_, best_en = recommend(EV, CFG, model, tier, ["en"], n_docs, ram_gb, floor, mode, goal)

note = f"Evidence: measured at **{TIER_N[tier]:,} passages** per language ({MODELS[model]}), the closest measured size to yours."
if n_docs > 1.5 * TIER_N[tiers[-1]]:
    note += " Your collection is larger than anything measured; losses usually grow with size, so leave extra margin."
st.info(note, icon="ℹ️")

st.subheader("Recommendation")
if best is None:
    fitting = [r for r in rows if r["fits"]]
    if not fitting:
        small = min(rows, key=lambda r: r["mem"])
        st.error(f"Nothing fits in {ram_gb:g} GB for {n_docs:,} documents. The smallest option, **{pretty(small['config'])}**, "
                 f"needs {fmt_bytes(small['mem'])}.")
    else:
        worst = (lambda r: min(r["delta"].values())) if mode == "points" else (lambda r: min(r["rel"].values()))
        close = max(fitting, key=worst)
        w = abs(worst(close))
        loss = f"{w:.3f} nDCG@10" if mode == "points" else f"{w:.1%} of its quality"
        st.error(f"Settings fit in {ram_gb:g} GB, but none keeps every chosen language within your floor. "
                 f"Closest: **{pretty(close['config'])}** (worst language loses {loss}). Add RAM or relax the floor.")
else:
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"### {pretty(best['config'])}")
    c1.caption(f"{best['kind']} · FAISS setting `{best['config']}`")
    c2.metric("Memory needed", fmt_bytes(best["mem"]), f"{best['mem'] / (ram_gb * 2**30):.0%} of your budget", delta_color="off")
    c3.metric("Latency per query", f"{best['lat']:.1f} ms", "single thread, measured", delta_color="off")
    st.markdown("**nDCG@10 change vs exact search, per language** (one-sided 95% lower bound, and share of quality)")
    cols = st.columns(len(langs))
    for col, l in zip(cols, langs):
        col.metric(LANG_NAMES[l], f"{best['delta'][l]:+.3f}", f"≥ {best['lo'][l]:+.3f} · {best['rel'][l]:+.1%}", delta_color="off")

    if best_en is not None and best_en["config"] != best["config"]:
        en_row = next(r for r in rows if r["config"] == best_en["config"])
        failing = [l for l in langs if not en_row["ok"][l]]
        if failing:
            st.warning("**Why language matters:** chosen on English alone, the same rule picks "
                       f"**{pretty(best_en['config'])}** ({fmt_bytes(en_row['mem'])}, {en_row['lat']:.1f} ms). "
                       "That setting breaks your floor in " + ", ".join(
                           f"{LANG_NAMES[l]} ({en_row['delta'][l]:+.3f}, lower bound {en_row['lo'][l]:+.4f})" for l in failing) + ".")
        else:
            st.success(f"An English-only choice would be **{pretty(best_en['config'])}**; it also passes in your languages.")
    elif best_en is not None:
        st.success("An English-only choice picks the same setting here.")

st.subheader("All settings for your setup")
tab = []
for r in sorted(rows, key=lambda r: r["mem"]):
    row = {"Setting": pretty(r["config"]), "Search": r["kind"], f"Memory for {n_docs:,} docs": fmt_bytes(r["mem"]),
           "Fits": "yes" if r["fits"] else "no", "Latency (ms)": round(r["lat"], 1)}
    for l in langs:
        row[f"{LANG_NAMES[l]} ΔnDCG@10"] = round(r["delta"][l], 3)
    row["Meets floor"] = "yes" if r["passes"] else "no"
    row["Verdict"] = ("recommended" if best is not None and r["config"] == best["config"] else
                      "ok" if r["fits"] and r["passes"] else ("too big" if not r["fits"] else "loses too much"))
    tab.append(row)
st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")

with st.expander("How this works and what to trust"):
    st.markdown("""
- **Memory** = measured index bytes per document at that size × your number of documents (includes graph links,
  codebooks and, for rerank settings, the FP16 copy kept for rescoring).
- **Quality** = nDCG@10 of the setting minus exact FP32 search in the same language and corpus, on 1,000
  held-out MS MARCO queries. In *points* mode a setting qualifies in a language when the one-sided 95% lower
  bound of that change is above minus your floor (the paper's rule uses 0.01). In *share* mode it uses the
  measured share of exact-search quality lost.
- **Latency** = single-thread median per query on a Kaggle CPU at the evidence size. Full scans grow roughly
  linearly with collection size; graph and cluster search much more slowly. English, Hindi and Bengali ran on one
  machine, the other three on another, so compare latencies within a language.
- **Limits:** one benchmark (machine-translated MS MARCO), two encoders, up to 950k passages, CPU only.
""")
