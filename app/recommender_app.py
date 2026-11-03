"""Langgap configuration recommender.

    python -m app.build_evidence          # once, after the analyses (scripts/reproduce.sh runs it too)
    streamlit run app/recommender_app.py

Tell it your encoder, languages, collection size and RAM budget; it recommends the vector index and compression
setting that fits, chosen on one half of the test queries and checked on the other half.
Evidence: data/results/app/evidence.csv (see app/build_evidence.py).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "data" / "results" / "app" / "evidence.csv"
LANG_NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "ur": "Urdu",
              "as": "Assamese", "or": "Odia"}
TIER_N = {"100k": 100_000, "300k": 300_000, "full": 950_627}
MODELS = {"bge-m3": "BGE-M3 (1,024-d)", "e5-base": "multilingual-e5-base (768-d)",
          "e5-large": "multilingual-e5-large (1,024-d)", "qwen3-0.6b": "Qwen3-Embedding-0.6B (1,024-d)"}
TRAINED = re.compile(r"^(flat_(sq4|sq8|pq\d+|pq\d+_rr10|rabitq\w*)|ivf_.*|hnsw32_sq8_.*)$")

st.set_page_config(page_title="Langgap recommender", layout="wide")


def pretty(c: str) -> str:
    m = re.match(r"^(hnsw32|ivf)_(f32|sq8|pq\d+)_(ef|np)(\d+)$", c)
    codec = {"f32": "FP32", "sq8": "8-bit"}
    if m:
        cd = codec.get(m.group(2), m.group(2).replace("pq", "PQ ") + " B")
        return (f"HNSW graph, {cd}, efSearch {m.group(4)}" if m.group(1) == "hnsw32"
                else f"IVF clusters, {cd}, nprobe {m.group(4)}")
    names = {"flat_fp16": "FP16, full scan", "flat_sq8": "8-bit, full scan", "flat_sq4": "4-bit, full scan",
             "flat_bin": "Binary, full scan", "flat_bin_rr10": "Binary + rerank (FP16 store)",
             "flat_rabitq1": "RaBitQ 1-bit, full scan", "flat_rabitq1_rr10": "RaBitQ 1-bit + rerank (FP16 store)",
             "flat_rabitq4": "RaBitQ 4-bit, full scan"}
    if c in names:
        return names[c]
    m = re.match(r"^flat_pq(\d+)(_rr10)?$", c)
    if m:
        return f"PQ {m.group(1)} B" + (" + rerank (FP16 store)" if m.group(2) else ", full scan")
    return c


# Training the codec on English instead of each language (batch 6; pooled over hi, bn, ta, te, ur; change in
# drop-out, half B / half A, percentage points). Settings not listed there were not measured.
E5_ENGLISH_CODEC = {"flat_pq48": "+8.0 / +9.1", "flat_pq96": "+7.9 / +7.1", "flat_rabitq1": "+2.1 / +2.9",
                    "ivf_f32_np32": "+3.0 / +3.8", "ivf_pq48_np128": "+13.5 / +14.3"}
E5_NO_EFFECT = {"flat_sq4", "flat_sq8", "flat_rabitq4", "ivf_f32_np128"}
BGE_TESTED = {"flat_sq4", "flat_sq8", "flat_pq64", "flat_pq128", "flat_rabitq1", "flat_rabitq4", "ivf_f32_np32",
              "ivf_f32_np128", "ivf_pq64_np128"}


def codec_note(model: str, config: str) -> str | None:
    if not TRAINED.match(config):
        return None
    if model == "e5-base" and config in E5_ENGLISH_CODEC:
        return (f"This setting trains a codec; the evidence trains it on each language's own corpus. Trained on English "
                f"instead, it dropped {E5_ENGLISH_CODEC[config]} percentage points more answers in the Indian languages "
                "(fresh / tuning queries, 300k). Train it on your own corpus.")
    if model == "e5-base" and config in E5_NO_EFFECT:
        return ("This setting trains a codec on each language's own corpus; training it on English instead made no "
                "measurable difference for multilingual-e5-base"
                + (", but IVF then scanned 2 to 4 times more vectors per query." if config.startswith("ivf") else "."))
    if model == "bge-m3" and config in BGE_TESTED:
        return ("This setting trains a codec on each language's own corpus; for BGE-M3, training it on English or on a "
                "mix of languages instead made no measurable difference to Indian-language drop-out (95% intervals within "
                "about 3 points, 950k).")
    return ("This setting trains a codec on each language's own corpus; training it on another language was not "
            "measured for this setting.")


def kind(c: str) -> str:
    return "graph" if c.startswith("hnsw") else ("clusters" if c.startswith("ivf") else "full scan")


def fmt_bytes(b: float) -> str:
    return f"{b / 2**30:.2f} GB" if b >= 2**30 else f"{b / 2**20:.0f} MB"


@st.cache_data(show_spinner=False)
def load() -> pd.DataFrame:
    ev = pd.read_csv(EVIDENCE)
    for c in ("model", "tier", "lang", "config"):
        ev[c] = ev[c].astype(str)
    return ev


def recommend(ev, model, tier, langs, n_docs, ram_gb, floor, margin, mode, goal):
    """Choose on half A (bound or share at least -floor * (1 - margin)), check on half B (at least -floor)."""
    e = ev[(ev.model == model) & (ev.tier == tier) & ev.lang.isin(langs)]
    choose_at = -floor * (1 - margin)
    rows = []
    for name, g in e.groupby("config"):
        g = g.set_index("lang")
        if not set(langs) <= set(g.index):
            continue
        a, b = ("lo_A", "lo_B") if mode == "points" else ("rel_A", "rel_B")
        chosen = {l: bool(g.loc[l, a] >= choose_at) for l in langs}
        held = {l: bool(g.loc[l, b] >= -floor) for l in langs}
        mem = float(g.bytes_per_passage.max()) * n_docs
        lat = float(g.loc[langs[0], "lat_ms_median"])
        rows.append({"config": name, "kind": kind(name), "mem": mem, "fits": mem <= ram_gb * 2**30, "lat": lat,
                     "chosen": chosen, "qualifies": all(chosen.values()), "held": held,
                     **{k: {l: float(g.loc[l, k]) for l in langs}
                        for k in ("delta_B", "lo_B", "rel_B", "dropout_B", "dropout_en_B")}})
    good = [r for r in rows if r["fits"] and r["qualifies"]]
    key = (lambda r: (r["mem"], r["lat"])) if goal == "Smallest memory" else (lambda r: (r["lat"], r["mem"]))
    good.sort(key=key)
    return rows, (good[0] if good else None)


# ------------------------------------------------------------------ page
st.title("Which index and compression should I use?")
st.caption("Langgap configuration recommender · Parth Krishan Goswami · Jagrit Goel · MSIT")

if not EVIDENCE.exists():
    st.error("Evidence not found. Run `bash scripts/reproduce.sh`, or `python -m app.build_evidence` after the analyses.")
    st.stop()
EV = load()

with st.sidebar:
    st.header("Your setup")
    model = st.selectbox("Embedding model", [m for m in MODELS if m in set(EV.model)], format_func=MODELS.get)
    have = [l for l in LANG_NAMES if l in set(EV[EV.model == model].lang)]
    langs = st.multiselect("Languages your users search in", have, default=[l for l in ("hi", "ta") if l in have],
                           format_func=LANG_NAMES.get)
    n_docs = st.number_input("Number of documents", min_value=10_000, max_value=50_000_000, value=950_000, step=50_000)
    ram_gb = st.number_input("RAM you can give the index (GB)", min_value=0.05, max_value=256.0, value=1.0, step=0.25)
    mode = st.radio("Quality floor measured as", ["points", "share"], horizontal=True,
                    format_func=lambda x: "nDCG@10 points lost" if x == "points" else "share of quality lost")
    if mode == "points":
        floor = st.slider("Allow at most this much nDCG@10 loss, in every language", 0.005, 0.05, 0.01, 0.005, format="%.3f")
    else:
        floor = st.slider("Allow at most this share of exact-search quality lost, in every language", 1, 20, 2,
                          format="%d%%") / 100
    margin = st.slider("Safety margin when choosing (share of the floor)", 0, 75, 50, 5, format="%d%%") / 100
    goal = st.radio("Among the settings that qualify, prefer", ["Smallest memory", "Fastest search"])

if not langs:
    st.warning("Pick at least one language.")
    st.stop()

tiers = sorted({t for t in set(EV[EV.model == model].tier)
                if set(langs) | {"en"} <= set(EV[(EV.model == model) & (EV.tier == t)].lang)}, key=TIER_N.get)
if not tiers:
    st.error("No measured corpus size covers all of these languages for this model.")
    st.stop()
tier = min(tiers, key=lambda t: abs(np.log(TIER_N[t]) - np.log(n_docs)))
rows, best = recommend(EV, model, tier, langs, n_docs, ram_gb, floor, margin, mode, goal)
_, best_en = recommend(EV, model, tier, ["en"], n_docs, ram_gb, floor, margin, mode, goal)

note = f"Evidence: measured at **{TIER_N[tier]:,} passages** per language ({MODELS[model]}), the closest measured size to yours."
if n_docs > 1.5 * TIER_N[tiers[-1]]:
    note += " Your collection is larger than anything measured; losses usually grow with size, so leave extra margin."
st.info(note, icon="ℹ️")

st.subheader("Recommendation")
floor_txt = f"{floor:.3f} nDCG@10" if mode == "points" else f"{floor:.0%} of exact quality"
if best is None:
    fitting = [r for r in rows if r["fits"]]
    if not fitting:
        small = min(rows, key=lambda r: r["mem"])
        st.error(f"Nothing fits in {ram_gb:g} GB for {n_docs:,} documents. The smallest option, **{pretty(small['config'])}**, "
                 f"needs {fmt_bytes(small['mem'])}.")
    else:
        col = "lo_A" if mode == "points" else "rel_A"
        e = EV[(EV.model == model) & (EV.tier == tier) & EV.lang.isin(langs)]
        worst = e[e.config.isin([r["config"] for r in fitting])].groupby("config")[col].min()
        close, w = worst.idxmax(), worst.max()
        need = -floor * (1 - margin)
        val = (f"lower bound {w:+.3f}, needs {need:+.3f}" if mode == "points" else f"{w:+.1%}, needs {need:+.1%}")
        st.error(f"Settings fit in {ram_gb:g} GB, but none qualifies on the tuning queries in every chosen language. "
                 f"Closest: **{pretty(close)}** (worst language: {val}). Add RAM, relax the floor or lower the margin.")
else:
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"### {pretty(best['config'])}")
    c1.caption(f"{best['kind']} · FAISS setting `{best['config']}`")
    c2.metric("Memory needed", fmt_bytes(best["mem"]), f"{best['mem'] / (ram_gb * 2**30):.0%} of your budget", delta_color="off")
    c3.metric("Latency per query", f"{best['lat']:.1f} ms", "single thread, measured", delta_color="off")

    held_all = all(best["held"].values())
    msg = (f"Chosen on 1,000 tuning queries; on 1,000 fresh queries it stays within {floor_txt} in every chosen language."
           if held_all else
           "Chosen on 1,000 tuning queries; on 1,000 fresh queries it misses the floor in "
           + ", ".join(LANG_NAMES[l] for l in langs if not best["held"][l]) + ". Raise the safety margin.")
    (st.success if held_all else st.warning)(msg)

    st.markdown("**Per language, on the fresh queries**")
    per = []
    for l in langs:
        row = {"Language": LANG_NAMES[l], "ΔnDCG@10": round(best["delta_B"][l], 3),
               "Lower bound (95%)": round(best["lo_B"][l], 3), "Quality change": f"{best['rel_B'][l]:+.1%}",
               "Answers dropped": f"{best['dropout_B'][l]:.1%}",
               "Answers dropped in English (same queries)": "–" if l == "en" else f"{best['dropout_en_B'][l]:.1%}",
               "Within floor": "yes" if best["held"][l] else "no"}
        per.append(row)
    st.dataframe(pd.DataFrame(per), hide_index=True, width="stretch")
    st.caption("Answers dropped: of the queries whose relevant passage exact search ranks in the top 10 (in English and "
               "in that language), the share that loses it from the top 10 with this setting. Compression drops answers "
               "more often in the Indian languages than in English, even when the average loss looks small.")

    if best_en is not None and best_en["config"] != best["config"]:
        en_row = next((r for r in rows if r["config"] == best_en["config"]), None)
        if en_row is not None:
            failing = [l for l in langs if not en_row["held"][l]]
            if failing:
                st.warning("**Why language matters:** chosen on English alone, the same rule picks "
                           f"**{pretty(best_en['config'])}** ({fmt_bytes(en_row['mem'])}, {en_row['lat']:.1f} ms). On the "
                           "fresh queries that setting misses your floor in " + ", ".join(
                               f"{LANG_NAMES[l]} (lower bound {en_row['lo_B'][l]:+.3f}, answers dropped "
                               f"{en_row['dropout_B'][l]:.1%} vs {en_row['dropout_en_B'][l]:.1%} in English)"
                               for l in failing) + ".")
            else:
                st.info(f"Chosen on English alone, the rule picks **{pretty(best_en['config'])}**; it also holds in your "
                        "languages on the fresh queries.")
    elif best_en is not None:
        st.info("Chosen on English alone, the rule picks the same setting.")

    notes = []
    note = codec_note(model, best["config"]) if any(l != "en" for l in langs) else None
    if note:
        notes.append(note)
    if best["config"].startswith("ivf"):
        notes.append("IVF cost depends on how evenly the clusters split the corpus. Centroids trained on another "
                     "language made queries scan up to 4 times more vectors for multilingual-e5-base.")
    for n in notes:
        st.caption("Note: " + n)

st.subheader("All settings for your setup")
tab = []
for r in sorted(rows, key=lambda r: r["mem"]):
    row = {"Setting": pretty(r["config"]), "Search": r["kind"], f"Memory for {n_docs:,} docs": fmt_bytes(r["mem"]),
           "Fits": "yes" if r["fits"] else "no", "Latency (ms)": round(r["lat"], 1)}
    for l in langs:
        row[f"{LANG_NAMES[l]} ΔnDCG@10"] = round(r["delta_B"][l], 3)
    row["Qualifies (tuning)"] = "yes" if r["qualifies"] else "no"
    row["Holds (fresh)"] = "yes" if all(r["held"].values()) else "no"
    row["Verdict"] = ("recommended" if best is not None and r["config"] == best["config"] else
                      "ok" if r["fits"] and r["qualifies"] else ("too big" if not r["fits"] else "loses too much"))
    tab.append(row)
st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")

with st.expander("How this works and what to trust"):
    st.markdown("""
- **Choosing and checking.** The 2,000 test queries are split in two. A setting qualifies when, on the 1,000 tuning
  queries, every chosen language stays within the floor minus the safety margin (in *points* mode: the one-sided 95%
  lower bound of the nDCG@10 change; in *share* mode: the share of exact-search quality lost). The recommendation is
  then checked on the other 1,000 queries, which played no part in choosing it. In our runs (BGE-M3 and
  multilingual-e5-base, 1-point floor), a margin of half the floor kept every pick within the floor on the fresh
  queries; with no margin, the fastest picks often missed it.
- **Memory** = measured index bytes per passage at the evidence size × your number of documents (includes graph
  links, codebooks and, for rerank settings, the FP16 copy kept for rescoring).
- **Latency** = single-thread median per query on a Kaggle CPU at the evidence size. Full scans grow roughly
  linearly with collection size; graph and cluster search much more slowly. For BGE-M3 and multilingual-e5-base,
  English, Hindi and Bengali were timed on one machine and the other languages on another, so compare latencies
  within a language.
- **Limits:** one benchmark (MS MARCO machine-translated into Indian languages; translation quality may explain part of
  the extra drop-out), up to 950k passages (300k for multilingual-e5-large, Qwen3-Embedding-0.6B, Assamese and Odia),
  CPU only, FAISS 1.15.1.
""")
