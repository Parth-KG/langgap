"""Figures for the headroom-matched comparison (conditional.py), sized for a two-column paper (7 in wide).

    decomposition_{model}_{size}   (a) share of queries answered by exact search, (b) share of those answers
                                   that compression pushes out of the top 10, (c) average nDCG@10 lost over
                                   all queries. English is highlighted, the Indian languages are grey.
    joint_gap_{model}_{size}       per setting, pooled over the five languages: extra drop-out in the Indian
                                   languages on jointly answered queries, and extra nDCG@10 lost on queries both
                                   languages rank first; half B (confirmatory) and half A (replication), 95% CIs.

Colours: categorical slots 1-2 of the reference palette (blue #2a78d6, orange #eb6834; validated with the
dataviz validator, light mode: all checks pass), grey for de-emphasis, text in ink tokens, solid hairline grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .stats import LANG_ORDER, NAMES

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a9a7a1"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
PRETTY = {"flat_bin": "Binary", "flat_bin_rr10": "Binary + re-rank", "flat_rabitq1": "RaBitQ 1-bit",
          "hnsw32_f32_ef128": "HNSW FP32, ef 128", "ivf_f32_np128": "IVF FP32, nprobe 128"}
SIZE = {"full": "950k", "300k": "300k", "100k": "100k"}
BY = {"flat_bin": "binary codes", "flat_bin_rr10": "binary codes + re-rank"}
ORDER = ["flat_bin", "flat_pq", "flat_rabitq1", "flat_bin_rr10", "hnsw32_f32_ef128", "ivf_f32_np128"]


def _rank(c: str) -> int:
    if c.startswith("flat_pq") and c[7:].isdigit():
        return ORDER.index("flat_pq")
    return ORDER.index(c) if c in ORDER else 99


def _pretty(c: str) -> str:
    if c.startswith("flat_pq") and c[7:].isdigit():
        return f"PQ {c[7:]} B"
    return PRETTY.get(c, c)


def _style(plt):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.facecolor": "white", "figure.facecolor": "white"})


def _grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.6, linestyle="-")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2, width=0.6)


def decomposition_fig(head: pd.DataFrame, dec: pd.DataFrame, model: str, tier: str, config: str, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    h = head[(head.model == model) & (head.tier == tier) & (head.half == "B")].set_index("lang")
    d = dec[(dec.model == model) & (dec.tier == tier) & (dec.half == "B") & (dec.config == config)].set_index("lang")
    langs = [l for l in LANG_ORDER if l in h.index and l in d.index]
    if not langs:
        return
    y = np.arange(len(langs))[::-1]
    colors = [BLUE if l == "en" else GREY for l in langs]
    panels = [("(a) Answered by exact search", "% of queries", [h.loc[l, "answered"] * 100 for l in langs]),
              (f"(b) Answers pushed out of the top 10\nby {BY.get(config, _pretty(config))}", "% of answered queries",
               [d.loc[l, "dropout"] * 100 for l in langs]),
              ("(c) Average loss over all queries", "nDCG@10 points lost", [-d.loc[l, "delta"] * 100 for l in langs])]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), sharey=True)
    for ax, (title, xlab, vals) in zip(axes, panels):
        ax.barh(y, vals, height=0.58, color=colors, edgecolor="none")
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.set_xlabel(xlab)
        hi = max(vals) if max(vals) > 0 else 1
        ax.set_xlim(0, hi * 1.12)
        _grid(ax)
    axes[0].set_yticks(y, [NAMES[l] for l in langs])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="English"), Patch(color=GREY, label="Indian languages")],
               loc="lower right", ncol=2, fontsize=7, bbox_to_anchor=(0.99, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    name = f"decomposition_{model}_{SIZE.get(tier, tier)}"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def joint_gap_fig(pool: pd.DataFrame, model: str, tier: str, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _style(plt)
    p = pool[(pool.model == model) & (pool.tier == tier) & pool.in_family]
    if p.empty:
        return
    configs = sorted(p.config.unique(), key=_rank)
    y = np.arange(len(configs))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
    spec = [("dropout", "(a) Extra drop-out in the Indian languages", "percentage points (Indian minus English)", 1),
            ("rank1", "(b) Extra nDCG@10 lost on rank-1 queries", "nDCG@10 points (Indian minus English)", -1)]
    for ax, (est, title, xlab, sign) in zip(axes, spec):
        ax.axvline(0, color=AXIS, linewidth=0.8)
        for half, color, off, filled in (("B", BLUE, 0.13, True), ("A", ORANGE, -0.13, False)):
            for yi, c in zip(y, configs):
                r = p[(p.config == c) & (p.estimand == est) & (p.half == half)]
                if r.empty:
                    continue
                r = r.iloc[0]
                m, lo, hi = sign * r["diff"] * 100, sign * r["lo95"] * 100, sign * r["hi95"] * 100
                lo, hi = min(lo, hi), max(lo, hi)
                ax.plot([lo, hi], [yi + off] * 2, color=color, linewidth=1.4, solid_capstyle="round")
                ax.plot(m, yi + off, "o", ms=5.2, color=color, mfc=color if filled else "white", mew=1.4,
                        markeredgecolor=color)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.set_xlabel(xlab)
        _grid(ax)
    axes[0].set_yticks(y, [_pretty(c) for c in configs])
    handles = [Line2D([], [], color=BLUE, marker="o", ms=5, linewidth=1.4, label="Half B (confirmatory)"),
               Line2D([], [], color=ORANGE, marker="o", ms=5, mfc="white", linewidth=1.4, label="Half A (replication)")]
    fig.legend(handles=handles, loc="lower right", ncol=2, fontsize=7, bbox_to_anchor=(0.99, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    name = f"joint_gap_{model}_{SIZE.get(tier, tier)}"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def make_figures(head: pd.DataFrame, dec: pd.DataFrame, pool: pd.DataFrame, figdir: Path):
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    for model, tier, config in (("bge-m3", "full", "flat_bin"), ("e5-base", "300k", "flat_bin_rr10")):
        decomposition_fig(head, dec, model, tier, config, figdir)
        joint_gap_fig(pool, model, tier, figdir)
