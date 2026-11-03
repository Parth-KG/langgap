"""Evidence table for the recommender, built from the analysis outputs.

    python -m app.build_evidence [--results data/results]

One row per (model, corpus size, language, setting) on MSMARCO-XI, from:
  rq/noninferiority.csv, batch4/safe.csv     nDCG@10 change vs exact search and its one-sided 95% lower bound,
                                             on half A (used to choose) and half B (used to check)
  per_query.parquet, batch4/per_query.parquet  share of exact quality lost per half; drop-out on queries answered by
                                             exact search in both English and the language (for English: its own
                                             answered queries)
  configs.csv, batch4/configs.csv            index bytes per passage and single-thread median latency
Writes {results}/app/evidence.csv.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

GRID = re.compile(r"^(flat_(f32|fp16|sq8|sq4|bin|bin_rr10|rabitq1|rabitq1_rr10|rabitq4|pq\d+|pq\d+_rr10)"
                  r"|hnsw32_(f32|sq8)_ef\d+|ivf_(f32|sq8|pq\d+)_np\d+)$")
KEY = ["model", "tier", "lang", "config"]


def _str(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("model", "collection", "tier", "lang", "config", "half"):
        if c in df:
            df[c] = df[c].astype(str)
    return df


def bounds(res: Path) -> pd.DataFrame:
    main = _str(pd.read_csv(res / "rq" / "noninferiority.csv"))
    main = main[main.collection == "msmarco"]
    b4 = _str(pd.read_csv(res / "batch4" / "safe.csv"))
    b4 = b4[b4.collection == "msmarco"]
    have = set(map(tuple, main[KEY].values))
    b4 = b4[[tuple(r) not in have for r in b4[KEY].values]]
    df = pd.concat([main, b4], ignore_index=True)
    df = df[df.config.map(lambda c: bool(GRID.match(c)) and c != "flat_f32")]
    return df.rename(columns={"delta": "delta_B", "lo_one_sided95": "lo_B"})[KEY + ["delta_A", "lo_A", "delta_B", "lo_B"]]


def per_query(res: Path) -> pd.DataFrame:
    cols = ["model", "collection", "tier", "lang", "config", "qid", "half", "ndcg10"]
    pq = pd.concat([_str(pd.read_parquet(res / "per_query.parquet", columns=cols)),
                    _str(pd.read_parquet(res / "batch4" / "per_query.parquet", columns=cols))], ignore_index=True)
    pq = pq[(pq.collection == "msmarco") & pq.half.isin(["A", "B"])]
    return pq.drop_duplicates(["model", "tier", "lang", "config", "qid"])


def quality(pq: pd.DataFrame) -> pd.DataFrame:
    """Share of exact quality lost and drop-out, per half."""
    rows = []
    for (model, tier), g in pq.groupby(["model", "tier"]):
        w = g.pivot_table(index=["config", "qid"], columns="lang", values="ndcg10")
        if "flat_f32" not in w.index.get_level_values(0):
            continue
        ex = w.loc["flat_f32"]
        half = g[g.config == "flat_f32"].drop_duplicates("qid").set_index("qid")["half"]
        for cfg in w.index.get_level_values(0).unique():
            if cfg == "flat_f32" or not GRID.match(cfg):
                continue
            cm = w.loc[cfg]
            for lang in cm.columns:
                for h in ("A", "B"):
                    q = half.index[half == h]
                    e, c = ex[lang].reindex(q), cm[lang].reindex(q)
                    ok = e.notna() & c.notna()
                    rel = float((c[ok].mean() - e[ok].mean()) / e[ok].mean()) if ok.any() else np.nan
                    if lang == "en":
                        ans = q[(ex["en"].reindex(q) > 0).values]
                    elif "en" in ex:
                        both = (ex["en"].reindex(q) > 0) & (ex[lang].reindex(q) > 0)
                        ans = q[both.values]
                    else:
                        ans = q[:0]
                    cl = cm[lang].reindex(ans)
                    drop = float((cl == 0).mean()) if len(ans) and cl.notna().all() else np.nan
                    drop_en = float((cm["en"].reindex(ans) == 0).mean()) if len(ans) and "en" in cm else np.nan
                    rows.append({"model": model, "tier": tier, "lang": lang, "config": cfg, "half": h, "rel": rel,
                                 "dropout": drop, "dropout_en": drop_en, "answered": int(len(ans))})
    q = pd.DataFrame(rows)
    return q.pivot_table(index=KEY, columns="half", values=["rel", "dropout", "dropout_en", "answered"]).pipe(
        lambda t: t.set_axis([f"{a}_{b}" for a, b in t.columns], axis=1)).reset_index()


def costs(res: Path) -> pd.DataFrame:
    cf = pd.concat([_str(pd.read_csv(res / "configs.csv")), _str(pd.read_csv(res / "batch4" / "configs.csv"))],
                   ignore_index=True)
    cf = cf[cf.collection == "msmarco"].drop_duplicates(KEY)
    cf["bytes_per_passage"] = cf.index_bytes / cf.n
    return cf[KEY + ["bytes_per_passage", "lat_ms_median", "cpu"]]


def build(results: str = "data/results") -> Path:
    res = Path(results)
    ev = bounds(res).merge(quality(per_query(res)), on=KEY, how="left").merge(costs(res), on=KEY, how="left")
    out = res / "app"
    out.mkdir(parents=True, exist_ok=True)
    ev.sort_values(KEY).to_csv(out / "evidence.csv", index=False)
    return out / "evidence.csv"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results")
    a = p.parse_args(argv)
    f = build(a.results)
    print("wrote", f, len(pd.read_csv(f)), "rows")


if __name__ == "__main__":
    main()
