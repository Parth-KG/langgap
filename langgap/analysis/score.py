"""Score downloaded Kaggle result zips against the relevance labels.

    python -m langgap.analysis.score --runs data/results/run1.zip data/results/run2.zip ... \
        --ids data/results/ids --out data/results

Inputs
    run*.zip      "Download output" of the experiments notebook; holds res/{model}/{coll}/{tier}/{lang}/
    ids/          passage-ID order of each source vector set (see ``export_ids``), because result
                  files store row numbers into the encoder's ids.txt, which stays on Kaggle
    qrels         data/processed/msmarco_xi/qrels.tsv and data/processed/miracl/{lang}/qrels.tsv

Outputs (under --out)
    per_query.parquet   one row per (model, collection, tier, lang, config, qid): ndcg10, mrr10,
                        r100, ann_r10, ann_r100, half (A/B; MIRACL: all)
    configs.csv         one row per (unit, config): timings, sizes, parameters, mean metrics

Label metrics use binary relevance; ANN-recall compares with flat_f32 in the same unit.
Score-based agreement (tolerant recall, score ratio) needs the vectors and runs on Kaggle
(langgap/experiments/score.py).
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

K10 = 10
_DISC = 1.0 / np.log2(np.arange(2, K10 + 2))
_IDCG = np.cumsum(_DISC)
LABEL = ["ndcg10", "mrr10", "r100"]
AGREE = ["ann_r10", "ann_r100"]


# ------------------------------------------------------------------ metrics
def label_metrics(I: np.ndarray, R: np.ndarray, nrel: np.ndarray) -> dict[str, np.ndarray]:
    """I: [nq, 100] rows (-1 = empty); R: [nq, m] relevant rows padded with -2; nrel >= 1."""
    hit = (I[:, :, None] == R[:, None, :]).any(-1) & (I >= 0)
    top = hit[:, :K10]
    ndcg = (top * _DISC).sum(1) / _IDCG[np.minimum(nrel, K10) - 1]
    first = np.where(top.any(1), top.argmax(1), -1)
    mrr = np.where(first >= 0, 1.0 / np.maximum(first + 1, 1), 0.0)
    r100 = hit.sum(1) / nrel
    return {"ndcg10": ndcg, "mrr10": mrr, "r100": r100}


def ann_recall(I: np.ndarray, E: np.ndarray, k: int) -> np.ndarray:
    a, b = I[:, :k], E[:, :k]
    return ((a[:, :, None] == b[:, None, :]).any(-1) & (a >= 0)).sum(1) / k


# ------------------------------------------------------------------ inputs
def read_qrels(path: Path) -> dict[str, set[str]]:
    rel: dict[str, set[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[3].strip() not in ("", "0"):
            rel.setdefault(p[0], set()).add(p[2])
    return rel


def read_halves(path: Path) -> dict[str, str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
    return dict(l.split("\t")[:2] for l in lines if l.strip())


def ids_name(model: str, coll: str, source_tier: str, lang: str) -> str:
    # ids depend only on collection, source tier and language (both models used the same order)
    return f"{coll}_{source_tier}_{lang}.txt"


def export_ids(processed: Path, out: Path) -> list[Path]:
    """Write the passage order each encoder used: corpus parquet order, filtered by tier."""
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    written = []
    ms = processed / "msmarco_xi"
    keep300 = set((ms / "tiers" / "300k.txt").read_text(encoding="utf-8").split())
    for lang in ["en", "hi", "bn", "ta", "te", "ur"]:
        pids = pq.read_table(ms / "corpus" / f"{lang}.parquet", columns=["pid"]).column("pid").to_pylist()
        for tier, sel in [("full", pids), ("300k", [p for p in pids if p in keep300])]:
            f = out / ids_name("", "msmarco", tier, lang)
            f.write_text("\n".join(sel) + "\n", encoding="utf-8")
            written.append(f)
    for lang in ["hi", "bn", "te"]:
        pids = pq.read_table(processed / "miracl" / lang / "corpus.parquet", columns=["pid"]).column("pid").to_pylist()
        f = out / ids_name("", "miracl", "full", lang)
        f.write_text("\n".join(pids) + "\n", encoding="utf-8")
        written.append(f)
    return written


class RunZip:
    """Read res/ units straight from a downloaded output zip (or an extracted folder)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.z = zipfile.ZipFile(self.path) if self.path.suffix == ".zip" else None
        names = self.z.namelist() if self.z else [p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()]
        self.names = set(names)
        # main runs live under res/; the truncation reruns (notebooks/truncation.ipynb) under res_trunc/
        self.units = sorted({n.rsplit("/", 1)[0] for n in names if n.endswith("/unit.json")
                             and ("/res/" in "/" + n or "/res_trunc/" in "/" + n)})

    def read(self, name: str) -> bytes:
        return self.z.read(name) if self.z else (self.path / name).read_bytes()

    def json(self, name: str) -> dict:
        return json.loads(self.read(name))

    def npy(self, name: str) -> np.ndarray:
        return np.load(io.BytesIO(self.read(name)))

    def configs(self, unit: str) -> list[str]:
        pre = unit + "/"
        return sorted(n[len(pre):-5] for n in self.names
                      if n.startswith(pre) and n.endswith(".json") and n.count("/") == unit.count("/") + 1
                      and not n.endswith(("/unit.json", "/patched.json")))


# ------------------------------------------------------------------ scoring
def score_unit(rz: RunZip, unit: str, ids: list[str], qrels: dict[str, set[str]], halves: dict[str, str]):
    u = rz.json(unit + "/unit.json")
    qids = u["query_ids"]
    pid_row = {p: i for i, p in enumerate(ids)}
    rel_rows = [[pid_row[p] for p in qrels.get(q, ()) if p in pid_row] for q in qids]
    nrel = np.array([len(r) for r in rel_rows])
    keep = nrel > 0
    R = np.full((len(qids), max(1, nrel.max())), -2, dtype=np.int64)
    for i, r in enumerate(rel_rows):
        R[i, :len(r)] = r
    half = np.array([halves.get(q, "all") for q in qids])
    E = rz.npy(unit + "/flat_f32.npy").astype(np.int64)
    assert E.max() < len(ids), f"{unit}: result rows exceed the ID list ({E.max()} >= {len(ids)}); wrong ids file?"
    keys = {k: u[k] for k in ("model", "collection", "tier", "lang")}
    frames, rows = [], []
    for name in rz.configs(unit):
        I = rz.npy(f"{unit}/{name}.npy").astype(np.int64)
        met = label_metrics(I, R, np.maximum(nrel, 1))
        met["ann_r10"], met["ann_r100"] = ann_recall(I, E, 10), ann_recall(I, E, 100)
        df = pd.DataFrame({"qid": qids, "half": half, **{k: v.astype(np.float32) for k, v in met.items()}})[keep]
        df.insert(0, "config", name)
        frames.append(df)
        meta = rz.json(f"{unit}/{name}.json")
        row = {**keys, "config": name, **{k: v for k, v in meta.items() if not isinstance(v, (list, dict)) and k != "name"},
               "cpu": u.get("env", {}).get("cpu"), "run": rz.path.stem, "nq_scored": int(keep.sum())}
        for k in LABEL + AGREE:
            row[k] = float(df[k].mean())
        rows.append(row)
    pqf = pd.concat(frames, ignore_index=True)
    for k, v in reversed(list(keys.items())):
        pqf.insert(0, k, v)
    return pqf, pd.DataFrame(rows), int((~keep).sum())


def run(runs: list[str], ids_dir: str, out: str, processed: str = "data/processed", log=print):
    processed = Path(processed)
    ms_qrels = read_qrels(processed / "msmarco_xi" / "qrels.tsv")
    halves = read_halves(processed / "msmarco_xi" / "test_queries.tsv")
    mir_qrels = {}
    ids_cache: dict[str, list[str]] = {}
    frames, cfgs = [], []
    for r in runs:
        rz = RunZip(Path(r))
        log(f"{r}: {len(rz.units)} units")
        for unit in rz.units:
            u = rz.json(unit + "/unit.json")
            name = ids_name(u["model"], u["collection"], u["source_tier"], u["lang"])
            if name not in ids_cache:
                ids_cache = {name: (Path(ids_dir) / name).read_text(encoding="utf-8").split()}
            if u["collection"] == "msmarco":
                qrels = ms_qrels
            else:
                qrels = mir_qrels.setdefault(u["lang"], read_qrels(processed / "miracl" / u["lang"] / "qrels.tsv"))
            pqf, cf, skipped = score_unit(rz, unit, ids_cache[name], qrels, halves)
            frames.append(pqf)
            cfgs.append(cf)
            log(f"   {u['model']:8s} {u['collection']:8s} {u['tier']:5s} {u['lang']}: {len(cf)} configs, "
                f"exact nDCG@10 {cf.loc[cf.config == 'flat_f32', 'ndcg10'].iloc[0]:.3f}"
                + (f", {skipped} queries without a relevant passage skipped" if skipped else ""))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pq_all = pd.concat(frames, ignore_index=True)
    for c in ("model", "collection", "tier", "lang", "config", "half"):
        pq_all[c] = pq_all[c].astype("category")
    pq_all.to_parquet(out / "per_query.parquet", index=False)
    cf_all = pd.concat(cfgs, ignore_index=True)
    cf_all.to_csv(out / "configs.csv", index=False)
    log(f"wrote {out / 'per_query.parquet'} ({len(pq_all):,} rows) and configs.csv ({len(cf_all)} rows)")
    return pq_all, cf_all


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--ids", default="data/results/ids")
    p.add_argument("--out", default="data/results")
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--export-ids", action="store_true", help="write the ID lists first (needs the corpora)")
    a = p.parse_args(argv)
    if a.export_ids:
        for f in export_ids(Path(a.processed), Path(a.ids)):
            print("wrote", f)
    run(a.runs, a.ids, a.out, a.processed)


if __name__ == "__main__":
    main()
