"""Score the saved top-100 lists: label metrics, agreement with exact search, score margins.

Runs on Kaggle next to the vectors (notebooks/score.ipynb), because the score-based agreement
measures need the true inner products of the returned passages, which the result files
don't store. Self-contained: numpy + pandas only.

For every result unit found under an attached ``res/`` tree it writes, under
``{out}/{model}/{collection}/{tier}/{lang}/``:

    per_query.parquet   one row per (config, query): ndcg10, mrr10, r100, ann_r10, ann_r100,
                        tol_r10, ratio10, tau10, plus the query's half (A/B; MIRACL: "all")
    margins.parquet     one row per query, from exact search: top-1 score, gap rank 1-2,
                        score at rank 10, gap rank 10-11, number of relevant passages
    configs.csv         one row per config: timings, sizes, parameters, and mean metrics
                        overall and per half

Definitions (exact = flat_f32 in the same language and tier; s = true inner product):
    ndcg10      binary-relevance nDCG@10, ideal DCG over min(#relevant, 10) passages
    mrr10       1 / rank of the first relevant passage in the top 10, else 0
    r100        share of the query's relevant passages found in the top 100
    ann_r10/100 share of exact search's top 10 / top 100 also returned
    tol_r10     share of the returned top 10 whose s >= s_exact[10] - 1% * |s_exact[10]|
    ratio10     mean over i of (i-th best returned s) / (i-th exact s), top 10
    tau10       Kendall's tau between the returned order and the true scores of the
                returned top 10 (1 = ordered exactly by true score)
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

K10, K100, TOL = 10, 100, 0.01
METRICS = ["ndcg10", "mrr10", "r100", "ann_r10", "ann_r100", "tol_r10", "ratio10", "tau10"]
_DISC = 1.0 / np.log2(np.arange(2, K10 + 2))
_IDCG = np.cumsum(_DISC)


# ------------------------------------------------------------------ inputs
def find_res_units(inputs: list[str]) -> list[Path]:
    hits = set()
    for root in inputs:
        hits |= {Path(p).parent for p in glob.glob(os.path.join(root, "**/res/*/*/*/*/unit.json"), recursive=True)}
    return sorted(hits)


def find_emb(inputs: list[str], model, coll, tier, lang) -> Path:
    pat = f"**/emb/{model}/{coll}/{tier}/{lang}/ids.txt"
    for root in inputs:
        hits = glob.glob(os.path.join(root, pat), recursive=True)
        if hits:
            return Path(hits[0]).parent
    raise FileNotFoundError(f"vectors for {model}/{coll}/{tier}/{lang} not attached: add the encoding notebook "
                            f"version that holds them (V3: en hi bn, V4: ta te ur, V5: MIRACL + e5)")


def find_file(inputs: list[str], rel: str) -> Path:
    for root in inputs:
        hits = glob.glob(os.path.join(root, "**", rel), recursive=True)
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"{rel} not found; attach the langgap-data dataset")


def read_qrels(path: Path) -> dict[str, set[str]]:
    rel: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[3].strip() not in ("", "0"):
            rel.setdefault(p[0], set()).add(p[2])
    return rel


def read_halves(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    return dict(l.split("\t")[:2] for l in lines if l.strip())


def load_vectors16(d: Path) -> np.ndarray:
    shards = sorted(d.glob("p_*.npy"))
    n = sum(np.load(s, mmap_mode="r").shape[0] for s in shards)
    dim = np.load(shards[0], mmap_mode="r").shape[1]
    x = np.empty((n, dim), dtype=np.float16)
    i = 0
    for s in shards:
        a = np.load(s)
        x[i:i + len(a)] = a
        i += len(a)
    return x


# ------------------------------------------------------------------ metrics
def true_scores(x16: np.ndarray, xq: np.ndarray, I: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Inner products of each query with its listed rows; -inf where the row is -1."""
    out = np.empty(I.shape, dtype=np.float32)
    n = len(x16)
    for s in range(0, len(I), chunk):
        rows = I[s:s + chunk]
        g = x16[np.clip(rows, 0, n - 1)].astype(np.float32)          # [b, k, d]
        out[s:s + chunk] = np.einsum("bkd,bd->bk", g, xq[s:s + chunk])
    out[I < 0] = -np.inf
    return out


def label_metrics(I: np.ndarray, R: np.ndarray, nrel: np.ndarray) -> dict[str, np.ndarray]:
    """I: [nq, 100] rows; R: [nq, m] relevant rows padded with -2; nrel: [nq] (>= 1)."""
    hit = (I[:, :, None] == R[:, None, :]).any(-1) & (I >= 0)
    top = hit[:, :K10]
    dcg = (top * _DISC).sum(1)
    ndcg = dcg / _IDCG[np.minimum(nrel, K10) - 1]
    first = np.where(top.any(1), top.argmax(1), -1)
    mrr = np.where(first >= 0, 1.0 / np.maximum(first + 1, 1), 0.0)
    r100 = hit[:, :K100].sum(1) / nrel
    return {"ndcg10": ndcg, "mrr10": mrr, "r100": r100}


def agreement_metrics(I: np.ndarray, E: np.ndarray, s: np.ndarray, es: np.ndarray) -> dict[str, np.ndarray]:
    """I, E: [nq, 100] rows (setting, exact); s: [nq, 10] true scores of I's top 10; es: [nq, 11] of E's."""
    ok = I >= 0
    a10 = ((I[:, :K10, None] == E[:, None, :K10]).any(-1) & ok[:, :K10]).sum(1) / K10
    a100 = ((I[:, :, None] == E[:, None, :]).any(-1) & ok).sum(1) / K100
    thr = es[:, K10 - 1] - TOL * np.abs(es[:, K10 - 1])
    tol = (s >= thr[:, None]).sum(1) / K10
    ss = -np.sort(-s, axis=1)
    ss = np.where(np.isfinite(ss), ss, 0.0)
    ratio = (ss / es[:, :K10]).mean(1)
    diff = s[:, :, None] - s[:, None, :]
    diff = np.where(np.isfinite(diff), diff, 0.0)
    iu = np.triu_indices(K10, 1)
    tau = np.sign(diff[:, iu[0], iu[1]]).mean(1)
    return {"ann_r10": a10, "ann_r100": a100, "tol_r10": tol, "ratio10": ratio, "tau10": tau}


# ------------------------------------------------------------------ driver
def score_unit(res_dir: Path, x16: np.ndarray, ids: list[str], xq: np.ndarray, qids: list[str],
               qrels: dict[str, set[str]], halves: dict[str, str], out: Path, log=print) -> int:
    u = json.loads((res_dir / "unit.json").read_text())
    assert u["query_ids"] == qids, "query order in res/ differs from the vectors' query_ids.txt"
    pid_row = {p: i for i, p in enumerate(ids)}
    rel_rows = [[pid_row[p] for p in qrels.get(q, ()) if p in pid_row] for q in qids]
    nrel = np.array([len(r) for r in rel_rows])
    keep = nrel > 0
    if not keep.all():
        log(f"   {int((~keep).sum())} queries without a relevant passage in this corpus are skipped")
    m = max(1, nrel.max())
    R = np.full((len(qids), m), -2, dtype=np.int64)
    for i, r in enumerate(rel_rows):
        R[i, :len(r)] = r
    half = np.array([halves.get(q, "all") for q in qids])

    E = np.load(res_dir / "flat_f32.npy").astype(np.int64)
    es = true_scores(x16, xq, E[:, :K10 + 1])
    margins = pd.DataFrame({"qid": qids, "half": half, "nrel": nrel, "top1": es[:, 0], "gap1_2": es[:, 0] - es[:, 1],
                            "s10": es[:, K10 - 1], "gap10_11": es[:, K10 - 1] - es[:, K10]})[keep]

    frames, rows = [], []
    for jf in sorted(res_dir.glob("*.json")):
        if jf.stem == "unit":
            continue
        name = jf.stem
        I = np.load(res_dir / f"{name}.npy").astype(np.int64)
        s = true_scores(x16, xq, I[:, :K10])
        met = {**label_metrics(I, R, np.maximum(nrel, 1)), **agreement_metrics(I, E, s, es)}
        df = pd.DataFrame({"config": name, "qid": qids, "half": half, **{k: v.astype(np.float32) for k, v in met.items()}})[keep]
        frames.append(df)
        meta = json.loads(jf.read_text())
        row = {k: v for k, v in meta.items() if not isinstance(v, (list, dict))}
        for k in METRICS:
            row[k] = float(df[k].mean())
            for h in ("A", "B"):
                sub = df.loc[df.half == h, k]
                if len(sub):
                    row[f"{k}_{h}"] = float(sub.mean())
        rows.append(row)

    keys = {"model": u["model"], "collection": u["collection"], "tier": u["tier"], "lang": u["lang"]}
    out.mkdir(parents=True, exist_ok=True)
    pq = pd.concat(frames, ignore_index=True)
    for k, v in keys.items():
        pq.insert(0, k, v)
        margins.insert(0, k, v)
    for c in ("model", "collection", "tier", "lang", "config", "half"):
        pq[c] = pq[c].astype("category")
    pq.to_parquet(out / "per_query.parquet", index=False)
    margins.to_parquet(out / "margins.parquet", index=False)
    cfg = pd.DataFrame(rows)
    for k, v in reversed(list(keys.items())):
        cfg.insert(0, k, v)
    cfg.sort_values("name").to_csv(out / "configs.csv", index=False)
    return len(rows)


def run(inputs: list[str], out_root: str, msmarco_qrels: str, log=print) -> None:
    units = find_res_units(inputs)
    if not units:
        raise FileNotFoundError("no res/ results attached: add the experiments notebook output")
    halves = read_halves(find_file(inputs, "msmarco/test_queries.tsv"))
    ms_qrels = read_qrels(Path(msmarco_qrels))
    groups: dict[Path, list[tuple[Path, dict]]] = {}
    missing = []
    for d in units:
        u = json.loads((d / "unit.json").read_text())
        out = Path(out_root) / u["model"] / u["collection"] / u["tier"] / u["lang"]
        if (out / "configs.csv").exists():
            continue                                   # already scored (resumed run)
        try:
            src = find_emb(inputs, u["model"], u["collection"], u["source_tier"], u["lang"])
        except FileNotFoundError:
            missing.append(f"{u['model']}/{u['collection']}/{u['tier']}/{u['lang']}")
            continue
        groups.setdefault(src, []).append((d, u))
    log(f"{len(units)} result units; scoring {sum(len(v) for v in groups.values())} now from {len(groups)} vector sets")
    if missing:
        log(f"skipped (vectors not attached in this session): {', '.join(missing)}")
    for src, items in groups.items():
        ids = src.joinpath("ids.txt").read_text(encoding="utf-8").split()
        qids = src.joinpath("query_ids.txt").read_text(encoding="utf-8").split()
        xq = np.load(src / "queries.npy").astype(np.float32)
        x16 = load_vectors16(src)
        log(f"== {src}: {x16.shape}")
        for d, u in items:
            qrels = ms_qrels if u["collection"] == "msmarco" else read_qrels(find_file(inputs, f"miracl/{u['lang']}/qrels.tsv"))
            out = Path(out_root) / u["model"] / u["collection"] / u["tier"] / u["lang"]
            n = score_unit(d, x16, ids, xq, qids, qrels, halves, out, log)
            log(f"   {u['model']} {u['collection']} {u['tier']} {u['lang']}: {n} configs scored")
        del x16
    log("all done")
