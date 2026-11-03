"""The two Kaggle follow-up steps (score-based metrics, truncation fix) on synthetic data."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

faiss = pytest.importorskip("faiss")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from langgap.analysis import score as A
from langgap.experiments import run as R
from langgap.experiments import score as KS
from langgap.experiments import truncation as TR


def build(tmp_path, n=2500, d=32, nq=40, lang="ta"):
    rng = np.random.default_rng(3)
    ids = [f"p{i:05d}" for i in range(n)]
    qids = [f"q{i}" for i in range(nq)]
    rel = rng.choice(n, nq, replace=False)
    x = rng.standard_normal((n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x[rel] + 0.1 * rng.standard_normal((nq, d))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    inp = tmp_path / "in"
    unit = inp / "emb" / "bge-m3" / "msmarco" / "full" / lang
    unit.mkdir(parents=True)
    (unit / "ids.txt").write_text("\n".join(ids) + "\n")
    np.save(unit / "p_00000.npy", x.astype(np.float16))
    lens = np.full(n, 100, dtype=np.int32)
    lens[:7] = 900                                              # 7 passages were truncated
    np.save(unit / "t_00000.npy", lens)
    np.save(unit / "queries.npy", q.astype(np.float16))
    (unit / "query_ids.txt").write_text("\n".join(qids) + "\n")
    data = inp / "langgap-data" / "msmarco"
    (data / "corpus").mkdir(parents=True)
    pq.write_table(pa.table({"pid": ids, "text": [f"text {i} " * (3 if i >= 7 else 50) for i in range(n)]}),
                   data / "corpus" / f"{lang}.parquet")
    (data / "test_queries.tsv").write_text("qid\tsplit\n" + "".join(f"{q_}\t{'AB'[i % 2]}\n" for i, q_ in enumerate(qids)))
    qrels = tmp_path / "qrels.tsv"
    qrels.write_text("".join(f"{q_}\t0\t{ids[r]}\t1\n" for q_, r in zip(qids, rel)))
    return inp, ids, qids, qrels, x


def test_kaggle_scorer_matches_local_scoring(tmp_path, monkeypatch):
    inp, ids, qids, qrels, x = build(tmp_path)
    monkeypatch.setitem(R.UNITS, "t", [("bge-m3", "msmarco", "full", "ta", ["full"])])
    R.run(["t"], [str(inp)], str(tmp_path / "work" / "res"), tmp=str(tmp_path / "tmp"), lat_flat=2, lat_ann=2, log=lambda s: None)
    logs = []
    KS.run([str(inp), str(tmp_path / "work")], str(tmp_path / "scores"), str(qrels), log=logs.append)
    d = tmp_path / "scores" / "bge-m3" / "msmarco" / "full" / "ta"
    per = pd.read_parquet(d / "per_query.parquet")
    marg = pd.read_parquet(d / "margins.parquet")
    assert per.config.nunique() == 33 and len(marg) == 40 and (marg.gap1_2 >= 0).all() and (marg.gap10_11 >= 0).all()
    ex = per[per.config == "flat_f32"]
    assert np.allclose(ex[["ann_r10", "tol_r10", "ratio10", "tau10"]].values, 1.0, atol=1e-5)
    assert (per.tol_r10 >= per.ann_r10 - 1e-6).all()            # tolerant recall never below strict recall
    # label metrics agree with the local scorer
    ids_dir = tmp_path / "ids"
    ids_dir.mkdir()
    (ids_dir / A.ids_name("bge-m3", "msmarco", "full", "ta")).write_text("\n".join(ids) + "\n")
    proc = tmp_path / "processed" / "msmarco_xi"
    proc.mkdir(parents=True)
    (proc / "qrels.tsv").write_text(qrels.read_text())
    (proc / "test_queries.tsv").write_text((inp / "langgap-data" / "msmarco" / "test_queries.tsv").read_text())
    loc, _ = A.run([str(tmp_path / "work")], str(ids_dir), str(tmp_path / "local"), processed=str(tmp_path / "processed"), log=lambda s: None)
    a = per.set_index(["config", "qid"])["ndcg10"].sort_index()
    b = loc.assign(config=loc.config.astype(str)).set_index(["config", "qid"])["ndcg10"].sort_index()
    assert np.allclose(a.values, b.loc[a.index].values, atol=1e-6)
    # a second session skips what is already scored
    logs.clear()
    KS.run([str(inp), str(tmp_path / "work")], str(tmp_path / "scores"), str(qrels), log=logs.append)
    assert any("scoring 0 now" in l for l in logs)


class FakeEncoder:
    spec = {"dim": 32}

    def __init__(self):
        self.calls = 0

    def lengths(self, texts):
        return np.array([len(t.split()) for t in texts])

    def embed(self, texts):
        self.calls += len(texts)
        v = np.stack([np.random.default_rng(abs(hash(t)) % 2**32).standard_normal(32) for t in texts])
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)


def test_truncation_fix(tmp_path):
    inp, ids, qids, qrels, x = build(tmp_path)
    from langgap.embed.encode import encode_texts
    enc = FakeEncoder()
    summ = TR.run([str(inp)], str(tmp_path / "out" / "res"), enc, encode_texts, lat_flat=2, lat_ann=2, log=lambda s: None)
    assert enc.calls == 7 and summ[0]["patched"] == 7 and summ[0]["rows"] == list(range(7))
    d = tmp_path / "out" / "res" / "bge-m3" / "msmarco" / "full" / "ta"
    got = sorted(p.stem for p in d.glob("*.json") if p.stem not in ("unit", "patched"))
    assert "flat_f32" in got and "hnsw32_f32_ef512" in got and "flat_bin_rr10" in got and not any(g.startswith("ivf") for g in got)
    u = json.loads((d / "unit.json").read_text())
    assert u["truncation_fix"]["patched"] == 7
    # rerun is a no-op
    enc2 = FakeEncoder()
    TR.run([str(inp)], str(tmp_path / "out" / "res"), enc2, encode_texts, log=lambda s: None)
    assert enc2.calls == 0
