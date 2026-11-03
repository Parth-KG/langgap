from __future__ import annotations

import hashlib
import zipfile

import numpy as np

from langgap.data import msmarco_xi, select, tiers
from langgap.embed import encode, package


class FakeEncoder:
    """Deterministic stand-in for HFEncoder: vector depends only on the text."""
    spec = {"dim": 8}

    def __init__(self):
        self.batches = []

    def lengths(self, texts):
        return np.array([len(t.split()) + 2 for t in texts], dtype=np.int32)

    @staticmethod
    def vec(t):
        h = np.frombuffer(hashlib.sha256(t.encode()).digest()[:32], dtype=np.uint8)[:8].astype(np.float32) + 1
        return (h / np.linalg.norm(h)).astype(np.float16)

    def embed(self, texts):
        self.batches.append(len(texts))
        return np.stack([self.vec(t) for t in texts])


def _prepare(cfg, tmp_path):
    cfg["tiers"]["sizes"] = [150, 250]
    msmarco_xi.build(cfg)
    select.select(cfg)
    tiers.build(cfg)
    for lang in ["hi", "bn", "te"]:  # minimal MIRACL stand-ins
        d = cfg["_paths"].miracl / lang
        d.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(cfg["_paths"].corpus(lang), d / "corpus.parquet")
        import pyarrow as pa, pyarrow.parquet as pq
        pq.write_table(pa.table({"qid": ["1"], "text": ["x"]}), d / "queries.parquet")
        (d / "qrels.tsv").write_text("1\t0\tp\t1\n")
    z = package.build_zip(cfg, tmp_path / "up" / "langgap-data.zip")
    root = tmp_path / "kaggle_input"
    with zipfile.ZipFile(z) as f:
        f.extractall(root)
    return root


def test_package_and_encode_resume(cfg, tmp_path, monkeypatch):
    data = _prepare(cfg, tmp_path)
    assert (data / "code" / "langgap" / "embed" / "encode.py").exists()
    monkeypatch.setattr(encode, "SHARD", 50)
    monkeypatch.setitem(encode.MODELS, "fake", {"hf": "-", "pool": "cls", "q_prefix": "q: ", "p_prefix": "p: ", "dim": 8})
    out = tmp_path / "emb"
    enc = FakeEncoder()
    enc.spec = encode.MODELS["fake"]
    for w in (1, 0):  # two "GPUs", run one after the other
        encode.run_unit(enc, data, out, "fake", "msmarco", "ta", "full", w, 2, token_budget=64, max_len=12)
    d = out / "fake" / "msmarco" / "full" / "ta"
    ids = (d / "ids.txt").read_text().split()
    vecs = np.concatenate([np.load(f) for f in sorted(d.glob("p_*.npy"))])
    assert vecs.shape == (len(ids), 8)
    import pyarrow.parquet as pq
    texts = dict(zip(*pq.read_table(data / "msmarco" / "corpus" / "ta.parquet").to_pydict().values()))
    for i in (0, 77, len(ids) - 1):  # each row is the vector of *its own* passage
        assert np.array_equal(vecs[i], FakeEncoder.vec("p: " + texts[ids[i]]))
    assert max(enc.batches) <= 64 // 3  # token budget respected (length is capped at max_len)
    q = np.load(d / "queries.npy")
    assert q.shape[0] == len((d / "query_ids.txt").read_text().split()) == 6
    # resume: nothing is recomputed
    enc.batches.clear()
    encode.run_unit(enc, data, out, "fake", "msmarco", "ta", "full", 0, 2, 64, 12)
    encode.run_unit(enc, data, out, "fake", "msmarco", "ta", "full", 1, 2, 64, 12)
    assert enc.batches == []


def test_tier_unit_selects_tier_rows(cfg, tmp_path):
    data = _prepare(cfg, tmp_path)
    pids, texts, qids, _ = encode.load_unit(data, "msmarco", "hi", "150")
    tier = set((data / "msmarco" / "tiers" / "150.txt").read_text().split())
    assert set(pids) == tier and len(pids) == 150
