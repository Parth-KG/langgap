from __future__ import annotations

import json

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
from langgap.experiments import run as R


def make_inputs(root, n=6000, d=64, nq=40, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((50, d))
    x = centers[rng.integers(0, 50, n)] + 0.6 * rng.standard_normal((n, d))
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16)
    q = x[rng.choice(n, nq, replace=False)].astype(np.float32) + 0.05 * rng.standard_normal((nq, d))
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float16)
    unit = root / "v3" / "emb" / "bge-m3" / "msmarco" / "full" / "en"
    unit.mkdir(parents=True)
    ids = [f"p{i:05d}" for i in range(n)]
    (unit / "ids.txt").write_text("\n".join(ids) + "\n")
    for k, s in enumerate(range(0, n, 2500)):
        np.save(unit / f"p_{k:05d}.npy", x[s:s + 2500])
    np.save(unit / "queries.npy", q)
    (unit / "query_ids.txt").write_text("\n".join(f"q{i}" for i in range(nq)) + "\n")
    tiers = root / "data" / "msmarco" / "tiers"
    tiers.mkdir(parents=True)
    perm = rng.permutation(n)
    (tiers / "small.txt").write_text("\n".join(ids[i] for i in perm[:2000]) + "\n")
    (tiers / "mid.txt").write_text("\n".join(ids[i] for i in perm[:4000]) + "\n")
    return x.astype(np.float32), q.astype(np.float32), ids, perm


def test_run_all_configs_and_resume(tmp_path, monkeypatch):
    x, q, ids, perm = make_inputs(tmp_path / "in")
    monkeypatch.setitem(R.UNITS, "t", [("bge-m3", "msmarco", "full", "en", ["small", "mid", "full"])])
    logs = []
    R.run(["t"], [str(tmp_path / "in")], str(tmp_path / "res"), tmp=str(tmp_path / "tmp"), lat_flat=3, lat_ann=5,
          log=logs.append)
    base = tmp_path / "res" / "bge-m3" / "msmarco"
    expected = ([c for c, _ in R.flat_configs(64)] + ["flat_bin", "flat_bin_rr10"]
                + [f"hnsw32_{t}_ef{e}" for t in ("f32", "sq8") for e in R.EF_GRID]
                + [f"{b}_np{p}" for b in ("ivf_f32", "ivf_sq8", "ivf_pq4") for p in R.NPROBE_GRID])
    for tier, size in [("small", 2000), ("mid", 4000), ("full", 6000)]:
        d = base / tier / "en"
        got = sorted(p.stem for p in d.glob("*.json") if p.stem != "unit")
        assert got == sorted(expected), set(expected) ^ set(got)
        allowed = set(perm[:size]) if tier != "full" else set(range(6000))
        rows = np.arange(6000) if tier == "full" else np.sort(perm[:size])
        gt = rows[np.argsort(-(x[rows] @ q.T), axis=0)[:100].T]  # exact top-100 in source-row space
        I = np.load(d / "flat_f32.npy")
        assert I.shape == (40, 100) and set(I.ravel()) <= allowed
        assert np.mean([len(set(a) & set(b)) / 100 for a, b in zip(I, gt)]) > 0.99
        def rec(name):
            J = np.load(d / f"{name}.npy")
            return np.mean([len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(J, I)])
        assert rec("flat_fp16") > 0.97 and rec("hnsw32_f32_ef512") > 0.95 and rec("ivf_f32_np128") > 0.95
        assert rec("flat_bin_rr10") >= rec("flat_bin") and rec("flat_pq4_rr10") >= rec("flat_pq4")
        meta = json.loads((d / "hnsw32_f32_ef128.json").read_text())
        assert meta["index_bytes"] > 0 and meta["lat_n"] == 5 and meta["family"] == "hnsw"
        u = json.loads((d / "unit.json").read_text())
        assert u["n"] == size and len(u["query_ids"]) == 40 and u["env"]["faiss"]
    # resume: a second run rebuilds nothing
    logs.clear()
    R.run(["t"], [str(tmp_path / "in")], str(tmp_path / "res"), tmp=str(tmp_path / "tmp"), log=logs.append)
    assert not any("build" in l for l in logs)


def test_missing_input_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="attach"):
        R.find_unit([str(tmp_path)], "bge-m3", "msmarco", "full", "xx")
