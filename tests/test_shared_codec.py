"""Batch 6 (shared-index codecs): the runner over three chained sessions, and the pre-declared analysis."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

faiss = pytest.importorskip("faiss")

from langgap.analysis import shared_codec as A
from langgap.experiments import run as R
from langgap.experiments import shared_codec as S

SIX = S.SIX


def make_unit(root, lang, n=3000, d=64, nq=20, seed=0, model="bge-m3", tier="full"):
    rng = np.random.default_rng(seed)
    shift = np.random.default_rng(100 + seed).standard_normal(d) * 0.3      # each language sits elsewhere
    x = rng.standard_normal((n, d)) + shift
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x[rng.choice(n, nq, replace=False)] + 0.05 * rng.standard_normal((nq, d))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    u = root / "emb" / model / "msmarco" / tier / lang
    u.mkdir(parents=True)
    (u / "ids.txt").write_text("\n".join(f"{lang}{i}" for i in range(n)) + "\n")
    (u / "query_ids.txt").write_text("\n".join(f"q{i}" for i in range(nq)) + "\n")
    np.save(u / "p_00000.npy", x[:1234].astype(np.float16))
    np.save(u / "p_00001.npy", x[1234:].astype(np.float16))
    np.save(u / "queries.npy", q.astype(np.float16))
    return u


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(S, "CODEC_N", 1500)
    monkeypatch.setattr(S, "PLAN", {("bge-m3", "msmarco", "full"): SIX})


def test_samples_match_run_py(tmp_path, small):
    u = make_unit(tmp_path, "en")
    x = R.load_vectors(u)
    idx = S.sample_index(len(x), 1500)
    assert np.array_equal(S.gather_rows(u, idx), R.train_sample(x, 1500))
    assert S.pool_shares(100) == {"en": 17, "hi": 17, "bn": 17, "ta": 17, "te": 16, "ur": 16}


def test_three_chained_sessions(tmp_path, small):
    a, b = tmp_path / "a", tmp_path / "b"
    for i, l in enumerate(SIX):
        make_unit(a if l in ("en", "hi", "bn") else b, l, seed=i)
    out = tmp_path / "out"
    res = out / "res" / "bge-m3" / "msmarco" / "full"
    have = lambda l: {p.stem for p in (res / l).glob("*.json")} - {"unit"}
    sets = S.settings(64)

    # session 1: en, hi, bn attached -> own everywhere, en for hi/bn, no pool yet
    s1 = S.run([str(a)], str(out), log=lambda m: None)
    assert {f"{s}__own" for s in sets} | {"flat_f32"} <= have("en")
    assert not any(n.endswith("__en") for n in have("en"))                 # English's "en" codec is its own
    assert {f"{s}__en" for s in sets} <= have("hi")
    assert not any(n.endswith("__pool") for n in have("hi"))
    assert set(s1["waiting"]) == {f"bge-m3/msmarco/full/{l}" for l in SIX}
    assert (out / "train" / "bge-m3" / "msmarco" / "full" / "en_codec.npy").exists()

    # session 2: ta, te, ur attached (+ session 1 output) -> own, en and pool for them
    s2 = S.run([str(b)], str(out), log=lambda m: None)
    assert set(S.planned("ta", 64)) <= have("ta")
    assert "bge-m3/msmarco/full/ta" not in s2["waiting"] and "bge-m3/msmarco/full/en" in s2["waiting"]

    # session 3: en, hi, bn again -> only their pool results; then the samples are removed
    before = {l: {n: (res / l / f"{n}.json").stat().st_mtime_ns for n in have(l)} for l in ("en", "hi")}
    s3 = S.run([str(a)], str(out), log=lambda m: None)
    assert s3["waiting"] == [] and not (out / "train").exists()
    for l in ("en", "hi"):
        assert set(S.planned(l, 64)) <= have(l)
        assert all((res / l / f"{n}.json").stat().st_mtime_ns == t for n, t in before[l].items())   # nothing redone

    # the own rerun equals a main-run build (same training sample, same seed)
    x = R.load_vectors(a / "emb" / "bge-m3" / "msmarco" / "full" / "hi")
    xq = np.load(a / "emb" / "bge-m3" / "msmarco" / "full" / "hi" / "queries.npy").astype(np.float32)
    idx = faiss.IndexPQ(64, 4, 8, faiss.METRIC_INNER_PRODUCT)
    idx.train(R.train_sample(x, 1500))
    R.add_chunked(idx, x)
    assert np.array_equal(idx.search(xq, R.K)[1], np.load(res / "hi" / "flat_pq4__own.npy"))
    # IVF files record the vectors scanned
    meta = json.loads((res / "ta" / "ivf_f32_np32__pool.json").read_text())
    assert meta["ndis_per_query"] > 0 and meta["source"] == "pool" and meta["nprobe"] == 32


def _pq_synthetic(effect_en: float, effect_pool: float, n=400, seed=0):
    """per_query rows: exact answers everything; own codec drops 10%; en codec drops 10% + effect_en in Indian
    languages; pool drops 10% + effect_pool in Indian languages and 10% in English."""
    rng = np.random.default_rng(seed)
    rows = []
    for half in ("A", "B"):
        for lang in SIX:
            for q in range(n):
                qid = f"{half}{q}"
                rows.append((lang, "flat_f32", qid, half, 1.0))
                for s in ("flat_sq4", "flat_pq4", "flat_rabitq1", "ivf_f32_np128"):
                    u = rng.random()
                    rows.append((lang, f"{s}__own", qid, half, 0.0 if u < 0.1 else 1.0))
                    if lang != "en":
                        rows.append((lang, f"{s}__en", qid, half, 0.0 if u < 0.1 + effect_en else 1.0))
                    rows.append((lang, f"{s}__pool", qid, half,
                                 0.0 if u < 0.1 + (effect_pool if lang != "en" else 0.0) else 1.0))
    df = pd.DataFrame(rows, columns=["lang", "config", "qid", "half", "ndcg10"])
    df["model"], df["collection"], df["tier"] = "bge-m3", "msmarco", "full"
    return df


def test_analysis_detects_direction():
    pq = _pq_synthetic(effect_en=0.15, effect_pool=0.0)
    pool = A.pooled(pq)
    d = A.decision(pool)
    assert set(d[d.hyp == "h6a"].setting) == {"flat_sq4", "flat_pq4", "flat_rabitq1", "ivf_f32_np128"}
    assert d[d.hyp == "h6a"].holds.all() and not d[d.hyp == "h6b"].holds.any()
    h6a = pool[(pool.hyp == "h6a") & (pool.half == "B") & (pool.setting == "flat_sq4")].iloc[0]
    assert 0.1 < h6a["diff"] < 0.2 and h6a["own"] == pytest.approx(h6a["alt"] - h6a["diff"])
    pl = A.per_language(pq)
    fam = pl[pl.in_family & (pl.hyp == "h6a") & (pl.half == "B")]
    assert len(fam) == 20 and (fam.p_holm < 0.05).all()


def test_analysis_pool_effect_and_null():
    d = A.decision(A.pooled(_pq_synthetic(effect_en=0.0, effect_pool=0.12, seed=1)))
    assert not d[d.hyp == "h6a"].holds.any() and d[d.hyp == "h6b"].holds.all()
    assert A.split_config("ivf_pq4_np128__pool") == ("ivf_pq4_np128", "pool") and A.split_config("flat_f32") is None


def test_notebook_matches_source():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("scnb", root / "scripts" / "build_shared_codec_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nb = json.loads((root / "notebooks" / "shared_codec.ipynb").read_text(encoding="utf-8"))
    assert nb == json.loads(json.dumps(mod.build())), "notebooks/shared_codec.ipynb is stale: run scripts/build_shared_codec_notebook.py"
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "%%writefile /tmp/langgap_shared.py" in src and "import langgap_shared as SC" in src
