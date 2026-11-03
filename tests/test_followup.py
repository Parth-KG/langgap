"""The follow-up runner (notebooks/followup.ipynb) end to end on small synthetic vector sets."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

faiss = pytest.importorskip("faiss")

from langgap.analysis import score as A
from langgap.experiments import followup as F

LANGS6 = ["en", "hi", "bn", "ta", "te", "ur"]


def make_unit(root, model, coll, tier, lang, n, d, nq, seed):
    """Vectors with a strong shared offset (as in real encoders), so raw sign bits are poor and centring helps."""
    rng = np.random.default_rng(seed)
    off = np.random.default_rng(99).standard_normal(d)
    off = 3.0 * off / np.linalg.norm(off)
    x = rng.standard_normal((n, d)) / np.sqrt(d) * 1.0 + off / np.sqrt(d) * 4
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    rel = rng.choice(n, nq, replace=False)
    q = x[rel] + 0.05 * rng.standard_normal((nq, d))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    u = root / "emb" / model / coll / tier / lang
    u.mkdir(parents=True)
    ids = [f"{lang}{i:05d}" for i in range(n)]
    (u / "ids.txt").write_text("\n".join(ids) + "\n")
    half = n // 2
    np.save(u / "p_00000.npy", x[:half].astype(np.float16))
    np.save(u / "p_00001.npy", x[half:].astype(np.float16))
    np.save(u / "queries.npy", q.astype(np.float16))
    (u / "query_ids.txt").write_text("\n".join(f"q{i}" for i in range(nq)) + "\n")
    return ids, rel


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(F, "TIME_N_ANN", 8)
    monkeypatch.setattr(F, "TIME_N_FLAT", 4)
    monkeypatch.setattr(F, "TIME_WARM", 2)
    monkeypatch.setattr(F, "TIME_BATCH", 4)
    monkeypatch.setattr(F, "ITQ_ITERS", 5)
    monkeypatch.setattr(F, "STAT_SAMPLE", 1500)
    monkeypatch.setattr(F, "GEOM_SAMPLE", 500)
    monkeypatch.setattr(F, "EF_FINE", [128, 256, 512])
    monkeypatch.setattr(F, "NPROBE_FINE", [8, 32, 64])
    monkeypatch.setattr(F, "NPROBE_SEED", [8, 32])
    monkeypatch.setattr(F, "NPROBE_PQRR", [8, 32])
    monkeypatch.setattr(F, "CALIB_N", 3000)
    monkeypatch.setattr(F, "CALIB_D", 64)
    monkeypatch.setattr(F, "CALIB_Q", 10)


def build_inputs(tmp_path, langs=LANGS6, n=2500, d=64, nq=24):
    a, b = tmp_path / "in1", tmp_path / "in2"                       # two attached sources, as on Kaggle
    truth = {}
    for i, lang in enumerate(langs):
        truth[lang] = make_unit(a if i < 3 else b, "bge-m3", "msmarco", "full", lang, n, d, nq, seed=i)
    return [str(a), str(b)], truth


def test_followup_end_to_end(tmp_path, small, monkeypatch):
    monkeypatch.setattr(F, "PLAN", {("bge-m3", "msmarco", "full"): F.PLAN[("bge-m3", "msmarco", "full")]})
    inputs, truth = build_inputs(tmp_path)
    out = tmp_path / "work" / "followup"
    logs = []
    F.run(inputs, str(out), tmp=str(tmp_path / "tmp"), log=logs.append)
    assert any("vector sets: bge-m3/msmarco/full: bn, en, hi, ta, te, ur" in l for l in logs)
    rel = out / "res" / "bge-m3" / "msmarco" / "full"
    en, hi = rel / "en", rel / "hi"
    # every planned config exists; S8 extras only for en/te/ur
    expect = {"flat_f32", *[b + s for b in F.BINARY for s in ("", "_rr10")], *[f"ivf_f32_np{p}" for p in F.NPROBE_FINE],
              *[f"ivf_pq4_rr10_np{p}" for p in F.NPROBE_PQRR], *[f"hnsw32_f32_ef{e}" for e in F.EF_FINE]}
    have_en = {p.stem for p in en.glob("*.json")} - {"unit"}
    assert expect <= have_en
    assert {f"hnsw32_f32_order{s}_ef{e}" for s in F.ORDER_SEEDS for e in F.EF_SEED} <= have_en
    assert {f"ivf_f32_seed{s}_np{p}" for s in F.KMEANS_SEEDS for p in F.NPROBE_SEED} <= have_en
    have_hi = {p.stem for p in hi.glob("*.json")} - {"unit"}
    assert expect <= have_hi and not any("order" in c or "seed" in c for c in have_hi)
    # exact search is exact; shuffled-insertion HNSW maps back to corpus rows; centring beats raw signs here
    x = np.concatenate([np.load(f).astype(np.float32) for f in sorted((tmp_path / "in1/emb/bge-m3/msmarco/full/en").glob("p_*.npy"))])
    q = np.load(tmp_path / "in1/emb/bge-m3/msmarco/full/en/queries.npy").astype(np.float32)
    E = np.load(en / "flat_f32.npy")
    assert (E[:, :10] == np.argsort(-(q @ x.T), axis=1)[:, :10]).mean() > 0.99
    rec = lambda c: np.mean([len(np.intersect1d(a[:10], b[:10])) / 10 for a, b in zip(np.load(en / f"{c}.npy"), E)])
    assert rec("hnsw32_f32_order2_ef512") > 0.9 and rec("hnsw32_f32_ef512") > 0.9
    assert rec("ivf_f32_np64") > 0.9 and rec("ivf_pq4_rr10_np32") > 0.5
    assert rec("flat_binmean_rr10") > rec("flat_bin_rr10")
    # candidate overlap and geometry
    c = np.load(out / "cand/bge-m3/msmarco/full/en/flat_binmean.npz")
    assert (c["r10_at1000"] >= c["r10_at100"]).all() and (c["r10_at100"] >= c["r10_at10"]).all()
    g = json.loads((out / "geom/bge-m3/msmarco/full/en.json").read_text())
    assert g["mean_norm"] > 0.5 and g["bits_skewed_centred"] < g["bits_skewed_raw"]
    assert (out / "geom/bge-m3/msmarco/full/pooled_mean.npy").exists()
    # timing for the key settings
    lat = {p.stem for p in (out / "latency/bge-m3/msmarco/full/en").glob("*.json")}
    assert {"flat_f32", "flat_sq8", "flat_bin_rr10", "hnsw32_f32_ef128", "hnsw32_sq8_ef512", "ivf_f32_np128",
            "ivf_pq4_rr10_np128"} <= lat
    t = json.loads((out / "latency/bge-m3/msmarco/full/en/hnsw32_f32_ef128.json").read_text())
    assert t["b1_n"] == 8 and t["b1_ms_p99"] >= t["b1_ms_p50"] > 0
    # resume: nothing is redone
    stamp = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    logs.clear()
    F.run(inputs, str(out), tmp=str(tmp_path / "tmp"), log=logs.append)
    assert sum("complete, skipped" in l for l in logs) == 6
    changed = [p.name for p, m in stamp.items() if p.stat().st_mtime_ns != m]
    assert changed == [], changed
    # the main scorer reads the output unchanged
    ids_dir = tmp_path / "ids"
    ids_dir.mkdir()
    for lang, (ids, _) in truth.items():
        (ids_dir / A.ids_name("bge-m3", "msmarco", "full", lang)).write_text("\n".join(ids) + "\n")
    proc = tmp_path / "processed" / "msmarco_xi"
    proc.mkdir(parents=True)
    (proc / "qrels.tsv").write_text("".join(f"q{i}\t0\t{truth[l][0][r]}\t1\n" for l in LANGS6 for i, r in enumerate(truth[l][1])))
    (proc / "test_queries.tsv").write_text("qid\tsplit\n" + "".join(f"q{i}\t{'AB'[i % 2]}\n" for i in range(24)))
    pqf, cf = A.run([str(tmp_path / "work")], str(ids_dir), str(tmp_path / "scored"), processed=str(tmp_path / "processed"),
                    log=lambda s: None)
    ex = pqf[pqf.config == "flat_f32"]
    assert np.allclose(ex.ann_r10, 1.0) and ex.lang.nunique() == 6


def test_pooled_mean_needs_every_language(tmp_path, small, monkeypatch):
    monkeypatch.setattr(F, "PLAN", {("bge-m3", "msmarco", "full"): {"langs": LANGS6, "tasks": ("exact", "geometry", "binary")}})
    inputs, _ = build_inputs(tmp_path, langs=["en", "hi", "bn", "ta", "te"], n=800)
    out = tmp_path / "followup"
    logs = []
    F.run(inputs, str(out), tmp=str(tmp_path / "tmp"), log=logs.append)
    assert any("no corpus mean yet for ur" in l for l in logs)
    have = {p.stem for p in (out / "res/bge-m3/msmarco/full/en").glob("*.json")}
    assert "flat_binmean_rr10" in have and "flat_binpool" not in have
    assert not (out / "latency").exists()


def test_itq_rotation_is_orthogonal_and_reduces_quantization_loss():
    rng = np.random.default_rng(0)
    v = rng.standard_normal((3000, 16)) @ rng.standard_normal((16, 16))
    v -= v.mean(0)
    r0, r = F.random_rotation(16), F.itq_rotation(v, iters=30)
    assert np.allclose(r.T @ r, np.eye(16), atol=1e-4)
    loss = lambda rot: np.linalg.norm(np.sign(v @ rot) - v @ rot)
    assert loss(r) < loss(r0)


def test_e5_and_miracl_get_binary_and_geometry_only(tmp_path, small):
    root = tmp_path / "v5"
    for i, lang in enumerate(LANGS6):
        make_unit(root, "e5-base", "msmarco", "300k", lang, 900, 48, 16, seed=10 + i)
    for i, lang in enumerate(["hi", "bn", "te"]):
        make_unit(root, "bge-m3", "miracl", "full", lang, 700 + 100 * i, 64, 16, seed=20 + i)
    out = tmp_path / "followup"
    logs = []
    F.run([str(root)], str(out), tmp=str(tmp_path / "tmp"), log=logs.append)
    assert any("e5-base/msmarco/300k: bn, en, hi, ta, te, ur" in l for l in logs)
    assert any("bge-m3/miracl/full: bn, hi, te" in l for l in logs)
    for rel in ["e5-base/msmarco/300k/ur", "bge-m3/miracl/full/te"]:
        have = {p.stem for p in (out / "res" / rel).glob("*.json")} - {"unit"}
        assert have == {"flat_f32", *[b + s for b in F.BINARY for s in ("", "_rr10")]}, rel
    assert (out / "geom/bge-m3/miracl/full/pooled_mean.npy").exists()
    assert not (out / "latency").exists()


def test_notebook_matches_source_and_runs(tmp_path, monkeypatch):
    """notebooks/followup.ipynb embeds exactly the repository code, and its cells run in a simulated /kaggle."""
    import re
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks/followup.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    files = {}
    for c in cells:
        if c.startswith("%%writefile"):
            head, body = c.split("\n", 1)
            files[head.split()[1]] = body
    assert files["/tmp/langgap_run.py"] == (root / "langgap/experiments/run.py").read_text(encoding="utf-8")
    assert files["/tmp/langgap_followup.py"] == (root / "langgap/experiments/followup.py").read_text(encoding="utf-8")
    # simulate Kaggle: inputs, working dir and /tmp redirected; shell lines dropped
    kin, kwork, ktmp = tmp_path / "kaggle/input", tmp_path / "kaggle/working", tmp_path / "ktmp"
    ktmp.mkdir(parents=True)
    for i, lang in enumerate(["en", "hi", "bn"]):
        make_unit(kin / "langgap-emb-v3", "e5-base", "msmarco", "300k", lang, 600, 48, 12, seed=i)
    for name, body in files.items():
        (ktmp / Path(name).name).write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(ktmp))
    for m in ("langgap_run", "langgap_followup"):
        sys.modules.pop(m, None)
    ns: dict = {}
    for c in cells:
        if c.startswith(("%%writefile", "!pip")):
            continue
        src = "\n".join(l for l in c.splitlines() if not l.lstrip().startswith("!"))
        src = src.replace("/kaggle/input", str(kin)).replace("/kaggle/working", str(kwork)).replace('"/tmp"', repr(str(ktmp)))
        exec(compile(src, "<cell>", "exec"), ns)
    assert set(ns["summary"]) == {f"e5-base/msmarco/300k/{l}" for l in ("en", "hi", "bn")}
    assert all(v == 11 for v in ns["summary"].values())       # flat_f32 + 10 binary settings (no pooled mean: 3 of 6 languages)
    for m in ("langgap_run", "langgap_followup"):
        sys.modules.pop(m, None)


def test_time_budget_stops_cleanly_and_resumes(tmp_path, small, monkeypatch):
    monkeypatch.setattr(F, "PLAN", {("bge-m3", "msmarco", "full"): {"langs": LANGS6, "tasks": ("exact", "geometry", "binary")}})
    inputs, _ = build_inputs(tmp_path, n=600)
    out = tmp_path / "followup"
    logs = []
    s = F.run(inputs, str(out), tmp=str(tmp_path / "tmp"), budget_h=0, log=logs.append)
    assert s.get("stopped_early") and any("stopping cleanly" in l for l in logs)
    s = F.run(inputs, str(out), tmp=str(tmp_path / "tmp"), log=logs.append)
    assert "stopped_early" not in s and len(s) == 6


def test_three_session_chain(tmp_path, small, monkeypatch):
    """Kaggle can attach only one version of langgap-emb-v3: en/hi/bn, then ta/te/ur, then en/hi/bn again, each
    session resuming from the previous output. The pooled mean comes from the carried-over means; nothing is redone."""
    import shutil
    monkeypatch.setattr(F, "PLAN", {("bge-m3", "msmarco", "full"): {"langs": LANGS6, "tasks": ("exact", "geometry", "binary", "timing")}})
    a, b = tmp_path / "v1", tmp_path / "v2"
    for i, lang in enumerate(LANGS6):
        make_unit(a if lang in ("en", "hi", "bn") else b, "bge-m3", "msmarco", "full", lang, 700, 64, 12, seed=i)

    def session(inp, prev, name):
        out = tmp_path / name / "followup"
        if prev is not None:                                    # the notebook's resume cell
            shutil.copytree(prev, out)
        logs = []
        F.run([str(inp)], str(out), tmp=str(tmp_path / "tmp"), log=logs.append)
        return out, logs

    o1, l1 = session(a, None, "s1")
    assert any("no corpus mean yet for ta, te, ur" in l for l in l1)
    assert not (o1 / "res/bge-m3/msmarco/full/en/flat_binpool.json").exists()
    o2, l2 = session(b, o1, "s2")
    assert (o2 / "geom/bge-m3/msmarco/full/pooled_mean.npy").exists()
    assert (o2 / "res/bge-m3/msmarco/full/ta/flat_binpool_rr10.json").exists()
    stamp = {p.relative_to(o2): p.stat().st_mtime_ns for p in o2.rglob("*.json")}
    o3, l3 = session(a, o2, "s3")
    for lang in ("en", "hi", "bn"):
        assert (o3 / f"res/bge-m3/msmarco/full/{lang}/flat_binpool_rr10.json").exists()
    new = {p.relative_to(o3) for p in o3.rglob("*.json")} - set(stamp)
    assert all("flat_binpool" in str(p) or "_calibration" in str(p) for p in new), new
    cal = list((o3 / "latency/_calibration").glob("*.json"))
    assert len(cal) >= 2                                       # one timing reference per session (stamps may coincide)
    assert json.loads((o3 / "latency/bge-m3/msmarco/full/ta/flat_f32.json").read_text())["session"]
