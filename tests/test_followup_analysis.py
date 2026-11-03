"""Batch-2 analysis (langgap.analysis.followup): hand-computable cases plus one end-to-end run on the output of
the follow-up runner over small synthetic vector sets."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

faiss = pytest.importorskip("faiss")

from langgap.analysis import followup as FA
from langgap.analysis import score as A
from langgap.experiments import followup as F
from test_followup import LANGS6, build_inputs, small  # noqa: F401  (small is a fixture)


# ------------------------------------------------------------------ effort interpolation
def test_needed_interpolates_in_log_effort():
    e, st = FA.needed([128, 256, 512], [0.90, 0.94, 0.98], 0.96)
    assert st == "interpolated" and e == pytest.approx(2 ** 8.5)            # halfway between 256 and 512 in log2
    assert FA.needed([128, 256], [0.96, 0.99], 0.95) == (128.0, "at_grid_start")
    e, st = FA.needed([128, 256], [0.90, 0.93], 0.95)
    assert st == "not_reached" and np.isinf(e)
    # a dip on the curve does not move the answer back: the running maximum is used
    e, _ = FA.needed([128, 256, 512, 1024], [0.90, 0.96, 0.95, 0.99], 0.955)
    assert 128 < e < 256


# ------------------------------------------------------------------ closure on hand-built scores
def _pq(rows):
    df = pd.DataFrame(rows, columns=["model", "collection", "tier", "lang", "config", "qid", "half", "ndcg10"])
    df["mrr10"] = df.ndcg10
    df["ann_r10"] = df["ann_r100"] = df["r100"] = 1.0
    return df


def test_closure_counts_the_gap_removed_by_centring():
    rows = []
    for q in range(40):
        qid, half = f"q{q}", "AB"[q % 2]
        for lang in ["en", *FA.INDIC]:
            rows.append(("m", "msmarco", "full", lang, "flat_f32", qid, half, 1.0))
            # raw signs + re-rank: English keeps every answer, every Indian language loses every answer
            rows.append(("m", "msmarco", "full", lang, "flat_bin_rr10", qid, half, 1.0 if lang == "en" else 0.0))
            rows.append(("m", "msmarco", "full", lang, "flat_bin", qid, half, 1.0 if lang == "en" else 0.0))
            # own mean + re-rank: nobody loses anything; without re-rank: half the Indian answers come back
            rows.append(("m", "msmarco", "full", lang, "flat_binmean_rr10", qid, half, 1.0))
            rows.append(("m", "msmarco", "full", lang, "flat_binmean", qid, half,
                         1.0 if lang == "en" or q % 4 < 2 else 0.0))
    cl, pooled = FA.closure(_pq(rows))
    fam = cl[cl.in_family]
    assert len(fam) == 2 * 5 and set(fam.variant) == {"flat_binmean"}
    assert np.allclose(fam.dropout_gap_raw, 1.0) and np.allclose(fam.dropout_gap_variant, 0.0)
    assert np.allclose(fam.closure, 1.0) and np.allclose(fam.share_closed, 1.0)
    assert (fam.closure_p_holm >= fam.closure_p).all()
    nr = cl[~cl.rerank]
    assert np.allclose(nr.closure, 0.5) and not nr.in_family.any()
    p = pooled[pooled.rerank].iloc[0]
    assert p.pairs == 5 * 20 and p.closure == pytest.approx(1.0) and p.lo95 == pytest.approx(1.0)


def test_cluster_ci_resamples_queries_not_rows():
    qid = np.repeat(np.arange(50), 5)                       # each query appears once per language
    x = np.repeat(np.r_[np.zeros(25), np.ones(25)], 5)
    m, lo, hi = FA._cluster_ci(qid, x)
    assert m == pytest.approx(0.5) and lo < 0.5 < hi
    # with rows treated as independent the interval would be about sqrt(5) narrower
    assert hi - lo > 0.2


# ------------------------------------------------------------------ cross-session timing
def _lat(root, model, lang, cfg, p50, session):
    d = root / "latency" / model / "msmarco" / "full" / lang
    d.mkdir(parents=True, exist_ok=True)
    rec = {"config": cfg, "session": session, "b1_n": 100, "b1_ms_p50": p50, "b1_ms_p95": p50, "b1_ms_p99": p50,
           "b1_ms_mean": p50, "b1_qps": 1000 / p50, "b32_batches": 3, "b32_ms_p50": p50 * 10, "b32_qps": 1.0,
           "threads": 4, "index_bytes": 2**20}
    (d / f"{cfg}.json").write_text(json.dumps(rec))


def test_machine_factor_and_same_session_ratios(tmp_path):
    cal = tmp_path / "latency" / "_calibration"
    cal.mkdir(parents=True)
    for s, flat, hn in (("s1", 70.0, 3.0), ("s2", 77.0, 2.7)):
        (cal / f"{s}.json").write_text(json.dumps({"session": s, "cpu": "x", "threads": 4, "hnsw_build_50k_s": 1.0,
                                                   "matmul_gflops": 1.0,
                                                   "flat": {"b1_ms_p50": flat, "b32_qps": 1.0},
                                                   "hnsw_ef128": {"b1_ms_p50": hn, "b32_qps": 1.0}}))
    for lang, s, k in (("en", "s1", 1.0), ("hi", "s1", 1.0), ("te", "s2", 1.3), ("ur", "s2", 1.3)):
        _lat(tmp_path, "bge-m3", lang, "flat_pq64", 80.0 * k, s)          # full scan: same cost in every language
        _lat(tmp_path, "bge-m3", lang, "hnsw32_f32_ef128", 1.0 * (1.2 if lang == "hi" else 1.0), s)
    fz = FA.FollowupZip(tmp_path)
    c = FA.calibration(fz)
    assert list(c.session) == ["s1", "s2"] and c.flat_b1_p50_vs_first.iloc[1] == pytest.approx(1.1)
    lat = FA.latency_table(fz, c)
    assert (lat.ref_session == "s1").all()
    hi = lat[(lat.lang == "hi") & (lat.config == "hnsw32_f32_ef128")].iloc[0]
    assert hi.same_session_as_en and hi.p50_vs_en_raw == pytest.approx(1.2)
    te = lat[(lat.lang == "te") & (lat.config == "flat_pq64")].iloc[0]
    assert not te.same_session_as_en and te.b1_ms_p50_adj == pytest.approx(104.0 * 70 / 77)
    mf = FA.machine_factor(lat)
    # the kernel-specific factor (1.3) is what the full-scan codec itself shows, not the reference's 1.1
    assert mf.set_index("config").loc["flat_pq64", "factor"] == pytest.approx(1.3)


# ------------------------------------------------------------------ end to end
def test_followup_analysis_end_to_end(tmp_path, small, monkeypatch):
    monkeypatch.setattr(F, "PLAN", {("bge-m3", "msmarco", "full"): F.PLAN[("bge-m3", "msmarco", "full")]})
    nq = 24
    inputs, truth = build_inputs(tmp_path, nq=nq)
    work = tmp_path / "work"
    F.run(inputs, str(work / "followup"), tmp=str(tmp_path / "tmp"), log=lambda s: None)
    ids_dir = tmp_path / "ids"
    ids_dir.mkdir()
    for lang, (ids, _) in truth.items():
        (ids_dir / A.ids_name("bge-m3", "msmarco", "full", lang)).write_text("\n".join(ids) + "\n")
    proc = tmp_path / "processed" / "msmarco_xi"
    proc.mkdir(parents=True)
    (proc / "qrels.tsv").write_text("".join(f"q{i}\t0\t{truth[l][0][r]}\t1\n" for l in LANGS6 for i, r in enumerate(truth[l][1])))
    (proc / "test_queries.tsv").write_text("qid\tsplit\n" + "".join(f"q{i}\t{'AB'[i % 2]}\n" for i in range(nq)))
    res = tmp_path / "results"
    A.run([str(work)], str(ids_dir), str(res / "followup"), processed=str(tmp_path / "processed"), log=lambda s: None)
    # main-run scores: the follow-up's own scores stand in for them (the full-scan codecs are timed only, so
    # their accuracy rows are absent and those settings drop out of the cost table, as they should)
    pd.read_parquet(res / "followup" / "per_query.parquet").to_parquet(res / "per_query.parquet")
    t = FA.run(str(res), str(work / "followup"), log=lambda s: None)
    out = res / "followup"
    for name in t:
        assert (out / f"{name}.csv").exists(), name
    s = (out / "SUMMARY.md").read_text()
    for head in ("## 1. Binary codes", "## 2. Search effort", "## 3. Build variance", "## 4. Latency", "## 5. Cost of equal"):
        assert head in s
    # binary: the re-rank pool decides the re-ranked agreement; centring helps on vectors with a shared offset
    b = t["binary"]
    nr = b[~b.rerank].set_index(["half", "lang", "variant"])
    rr = b[b.rerank].set_index(["half", "lang", "variant"])
    assert np.allclose(rr.ann_r10, nr.ovl_at1000.reindex(rr.index), atol=0.02)
    assert np.allclose(nr.ovl_at10, nr.ann_r10)
    en = b[(b.lang == "en") & ~b.rerank].groupby("variant").ann_r10.mean()
    assert en["flat_binmean"] > en["flat_bin"]
    # confirmatory family: 5 variants x 5 languages per half, Holm-adjusted
    fam = t["closure"][t["closure"].in_family]
    assert len(fam) == 5 * 5 * 2 and fam.closure_p_holm.between(0, 1).all()
    assert (fam.closure_p_holm >= fam.closure_p - 1e-12).all()
    # effort: English's ratio is 1 wherever it is defined; every grid family is present
    nee = t["effort_needed"]
    assert np.allclose(nee[(nee.lang == "en") & nee.ratio_to_en.notna()].ratio_to_en, 1.0)
    assert set(nee.status) <= {"interpolated", "at_grid_start", "not_reached", "reference"}
    assert {"hnsw32_f32", "ivf_f32", "ivf_pq4_rr10"} <= set(t["effort_curve"].family)
    # IVF-PQ + re-rank cannot beat IVF-FP32 at the same nprobe (it re-scores candidates from the same lists)
    assert (t["pqrr_vs_flat"].ann_diff <= 0.05).all()
    # build variance: 4 HNSW builds and 3 k-means seeds per S8 language; gaps over all 16 / 9 pairings
    vb = t["variance_builds"]
    assert set(vb.lang) == {"en", "te", "ur"}
    assert vb[(vb.structure == "hnsw") & (vb.half == "B")].groupby(["lang", "param"]).size().eq(4).all()
    assert vb[(vb.structure == "ivf") & (vb.half == "B")].groupby(["lang", "param"]).size().eq(3).all()
    vg = t["variance_gap"]
    assert set(vg.lang) == {"te", "ur"}
    assert set(vg[vg.structure == "hnsw"].pairings) == {16} and set(vg[vg.structure == "ivf"].pairings) == {9}
    # latency and cost: one session here, so nothing to compare across sessions
    assert len(t["calibration"]) == 1 and t["machine_factor"].empty
    assert t["latency"].same_session_as_en.all()
    ce = t["cost_equal"]
    assert set(ce[ce.pick == "own_fastest"].lang) == set(LANGS6)
    assert (ce.lo_A[ce.pick == "own_fastest"] >= -FA.SAFE).all()
