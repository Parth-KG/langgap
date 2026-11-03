from __future__ import annotations

import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest

faiss = pytest.importorskip("faiss")
from langgap.analysis import score as S
from langgap.analysis import stats as T
from langgap.experiments import run as R


def make_lang(root, lang, x, q, ids, qids):
    unit = root / "emb" / "bge-m3" / "msmarco" / "full" / lang
    unit.mkdir(parents=True)
    (unit / "ids.txt").write_text("\n".join(ids) + "\n")
    np.save(unit / "p_00000.npy", x.astype(np.float16))
    np.save(unit / "queries.npy", q.astype(np.float16))
    (unit / "query_ids.txt").write_text("\n".join(qids) + "\n")


def test_score_and_stats_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n, d, nq = 3000, 32, 60
    ids = [f"p{i:05d}" for i in range(n)]
    qids = [f"q{i}" for i in range(nq)]
    rel = rng.choice(n, nq, replace=False)                      # one relevant passage per query
    inp = tmp_path / "in"
    for lang, noise in [("en", 0.05), ("ta", 0.15)]:            # 'ta' queries are noisier -> lower quality
        x = rng.standard_normal((n, d))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = x[rel] + noise * rng.standard_normal((nq, d))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        make_lang(inp, lang, x, q, ids, qids)
    tiers = inp / "data" / "msmarco" / "tiers"
    tiers.mkdir(parents=True)
    keep = sorted(set(rng.choice(n, 1500, replace=False)) | set(rel))
    (tiers / "100k.txt").write_text("\n".join(ids[i] for i in keep) + "\n")
    monkeypatch.setitem(R.UNITS, "t", [("bge-m3", "msmarco", "full", l, ["100k", "full"]) for l in ("en", "ta")])
    R.run(["t"], [str(inp)], str(tmp_path / "out" / "res"), tmp=str(tmp_path / "tmp"), lat_flat=2, lat_ann=2, log=lambda s: None)
    z = tmp_path / "run1.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in (tmp_path / "out").rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(tmp_path / "out").as_posix())

    proc = tmp_path / "processed" / "msmarco_xi"
    proc.mkdir(parents=True)
    (proc / "qrels.tsv").write_text("".join(f"{q}\t0\t{ids[r]}\t1\n" for q, r in zip(qids, rel)))
    (proc / "test_queries.tsv").write_text("qid\tsplit\n" + "".join(f"{q}\t{'AB'[i % 2]}\n" for i, q in enumerate(qids)))
    idd = tmp_path / "ids"
    idd.mkdir()
    for lang in ("en", "ta"):
        (idd / S.ids_name("bge-m3", "msmarco", "full", lang)).write_text("\n".join(ids) + "\n")

    pq, cf = S.run([str(z)], str(idd), str(tmp_path / "results"), processed=str(tmp_path / "processed"), log=lambda s: None)
    assert set(pq.lang) == {"en", "ta"} and set(pq.tier) == {"100k", "full"}
    assert pq.config.nunique() == 33 and len(cf) == 2 * 2 * 33
    ex = cf[cf.config == "flat_f32"].set_index(["tier", "lang"])["ndcg10"]
    assert ex[("full", "en")] > 0.9 and ex[("full", "en")] > ex[("full", "ta")]   # labels line up with rows
    assert (cf.loc[cf.config == "flat_f32", "ann_r10"] == 1).all()
    assert cf.loc[cf.config == "flat_fp16", "ann_r10"].min() > 0.95

    loss, gap, matched = T.run(str(tmp_path / "results"), log=lambda s: None)
    nd = loss[(loss.metric == "ndcg10")]
    assert len(nd) == 2 * 2 * 32 and nd.n.eq(30).all()                           # half B only
    assert (nd.lo95 <= nd.delta).all() and (nd.delta <= nd.hi95).all()
    assert nd.set_index(["tier", "lang", "config"]).loc[("full", "en", "flat_fp16"), "equivalent"]
    assert set(gap.lang) == {"ta"} and gap.p_holm.between(0, 1).all() and (gap.p_holm >= gap.p - 1e-12).all()
    assert set(matched.family) == {"hnsw32_f32", "hnsw32_sq8", "ivf_f32", "ivf_sq8", "ivf_pq2"}
    assert (tmp_path / "results" / "RESULTS.md").read_text().startswith("# Langgap results")

    from langgap.analysis import rq as Q
    out = Q.run(str(tmp_path / "results"), log=lambda s: None)
    inter, corr, ni, rule, held = out["interaction"], out["proxy"], out["noninferiority"], out["rule"], out["rule_heldout"]
    assert set(inter.contrast) >= {"sq8 x HNSW (ef512)", "PQ x IVF (np128)"}
    assert inter.p_holm.between(0, 1).all() and (inter.p_holm >= inter.p - 1e-12).all()
    assert ni[ni.config == "flat_f32"].passes.all() and ni[ni.config == "flat_fp16"].passes.all()
    assert ni["lo_A"].notna().all()                                            # half-A bounds for MS MARCO
    assert set(rule.budget_mb) == set(Q.BUDGETS_MB) and corr.spearman.notna().any()
    assert set(held.half_a_threshold) == {-t for t in Q.SAFETY} and set(held.rule) == {"all_languages", "english_only"}
    picked = held[held.config.notna()]
    assert len(picked) and picked.holds_on_B.isin([True, False]).all()
    assert (picked[picked.holds_on_B].fails_on_B == "").all()
    res = tmp_path / "results"
    assert not (res / "rq" / "mixed_model.txt").exists()
    for f in ["rule_heldout.csv", "rule_relative.csv", "effort.csv", "proxy_lolo_summary.csv", "RULES.md"]:
        assert (res / "rq" / f).exists(), f
    eff = pd.read_csv(res / "rq" / "effort.csv")
    assert {"ann_r10_A", "ann_r10_B", "delta_B", "family", "param"} <= set(eff.columns)
    assert (tmp_path / "results" / "figures" / "abs_vs_rel_950k.png").exists()


def test_holm_and_boot():
    p = pd.Series([0.01, 0.04, 0.03, 0.5])
    assert list(T.holm(p).round(4)) == [0.04, 0.09, 0.09, 0.5]
    b = T.boot(np.zeros(50))
    assert b["mean"] == 0 and b["p"] == 1.0
