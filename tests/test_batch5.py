"""Batch 5a: translation-quality scoring (experiments.translation_qe) and the stratified analysis (analysis.translation)."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from conftest import make_records
from langgap.analysis import translation as T
from langgap.experiments import translation_qe as QE
from test_batch4 import _collection, _data_roots, _write_as


def bag_encoder(texts):
    """Stand-in for LaBSE: hashed bag of the Latin tokens (the synthetic 'translations' keep the English words)."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z]+\d*", t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def test_scoring_job_on_the_collection(cfg, tmp_path):
    from langgap.data import extra_langs as XL
    p = _collection(cfg)
    data, extra = _data_roots(p, tmp_path)
    raw = tmp_path / "asmval.parquet"
    _write_as(raw, make_records())
    xo = tmp_path / "xo"
    XL.build(raw, "as", data, extra, xo, tier="250", log=lambda s: None)
    meta = QE.run(str(data), str(extra / "qrels.tsv"), str(tmp_path / "qe"), extra=str(xo), encode=bag_encoder, log=lambda s: None)
    q = pd.read_parquet(tmp_path / "qe" / "queries.parquet")
    pp = pd.read_parquet(tmp_path / "qe" / "passages.parquet")
    test = [l.split("\t")[0] for l in (data / "msmarco" / "test_queries.tsv").read_text().splitlines()[1:]]
    assert set(q.lang) == {"hi", "bn", "ta", "te", "ur", "as"} and "en" not in set(q.lang)
    assert q.groupby("lang").size().max() == len(test) and q.cos.between(-1.0001, 1.0001).all()
    assert meta["counts"]["hi"]["passages"] == pp[pp.lang == "hi"].shape[0] > 0
    # a translation keeps the English words in this stand-in, so similarity is high; Urdu's word order differs
    assert pp[pp.lang == "hi"].cos.median() > 0.5
    # every scored pair is saved for the second measure, and CometKiwi's wrapper scores exactly those pairs
    pairs = pd.read_parquet(tmp_path / "qe" / "pairs.parquet")
    assert len(pairs) == len(q) + len(pp) and set(pairs.kind) == {"query", "passage"}
    from langgap.experiments import comet_qe as CQ
    summ = CQ.score(str(tmp_path / "qe" / "pairs.parquet"), str(tmp_path / "qe" / "comet.parquet"),
                    predict=lambda src, mt: [min(1.0, len(m) / max(1, len(s_))) for s_, m in zip(src, mt)], log=lambda s: None)
    k = pd.read_parquet(tmp_path / "qe" / "comet.parquet")
    assert summ["pairs"] == len(k) == len(pairs) and list(k.columns) == ["kind", "id", "lang", "comet"]


def _synthetic(n_per_half=150, drop_where="bottom"):
    """BGE-M3 950k scores where the Indian-language drop-out happens only in one tercile of translation quality."""
    langs = ["en", "hi", "bn", "ta", "te", "ur"]
    configs = ["flat_f32", "flat_bin", "flat_pq128", "flat_pq64", "flat_rabitq1", "flat_bin_rr10", "hnsw32_f32_ef128", "ivf_f32_np128"]
    rows, srows = [], []
    for i in range(2 * n_per_half):
        half, k = "AB"[i % 2], i // 2
        u = (k + 0.5) / n_per_half                                  # translation quality rank within the half
        terc = "bottom" if u < 1 / 3 else "top" if u >= 2 / 3 else "middle"
        for lang in langs:
            if lang != "en":
                srows.append((f"q{i}", lang, u, u))
            for c in configs:
                dropped = lang != "en" and c in ("flat_bin", "flat_pq64", "flat_rabitq1", "ivf_f32_np128") and \
                    (terc == drop_where or drop_where == "all") and k % 2 == 0
                rows.append(("bge-m3", "msmarco", "full", lang, c, f"q{i}", half, 0.0 if dropped else 1.0))
    pqf = pd.DataFrame(rows, columns=["model", "collection", "tier", "lang", "config", "qid", "half", "ndcg10"])
    pqf["mrr10"] = pqf.ndcg10
    q = pd.DataFrame(srows, columns=["qid", "lang", "cos", "p"])
    return pqf, q


def _qe_dir(tmp_path, q, comet=True):
    d = tmp_path / "qe"
    d.mkdir(exist_ok=True)
    if comet:   # a second measure that agrees with the first up to a monotone transform
        c = pd.concat([q.assign(kind="query", id=q.qid, comet=q.cos ** 2),
                       q.assign(kind="passage", id="r" + q.qid.str[1:], comet=q.p ** 2)])
        c[["kind", "id", "lang", "comet"]].to_parquet(d / "comet.parquet")
    q[["qid", "lang", "cos"]].assign(chars_en=10, chars_lang=10).to_parquet(d / "queries.parquet")
    q.assign(pid="r" + q.qid.str[1:])[["pid", "lang", "p"]].rename(columns={"p": "cos"}).assign(chars_en=10, chars_lang=10) \
        .to_parquet(d / "passages.parquet")
    rel = {f"q{i}": {f"r{i}"} for i in range(q.qid.str[1:].astype(int).max() + 1)}
    return d, rel


def test_terciles_and_top_tercile_excess(tmp_path):
    pqf, q = _synthetic(drop_where="bottom")
    d, rel = _qe_dir(tmp_path, q)
    s = T.scores(d, rel)
    assert s.groupby(["lang", "tercile"]).size().unstack().min().min() >= 90       # about a third each
    joint, pooled = T.top_joint(pqf, s)
    fam = joint[joint.in_family]
    assert fam.groupby("half").size().eq(30).all()
    assert fam.dropout_diff.abs().max() == 0                                         # no excess among well-translated
    b = T.h5b(pqf, s)
    pb = b[(b.lang == "pooled") & (b.setting == "flat_bin") & (b.half == "B")].iloc[0]
    assert pb.excess_top == 0 and pb.excess_bottom == pytest.approx(0.5, abs=0.02) and pb.hi95 < 0
    assert set(b[b.lang != "pooled"].setting) <= set(T.SET_LABEL) and "flat_pq128" not in set(b.config)
    # where the excess is everywhere, the top tercile keeps it
    pqf2, _ = _synthetic(drop_where="all")
    j2, _ = T.top_joint(pqf2, s)
    f2 = j2[j2.in_family & (j2.config == "flat_bin")]
    assert (f2.dropout_diff > 0.4).all() and (f2.dropout_p_holm < 0.05).all()


def test_run_end_to_end_and_handcheck(tmp_path):
    pytest.importorskip("openpyxl")
    pqf, q = _synthetic(drop_where="all")
    res = tmp_path / "results"
    res.mkdir()
    pqf.assign(r100=pqf.ndcg10, ann_r10=1.0, ann_r100=1.0).to_parquet(res / "per_query.parquet")
    d, rel = _qe_dir(tmp_path, q)
    qrels = tmp_path / "qrels.tsv"
    qrels.write_text("".join(f"{k}\t0\t{next(iter(v))}\t1\n" for k, v in rel.items()))
    sheet = tmp_path / "handcheck.xlsx"
    pp = pd.read_parquet(d / "passages.parquet")
    with pd.ExcelWriter(sheet) as w:
        h = pp[pp.lang == "hi"].sort_values("cos").iloc[::15]           # 20 passages spread over the range
        # the layout of docs/Langgap_translation_handcheck.xlsx: one sheet per language, these column names
        h = h.assign(adequacy=(h.cos * 4).round() + 1).rename(columns={"pid": "Passage ID", "adequacy": "Adequacy (1–5)"})
        h[["Passage ID", "Adequacy (1–5)"]].to_excel(w, sheet_name="Hindi", index=False)
        pd.DataFrame({"Language": ["Hindi"], "Rated": [20]}).to_excel(w, sheet_name="Summary", index=False)
    t = T.run(str(res), str(d), str(qrels), str(sheet), log=lambda s: None)
    out = res / "translation"
    assert (out / "SUMMARY.md").exists() and "H5a" in (out / "SUMMARY.md").read_text()
    hc = t["handcheck"]
    assert len(hc) == 1 and hc.iloc[0].lang == "hi" and hc.iloc[0].spearman_cos_adequacy > 0.9
    assert {"bottom", "middle", "top"} <= set(t["strata"].tercile)
    # both measures: same terciles here, so perfect agreement; the excess is everywhere, so the rule is met
    ag = t["agreement"]
    assert (ag.spearman_queries > 0.99).all() and (ag.top_overlap_jaccard == 1).all()
    d = t["decision"]
    assert set(d.measure) == {"labse", "cometkiwi"} and len(d) == 8 and d.rule_met_overall.all()
    assert "Decision rule" in (out / "SUMMARY.md").read_text()


def test_decision_rule_fails_when_excess_is_only_in_poor_translations(tmp_path):
    pqf, q = _synthetic(drop_where="bottom")
    res = tmp_path / "results"
    res.mkdir()
    pqf.assign(r100=pqf.ndcg10, ann_r10=1.0, ann_r100=1.0).to_parquet(res / "per_query.parquet")
    d, rel = _qe_dir(tmp_path, q)
    qrels = tmp_path / "qrels.tsv"
    qrels.write_text("".join(f"{k}\t0\t{next(iter(v))}\t1\n" for k, v in rel.items()))
    t = T.run(str(res), str(d), str(qrels), None, log=lambda s: None)
    assert not t["decision"].rule_met_overall.any() and not t["decision"].holds.any()


def test_batch5_notebook_matches_source():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("b5nb", root / "scripts" / "build_batch5_notebooks.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for rel, nb in m.notebooks().items():
        assert json.loads((root / rel).read_text(encoding="utf-8")) == json.loads(json.dumps(nb, ensure_ascii=False)), \
            f"{rel} is stale: run scripts/build_batch5_notebooks.py"
    src = "".join("".join(c["source"]) for c in m.build_qe()["cells"])
    assert (root / "langgap/experiments/translation_qe.py").read_text(encoding="utf-8").strip()[:300] in src
