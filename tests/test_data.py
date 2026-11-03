from __future__ import annotations

import gzip
import json

import numpy as np
import pyarrow.parquet as pq

from langgap.config import all_langs
from langgap.data import bm25, miracl, msmarco_xi, report, select, tiers
from langgap.data.__main__ import main
from langgap.io import read_qrels
from langgap.textnorm import clean_english_query, passage_id, tokenize


def test_tokenize_keeps_indic_words_whole():
    assert tokenize("नमस्ते, दुनिया।") == ["नमस्ते", "दुनिया"]
    assert tokenize("புத்தகம் (அறிவியல்)") == ["புத்தகம்", "அறிவியல்"]
    assert tokenize("পর‌দা") == ["পরদা"]  # ZWNJ removed, not split
    assert tokenize("Hello WORLD!!") == ["hello", "world"]


def test_clean_query_and_ids():
    assert clean_english_query(") what is x") == "what is x"
    assert clean_english_query(" . why  y ") == "why y"
    assert passage_id("a  b") == passage_id(" a b ")


def test_build_parallel_corpora(cfg):
    stats = msmarco_xi.build(cfg)
    paths = cfg["_paths"]
    # 40 queries; 1004 misaligned in ta, 1006 missing in ur
    assert stats["universe_queries"] == 38
    assert stats["dropped_reasons_first"] == {"list_length_mismatch": 1}
    pid_sets = {}
    for lang in all_langs(cfg):
        t = pq.read_table(paths.corpus(lang)).to_pydict()
        assert len(t["pid"]) == len(set(t["pid"])), lang
        assert all(x.strip() for x in t["text"])
        pid_sets[lang] = set(t["pid"])
        q = pq.read_table(paths.queries(lang)).to_pydict()
        assert len(q["qid"]) == 38
    assert len({frozenset(s) for s in pid_sets.values()}) == 1  # same passages in every language
    # 38 queries x 10 passages, minus 1 shared and 1 in-record duplicate
    assert stats["pool_passages"] == 38 * 10 - 2
    assert stats["translation_conflicts"]["bn"] == 1
    assert stats["translation_conflicts"]["hi"] == 0
    qrels = read_qrels(paths.qrels)
    assert "1001" not in qrels and len(qrels) == 37
    en_q = dict(zip(*pq.read_table(paths.queries("en")).to_pydict().values()))
    assert not en_q["1005"].startswith(")")
    cand = pq.read_table(paths.candidates).to_pandas()
    assert not cand.duplicated(["qid", "pid"]).any()


def test_select_is_deterministic(cfg):
    msmarco_xi.build(cfg)
    a = select.select(cfg)
    first = cfg["_paths"].test_queries.read_text()
    b = select.select(cfg)
    assert first == cfg["_paths"].test_queries.read_text()
    assert a["splits"] == {"A": 3, "B": 3}
    tq = select.read_test_queries(cfg["_paths"].test_queries)
    qrels = read_qrels(cfg["_paths"].qrels)
    assert all(q in qrels for q in tq)


def test_bm25_matches_bruteforce():
    docs = ["the cat sat on the mat", "a dog and a cat", "विज्ञान की किताब", "cat cat cat"]
    bm = bm25.BM25(k1=0.9, b=0.4).fit(docs)
    idx, sc = bm.search(["cat", "किताब", "zebra"], k=4)
    # brute force for "cat"
    toks = [d.split() for d in docs]
    avg = np.mean([len(t) for t in toks])
    df = sum("cat" in t for t in toks)
    idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5))
    expect = [idf * t.count("cat") * 1.9 / (t.count("cat") + 0.9 * (0.6 + 0.4 * len(t) / avg)) for t in toks]
    order = [i for i in np.argsort(-np.array(expect)) if expect[i] > 0]
    assert list(idx[0][: len(order)]) == order
    assert np.allclose(sc[0][: len(order)], np.array(expect)[order], rtol=1e-5)
    assert idx[1][0] == 2 and idx[1][1] == -1
    assert (idx[2] == -1).all()


def test_full_pipeline_and_tiers(cfg):
    paths = cfg["_paths"]
    msmarco_xi.build(cfg)
    select.select(cfg)
    out = bm25.run(cfg, all_langs(cfg))
    assert out["hi"]["queries"] == 6
    n = pq.read_table(paths.negatives("bm25", "ta")).to_pandas()
    tq = select.read_test_queries(paths.test_queries)
    # only the relevant passage shares the query's unique key word, so BM25 must rank it first
    qrels = read_qrels(paths.qrels)
    top1 = n[n["rank"] == 0].set_index("qid").pid
    assert all(top1[q] in qrels[q] for q in tq)
    s = tiers.build(cfg)
    names = list(s["tiers"])
    assert names[-1] == "full" and s["tiers"]["full"] == s["pool"]
    lists = [tiers.read_tier(paths, x) for x in names]
    for small, big in zip(lists, lists[1:]):
        assert big[: len(small)] == small  # nested
    must = {p for q in tq for p in qrels[q]}
    assert must <= set(lists[0])
    assert s["hard_negatives"] > 0
    rep = report.write(cfg)
    assert "parallel build" in rep


def test_cli_runs(cfg, tmp_path):
    cfg_path = tmp_path / "configs" / "data.yaml"
    main(["all", "--config", str(cfg_path), "--skip", "download", "miracl"])
    assert (cfg["_paths"].root / "DATA_REPORT.md").exists()


def test_miracl_convert(cfg):
    raw = cfg["_paths"].raw_miracl
    base = raw / "miracl-v1.0-hi"
    (base / "topics").mkdir(parents=True)
    (base / "qrels").mkdir(parents=True)
    (base / "topics" / "topics.miracl-v1.0-hi-dev.tsv").write_text("1\tविज्ञान क्या है\n2\tपानी\n", encoding="utf-8")
    (base / "qrels" / "qrels.miracl-v1.0-hi-dev.tsv").write_text("1\tQ0\td1#0\t1\n1\tQ0\td2#0\t0\n2\tQ0\td2#0\t1\n", encoding="utf-8")
    cdir = raw / "miracl-corpus-v1.0-hi"
    cdir.mkdir(parents=True)
    with gzip.open(cdir / "docs-0.jsonl.gz", "wt", encoding="utf-8") as fh:
        for d in [{"docid": "d1#0", "title": "विज्ञान", "text": "विज्ञान ज्ञान है"}, {"docid": "d2#0", "title": "पानी", "text": "पानी  तरल"}]:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    s = miracl.build(cfg)
    assert s["hi"] == {"queries": 2, "queries_with_positive": 2, "positive_qrels": 2, "judged_non_relevant": 1, "passages": 2}
    t = pq.read_table(cfg["_paths"].miracl / "hi" / "corpus.parquet").to_pydict()
    assert t["text"][1] == "पानी पानी तरल"


def test_tiers_refuse_too_small(cfg):
    import pytest
    msmarco_xi.build(cfg)
    cfg["test_queries"]["n"] = 30
    select.select(cfg)
    with pytest.raises(ValueError):
        tiers.build(cfg)


def test_build_resumes_from_cache(cfg):
    paths = cfg["_paths"]
    first = msmarco_xi.build(cfg)
    hi_corpus = paths.corpus("hi").read_bytes()
    # simulate a run killed during pass 2 of Tamil: its marker is missing
    (paths.mx / "_cache" / "pass2_ta.json").unlink()
    paths.corpus("ta").write_bytes(b"partial")
    second = msmarco_xi.build(cfg)
    assert first == second
    assert paths.corpus("hi").read_bytes() == hi_corpus
    assert pq.read_table(paths.corpus("ta")).num_rows == first["pool_passages"]


def test_bm25_parallel_matches_serial(tmp_path):
    import pyarrow as pa
    rng = np.random.default_rng(1)
    words = ["नमस्ते", "किताब", "विज्ञान", "पानी", "शहर", "alpha", "beta", "gamma", "delta", "पुस्तक"]
    docs = [" ".join(rng.choice(words, 12)) for _ in range(500)]
    f = tmp_path / "c.parquet"
    pq.write_table(pa.table({"pid": [str(i) for i in range(500)], "text": docs}), str(f), row_group_size=60)
    qs = ["किताब पानी", "alpha delta शहर", "zzz"]
    a = bm25.BM25().fit(docs).search(qs, 20)
    for w in (1, 3):
        b = bm25.BM25().fit_parquet(f, workers=w).search(qs, 20)
        assert np.allclose(a[1], b[1], rtol=1e-5)
        assert (a[0][:, :5] == b[0][:, :5]).all() or np.allclose(a[1][:, :5], b[1][:, :5])
