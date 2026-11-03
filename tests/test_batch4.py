"""Batch 4: languages added on top of the collection (extra_langs), the new encoder settings, and the CPU runner."""
from __future__ import annotations

import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import SCHEMA, fake_translate, make_records
from langgap.data import extra_langs as XL
from langgap.data import msmarco_xi, select, tiers
from langgap.embed import encode
from langgap.textnorm import passage_id


# ------------------------------------------------------------------ helpers
def _collection(cfg):
    """Build the six-language collection and lay it out as the Kaggle inputs (langgap-data, langgap-extra)."""
    cfg["tiers"]["sizes"] = [150, 250]
    msmarco_xi.build(cfg)
    select.select(cfg)
    tiers.build(cfg)
    p = cfg["_paths"]
    return p


def _data_roots(p, tmp_path):
    import shutil
    data, extra = tmp_path / "kdata", tmp_path / "kextra"
    for lang in ["en", "hi", "bn", "ta", "te", "ur"]:
        (data / "msmarco" / "corpus").mkdir(parents=True, exist_ok=True)
        (data / "msmarco" / "queries").mkdir(parents=True, exist_ok=True)
        shutil.copy(p.corpus(lang), data / "msmarco" / "corpus" / f"{lang}.parquet")
        shutil.copy(p.queries(lang), data / "msmarco" / "queries" / f"{lang}.parquet")
    shutil.copy(p.test_queries, data / "msmarco" / "test_queries.tsv")
    (data / "msmarco" / "tiers").mkdir(parents=True, exist_ok=True)
    for t in p.tiers.glob("*.txt"):
        shutil.copy(t, data / "msmarco" / "tiers" / t.name)
    extra.mkdir()
    shutil.copy(p.candidates, extra / "candidates.parquet")
    shutil.copy(p.qrels, extra / "qrels.tsv")
    return data, extra


def _write_as(path, recs, edit=lambda r, row: row):
    rows = []
    for r in recs:
        tr = [fake_translate("hi", e).replace("न", "ন") for e in r["en"]]   # stand-in Assamese text
        row = {"source_lang": "eng_Latn", "target_lang": "as", "query": "q-as " + r["en_query"], "Answer": "",
               "query_id": r["qid"], "query_type": "DESCRIPTION",
               "passages": {"is_selected": list(r["sel"]), "English_passages": list(r["en"]), "Translated_passages": tr},
               "Eng_Query": r["en_query"], "Eng_Answer": ""}
        row = edit(r, row)
        if row is not None:
            rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), str(path), row_group_size=7)


# ------------------------------------------------------------------ extra_langs
def test_extra_language_matches_the_collection(cfg, tmp_path):
    p = _collection(cfg)
    data, extra = _data_roots(p, tmp_path)
    recs = make_records()
    raw = tmp_path / "asmval.parquet"
    _write_as(raw, recs)
    rep = XL.build(raw, "as", data, extra, tmp_path / "out", tier="250", log=lambda s: None)
    assert rep["passages_missing"] == 0 and rep["same_order_as_english"]
    # same passages in the same order as English for the tier; translations differ from English
    en = pq.read_table(data / "msmarco" / "corpus" / "en.parquet").to_pydict()
    keep = set((data / "msmarco" / "tiers" / "250.txt").read_text().split())
    a = pq.read_table(tmp_path / "out" / "msmarco" / "corpus" / "as.parquet").to_pydict()
    assert a["pid"] == [x for x in en["pid"] if x in keep]
    assert all(t != e for t, e in zip(a["text"], [en["text"][en["pid"].index(x)] for x in a["pid"]]))
    # queries: exactly the existing query set (minus records invalid in every language, e.g. the misaligned one)
    q_hi = pq.read_table(data / "msmarco" / "queries" / "hi.parquet").column("qid").to_pylist()
    q_as = pq.read_table(tmp_path / "out" / "msmarco" / "queries" / "as.parquet").column("qid").to_pylist()
    assert q_as == q_hi and rep["test_queries_usable"] == rep["test_queries"]
    assert json.loads((tmp_path / "out" / "msmarco" / "extra_as.json").read_text())["lang"] == "as"


def test_extra_language_edge_cases(cfg, tmp_path):
    p = _collection(cfg)
    data, extra = _data_roots(p, tmp_path)
    recs = make_records()
    q_hi = pq.read_table(data / "msmarco" / "queries" / "hi.parquet").column("qid").to_pylist()
    rel = {}
    for line in (extra / "qrels.tsv").read_text().splitlines():
        a = line.split("\t")
        rel.setdefault(a[0], set()).add(a[2])
    gone = "1010"            # record missing from the file: its unique passages have no translation anywhere
    wrong_en = "1011"        # one English passage differs: query unusable, its other passages still usable (loose)
    wrong_sel = "1012"       # relevance flags differ: query unusable
    dup = "1013"             # two records with the same id: query dropped, passages usable
    assert {gone, wrong_en, wrong_sel, dup} <= set(q_hi)

    def edit(r, row):
        q = str(r["qid"])
        if q == gone:
            return None
        ps = dict(row["passages"])
        if q == wrong_en:
            ps["English_passages"] = list(ps["English_passages"]); ps["English_passages"][0] += " changed"
        if q == wrong_sel:
            ps["is_selected"] = [1 - s for s in ps["is_selected"]]
        row["passages"] = ps
        return row

    raw = tmp_path / "asmval.parquet"
    _write_as(raw, recs + [r for r in recs if str(r["qid"]) == dup], edit)
    with pytest.raises(RuntimeError, match="no translation anywhere"):
        XL.build(raw, "as", data, extra, tmp_path / "strict", tier="250", max_missing=0.0, log=lambda s: None)
    rep = XL.build(raw, "as", data, extra, tmp_path / "out", tier="250", max_missing=0.2, log=lambda s: None)
    assert rep["dropped"] == {"english_mismatch": 1, "is_selected_mismatch": 1, "duplicate_query_id": 1}
    assert rep["passages_loose"] >= 9 and rep["passages_missing"] > 0 and not rep["same_order_as_english"]
    q_as = set(pq.read_table(tmp_path / "out" / "msmarco" / "queries" / "as.parquet").column("qid").to_pylist())
    assert not ({gone, wrong_en, wrong_sel, dup} & q_as)
    # the missing record's passages are left out, never replaced by English text
    a = pq.read_table(tmp_path / "out" / "msmarco" / "corpus" / "as.parquet").to_pydict()
    gone_pids = {passage_id(e) for r in recs if str(r["qid"]) == gone for e in r["en"]}
    assert not (gone_pids & set(a["pid"]))
    assert rep["corpus_rows"] == len(a["pid"]) == rep["tier_passages"] - rep["passages_missing"]
    # no remaining query has a relevant passage that was left out
    assert all(not (rel.get(q, set()) - set(a["pid"]) & gone_pids) for q in q_as)


# ------------------------------------------------------------------ encoder settings
def test_new_models_are_specified_as_their_cards_say():
    q = encode.MODELS["qwen3-0.6b"]
    assert q["pool"] == "last" and q["padding_side"] == "left" and q["p_prefix"] == "" and q["dim"] == 1024
    assert q["q_prefix"] == "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
    e = encode.MODELS["e5-large"]
    assert (e["pool"], e["q_prefix"], e["p_prefix"], e["dim"]) == ("mean", "query: ", "passage: ", 1024)
    assert encode.max_len_for("qwen3-0.6b", 512) == 2048 and encode.max_len_for("e5-large", 512) == 512
    for job in ("b4_smoke", "b4_a", "b4_b"):
        assert all(u[0] in encode.MODELS for u in encode.JOBS[job])
    # nothing about the models already used changed
    assert encode.MODELS["bge-m3"] == {"hf": "BAAI/bge-m3", "pool": "cls", "q_prefix": "", "p_prefix": "", "dim": 1024}
    assert encode.MODELS["e5-base"]["hf"] == "intfloat/multilingual-e5-base"


def test_last_token_pooling_left_and_right_padding():
    h = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    left = np.array([[0, 1, 1, 1], [1, 1, 1, 1]])
    assert np.array_equal(encode.pool(h, left, "last"), h[:, -1])
    right = np.array([[1, 1, 0, 0], [1, 1, 1, 1]])
    assert np.array_equal(encode.pool(h, right, "last"), np.stack([h[0, 1], h[1, 3]]))
    assert np.array_equal(encode.pool(h, right, "cls"), h[:, 0])


class _Enc:
    spec = {"dim": 4, "p_prefix": "", "q_prefix": ""}

    def lengths(self, texts):
        return np.full(len(texts), 5, dtype=np.int32)

    def embed(self, texts):
        return np.ones((len(texts), 4), dtype=np.float16) / 2


def test_added_language_inputs_and_time_budget(cfg, tmp_path, monkeypatch):
    p = _collection(cfg)
    data, extra = _data_roots(p, tmp_path)
    recs = make_records()
    raw = tmp_path / "asmval.parquet"
    _write_as(raw, recs, lambda r, row: None if str(r["qid"]) == "1010" else row)
    xo = tmp_path / "xo"
    XL.build(raw, "as", data, extra, xo, tier="250", max_missing=0.2, log=lambda s: None)
    pids, texts, qids, _ = encode.load_unit(data, "msmarco", "as", "250", xo)
    test = [l.split("\t")[0] for l in (data / "msmarco" / "test_queries.tsv").read_text().splitlines()[1:]]
    assert set(qids) <= set(test) and "1010" not in qids
    assert len(pids) <= len((data / "msmarco" / "tiers" / "250.txt").read_text().split())
    # a core language is unchanged: every test query, the whole tier
    _, _, qids_hi, _ = encode.load_unit(data, "msmarco", "hi", "250", xo)
    assert qids_hi == test
    # the time budget stops before the next shard and reports it
    monkeypatch.setattr(encode, "SHARD", 40)
    monkeypatch.setitem(encode.MODELS, "tiny", dict(_Enc.spec, hf="-", pool="cls"))
    out = tmp_path / "emb"
    assert encode.run_unit(_Enc(), data, out, "tiny", "msmarco", "as", "250", 0, 1, 1000, 512, xo, deadline=0) is False
    assert not list((out / "tiny/msmarco/250/as").glob("p_*.npy"))
    assert encode.run_unit(_Enc(), data, out, "tiny", "msmarco", "as", "250", 0, 1, 1000, 512, xo, deadline=math.inf)
    assert (out / "tiny/msmarco/250/as/queries.npy").exists()


# ------------------------------------------------------------------ notebooks
def test_batch4_notebooks_match_source():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("b4nb", root / "scripts" / "build_batch4_notebooks.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for rel, nb in m.notebooks().items():
        on_disk = json.loads((root / rel).read_text(encoding="utf-8"))
        assert on_disk == json.loads(json.dumps(nb, ensure_ascii=False)), f"{rel} is stale: run scripts/build_batch4_notebooks.py"
        src = "".join("".join(c["source"]) for c in nb["cells"])
        for f in m.ENCODE_FILES if "encode" in rel else ["langgap/experiments/batch4.py"]:
            assert (root / f).read_text(encoding="utf-8").strip()[:200] in src


# ------------------------------------------------------------------ CPU runner
def test_batch4_runner_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("faiss")
    from test_followup import make_unit
    from langgap.analysis import score as A
    from langgap.experiments import batch4 as B4
    from langgap.experiments import followup as F
    for k, v in {"TIME_N_ANN": 8, "TIME_N_FLAT": 4, "TIME_WARM": 2, "TIME_BATCH": 4, "ITQ_ITERS": 5,
                 "STAT_SAMPLE": 1200, "GEOM_SAMPLE": 400}.items():
        monkeypatch.setattr(F, k, v)
    plan_before = dict(F.PLAN)
    root = tmp_path / "in"
    truth = {}
    for i, lang in enumerate(B4.SIX):
        truth[("e5-large", lang)] = make_unit(root, "e5-large", "msmarco", "300k", lang, 1500, 64, 20, seed=i)
    for i, lang in enumerate(B4.EXTRA):
        truth[("bge-m3", lang)] = make_unit(root, "bge-m3", "msmarco", "300k", lang, 1500, 64, 20, seed=10 + i)
    out = tmp_path / "b4"
    B4.run(["bge_extra", "e5l"], [str(root)], str(out), tmp=str(tmp_path / "tmp"), lat_flat=2, lat_ann=2, log=lambda s: None)
    assert F.PLAN == plan_before                                    # the follow-up plan is restored
    n = lambda m, l: len([p for p in (out / "res" / m / "msmarco" / "300k" / l).glob("*.json") if p.name != "unit.json"])
    assert all(n("e5-large", l) == 43 for l in B4.SIX)             # 33 grid + 5 centred variants x (alone, + re-rank)
    assert all(n("bge-m3", l) == 41 for l in B4.EXTRA)             # no pooled mean without the six languages
    assert (out / "geom/e5-large/msmarco/300k/pooled_mean.npy").exists()
    assert not (out / "geom/bge-m3/msmarco/300k/pooled_mean.npy").exists()
    assert len(list(out.glob("cand/e5-large/msmarco/300k/*/flat_binmean.npz"))) == 6
    for l in B4.EXTRA:
        assert (out / "ids" / f"msmarco_300k_{l}.txt").read_text().split() == truth[("bge-m3", l)][0]
    # the scorer reads the output unchanged
    ids_dir = tmp_path / "ids"
    ids_dir.mkdir()
    for (m, l), (ids, _) in truth.items():
        (ids_dir / A.ids_name(m, "msmarco", "300k", l)).write_text("\n".join(ids) + "\n")
    proc = tmp_path / "processed" / "msmarco_xi"
    proc.mkdir(parents=True)
    # one relevance label per query: the passage it was drawn from (same row for every language in this stand-in)
    (proc / "qrels.tsv").write_text("".join(f"q{i}\t0\t{ids[r]}\t1\n" for (m, l), (ids, rel) in truth.items()
                                            if m == "e5-large" for i, r in enumerate(rel)))
    (proc / "test_queries.tsv").write_text("qid\tsplit\n" + "".join(f"q{i}\t{'AB'[i % 2]}\n" for i in range(20)))
    pqf, cf = A.run([str(out)], str(ids_dir), str(tmp_path / "scored"), processed=str(tmp_path / "processed"), log=lambda s: None)
    e5 = cf[cf.model == "e5-large"]
    assert set(e5.lang) == set(B4.SIX) and (e5.groupby("lang").size() == 43).all()
    assert np.allclose(pqf[pqf.config == "flat_f32"].ann_r10, 1.0)


class _OOMEnc:
    """Fails like CUDA when a batch is larger than ``limit`` texts; records batch sizes."""
    def __init__(self, limit, spec=None):
        self.limit, self.sizes, self.freed = limit, [], 0
        self.spec = spec or {"dim": 4}

    def lengths(self, texts):
        return np.array([len(t) for t in texts], dtype=np.int32)

    def embed(self, texts):
        if len(texts) > self.limit:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1024.00 MiB")
        self.sizes.append(len(texts))
        return np.ones((len(texts), 4), dtype=np.float16)

    def free(self):
        self.freed += 1


def test_out_of_memory_halves_the_batch_and_keeps_order():
    texts = [("x" * (5 + i % 7)) for i in range(100)]
    enc = _OOMEnc(limit=10)
    v, lens = encode.encode_texts(enc, texts, token_budget=10_000, max_len=512, max_batch=64)
    assert v.shape == (100, 4) and np.isfinite(v.astype(np.float32)).all()
    assert max(enc.sizes) <= 10 and sum(enc.sizes) == 100 and enc.freed >= 1
    assert list(lens) == [len(t) for t in texts]
    with pytest.raises(RuntimeError, match="device-side"):            # other errors are not swallowed
        class _Bad(_OOMEnc):
            def embed(self, texts):
                raise RuntimeError("device-side assert triggered")
        encode.encode_texts(_Bad(10), texts, 10_000, 512)


def test_attention_budget_caps_long_batches_only():
    long, short = ["y" * 1000] * 40, ["z" * 100] * 40
    spec = {"dim": 4, "attn_budget": 4_000_000}                      # 1000-token texts: 4 per batch; 100-token: 400
    enc = _OOMEnc(limit=10_000, spec=spec)
    encode.encode_texts(enc, long + short, token_budget=1_000_000, max_len=2048, max_batch=256)
    assert enc.sizes[:10] == [4] * 10 and max(enc.sizes[10:]) == 40
    enc2 = _OOMEnc(limit=10_000)                                     # no attn_budget: unchanged behaviour
    encode.encode_texts(enc2, long, token_budget=1_000_000, max_len=2048, max_batch=256)
    assert enc2.sizes == [40]
    assert "attn_budget" in encode.MODELS["qwen3-0.6b"] and "attn_budget" not in encode.MODELS["bge-m3"]
    assert [u[2] for u in encode.JOBS["b4_b"] + encode.JOBS["b4_c"]] == ["en", "hi", "bn", "ur", "ta", "te"]
