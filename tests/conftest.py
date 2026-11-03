"""Synthetic MSMARCO-XI replica with the real column layout and known edge cases."""
from __future__ import annotations

import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from langgap.config import load_config

LANGS = {"hi": "hin", "bn": "ben", "ta": "tam", "te": "tel", "ur": "urd"}
SCRIPT_WORDS = {  # a few real words per script so tokenisation is exercised
    "hi": ["नमस्ते", "किताब", "विज्ञान", "पानी", "शहर"],
    "bn": ["বই", "বিজ্ঞান", "জল", "শহর", "ভাষা"],
    "ta": ["புத்தகம்", "அறிவியல்", "தண்ணீர்", "நகரம்", "மொழி"],
    "te": ["పుస్తకం", "విజ్ఞానం", "నీరు", "నగరం", "భాష"],
    "ur": ["کتاب", "سائنس", "پانی", "شہر", "زبان"],
}
EN_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
            "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango"]

PASSAGES_TYPE = pa.struct([("is_selected", pa.list_(pa.int32())),
                           ("English_passages", pa.list_(pa.string())),
                           ("Translated_passages", pa.list_(pa.string()))])
SCHEMA = pa.schema([("source_lang", pa.string()), ("target_lang", pa.string()), ("query", pa.string()),
                    ("Answer", pa.string()), ("query_id", pa.int64()), ("query_type", pa.string()),
                    ("passages", PASSAGES_TYPE), ("Eng_Query", pa.string()), ("Eng_Answer", pa.string())])


def fake_translate(lang, en_text):
    """Deterministic 'translation': map each English token to a script word + the token (keeps BM25 meaningful)."""
    words = SCRIPT_WORDS[lang]
    return " ".join(f"{words[sum(map(ord, w)) % len(words)]}{w}" if lang != "ur" else f"{w}{words[0]}" for w in en_text.split())


def make_records(n_queries=40, seed=0):
    rnd = random.Random(seed)
    shared = "alpha bravo shared passage about charlie"
    recs = []
    for q in range(n_queries):
        qid = 1000 + q
        topic = [EN_WORDS[(q + k) % len(EN_WORDS)] for k in range(3)]
        en = [f"{' '.join(topic)} passage {q} {r} " + " ".join(rnd.choice(EN_WORDS) for _ in range(8)) for r in range(10)]
        sel = [0] * 10
        rel = rnd.randrange(10)
        sel[rel] = 1
        en[rel] += f" key{q}"  # only the relevant passage carries the query's key word
        if q == 1:
            sel = [0] * 10  # no relevant passage
        if q in (2, 3):
            en[4] = shared  # repeated across records -> one pid
        if q == 7:
            en[6] = en[5]  # duplicated inside one record
        recs.append({"qid": qid, "en_query": " ".join(topic) + f" key{q} question", "en": en, "sel": sel})
    recs[5]["en_query"] = ") " + recs[5]["en_query"]  # stray leading punctuation
    return recs


def write_lang_file(path: Path, lang: str, recs):
    rows = []
    for r in recs:
        qid = r["qid"]
        if lang == "ur" and qid == 1006:
            continue  # missing from one language
        tr = [fake_translate(lang, e) for e in r["en"]]
        if lang == "bn" and qid == 1003:
            tr[4] = "ভিন্ন অনুবাদ " + tr[4]  # same passage translated differently
        if lang == "ta" and qid == 1004:
            tr = tr[:9]  # misaligned record
        rows.append({"source_lang": "eng_Latn", "target_lang": lang, "query": fake_translate(lang, r["en_query"]),
                     "Answer": "", "query_id": qid, "query_type": "DESCRIPTION",
                     "passages": {"is_selected": r["sel"], "English_passages": r["en"], "Translated_passages": tr},
                     "Eng_Query": r["en_query"], "Eng_Answer": ""})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), str(path), row_group_size=7)


@pytest.fixture()
def cfg(tmp_path):
    data = tmp_path / "data"
    recs = make_records()
    for lang, prefix in LANGS.items():
        write_lang_file(data / "raw" / "msmarco_xi" / "validation" / f"{prefix}val.parquet", lang, recs)
    conf = {
        "seed": 13, "data_dir": str(data),
        "msmarco_xi": {"repo_id": "x", "split_dir": "validation", "languages": LANGS, "english_from": "hi", "batch_size": 5},
        "test_queries": {"n": 6, "halves": True},
        "negatives": {"bm25_depth": 10, "bm25_k1": 0.9, "bm25_b": 0.4, "query_chunk": 4},
        "tiers": {"sizes": [150, 250], "core_budget_fraction": 0.5},
        "miracl": {"repo_id": "x", "corpus_repo_id": "y", "languages": ["hi"], "split": "dev"},
    }
    (tmp_path / "configs").mkdir()
    p = tmp_path / "configs" / "data.yaml"
    p.write_text(yaml.safe_dump(conf, allow_unicode=True), encoding="utf-8")
    return load_config(p)
