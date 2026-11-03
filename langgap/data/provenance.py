"""Provenance checks for the test collection (2 Nov 2026).

1. ``split``: are our queries MS MARCO v2.1 dev? Joins our query IDs to the official v2.1 validation file
   (``microsoft/ms_marco``, ``v2.1/validation-00000-of-00001.parquet``) and checks, per query, the English text, the
   candidate passages (by the same passage ID as the build: SHA-1 of the whitespace-normalised English text) and the
   relevant passages.
2. ``indicmsmarco``: can the IndicMSMARCO queries (``ai4bharat/IndicMSMARCO``, MS MARCO v1.1 dev IDs, no English
   text) be linked to ours? Takes their English text from the official v1.1 validation file and matches it to our
   English queries; checks the candidate passages against our corpus.

    python -m langgap.data.provenance split --v21 data/raw/msmarco_v21/validation-00000-of-00001.parquet \\
        --data data/processed/msmarco_xi --out data/results/provenance
    python -m langgap.data.provenance indicmsmarco --ims data/raw/indicmsmarco --v11 \\
        data/raw/indicmsmarco/validation-00000-of-00001.parquet --data data/processed/msmarco_xi \\
        --out data/results/provenance

Each writes one JSON report; nothing else in the pipeline depends on these files.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ..textnorm import clean_english_query, passage_id, tokenize


def _key(text) -> str:
    return " ".join(tokenize(clean_english_query(text or "")))


def _ours(data: Path):
    en = pd.read_parquet(data / "queries" / "en.parquet")
    cand = pd.read_parquet(data / "candidates.parquet", columns=["qid", "pid"])
    qrels = pd.read_csv(data / "qrels.tsv", sep="\t", header=None, dtype=str, names=["qid", "it", "pid", "rel"])
    test = set(pd.read_csv(data / "test_queries.tsv", sep="\t", dtype=str).qid)
    return en, cand, qrels, test


def split_check(v21: str, data: str) -> dict:
    data = Path(data)
    en, cand, qrels, test = _ours(data)
    v = pq.read_table(v21, columns=["query_id", "query", "passages"]).to_pandas()
    v["qid"] = v.query_id.astype(str)
    ours, ids = set(en.qid), set(v.qid)
    m = en.merge(v[["qid", "query"]], on="qid")
    same_text = int((m.text.map(_key) == m["query"].map(_key)).sum())
    cp = cand.groupby("qid").pid.apply(set).to_dict()
    rel = qrels.groupby("qid").pid.apply(set).to_dict()
    cand_same = rel_same = 0
    rel_kinds = Counter()
    for q, p in zip(v.qid, v.passages):
        if q not in ours:
            continue
        texts, sel = p["passage_text"], p["is_selected"]
        cand_same += {passage_id(t) for t in texts} == cp.get(q, set())
        r = {passage_id(t) for t, s in zip(texts, sel) if s}
        o = rel.get(q, set())
        if r == o:
            rel_same += 1
        else:
            rel_kinds[f"v21={len(r)} ours={len(o)} shared={len(r & o)}" + (" test" if q in test else "")] += 1
    return {"v21_dev_queries": len(ids), "our_queries": len(ours), "ours_in_v21_dev": len(ours & ids),
            "v21_dev_not_ours": len(ids - ours), "same_english_text": same_text,
            "same_candidate_set": int(cand_same), "same_relevant_set": int(rel_same),
            "relevant_set_differences": dict(rel_kinds), "test_queries": len(test), "test_in_v21_dev": len(test & ids)}


def indicmsmarco_join(ims_dir: str, v11: str, data: str) -> dict:
    data = Path(data)
    en, cand, _, test = _ours(data)
    langs, qsets = {}, []
    for f in sorted(glob.glob(str(Path(ims_dir) / "train*.parquet"))):
        d = pd.read_parquet(f, columns=["query_id", "language"])
        langs[d.language.iloc[0]] = len(d)
        qsets.append(frozenset(d.query_id.astype(str)))
    ims = set().union(*qsets) if qsets else set()
    v = pd.read_parquet(v11, columns=["query_id", "query", "passages"])
    v["qid"] = v.query_id.astype(str)
    sub = v[v.qid.isin(ims)]
    ours_by_key = en.assign(k=en.text.map(_key)).groupby("k").qid.apply(list).to_dict()
    matched = [q for k in sub["query"].map(_key) for q in ours_by_key.get(k, [])[:1]]
    all_v11_matched = int(v["query"].map(_key).isin(set(ours_by_key)).sum())
    corpus = set(cand.pid)
    pids = [passage_id(t) for p in sub.passages for t in p["passage_text"]]
    sel = [passage_id(t) for p in sub.passages for t, s in zip(p["passage_text"], p["is_selected"]) if s]
    return {"files": langs, "queries_same_in_every_file": len(set(qsets)) == 1, "queries": len(ims),
            "found_in_v11_dev": len(sub), "v11_dev_queries": len(v),
            "matched_to_ours_by_english_text": len(matched), "matched_in_test": len(set(matched) & test),
            "all_v11_dev_matched_to_ours": all_v11_matched,
            "candidate_passages": len(pids), "candidate_passages_in_our_corpus": sum(p in corpus for p in pids),
            "selected_passages": len(sel), "selected_passages_in_our_corpus": sum(p in corpus for p in sel)}


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("split")
    a.add_argument("--v21", required=True)
    b = sub.add_parser("indicmsmarco")
    b.add_argument("--ims", required=True)
    b.add_argument("--v11", required=True)
    for s in (a, b):
        s.add_argument("--data", default="data/processed/msmarco_xi")
        s.add_argument("--out", default="data/results/provenance")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "split":
        rep, name = split_check(args.v21, args.data), "split_v21.json"
    else:
        rep, name = indicmsmarco_join(args.ims, args.v11, args.data), "indicmsmarco_join.json"
    (out / name).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
