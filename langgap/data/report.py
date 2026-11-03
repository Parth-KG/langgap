"""Write a short markdown report of what the data step produced (data/DATA_REPORT.md)."""
from __future__ import annotations

import json

import pyarrow.parquet as pq

from ..config import all_langs
from ..textnorm import tokenize


def _length_stats(path, sample=5000):
    t = pq.read_table(path, columns=["text"])
    n = t.num_rows
    texts = t.column("text").slice(0, min(sample, n)).to_pylist()
    toks = sorted(len(tokenize(x)) for x in texts) or [0]
    chars = sorted(len(x) for x in texts) or [0]
    mid = len(toks) // 2
    return n, toks[mid], chars[mid]


def bm25_scores(cfg: dict) -> dict:
    """MRR@10 and Recall@100 of the BM25 runs over the full pool (test queries)."""
    from ..io import read_qrels
    from .select import read_test_queries
    paths = cfg["_paths"]
    qrels = read_qrels(paths.qrels)
    test = read_test_queries(paths.test_queries)
    out = {}
    for lang in all_langs(cfg):
        f = paths.negatives("bm25", lang)
        if not f.exists():
            continue
        t = pq.read_table(f, columns=["qid", "pid", "rank"]).to_pandas().sort_values(["qid", "rank"])
        runs = t.groupby("qid").pid.apply(list).to_dict()
        mrr, rec = [], []
        for q in test:
            rel, ranked = qrels[q], runs.get(q, [])
            mrr.append(next((1.0 / (i + 1) for i, p in enumerate(ranked[:10]) if p in rel), 0.0))
            rec.append(len(rel & set(ranked[:100])) / len(rel))
        out[lang] = {"MRR@10": round(sum(mrr) / len(mrr), 4), "Recall@100": round(sum(rec) / len(rec), 4)}
    return out


def write(cfg: dict) -> str:
    paths = cfg["_paths"]
    lines = ["# Data report", ""]
    if paths.build_stats.exists():
        bs = json.loads(paths.build_stats.read_text(encoding="utf-8"))
        lines += ["## MSMARCO-XI parallel build", "",
                  f"- Queries kept in every language: **{bs['universe_queries']:,}** "
                  f"(dropped {bs['dropped_queries_total']:,}: {bs['dropped_reasons_first']})",
                  f"- Queries with a relevant passage: {bs['queries_with_relevant_passage']:,}; qrels: {bs['qrels']:,}",
                  f"- Unique passages in the pool: **{bs['pool_passages']:,}** "
                  f"(from {bs['passage_occurrences']:,} occurrences; {bs['passages_seen_more_than_once']:,} repeated)",
                  f"- Repeated passages translated differently, per language: {bs['translation_conflicts']}",
                  "", "| lang | passages | queries | median tokens / passage | median chars / passage |",
                  "|---|---|---|---|---|"]
        for lang in all_langs(cfg):
            if paths.corpus(lang).exists():
                n, tok, ch = _length_stats(paths.corpus(lang))
                nq = pq.read_metadata(paths.queries(lang)).num_rows
                lines.append(f"| {lang} | {n:,} | {nq:,} | {tok} | {ch} |")
        lines.append("")
    if paths.test_queries.exists():
        n = sum(1 for _ in paths.test_queries.open()) - 1
        lines += [f"- Test queries: {n:,} (halves A/B)", ""]
    s = paths.tiers / "summary.json"
    if s.exists():
        ts = json.loads(s.read_text(encoding="utf-8"))
        lines += ["## Tiers", "", f"- Must-include: {ts['must_include']:,}; hard negatives: {ts['hard_negatives']:,} "
                  f"from {ts['negative_sources']}",
                  "- Sizes: " + ", ".join(f"{k} = {v:,}" for k, v in ts["tiers"].items()), ""]
    if paths.test_queries.exists() and (paths.mx / "negatives").exists():
        sc = bm25_scores(cfg)
        if sc:
            lines += ["## BM25 baseline (full pool, 2,000 test queries)", "",
                      "| lang | MRR@10 | Recall@100 |", "|---|---|---|"]
            lines += [f"| {l} | {v['MRR@10']:.3f} | {v['Recall@100']:.3f} |" for l, v in sc.items()]
            lines += ["", "BM25 gaps mix tokenisation/morphology with translation quality; they motivate, "
                      "but are not, the dense-compression measurements.", ""]
    m = paths.miracl / "stats.json"
    if m.exists():
        ms = json.loads(m.read_text(encoding="utf-8"))
        lines += ["## MIRACL dev", "", "| lang | queries | with positive | positive qrels | passages |", "|---|---|---|---|---|"]
        for lang, v in ms.items():
            lines.append(f"| {lang} | {v['queries']:,} | {v['queries_with_positive']:,} | {v['positive_qrels']:,} | {v['passages']:,} |")
        lines.append("")
    text = "\n".join(lines)
    (paths.root / "DATA_REPORT.md").write_text(text, encoding="utf-8")
    return text
