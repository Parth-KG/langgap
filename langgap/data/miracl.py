"""Convert MIRACL dev (hi, bn, te) to the same layout as MSMARCO-XI.

MIRACL is the native-language check: queries written by native speakers over
Wikipedia, not machine-translated. Passage text is ``title + " " + text`` (the usual
convention for MIRACL baselines). Only positive judgments go to qrels.tsv; the count
of judged non-relevant passages is reported in stats.
"""
from __future__ import annotations

import gzip
import json
import logging
from collections import Counter

import pyarrow as pa

from ..io import BatchedParquetWriter, write_json, write_qrels
from ..textnorm import normalize_space

log = logging.getLogger(__name__)

CORPUS_SCHEMA = pa.schema([("pid", pa.string()), ("text", pa.string())])
QUERY_SCHEMA = pa.schema([("qid", pa.string()), ("text", pa.string())])


def _raw(cfg, lang):
    base = f"miracl-v1.0-{lang}"
    split = cfg["miracl"]["split"]
    raw = cfg["_paths"].raw_miracl
    return {
        "topics": raw / base / "topics" / f"topics.{base}-{split}.tsv",
        "qrels": raw / base / "qrels" / f"qrels.{base}-{split}.tsv",
        "corpus": sorted((raw / f"miracl-corpus-v1.0-{lang}").glob("*.jsonl.gz")),
    }


def build(cfg: dict) -> dict:
    out_root = cfg["_paths"].miracl
    stats = {}
    for lang in cfg["miracl"]["languages"]:
        files = _raw(cfg, lang)
        out = out_root / lang
        out.mkdir(parents=True, exist_ok=True)

        with BatchedParquetWriter(out / "queries.parquet", QUERY_SCHEMA) as w:
            n_q = 0
            with files["topics"].open(encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        w.add(qid=parts[0], text=normalize_space(parts[1]))
                        n_q += 1

        pos, judged_neg = [], 0
        with files["qrels"].open(encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 4:
                    continue
                qid, _, pid, rel = parts[:4]
                if int(rel) > 0:
                    pos.append((qid, pid))
                else:
                    judged_neg += 1
        write_qrels(out / "qrels.tsv", pos)

        if not files["corpus"]:
            raise FileNotFoundError(f"MIRACL corpus shards for {lang} not found; run download first")
        n_docs = 0
        with BatchedParquetWriter(out / "corpus.parquet", CORPUS_SCHEMA) as w:
            for shard in files["corpus"]:
                with gzip.open(shard, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        d = json.loads(line)
                        text = normalize_space(f"{d.get('title', '')} {d.get('text', '')}")
                        w.add(pid=str(d["docid"]), text=text)
                        n_docs += 1
        per_q = Counter(q for q, _ in pos)
        stats[lang] = {"queries": n_q, "queries_with_positive": len(per_q), "positive_qrels": len(pos),
                       "judged_non_relevant": judged_neg, "passages": n_docs}
        log.info("MIRACL %s: %s", lang, stats[lang])
    write_json(out_root / "stats.json", stats)
    return stats
