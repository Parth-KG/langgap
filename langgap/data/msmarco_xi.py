"""Turn MSMARCO-XI validation files into parallel, de-duplicated corpora.

Each MSMARCO-XI record holds one MS MARCO query with its 10 candidate passages in
English and in translation, plus ``is_selected`` relevance flags. We

1. give every passage an ID from its English text (``textnorm.passage_id``), so a
   passage has the same ID in every language and repeated passages collapse;
2. keep only queries that are present and well-formed in every language and whose
   English passages agree across files (the "universe");
3. take each passage's text from one canonical record (its first occurrence in
   the English reference file), so all languages are translations of the same
   record;
4. write per-language corpora and queries, plus shared qrels and candidates.

Files are streamed in batches so peak memory stays well under 2 GB. Each language's
pass is cached under ``_cache/``, so an interrupted build resumes where it stopped
(useful when a machine kills long-running commands).
"""
from __future__ import annotations

import hashlib
import logging
import pickle
from collections import Counter, defaultdict

import pyarrow as pa

from ..config import all_langs
from ..io import BatchedParquetWriter, iter_parquet, read_json, write_json, write_qrels
from ..textnorm import clean_english_query, normalize_space, passage_id
from .download import raw_msmarco_file

log = logging.getLogger(__name__)

COLUMNS = ["query_id", "query", "Eng_Query", "passages"]
CORPUS_SCHEMA = pa.schema([("pid", pa.string()), ("text", pa.string())])
QUERY_SCHEMA = pa.schema([("qid", pa.string()), ("text", pa.string())])
CAND_SCHEMA = pa.schema([("qid", pa.string()), ("pid", pa.string()), ("rank", pa.int16())])


def _rows(path, batch_size):
    """Yield (qid, query, eng_query, english, translated, selected) per record."""
    for batch in iter_parquet(path, columns=COLUMNS, batch_size=batch_size):
        qids = batch.column("query_id").to_pylist()
        queries = batch.column("query").to_pylist()
        eng_queries = batch.column("Eng_Query").to_pylist()
        passages = batch.column("passages").to_pylist()
        for qid, q, eq, p in zip(qids, queries, eng_queries, passages):
            p = p or {}
            yield (str(qid), q or "", eq or "", p.get("English_passages") or [],
                   p.get("Translated_passages") or [], p.get("is_selected") or [])


def _short_hash(text: str) -> bytes:
    return hashlib.blake2b(normalize_space(text).encode("utf-8"), digest_size=8).digest()


def _signature(path) -> list:
    st = path.stat()
    return [st.st_size, int(st.st_mtime)]


def build(cfg: dict) -> dict:
    paths = cfg["_paths"]
    mx = cfg["msmarco_xi"]
    batch_size = int(mx.get("batch_size", 2000))
    ref_lang = mx["english_from"]
    indic = list(mx["languages"].keys())
    order = [ref_lang] + [l for l in indic if l != ref_lang]  # reference first

    stats: dict = {"languages": {}, "reference_language": ref_lang}

    # ---- pass 1: validate every file, collect reference structure -------------
    ref: dict[str, tuple[tuple[str, ...], tuple[int, ...], str]] = {}
    ref_order: list[str] = []
    present: dict[str, set[str]] = {}
    invalid: dict[str, str] = {}  # qid -> first reason

    cache = paths.mx / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for lang in order:
        c1 = cache / f"pass1_{lang}.pkl"
        if c1.exists():
            with c1.open("rb") as fh:
                d = pickle.load(fh)
        if c1.exists() and d.get("signature") == _signature(raw_msmarco_file(cfg, lang)):
            if lang == ref_lang:
                ref, ref_order = d["ref"], d["ref_order"]
            for q, r in d["invalid"].items():
                invalid.setdefault(q, r)
            present[lang] = d["present"]
            stats["languages"][lang] = d["stats"]
            log.info("pass 1 (validate) %s: cached", lang)
            continue
        path = raw_msmarco_file(cfg, lang)
        log.info("pass 1 (validate) %s: %s", lang, path)
        lang_invalid: dict[str, str] = {}
        seen: set[str] = set()
        reasons: Counter = Counter()
        rows = 0
        for qid, _q, eq, en, tr, sel in _rows(path, batch_size):
            rows += 1
            if qid in seen:
                reasons["duplicate_query_id"] += 1
                lang_invalid.setdefault(qid, f"{lang}:duplicate_query_id")
                continue
            seen.add(qid)
            if not (len(en) == len(tr) == len(sel)) or len(en) == 0:
                reasons["list_length_mismatch"] += 1
                lang_invalid.setdefault(qid, f"{lang}:list_length_mismatch")
                continue
            if any(not (t or "").strip() for t in tr) or any(not (e or "").strip() for e in en):
                reasons["empty_passage"] += 1
                lang_invalid.setdefault(qid, f"{lang}:empty_passage")
                continue
            pids = tuple(passage_id(e) for e in en)
            if lang == ref_lang:
                ref[qid] = (pids, tuple(int(s) for s in sel), eq)
                ref_order.append(qid)
            else:
                r = ref.get(qid)
                if r is not None and r[0] != pids:
                    reasons["english_mismatch_vs_reference"] += 1
                    lang_invalid.setdefault(qid, f"{lang}:english_mismatch")
                    continue
                if r is not None and r[1] != tuple(int(s) for s in sel):
                    reasons["is_selected_mismatch_vs_reference"] += 1
                    lang_invalid.setdefault(qid, f"{lang}:is_selected_mismatch")
                    continue
        present[lang] = seen
        stats["languages"][lang] = {"rows": rows, "unique_query_ids": len(seen), "dropped": dict(reasons)}
        for q, r in lang_invalid.items():
            invalid.setdefault(q, r)
        d = {"present": seen, "invalid": lang_invalid, "stats": stats["languages"][lang],
             "signature": _signature(path)}
        if lang == ref_lang:
            d.update(ref=ref, ref_order=ref_order)
        tmp = c1.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(d, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(c1)

    universe = set(ref.keys())
    for lang in order:
        universe &= present[lang]
    universe -= set(invalid.keys())
    ordered_universe = [q for q in ref_order if q in universe]
    log.info("universe: %d queries present and valid in all %d languages", len(ordered_universe), len(order))

    # ---- canonical occurrence per passage --------------------------------------
    canonical: dict[str, tuple[str, int]] = {}
    occurrences: Counter = Counter()
    for qid in ordered_universe:
        for rank, pid in enumerate(ref[qid][0]):
            occurrences[pid] += 1
            canonical.setdefault(pid, (qid, rank))
    multi = {pid for pid, n in occurrences.items() if n > 1}

    # ---- pass 2: write corpora and queries --------------------------------------
    conflicts: dict[str, int] = {}
    for lang in order:
        c2 = cache / f"pass2_{lang}.json"
        universe_key = hashlib.blake2b("\n".join(ordered_universe).encode(), digest_size=8).hexdigest()
        prev = read_json(c2) if c2.exists() else {}
        if prev.get("universe") == universe_key and prev.get("signature") == _signature(raw_msmarco_file(cfg, lang)):
            conflicts[lang] = prev["conflicts"]
            log.info("pass 2 (write) %s: cached", lang)
            continue
        path = raw_msmarco_file(cfg, lang)
        log.info("pass 2 (write) %s", lang)
        variants: dict[str, set[bytes]] = defaultdict(set)
        with BatchedParquetWriter(paths.corpus(lang), CORPUS_SCHEMA) as corpus_w, \
             BatchedParquetWriter(paths.queries(lang), QUERY_SCHEMA) as query_w:
            en_corpus_w = BatchedParquetWriter(paths.corpus("en"), CORPUS_SCHEMA) if lang == ref_lang else None
            en_query_w = BatchedParquetWriter(paths.queries("en"), QUERY_SCHEMA) if lang == ref_lang else None
            written: set[str] = set()
            for qid, q, eq, en, tr, _sel in _rows(path, batch_size):
                if qid not in universe or qid in written:
                    continue
                written.add(qid)
                query_w.add(qid=qid, text=normalize_space(q))
                if en_query_w is not None:
                    en_query_w.add(qid=qid, text=clean_english_query(eq))
                for rank, pid in enumerate(ref[qid][0]):
                    if pid in multi:
                        variants[pid].add(_short_hash(tr[rank]))
                    if canonical[pid] == (qid, rank):
                        corpus_w.add(pid=pid, text=tr[rank].strip())
                        if en_corpus_w is not None:
                            en_corpus_w.add(pid=pid, text=en[rank].strip())
            if en_corpus_w is not None:
                en_corpus_w.close()
                en_query_w.close()
        conflicts[lang] = sum(1 for v in variants.values() if len(v) > 1)
        write_json(c2, {"conflicts": conflicts[lang], "universe": universe_key, "signature": _signature(path)})

    # ---- qrels and candidates -----------------------------------------------------
    pairs = []
    with BatchedParquetWriter(paths.candidates, CAND_SCHEMA) as cand_w:
        for qid in ordered_universe:
            pids, sel, _ = ref[qid]
            seen_pid: set[str] = set()
            for rank, (pid, s) in enumerate(zip(pids, sel)):
                if pid in seen_pid:
                    continue
                seen_pid.add(pid)
                cand_w.add(qid=qid, pid=pid, rank=rank)
                if s == 1:
                    pairs.append((qid, pid))
    n_qrels = write_qrels(paths.qrels, pairs)
    rel_per_query = Counter(q for q, _ in pairs)

    stats.update({
        "universe_queries": len(ordered_universe),
        "queries_with_relevant_passage": len(rel_per_query),
        "qrels": n_qrels,
        "relevant_per_query": dict(sorted(Counter(rel_per_query.values()).items())),
        "pool_passages": len(canonical),
        "passage_occurrences": sum(occurrences.values()),
        "passages_seen_more_than_once": len(multi),
        "translation_conflicts": conflicts,
        "dropped_queries_total": len(invalid),
        "dropped_reasons_first": dict(Counter(r.split(":", 1)[1] for r in invalid.values())),
        "languages_written": all_langs(cfg),
    })
    write_json(paths.build_stats, stats)
    log.info("pool: %d passages; %d queries with a relevant passage", len(canonical), len(rel_per_query))
    return stats
