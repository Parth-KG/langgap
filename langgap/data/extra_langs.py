"""Add MSMARCO-XI languages to the existing collection without changing it (review item B2: Assamese, Odia).

    python -m langgap.data.extra_langs --raw asmval.parquet --lang as --data <langgap-data root> \
        --extra <langgap-extra root> --out <output root> [--tier 300k]

The six-language collection (``msmarco_xi.build``) keeps a query only if it is valid in every language. Rebuilding
it with more languages would change that query set and with it every result already computed, so new languages
are added on top instead:

* passage IDs come from each record's own English text (``textnorm.passage_id``), so they match by construction;
* a record is used only if its English passage list (de-duplicated, in rank order) and its relevance flags equal
  those of the existing collection for that query (``candidates.parquet``, ``qrels.tsv``);
* each passage's translation comes from the same record as in the other languages: the canonical occurrence is
  the first (query, rank) of that passage in ``candidates.parquet``, which is written in the reference order.
  If that record is not usable, the first usable record carrying the same English passage supplies it; failing
  that, any record whose lists are aligned and whose English text at that rank is the same passage (a record can
  fail the query-level checks and still hold a correct translation of one passage). Each source is counted;
* passages with no translation anywhere are left out of the new language's corpus (counted; the build stops if
  they exceed ``max_missing`` of the tier), and every query whose relevant passage was left out is dropped for
  that language, so no query becomes unanswerable by construction. No English text is ever substituted;
* the corpus is written for one tier, in the row order of the English corpus restricted to that tier (minus any
  left-out passages), so the new language's ``ids.txt`` is English's for that tier when nothing is left out;
* queries are written for every usable record of the existing query set. Test queries whose record is not usable
  are simply absent: the encoder skips them for this language, and paired analyses drop them.

Writes under ``{out}/msmarco/``: ``corpus/{lang}.parquet``, ``queries/{lang}.parquet`` and ``extra_{lang}.json``
(the report).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..textnorm import normalize_space, passage_id

RAW_PREFIX = {"as": "asm", "or": "ori"}          # MSMARCO-XI validation/<prefix>val.parquet (checked 31 Oct 2026)
COLUMNS = ["query_id", "query", "Eng_Query", "passages"]


def raw_rows(path, batch_size: int = 2000):
    """(qid, query, english passages, translated passages, is_selected) per record."""
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=COLUMNS):
        for qid, q, p in zip(batch.column("query_id").to_pylist(), batch.column("query").to_pylist(),
                             batch.column("passages").to_pylist()):
            p = p or {}
            yield (str(qid), q or "", p.get("English_passages") or [], p.get("Translated_passages") or [],
                   p.get("is_selected") or [])


def reference(extra: Path):
    """Per query: the de-duplicated (rank, pid) list and the relevant pids; canonical (qid, rank) per pid."""
    t = pq.read_table(extra / "candidates.parquet").to_pydict()
    ref: dict[str, list[tuple[int, str]]] = {}
    canonical: dict[str, tuple[str, int]] = {}
    for qid, pid, rank in zip(t["qid"], t["pid"], t["rank"]):
        ref.setdefault(qid, []).append((int(rank), pid))
        canonical.setdefault(pid, (qid, int(rank)))
    rel: dict[str, set[str]] = {}
    for line in (extra / "qrels.tsv").read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[3].strip() not in ("", "0"):
            rel.setdefault(p[0], set()).add(p[2])
    return ref, canonical, rel


def check_record(en, tr, sel, ref_list, rel_set):
    """None if the record matches the reference query, else the reason."""
    if not (len(en) == len(tr) == len(sel)) or not en:
        return "list_length_mismatch"
    if any(not (x or "").strip() for x in tr) or any(not (x or "").strip() for x in en):
        return "empty_passage"
    seen, firsts, pos = set(), [], set()
    for rank, e in enumerate(en):
        pid = passage_id(e)
        if pid in seen:
            continue
        seen.add(pid)
        firsts.append((rank, pid))
        if int(sel[rank]) == 1:
            pos.add(pid)
    if firsts != ref_list:
        return "english_mismatch"
    if pos != rel_set:
        return "is_selected_mismatch"
    return None


def build(raw: Path, lang: str, data: Path, extra: Path, out: Path, tier: str = "300k", max_missing: float = 0.005,
          log=print) -> dict:
    ref, canonical, rel = reference(extra)
    keep = set((data / "msmarco" / "tiers" / f"{tier}.txt").read_text(encoding="utf-8").split())
    test = [l.split("\t")[0] for l in (data / "msmarco" / "test_queries.tsv").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    text: dict[str, str] = {}            # pid -> translation from its canonical record
    fallback: dict[str, str] = {}        # pid -> translation from the first other usable record
    loose: dict[str, str] = {}           # pid -> translation from any aligned record (failed checks or other queries)
    queries: dict[str, str] = {}
    reasons: Counter = Counter()
    seen: set[str] = set()
    rows = 0
    def take_loose(en, tr):
        if len(en) != len(tr):
            return
        for e, t in zip(en, tr):
            if (e or "").strip() and (t or "").strip():
                pid = passage_id(e)
                if pid in keep and pid not in loose:
                    loose[pid] = t.strip()

    for qid, q, en, tr, sel in raw_rows(raw):
        rows += 1
        if qid not in ref:
            take_loose(en, tr)           # not in the existing query set: only a source of passage translations
            continue
        if qid in seen:
            reasons["duplicate_query_id"] += 1
            queries.pop(qid, None)       # ambiguous: drop the query (its passages already read stay usable)
            continue
        seen.add(qid)
        why = check_record(en, tr, sel, ref[qid], rel.get(qid, set()))
        if why:
            reasons[why] += 1
            take_loose(en, tr)
            continue
        if not q.strip():
            reasons["empty_query"] += 1
        else:
            queries[qid] = normalize_space(q)
        for rank, e in enumerate(en):
            pid = passage_id(e)
            if pid not in keep:
                continue
            if canonical.get(pid) == (qid, rank):
                text[pid] = tr[rank].strip()
            elif pid not in fallback:
                fallback[pid] = tr[rank].strip()
    order = [p for p in pq.read_table(data / "msmarco" / "corpus" / "en.parquet", columns=["pid"]).column("pid").to_pylist()
             if p in keep]
    source = {}
    for p in order:
        source[p] = "canonical" if p in text else "fallback" if p in fallback else "loose" if p in loose else "missing"
    missing = {p for p in order if source[p] == "missing"}
    # a query whose relevant passage has no translation would be unanswerable by construction: drop it here
    no_answer = [q for q in list(queries) if rel.get(q, set()) & missing]
    for q in no_answer:
        del queries[q]
    kept = [p for p in order if p not in missing]
    cnt = Counter(source.values())
    report = {"lang": lang, "raw_file": Path(raw).name, "raw_rows": rows, "tier": tier, "tier_passages": len(order),
              "reference_queries": len(ref), "queries_present": len(seen), "queries_usable": len(queries),
              "dropped": dict(reasons), "queries_dropped_answer_missing": len(no_answer), "test_queries": len(test),
              "test_queries_usable": sum(1 for q in test if q in queries),
              "test_queries_missing_record": sum(1 for q in test if q not in seen),
              "passages_canonical": cnt["canonical"], "passages_fallback": cnt["fallback"],
              "passages_loose": cnt["loose"], "passages_missing": cnt["missing"], "corpus_rows": len(kept),
              "same_order_as_english": not missing}
    o = out / "msmarco"
    (o / "corpus").mkdir(parents=True, exist_ok=True)
    (o / "queries").mkdir(parents=True, exist_ok=True)
    (o / f"extra_{lang}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(json.dumps(report))
    if len(missing) > max_missing * len(order):
        raise RuntimeError(f"{lang}: {len(missing)} passages of the {tier} tier have no translation anywhere "
                           f"(more than {max_missing:.1%}); see extra_{lang}.json")
    pick = lambda p: text.get(p) or fallback.get(p) or loose[p]
    pq.write_table(pa.table({"pid": kept, "text": [pick(p) for p in kept]}), o / "corpus" / f"{lang}.parquet")
    qids = [q for q in ref if q in queries]      # reference order
    pq.write_table(pa.table({"qid": qids, "text": [queries[q] for q in qids]}), o / "queries" / f"{lang}.parquet")
    return report


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--lang", required=True, choices=sorted(RAW_PREFIX))
    p.add_argument("--data", required=True, help="root holding msmarco/corpus/en.parquet, msmarco/tiers, msmarco/test_queries.tsv")
    p.add_argument("--extra", required=True, help="root holding candidates.parquet and qrels.tsv")
    p.add_argument("--out", required=True)
    p.add_argument("--tier", default="300k")
    a = p.parse_args(argv)
    build(Path(a.raw), a.lang, Path(a.data), Path(a.extra), Path(a.out), a.tier)


if __name__ == "__main__":
    main()
