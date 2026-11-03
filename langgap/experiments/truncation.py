"""Truncation robustness: re-encode every passage that was cut at 512 tokens, at full length, and
rerun the key settings on the patched vectors (notebooks/truncation.ipynb, GPU session).

For each attached BGE-M3 full-corpus vector set (MS MARCO-XI languages and MIRACL), it:
  1. finds passages whose untruncated token count (t_*.npy, saved at encoding time) exceeds 512,
  2. re-encodes them with max length 8,192 (BGE-M3's limit) and patches those rows,
  3. runs the settings in ``ONLY`` with the same code as the main experiments, writing
     ``{out}/bge-m3/{collection}/full/{lang}/`` in the same format, plus ``patched.json``.
Score the output exactly like the main runs; comparing the two shows whether truncation, which
hits Tamil and MIRACL Telugu most, changes any per-language conclusion.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

try:                                   # inside the notebook the runner is written to /tmp/langgap_run.py
    import langgap_run as R
except ImportError:                    # in the repository
    from langgap.experiments import run as R

ONLY = ("flat_f32", "flat_sq8", "flat_sq4", "flat_bin", "flat_pq64", "flat_rabitq1", "hnsw32_f32")
THRESHOLD, MAX_LONG = 512, 8192


def find_vector_sets(inputs: list[str]) -> list[tuple[str, str, Path]]:
    out = []
    for root in inputs:
        for f in glob.glob(os.path.join(root, "**/emb/bge-m3/*/full/*/ids.txt"), recursive=True):
            d = Path(f).parent
            out.append((d.parent.parent.name, d.name, d))     # (collection, lang, dir)
    seen, uniq = set(), []
    for c, l, d in sorted(out):
        if (c, l) not in seen:
            seen.add((c, l))
            uniq.append((c, l, d))
    return uniq


def find_data(inputs: list[str]) -> Path:
    for root in inputs:
        hits = glob.glob(os.path.join(root, "**/msmarco/test_queries.tsv"), recursive=True)
        if hits:
            return Path(hits[0]).parents[1]
    raise FileNotFoundError("attach the langgap-data dataset")


def corpus_texts(data: Path, coll: str, lang: str, want: set[str]) -> dict[str, str]:
    import pyarrow.parquet as pq
    f = data / "msmarco" / "corpus" / f"{lang}.parquet" if coll == "msmarco" else data / "miracl" / lang / "corpus.parquet"
    t = pq.read_table(f, columns=["pid", "text"])
    pids, texts = t.column("pid").to_pylist(), t.column("text").to_pylist()
    return {p: x for p, x in zip(pids, texts) if p in want}


def run(inputs: list[str], out_root: str, encoder, encode_texts, token_budget: int = 16384, max_long: int = MAX_LONG,
        threshold: int = THRESHOLD, only=ONLY, tmp: str = "/tmp/langgap_tmp", lat_flat: int = 30, lat_ann: int = 200,
        log=print) -> list[dict]:
    """encoder/encode_texts: the HFEncoder (max_len = max_long) and encode_texts from langgap.embed.encode."""
    data = find_data(inputs)
    sets = find_vector_sets(inputs)
    if not sets:
        raise FileNotFoundError("no BGE-M3 full-corpus vectors attached (emb/bge-m3/*/full/*)")
    log(f"vector sets: {', '.join(f'{c}/{l}' for c, l, _ in sets)}")
    tmpd = Path(tmp)
    tmpd.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count() or 4
    summary = []
    for coll, lang, src in sets:
        out = Path(out_root) / "bge-m3" / coll / "full" / lang
        if (out / "patched.json").exists() and all((out / f"{c}.json").exists() for c in ("flat_f32",)):
            done = json.loads((out / "patched.json").read_text())
            if done.get("complete"):
                log(f"== {coll}/{lang}: already done, skipped")
                summary.append(done)
                continue
        out.mkdir(parents=True, exist_ok=True)
        ids = src.joinpath("ids.txt").read_text(encoding="utf-8").split()
        qids = src.joinpath("query_ids.txt").read_text(encoding="utf-8").split()
        lens = np.concatenate([np.load(f) for f in sorted(src.glob("t_*.npy"))])
        assert len(lens) == len(ids), (len(lens), len(ids))
        long_rows = np.flatnonzero(lens > threshold)
        log(f"== {coll}/{lang}: {len(ids):,} passages, {len(long_rows):,} over {threshold} tokens "
            f"({100 * len(long_rows) / len(ids):.2f}%), longest {int(lens.max()):,}")
        x = R.load_vectors(src)
        if len(long_rows):
            want = {ids[i] for i in long_rows}
            text = corpus_texts(data, coll, lang, want)
            missing = want - set(text)
            assert not missing, f"{len(missing)} long passages not found in the corpus"
            texts = [text[ids[i]] for i in long_rows]
            v, _ = encode_texts(encoder, texts, token_budget, max_long)
            v = v.astype(np.float32)
            old = x[long_rows].copy()
            x[long_rows] = v
            cos = float(np.mean(np.sum(old * v, axis=1)))
            log(f"   re-encoded {len(long_rows):,} passages; mean cosine to the truncated vector {cos:.3f}")
        else:
            cos = 1.0
        xq = np.load(src / "queries.npy").astype(np.float32)
        if not (out / "unit.json").exists():
            (out / "unit.json").write_text(json.dumps({
                "model": "bge-m3", "collection": coll, "tier": "full", "lang": lang, "source_tier": "full",
                "n": len(ids), "dim": int(xq.shape[1]), "query_ids": qids, "env": R.env_info(),
                "truncation_fix": {"threshold": threshold, "max_len": max_long, "patched": int(len(long_rows))}}, indent=1))
        R.run_tier(x, np.arange(len(ids)), xq, out, tmpd, threads, lat_flat, lat_ann, set(only), log)
        info = {"collection": coll, "lang": lang, "n": len(ids), "patched": int(len(long_rows)),
                "share": len(long_rows) / len(ids), "max_tokens": int(lens.max()), "mean_cos_old_new": cos,
                "rows": long_rows.tolist(), "complete": True}
        (out / "patched.json").write_text(json.dumps(info))
        summary.append(info)
        del x
    return summary
