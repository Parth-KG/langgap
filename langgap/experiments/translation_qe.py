"""Translation-quality scores for the test collection (review item M5, batch 5a): how close each translated test
query and each translated relevant passage is to its English source, by LaBSE similarity.

    run on Kaggle GPU through notebooks/translation_qe.ipynb (it embeds this file)

LaBSE (Feng et al., ACL 2022) embeds 109 languages into one space built for translation-pair retrieval, so the
cosine between an English text and its translation is a reference-free proxy for translation adequacy. It is a
proxy only: it also responds to length and to how much of the text survives truncation, so every analysis that
uses it reports the score distributions and keeps the hand-check (50 Hindi + 50 Tamil passages rated by people)
as the validation.

Scored: the 2,000 test queries and every relevant passage of those queries (plus the hand-check passages), in each
language whose corpus is attached (the five Indian languages from ``langgap-data``; Assamese and Odia if the batch-4
``extra/msmarco`` output is attached). English is the reference and is not scored against itself.

Output under ``{out}/``: ``queries.parquet`` (qid, lang, cos, chars_en, chars_lang), ``passages.parquet`` (pid,
lang, cos, chars_en, chars_lang), ``pairs.parquet`` (kind, id, lang, src, mt: every English/translation pair scored,
the input of the second measure, ``comet_qe.py``) and ``meta.json`` (model, max length, counts, environment).
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MODEL = "sentence-transformers/LaBSE"
MAX_LEN = 512
LANGS = ["hi", "bn", "ta", "te", "ur", "as", "or"]


def labse_encoder(device: str = "cuda", max_len: int = MAX_LEN, batch: int = 128):
    """Return encode(texts) -> L2-normalised float32 vectors (sentence-transformers' LaBSE: CLS, dense, tanh)."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device=device)
    m.max_seq_length = max_len

    def encode(texts):
        return m.encode(list(texts), batch_size=batch, normalize_embeddings=True, convert_to_numpy=True,
                        show_progress_bar=False).astype(np.float32)
    return encode


def _read(path: Path, key: str, keep: set[str] | None = None) -> dict[str, str]:
    t = pq.read_table(path).to_pydict()
    ids, texts = t[key], t["text"]
    return {i: x for i, x in zip(ids, texts) if keep is None or i in keep}


def _test_and_relevant(data: Path, qrels: Path):
    test = [l.split("\t")[0] for l in (data / "msmarco" / "test_queries.tsv").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    ts = set(test)
    rel: dict[str, set[str]] = {}
    for line in qrels.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[0] in ts and p[3].strip() not in ("", "0"):
            rel.setdefault(p[0], set()).add(p[2])
    return test, rel


def run(data: str, qrels: str, out: str, extra: str | None = None, handcheck: str | None = None, encode=None,
        log=print) -> dict:
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    test, rel = _test_and_relevant(data, Path(qrels))
    pids = set().union(*rel.values()) if rel else set()
    if handcheck and Path(handcheck).exists():
        for v in json.loads(Path(handcheck).read_text(encoding="utf-8")).get("pick", {}).values():
            pids |= set(v)
    encode = encode or labse_encoder()
    t0 = time.time()
    en_q = _read(data / "msmarco" / "queries" / "en.parquet", "qid", set(test))
    en_p = _read(data / "msmarco" / "corpus" / "en.parquet", "pid", pids)
    qids_en, pids_en = sorted(en_q), sorted(en_p)
    vq = dict(zip(qids_en, encode([en_q[q] for q in qids_en])))
    vp = dict(zip(pids_en, encode([en_p[p] for p in pids_en])))
    qrows, prows, counts, pairs = [], [], {}, []
    for lang in LANGS:
        roots = [data] + ([Path(extra)] if extra else [])
        root = next((r for r in roots if (r / "msmarco" / "corpus" / f"{lang}.parquet").exists()), None)
        if root is None:
            continue
        lq = _read(root / "msmarco" / "queries" / f"{lang}.parquet", "qid", set(test))
        lp = _read(root / "msmarco" / "corpus" / f"{lang}.parquet", "pid", pids)
        qs = [q for q in qids_en if q in lq]
        ps = [p for p in pids_en if p in lp]
        uq, up = encode([lq[q] for q in qs]), encode([lp[p] for p in ps])
        for q, v in zip(qs, uq):
            qrows.append((q, lang, float(v @ vq[q]), len(en_q[q]), len(lq[q])))
            pairs.append(("query", q, lang, en_q[q], lq[q]))
        for p, v in zip(ps, up):
            prows.append((p, lang, float(v @ vp[p]), len(en_p[p]), len(lp[p])))
            pairs.append(("passage", p, lang, en_p[p], lp[p]))
        counts[lang] = {"queries": len(qs), "passages": len(ps)}
        log(f"{lang}: {len(qs)} queries (median cos {np.median([r[2] for r in qrows if r[1] == lang]):.3f}), "
            f"{len(ps)} passages (median cos {np.median([r[2] for r in prows if r[1] == lang]):.3f})")
    cols = ["lang", "cos", "chars_en", "chars_lang"]
    pq.write_table(pa.table(dict(zip(["qid"] + cols, map(list, zip(*qrows))))), out / "queries.parquet")
    pq.write_table(pa.table(dict(zip(["pid"] + cols, map(list, zip(*prows))))), out / "passages.parquet")
    pq.write_table(pa.table(dict(zip(["kind", "id", "lang", "src", "mt"], map(list, zip(*pairs))))), out / "pairs.parquet")
    meta = {"model": MODEL, "max_len": MAX_LEN, "test_queries": len(test), "passages": len(pids), "counts": counts,
            "seconds": round(time.time() - t0, 1), "python": platform.python_version()}
    try:
        import sentence_transformers, torch, transformers
        meta.update(sentence_transformers=sentence_transformers.__version__, torch=torch.__version__,
                    transformers=transformers.__version__)
    except ImportError:
        pass
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta
