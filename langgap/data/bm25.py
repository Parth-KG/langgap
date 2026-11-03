"""BM25 hard negatives for the test queries, one language at a time.

Why not an off-the-shelf package: bm25s keeps token IDs as Python lists (several GB
for a 300k-passage pool) and its default regex splits Indian-script words at vowel
signs. Here the corpus becomes one sparse int32 count matrix (a few hundred MB) and
tokenisation is ``textnorm.tokenize``.

Output per language: negatives/bm25_{lang}.parquet with (qid, pid, rank, score).
The tier builder treats these as hard negatives; relevant passages are kept too,
they are simply already in the must-include set.
"""
from __future__ import annotations

import logging
import multiprocessing as mp

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from ..io import BatchedParquetWriter
from ..textnorm import tokenize
from .select import read_test_queries

log = logging.getLogger(__name__)

NEG_SCHEMA = pa.schema([("qid", pa.string()), ("pid", pa.string()),
                        ("rank", pa.int16()), ("score", pa.float32())])


def _identity(x):
    return x


def _count_row_group(job):
    path, i = job
    texts = pq.ParquetFile(path).read_row_group(i, columns=["text"]).column("text").to_pylist()
    vec = CountVectorizer(analyzer=_identity, dtype=np.int32)
    x = vec.fit_transform(tokenize(t) for t in texts).tocsr()
    return x, vec.get_feature_names_out().tolist()


def _remap(x, words, vocab: dict):
    cols = np.fromiter((vocab.setdefault(w, len(vocab)) for w in words), dtype=np.int32, count=len(words))
    x = sparse.csr_matrix((x.data, cols[x.indices], x.indptr), shape=(x.shape[0], max(len(vocab), 1)))
    return x


class BM25:
    def __init__(self, k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b

    def fit(self, texts) -> "BM25":
        """Index an iterable of passage texts (single process)."""
        vec = CountVectorizer(analyzer=_identity, dtype=np.int32)
        tf = vec.fit_transform(tokenize(t) for t in texts).tocsr()
        return self._finish(tf, vec.vocabulary_)

    def fit_parquet(self, path, workers: int = 3) -> "BM25":
        """Index the ``text`` column of a parquet file, tokenising row groups in parallel.

        Each worker counts one row group with its own small vocabulary; the main process
        merges vocabularies and remaps columns. Only count matrices cross processes.
        """
        n_groups = pq.ParquetFile(str(path)).num_row_groups
        vocab: dict[str, int] = {}
        parts = [None] * n_groups
        jobs = [(str(path), i) for i in range(n_groups)]
        if workers > 1 and n_groups > 1:
            ctx = mp.get_context("spawn")  # fork after pyarrow starts threads can deadlock
            with ctx.Pool(min(workers, n_groups)) as pool:
                results = pool.imap(_count_row_group, jobs)
                for i, (x, words) in enumerate(results):
                    parts[i] = _remap(x, words, vocab)
        else:
            for i, job in enumerate(jobs):
                parts[i] = _remap(*_count_row_group(job), vocab)
        for x in parts:
            x.resize(x.shape[0], len(vocab))
        tf = sparse.vstack(parts, format="csr") if parts else sparse.csr_matrix((0, 0), dtype=np.int32)
        del parts
        return self._finish(tf, vocab)

    def _finish(self, tf, vocab: dict) -> "BM25":
        self.vocab = vocab
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(dl.mean()) if n_docs else 1.0
        df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.float32)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        data = tf.data.astype(np.float32)
        row_of = np.repeat(np.arange(n_docs, dtype=np.int32), np.diff(tf.indptr))
        norm = self.k1 * (1.0 - self.b + self.b * dl[row_of] / avgdl)
        data = idf[tf.indices] * data * (self.k1 + 1.0) / (data + norm)
        w = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape)
        self.weights_t = w.T.tocsr()  # terms x docs, fast row slicing per query term
        self.n_docs = n_docs
        del tf, row_of, norm, data
        return self

    def _scores(self, query: str) -> np.ndarray:
        # Per query: gather the posting rows of its terms and sum them into one dense
        # vector. A sparse (queries x docs) product would be almost dense for common
        # words and cost GBs; this needs only one float32 vector per query.
        vocab = self.vocab
        ids = sorted({vocab[t] for t in tokenize(query) if t in vocab})  # each term counts once
        if not ids:
            return np.zeros(self.n_docs, dtype=np.float32)
        sub = self.weights_t[ids]
        return np.bincount(sub.indices, weights=sub.data, minlength=self.n_docs).astype(np.float32)

    def search(self, queries, k: int):
        """Return (indices, scores) arrays of shape (len(queries), k); -1 marks empty slots.

        Top-k is taken one query at a time so memory stays at one corpus-length vector.
        """
        k = min(k, self.n_docs)
        idx = np.full((len(queries), k), -1, dtype=np.int64)
        top = np.zeros((len(queries), k), dtype=np.float32)
        for row, q in enumerate(queries):
            s = self._scores(q)
            cand = np.argpartition(-s, kth=k - 1)[:k] if k < self.n_docs else np.arange(self.n_docs)
            cand = cand[np.argsort(-s[cand], kind="stable")]
            keep = s[cand] > 0
            n = int(keep.sum())
            idx[row, :n] = cand[keep]
            top[row, :n] = s[cand[keep]]
        return idx, top


def run(cfg: dict, langs: list[str]) -> dict:
    paths = cfg["_paths"]
    neg = cfg["negatives"]
    depth, chunk = int(neg["bm25_depth"]), int(neg.get("query_chunk", 64))
    test = read_test_queries(paths.test_queries)
    out = {}
    for lang in langs:
        log.info("BM25 %s: indexing pool", lang)
        pids = pq.read_table(paths.corpus(lang), columns=["pid"]).column("pid").to_pylist()
        bm = BM25(k1=float(neg["bm25_k1"]), b=float(neg["bm25_b"])).fit_parquet(
            paths.corpus(lang), workers=int(neg.get("workers", 3)))
        assert bm.n_docs == len(pids)
        q = pq.read_table(paths.queries(lang)).to_pandas().set_index("qid")["text"]
        qids = [x for x in test if x in q.index]
        rows = 0
        with BatchedParquetWriter(paths.negatives("bm25", lang), NEG_SCHEMA) as w:
            for s in range(0, len(qids), chunk):
                batch = qids[s:s + chunk]
                idx, sc = bm.search([q[x] for x in batch], depth)
                for qid, irow, srow in zip(batch, idx, sc):
                    r = 0
                    for i, v in zip(irow, srow):
                        if i < 0:
                            break
                        w.add(qid=qid, pid=pids[i], rank=r, score=float(v))
                        r += 1
                        rows += 1
        log.info("BM25 %s: %d rows for %d queries", lang, rows, len(qids))
        out[lang] = {"queries": len(qids), "rows": rows, "vocab": len(bm.vocab)}
        del bm
    return out
