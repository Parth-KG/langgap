"""Encode passages and queries on a GPU (Kaggle or Colab): BGE-M3, multilingual-e5 base and large,
Qwen3-Embedding-0.6B.

Run inside the notebook ``notebooks/encode.ipynb`` (it launches one process per GPU):

    python -m langgap.embed.encode --data /kaggle/input/langgap-data --out /kaggle/working/emb \
        --job bge_msmarco_a --worker 0 --workers 2

Output per unit, under ``{out}/{model}/{collection}/{tier}/{lang}/``:
    ids.txt               passage IDs in row order
    p_00000.npy, ...      float16 [rows, dim] L2-normalised passage vectors, one file per shard
    t_00000.npy, ...      int32 token count *before* truncation (truncation audit)
    queries.npy, query_ids.txt, query_tokens.npy
Finished shards are skipped, so a re-run resumes. Rows are processed longest-first
inside a shard with a token budget per batch, which keeps the GPU busy without OOM.
With ``--budget-h`` a worker starts no new shard after that many hours and exits cleanly (Kaggle stops a session
at 12 hours and may then lose its output).

Model settings (MODELS): pooling, prefixes or instruction, dimension and the longest input. Qwen3-Embedding puts
an English instruction on queries only (as its model card recommends), pads on the left and pools the last token.
Languages added on top of the six-language collection (``langgap.data.extra_langs``: Assamese, Odia) are read
from ``--extra``; their test queries may be a subset (queries whose record was unusable are absent).
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

log = logging.getLogger("langgap.embed")

QWEN_TASK = "Given a web search query, retrieve relevant passages that answer the query"
MODELS = {
    "bge-m3": {"hf": "BAAI/bge-m3", "pool": "cls", "q_prefix": "", "p_prefix": "", "dim": 1024},
    "e5-base": {"hf": "intfloat/multilingual-e5-base", "pool": "mean", "q_prefix": "query: ",
                "p_prefix": "passage: ", "dim": 768},
    "e5-large": {"hf": "intfloat/multilingual-e5-large", "pool": "mean", "q_prefix": "query: ",
                 "p_prefix": "passage: ", "dim": 1024},
    # max_len: Qwen's byte-level tokenizer splits Indic scripts into many more tokens than XLM-R's, so 512 would
    # truncate far more Indian-language text than English; the smoke job reports the truncation actually seen
    "qwen3-0.6b": {"hf": "Qwen/Qwen3-Embedding-0.6B", "pool": "last", "q_prefix": f"Instruct: {QWEN_TASK}\nQuery:",
                   "p_prefix": "", "dim": 1024, "padding_side": "left", "max_len": 2048,
                   # attention cells (length x length) per batch: 2 passages at 2,048 tokens, 8 at 1,024, 32 at 512;
                   # 2**25 would still need ~1 GB per layer at 2,048 tokens, the size of the allocation that failed
                   "attn_budget": 2 ** 23},
}
MSMARCO_LANGS = ["en", "hi", "bn", "ta", "te", "ur"]
EXTRA_LANGS = ["as", "or"]
JOBS = {  # each job fits comfortably in one 12-hour Kaggle run on 2 x T4 and in 20 GB of output
    "bge_msmarco_a": [("bge-m3", "msmarco", l, "full") for l in ["en", "hi", "bn"]],
    "bge_msmarco_b": [("bge-m3", "msmarco", l, "full") for l in ["ta", "te", "ur"]],
    "bge_miracl_e5": [("bge-m3", "miracl", l, "full") for l in ["hi", "bn", "te"]]
                     + [("e5-base", "msmarco", l, "300k") for l in MSMARCO_LANGS],
    "smoke": [("bge-m3", "msmarco", "ta", "smoke")],  # 2,000 passages: check speed + truncation first
    # batch 4 (review M4, B2): two more encoders at 300k, and Assamese + Odia with BGE-M3 at 300k
    "b4_smoke": [(m, "msmarco", l, "smoke") for m in ("e5-large", "qwen3-0.6b") for l in ("en", "ta")]
                + [("bge-m3", "msmarco", l, "smoke") for l in EXTRA_LANGS],
    "b4_a": [("bge-m3", "msmarco", l, "300k") for l in EXTRA_LANGS]
            + [("e5-large", "msmarco", l, "300k") for l in MSMARCO_LANGS],
    # Qwen3 in two runs (31 Oct: one run would exceed Kaggle's 12 hours; Indic passages are 3-6x longer in its tokens)
    "b4_b": [("qwen3-0.6b", "msmarco", l, "300k") for l in ["en", "hi", "bn", "ur"]],
    "b4_c": [("qwen3-0.6b", "msmarco", l, "300k") for l in ["ta", "te"]],
}
SHARD = 100_000


# ---------------------------------------------------------------- inputs
def load_unit(data: Path, collection: str, lang: str, tier: str, extra: Path | None = None):
    """Return (pids, texts, qids, qtexts) for one unit."""
    if collection == "msmarco":
        src = extra if (lang in EXTRA_LANGS and extra is not None) else data
        t = pq.read_table(src / "msmarco" / "corpus" / f"{lang}.parquet")
        pids, texts = t.column("pid").to_pylist(), t.column("text").to_pylist()
        if tier == "smoke":
            pids, texts = pids[:2000], texts[:2000]
        elif tier != "full":
            keep = set((data / "msmarco" / "tiers" / f"{tier}.txt").read_text(encoding="utf-8").split())
            sel = [i for i, p in enumerate(pids) if p in keep]
            pids, texts = [pids[i] for i in sel], [texts[i] for i in sel]
            # an added language may leave out the few passages with no translation anywhere; extra_langs limits and
            # reports how many, so here only the core languages must hold the whole tier
            assert len(pids) == len(keep) or lang in EXTRA_LANGS, (len(pids), len(keep))
        test = [l.split("\t")[0] for l in (data / "msmarco" / "test_queries.tsv").read_text().splitlines()[1:]]
        q = dict(zip(*pq.read_table(src / "msmarco" / "queries" / f"{lang}.parquet").to_pydict().values()))
        qids = [x for x in test if x in q] if lang in EXTRA_LANGS else test
        qtexts = [q[x] for x in qids]
    elif collection == "miracl":
        t = pq.read_table(data / "miracl" / lang / "corpus.parquet")
        pids, texts = t.column("pid").to_pylist(), t.column("text").to_pylist()
        qt = pq.read_table(data / "miracl" / lang / "queries.parquet").to_pydict()
        qids, qtexts = qt["qid"], qt["text"]
    else:
        raise ValueError(collection)
    return pids, texts, qids, qtexts


# ---------------------------------------------------------------- encoder
class HFEncoder:
    def __init__(self, name: str, max_len: int = 512, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        spec = MODELS[name]
        self.spec, self.max_len, self.device, self.torch = spec, max_len, device, torch
        self.tok = AutoTokenizer.from_pretrained(spec["hf"], padding_side=spec.get("padding_side", "right"))
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(spec["hf"], torch_dtype=dtype).to(device).eval()

    def lengths(self, texts):
        """Token counts without truncation (special tokens included)."""
        out = self.tok(texts, add_special_tokens=True, truncation=False, return_attention_mask=False,
                       return_token_type_ids=False, verbose=False)["input_ids"]
        return np.fromiter((len(x) for x in out), dtype=np.int32, count=len(out))

    def embed(self, texts):
        torch = self.torch
        b = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            h = self.model(**b).last_hidden_state
            v = pool(h, b["attention_mask"], self.spec["pool"])
            v = torch.nn.functional.normalize(v.float(), dim=-1)
        v = v.cpu().numpy()
        del b, h
        if not np.isfinite(v).all():   # fp16 overflow (models trained in bf16 can hit it on a T4)
            raise FloatingPointError(f"{self.spec['hf']}: non-finite embeddings in fp16")
        return v.astype(np.float16)


    def free(self):
        """Release cached GPU memory after an out-of-memory error."""
        import gc
        gc.collect()
        self.torch.cuda.empty_cache()


def pool(h, mask, kind: str):
    """CLS (first token), mean over real tokens, or the last real token (left or right padding)."""
    if kind == "cls":
        return h[:, 0]
    if kind == "mean":
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)
    if kind == "last":
        if bool((mask[:, -1] == 1).all()):                  # left padding: every row ends with a real token
            return h[:, -1]
        last = mask.sum(1) - 1                              # right padding: index of the last real token
        return h[range(h.shape[0]), last]
    raise ValueError(kind)


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower()


def encode_texts(enc, texts, token_budget: int, max_len: int, max_batch: int = 256):
    """Embed texts longest-first in batches; return (vectors, untruncated lengths) in input order.

    A batch holds at most ``token_budget`` tokens and, if the model sets ``attn_budget``, at most that many
    (length x length) attention cells per head, because attention memory grows with the square of the length
    (Qwen3 at 2,048 tokens ran out of memory on a T4 under the token budget alone). On a CUDA out-of-memory error
    the batch size is halved and the batch retried; the reduction then holds for the rest of these texts."""
    lens = enc.lengths(texts)
    order = np.argsort(-lens, kind="stable")
    vecs = np.zeros((len(texts), enc.spec["dim"]), dtype=np.float16)
    attn = enc.spec.get("attn_budget")
    shrink = 1
    i = 0
    while i < len(order):
        L = max(int(min(lens[order[i]], max_len)), 1)
        n = min(max_batch, token_budget // L)
        if attn:
            n = min(n, attn // (L * L))
        n = max(1, n // shrink)
        idx = order[i:i + n]
        try:
            vecs[idx] = enc.embed([texts[j] for j in idx])
        except Exception as e:                                  # torch.cuda.OutOfMemoryError, without importing torch
            if not _is_oom(e) or n == 1:
                raise
            getattr(enc, "free", lambda: None)()
            shrink *= 2
            log.warning("out of memory at %d texts x %d tokens; retrying with batches %dx smaller", n, L, shrink)
            continue
        i += n
    return vecs, lens


# ---------------------------------------------------------------- driver
def max_len_for(model: str, default: int) -> int:
    return int(MODELS[model].get("max_len", default))


def run_unit(enc, data: Path, out: Path, model: str, collection: str, lang: str, tier: str,
             worker: int, workers: int, token_budget: int, max_len: int, extra: Path | None = None,
             deadline: float = math.inf) -> bool:
    """Encode one unit's shards (this worker's share) and, on worker 0, its queries. False if the deadline
    stopped it before everything was written."""
    d = out / model / collection / tier / lang
    d.mkdir(parents=True, exist_ok=True)
    pids, texts, qids, qtexts = load_unit(data, collection, lang, tier, extra)
    spec = MODELS[model]
    if worker == 0 and not (d / "ids.txt").exists():
        tmp = d / "ids.txt.tmp"
        tmp.write_text("\n".join(pids) + "\n", encoding="utf-8")
        tmp.replace(d / "ids.txt")
    n_shards = (len(pids) + SHARD - 1) // SHARD
    for k in range(n_shards):
        if k % workers != worker:
            continue
        f = d / f"p_{k:05d}.npy"
        if f.exists():
            continue
        if time.time() > deadline:
            log.info("time budget reached before %s/%s/%s/%s shard %d; stopping cleanly", model, collection, tier, lang, k + 1)
            return False
        t0 = time.time()
        chunk = [spec["p_prefix"] + x for x in texts[k * SHARD:(k + 1) * SHARD]]
        v, lens = encode_texts(enc, chunk, token_budget, max_len)
        np.save(d / f"t_{k:05d}.npy", lens)
        np.save(str(f) + ".tmp.npy", v)
        os.replace(str(f) + ".tmp.npy", f)  # shard counts as done only once fully written
        dt = time.time() - t0
        log.info("%s/%s/%s/%s shard %d/%d: %d rows in %.0fs (%.0f/s), truncated %.2f%%", model, collection,
                 tier, lang, k + 1, n_shards, len(chunk), dt, len(chunk) / dt, 100 * np.mean(lens > max_len))
    if worker == 0 and not (d / "queries.npy").exists():
        qv, ql = encode_texts(enc, [spec["q_prefix"] + x for x in qtexts], token_budget, max_len)
        np.save(d / "query_tokens.npy", ql)
        (d / "query_ids.txt").write_text("\n".join(qids) + "\n", encoding="utf-8")
        np.save(d / "queries.tmp.npy", qv)
        os.replace(d / "queries.tmp.npy", d / "queries.npy")
    return True


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--job", required=True, choices=sorted(JOBS))
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--token-budget", type=int, default=32_768)
    p.add_argument("--device", default="cuda")
    p.add_argument("--extra", default=None, help="root holding msmarco/corpus|queries for the added languages")
    p.add_argument("--budget-h", type=float, default=math.inf, help="start no new shard after this many hours")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s w{a.worker} %(message)s")
    data, out = Path(a.data), Path(a.out)
    extra = Path(a.extra) if a.extra else None
    deadline = time.time() + a.budget_h * 3600
    encoders = {}
    for model, collection, lang, tier in JOBS[a.job]:
        ml = max_len_for(model, a.max_len)
        if model not in encoders:
            encoders.clear()  # one model in GPU memory at a time
            encoders[model] = HFEncoder(model, ml, a.device)
        if not run_unit(encoders[model], data, out, model, collection, lang, tier, a.worker, a.workers,
                        a.token_budget, ml, extra, deadline):
            log.info("job %s worker %d STOPPED EARLY at the time budget", a.job, a.worker)
            return
    log.info("job %s worker %d finished", a.job, a.worker)


if __name__ == "__main__":
    main()
