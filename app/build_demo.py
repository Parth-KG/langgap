"""Build the demo corpus for the Streamlit app (run once, on your own computer).

    python -m app.build_demo

Picks 300 of our test queries, keeps their 10 MS MARCO candidates (the relevant
passage plus nine hard negatives) and 1,000 random passages, in all six languages,
then encodes passages and queries with BGE-M3. Output goes to data/demo/.
Each language is saved as soon as it is done, so an interrupted build resumes.

Time: about 5 minutes on an Apple-silicon GPU (MPS), 15-25 minutes on CPU.
First run downloads BGE-M3 (about 2.3 GB) from Hugging Face.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch and faiss each ship OpenMP on macOS
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from langgap.config import load_config  # noqa: E402
from langgap.data.select import read_test_queries  # noqa: E402
from langgap.io import read_qrels  # noqa: E402

LANGS = ["en", "hi", "ta", "bn", "te", "ur"]
MODEL = os.environ.get("LANGGAP_DEMO_MODEL", "BAAI/bge-m3")
N_QUERIES = int(os.environ.get("LANGGAP_DEMO_QUERIES", "300"))
N_FILLER = int(os.environ.get("LANGGAP_DEMO_FILLER", "1000"))
P_MAX_LEN, Q_MAX_LEN = 256, 64
SEED = 7


class Encoder:
    """BGE-M3 dense head: CLS pooling, L2-normalised (same as the main pipeline)."""

    def __init__(self, name: str = MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        if torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float16
        elif torch.cuda.is_available():
            self.device, dtype = "cuda", torch.float16
        else:
            self.device, dtype = "cpu", torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()

    def encode(self, texts: list[str], max_len: int, batch: int = 32, progress=None) -> np.ndarray:
        torch = self.torch
        order = np.argsort([-len(t) for t in texts], kind="stable")
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for s in range(0, len(texts), batch):
            idx = order[s:s + batch]
            b = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                         return_tensors="pt").to(self.device)
            with torch.inference_mode():
                v = self.model(**b).last_hidden_state[:, 0].float()
                v = torch.nn.functional.normalize(v, dim=-1)
            out[idx] = v.cpu().numpy()
            if progress:
                progress(min(s + batch, len(texts)), len(texts))
        return out


def select(cfg) -> dict:
    paths = cfg["_paths"]
    qrels = read_qrels(paths.qrels)
    test = sorted(q for q in read_test_queries(paths.test_queries) if q in qrels)
    rng = np.random.default_rng(SEED)
    qids = sorted(rng.choice(test, size=min(N_QUERIES, len(test)), replace=False).tolist())
    cand = pq.read_table(paths.candidates, filters=[("qid", "in", qids)]).to_pandas()
    core = list(dict.fromkeys(cand.sort_values(["qid", "rank"]).pid.tolist()))
    pool = pq.read_table(paths.corpus("en"), columns=["pid"]).column("pid").to_pylist()
    core_set = set(core)
    rest = [p for p in pool if p not in core_set]
    filler = [rest[i] for i in rng.choice(len(rest), size=min(N_FILLER, len(rest)), replace=False)]
    pids = core + filler
    return {"qids": qids, "pids": pids, "qrels": {q: sorted(qrels[q]) for q in qids},
            "model": MODEL, "p_max_len": P_MAX_LEN, "q_max_len": Q_MAX_LEN,
            "n_core": len(core), "n_filler": len(filler)}


def texts_for(cfg, lang: str, pids: list[str], qids: list[str]) -> tuple[list[str], list[str]]:
    paths = cfg["_paths"]
    t = pq.read_table(paths.corpus(lang), filters=[("pid", "in", pids)]).to_pydict()
    by_pid = dict(zip(t["pid"], t["text"]))
    q = pq.read_table(paths.queries(lang), filters=[("qid", "in", qids)]).to_pydict()
    by_qid = dict(zip(q["qid"], q["text"]))
    missing = [p for p in pids if p not in by_pid] + [x for x in qids if x not in by_qid]
    if missing:
        raise RuntimeError(f"{lang}: {len(missing)} passages/queries missing from the processed data")
    return [by_pid[p] for p in pids], [by_qid[x] for x in qids]


def build(config: str = "configs/data.yaml", langs: list[str] = LANGS, log=print) -> Path:
    cfg = load_config(REPO / config if not Path(config).is_absolute() else config)
    out = cfg["_paths"].root / "demo"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = select(cfg)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    log(f"demo corpus: {len(meta['qids'])} queries, {len(meta['pids'])} passages per language "
        f"({meta['n_core']} candidates + {meta['n_filler']} random)")
    enc = None
    for lang in langs:
        if (out / f"{lang}.npz").exists():
            log(f"{lang}: already built")
            continue
        if enc is None:
            log(f"loading {MODEL} (first run downloads it)...")
            enc = Encoder()
            log(f"model on {enc.device}")
        t0 = time.time()
        ptexts, qtexts = texts_for(cfg, lang, meta["pids"], meta["qids"])

        def prog(i, n, lang=lang):
            if i == n or i % 512 < 32:
                log(f"  {lang}: {i}/{n} passages ({time.time() - t0:.0f}s)")

        p = enc.encode(ptexts, P_MAX_LEN, progress=prog)
        q = enc.encode(qtexts, Q_MAX_LEN)
        (out / f"{lang}_text.json").write_text(json.dumps({"passages": ptexts, "queries": qtexts}, ensure_ascii=False),
                                               encoding="utf-8")
        np.savez(out / f"{lang}.tmp.npz", p=p.astype(np.float16), q=q.astype(np.float16))
        os.replace(out / f"{lang}.tmp.npz", out / f"{lang}.npz")
        log(f"{lang}: done in {time.time() - t0:.0f}s")
    log(f"demo data ready in {out}")
    return out


if __name__ == "__main__":
    build()
