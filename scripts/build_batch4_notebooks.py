"""Write the batch-4 Kaggle notebooks from the repository source, so they always run the tested code.

    python scripts/build_batch4_notebooks.py

notebooks/batch4_encode.ipynb       GPU: builds Assamese and Odia on top of the collection, encodes multilingual-e5-large
                                 and Qwen3-Embedding-0.6B (300k, six languages) and BGE-M3 (300k, as + or)
notebooks/batch4_experiments.ipynb  CPU: the 33-setting grid plus centred binary codes and geometry on those vectors
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_style import code, md  # noqa: E402

ENCODE_FILES = ["langgap/__init__.py", "langgap/textnorm.py", "langgap/data/__init__.py", "langgap/data/extra_langs.py",
                "langgap/embed/__init__.py", "langgap/embed/encode.py"]

ENCODE_INTRO = """# Batch 4: encoding
"""

ENCODE_PARAMS = """JOB = "b4_b"           # b4_smoke | b4_a | b4_b | b4_c
TOKEN_BUDGET = 32768   # tokens per batch per GPU; lower to 16384 if you see CUDA out-of-memory
BUDGET_H = 10.0        # stop starting new shards after this many hours (Kaggle stops at 12; a Qwen shard can take ~1 h)
"""

ENCODE_SETUP = """import glob, importlib.metadata as md, json, os, shutil, subprocess, sys, time
from pathlib import Path
print("transformers", md.version("transformers"), "| torch", md.version("torch"))
from packaging.version import Version
if Version(md.version("transformers")) < Version("4.51"):        # Qwen3 needs 4.51 or later
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51"], check=True)
    print("upgraded transformers to", subprocess.run([sys.executable, "-c", "import transformers; print(transformers.__version__)"],
                                                     capture_output=True, text=True).stdout.strip())
hits = glob.glob("/kaggle/input/**/msmarco/test_queries.tsv", recursive=True)
assert hits, "langgap-data not attached"
DATA = Path(hits[0]).parents[1]
hits = glob.glob("/kaggle/input/**/candidates.parquet", recursive=True)
assert hits, "langgap-extra not attached"
XIN = Path(hits[0]).parent
OUT, EXTRA = Path("/kaggle/working/emb"), Path("/kaggle/working/extra")
OUT.mkdir(parents=True, exist_ok=True); EXTRA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/tmp/lg")
from langgap.embed.encode import EXTRA_LANGS, JOBS, MODELS, SHARD, max_len_for
from langgap.data import extra_langs as XL
import torch
N_GPU = max(1, torch.cuda.device_count())
print("data:", DATA, "| extra:", XIN, "| GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
for name in ("emb", "extra"):           # resume: copy finished files from an earlier run attached as input
    for prev in glob.glob(f"/kaggle/input/**/{name}", recursive=True):
        n = 0
        for f in Path(prev).rglob("*"):
            dst = Path("/kaggle/working") / name / f.relative_to(prev)
            if f.is_file() and ".tmp" not in f.name and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); n += 1
        print(f"resumed {n} files from {prev}")
"""

ENCODE_EXTRA = """# Assamese and Odia on top of the collection (only if this job needs them and they are not built yet)
from huggingface_hub import hf_hub_download
for lang in sorted({u[2] for u in JOBS[JOB]} & set(EXTRA_LANGS)):
    if (EXTRA / "msmarco" / "corpus" / f"{lang}.parquet").exists():
        print(lang, "already built:", json.loads((EXTRA / "msmarco" / f"extra_{lang}.json").read_text())); continue
    raw = hf_hub_download("ai4bharat/MSMARCO-XI", f"validation/{XL.RAW_PREFIX[lang]}val.parquet", repo_type="dataset",
                          local_dir="/kaggle/temp/raw")
    rep = XL.build(Path(raw), lang, DATA, XIN, EXTRA, tier="300k")
    assert rep["test_queries_usable"] >= 0.95 * rep["test_queries"], f"{lang}: only {rep['test_queries_usable']} usable test queries"
    print(f"{lang}: {rep['test_queries_usable']}/{rep['test_queries']} test queries usable; passages: "
          f"{rep['passages_canonical']:,} canonical, {rep['passages_fallback']:,} other usable record, "
          f"{rep['passages_loose']:,} other aligned record, {rep['passages_missing']:,} left out; dropped {rep['dropped']}")
"""

ENCODE_MODELS = """# download each model once, before the GPU workers start (skip ONNX, images, extra heads)
from huggingface_hub import snapshot_download
SKIP = ["onnx/*", "imgs/*", "*.jpg", "*.webp", "*.onnx", "*.onnx_data", "*.h5", "*.msgpack", "*.ot",
        "colbert_linear.pt", "sparse_linear.pt", "openvino/*"]
for m in sorted({u[0] for u in JOBS[JOB]}):
    snapshot_download(MODELS[m]["hf"], ignore_patterns=SKIP)
    print(m, MODELS[m])
"""

ENCODE_TOKENS = """# token lengths per tokenizer and language (2,000 passages each): how much each max_len truncates
if JOB == "b4_smoke":
    import numpy as np, pyarrow.parquet as pq
    from transformers import AutoTokenizer
    rows = []
    for m in ("bge-m3", "e5-large", "qwen3-0.6b"):
        tok = AutoTokenizer.from_pretrained(MODELS[m]["hf"])
        for lang in ["en", "hi", "bn", "ta", "te", "ur"] + EXTRA_LANGS:
            src = EXTRA if lang in EXTRA_LANGS else DATA
            f = src / "msmarco" / "corpus" / f"{lang}.parquet"
            if not f.exists():
                continue
            texts = pq.read_table(f).slice(0, 2000).column("text").to_pylist()
            lens = np.array([len(x) for x in tok([MODELS[m]["p_prefix"] + t for t in texts], truncation=False)["input_ids"]])
            rows.append((m, lang, int(np.median(lens)), int(np.percentile(lens, 99)),
                         *[float(np.mean(lens > L)) for L in (512, 1024, 2048)], max_len_for(m, 512)))
    print(f"{'model':11s} {'lang':4s} {'median':>6s} {'p99':>6s} {'>512':>7s} {'>1024':>7s} {'>2048':>7s}  max_len")
    for r in rows:
        print(f"{r[0]:11s} {r[1]:4s} {r[2]:6d} {r[3]:6d} {r[4]:7.2%} {r[5]:7.2%} {r[6]:7.2%}  {r[7]}")
"""

ENCODE_RUN = """env = dict(os.environ, PYTHONPATH="/tmp/lg", TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
procs, t0 = [], time.time()
for w in range(N_GPU):
    log = open(f"/kaggle/working/encode_w{w}.log", "w")
    procs.append(subprocess.Popen([sys.executable, "-m", "langgap.embed.encode", "--data", str(DATA), "--out", str(OUT),
                                   "--extra", str(EXTRA), "--job", JOB, "--worker", str(w), "--workers", str(N_GPU),
                                   "--token-budget", str(TOKEN_BUDGET), "--budget-h", str(BUDGET_H)],
                                  env=dict(env, CUDA_VISIBLE_DEVICES=str(w)), stdout=log, stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(60)
    print(f"{(time.time()-t0)/60:.0f} min |", " | ".join(open(f"/kaggle/working/encode_w{w}.log").read().strip().splitlines()[-1][:110]
                                              for w in range(N_GPU) if os.path.getsize(f"/kaggle/working/encode_w{w}.log")), flush=True)
codes = [p.returncode for p in procs]
for w in range(N_GPU):
    print(f"--- worker {w} (exit {codes[w]}) ---"); print("".join(open(f"/kaggle/working/encode_w{w}.log").readlines()[-15:]))
assert all(c == 0 for c in codes), "worker failed"
STOPPED = any("STOPPED EARLY" in open(f"/kaggle/working/encode_w{w}.log").read() for w in range(N_GPU))
print(f"encoding took {(time.time()-t0)/3600:.2f} h" + (" (stopped early)" if STOPPED else ""))
"""

ENCODE_CHECK = """# verify every unit: rows, shards, finite unit-norm vectors, queries, truncation at that model's max_len
import numpy as np
ok = True
for model, coll, lang, tier in JOBS[JOB]:
    d = OUT / model / coll / tier / lang
    if not (d / "ids.txt").exists():
        print("MISSING", model, lang, tier); ok = False; continue
    n = len((d / "ids.txt").read_text().split())
    shards = sorted(d.glob("p_*.npy")); expect = (n + SHARD - 1) // SHARD
    rows = sum(np.load(s, mmap_mode="r").shape[0] for s in shards)
    lens = np.concatenate([np.load(s) for s in sorted(d.glob("t_*.npy"))]) if shards else np.zeros(1)
    v = np.concatenate([np.load(s, mmap_mode="r")[:500].astype(np.float32) for s in shards]) if shards else np.zeros((1, 1))
    norms = np.linalg.norm(v, axis=1)
    nq = len((d / "query_ids.txt").read_text().split()) if (d / "query_ids.txt").exists() else 0
    ml = max_len_for(model, 512)
    good = len(shards) == expect and rows == n and (d / "queries.npy").exists() and np.isfinite(v).all() and abs(norms.mean() - 1) < 1e-2
    ok &= good
    print(f"{'OK ' if good else 'BAD'} {model:10s} {tier:5s} {lang}: {rows:,}/{n:,} rows, {len(shards)}/{expect} shards, {nq:,} queries, "
          f"median {int(np.median(lens))} tok, >{ml} tok: {100*np.mean(lens > ml):.2f}%, p99 {int(np.percentile(lens, 99))} tok")
assert ok or STOPPED, "a unit is incomplete or bad"
!du -sh /kaggle/working/emb /kaggle/working/extra
"""

EXP_INTRO = """# Batch 4: experiments
"""

EXP_PARAMS = """JOBS = ["bge_extra", "e5l"]     # run A; run B: ["qwen"]
"""

EXP_RUN = """import glob, shutil, sys, time
from pathlib import Path
sys.path.insert(0, "/tmp")
import langgap_batch4 as B4
OUT = Path("/kaggle/working/b4"); OUT.mkdir(parents=True, exist_ok=True)
for prev in glob.glob("/kaggle/input/**/b4", recursive=True):       # resume from an earlier run of this notebook
    n = 0
    for f in Path(prev).rglob("*"):
        dst = OUT / f.relative_to(prev)
        if f.is_file() and ".tmp" not in f.name and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); n += 1
    print(f"resumed {n} files from {prev}")
t0 = time.time()
summary = B4.run(JOBS, ["/kaggle/input"], str(OUT), log=lambda s: print(f"[{(time.time() - t0) / 60:6.1f} min] {s}", flush=True))
"""

EXP_CHECK = """# check: settings per unit (33 from the grid + centred binary variants), geometry, ID lists
if summary.pop("stopped_early", False):
    print("stopped early")
for j in JOBS:
    for model, coll, tier, lang, _ in B4.UNITS[j]:
        d = OUT / "res" / model / coll / tier / lang
        n = len([p for p in d.glob("*.json") if p.name != "unit.json"])
        print(f"{model:10s} {lang}: {n} settings (expect {41 if lang in B4.EXTRA else 43})")
print(len(list(OUT.glob("geom/**/*.json"))), "geometry files;", sorted(p.name for p in OUT.glob("ids/*.txt")))
!du -sh /kaggle/working/b4
"""






def _nb(cells, accel):
    return {"cells": cells, "metadata": {"accelerator": accel, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                                            "name": "python3"},
                                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def build_encode() -> dict:
    write = [code(f"%%writefile /tmp/lg/{f}\n" + ((ROOT / f).read_text(encoding="utf-8") or "\n")) for f in ENCODE_FILES]
    mk = code("import os\nfor d in ['langgap', 'langgap/data', 'langgap/embed']:\n    os.makedirs(f'/tmp/lg/{d}', exist_ok=True)\n")
    return _nb([md(ENCODE_INTRO), code(ENCODE_PARAMS), mk, *write, code(ENCODE_SETUP), code(ENCODE_EXTRA),
                code(ENCODE_MODELS), code(ENCODE_TOKENS), code(ENCODE_RUN), code(ENCODE_CHECK)], "nvidiaTeslaT4")


def build_experiments() -> dict:
    src = {n: (ROOT / f"langgap/experiments/{n}.py").read_text(encoding="utf-8") for n in ("run", "followup", "batch4")}
    return _nb([md(EXP_INTRO), code(EXP_PARAMS), code("!pip install -q faiss-cpu==1.15.1"),
                code("%%writefile /tmp/langgap_run.py\n" + src["run"]),
                code("%%writefile /tmp/langgap_followup.py\n" + src["followup"]),
                code("%%writefile /tmp/langgap_batch4.py\n" + src["batch4"]), code(EXP_RUN), code(EXP_CHECK)], "None")


def notebooks() -> dict[str, dict]:
    return {"notebooks/batch4_encode.ipynb": build_encode(), "notebooks/batch4_experiments.ipynb": build_experiments()}


if __name__ == "__main__":
    for rel, nb in notebooks().items():
        (ROOT / rel).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {ROOT / rel}")
