"""Write the batch-5 Kaggle notebook from the repository source, so it always runs the tested code.

    python scripts/build_batch5_notebooks.py

notebooks/translation_qe.ipynb   GPU: LaBSE similarity of every translated test query and relevant passage to its English
                              source (review item M5, batch 5a)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_style import code, md  # noqa: E402

INTRO = """# Translation quality
"""

SETUP = """import glob, json, sys
from pathlib import Path
sys.path.insert(0, "/tmp")
import langgap_qe as QE
hits = glob.glob("/kaggle/input/**/msmarco/test_queries.tsv", recursive=True)
assert hits, "langgap-data not attached"
DATA = Path(hits[0]).parents[1]
hits = glob.glob("/kaggle/input/**/candidates.parquet", recursive=True)   # langgap-extra: its qrels.tsv sits beside it
assert hits, "langgap-extra not attached"
QRELS = str(Path(hits[0]).parent / "qrels.tsv")                            # (langgap-data also holds MIRACL qrels.tsv files)
hits = glob.glob("/kaggle/input/**/extra/msmarco/corpus/as.parquet", recursive=True)
EXTRA = str(Path(hits[0]).parents[2]) if hits else None
import torch
print("data:", DATA, "| qrels:", QRELS, "| extra (as/or):", EXTRA, "| GPU:", torch.cuda.is_available())
assert torch.cuda.is_available(), "no GPU"
"""

RUN = """meta = QE.run(str(DATA), QRELS, "/kaggle/working/qe", extra=EXTRA)
print(json.dumps(meta, indent=1))
"""

COMET_ENV = """# CometKiwi's own Python 3.11 environment (its package pins numpy < 2 and transformers < 5), built first so a
# broken environment stops the run in minutes instead of after the LaBSE scores
import os, subprocess, sys, torch
from pathlib import Path
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN: found")
except Exception as e:
    raise RuntimeError(f"HF_TOKEN secret missing: {type(e).__name__}")
ver, _, cuda = torch.__version__.partition("+")
env, py = "/tmp/cometenv", "/tmp/cometenv/bin/python"
# pyarrow 26 needs numpy >= 2, which unbabel-comet 2.2.7 rules out; 21.0.0 is the version checked with numpy 1.26.4
steps = [[sys.executable, "-m", "pip", "install", "-q", "uv"],
         ["uv", "venv", "-q", "-p", "3.11", env],
         ["uv", "pip", "install", "-q", "--python", py, f"torch=={ver}"] + (["--index-url", f"https://download.pytorch.org/whl/{cuda}"] if cuda else []),
         ["uv", "pip", "install", "-q", "--python", py, "unbabel-comet==2.2.7", "pyarrow==21.0.0"],
         [py, "-c", "import comet, numpy, pandas as pd, pyarrow; pd.DataFrame({'a': [1.0]}).to_parquet('/tmp/_t.parquet'); "
                    "assert len(pd.read_parquet('/tmp/_t.parquet')) == 1; print('comet env ok: numpy', numpy.__version__, "
                    "'pandas', pd.__version__, 'pyarrow', pyarrow.__version__)"]]
for cmd in steps:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("FAILED: " + " ".join(cmd[:6]) + "\\n" + r.stderr[-2000:])
print(r.stdout.strip())
os.makedirs("/kaggle/working/qe", exist_ok=True)
Path("/kaggle/working/qe/comet_env.txt").write_text(subprocess.run(["uv", "pip", "freeze", "--python", py], capture_output=True, text=True).stdout)
"""

COMET = """# CometKiwi on every pair LaBSE scored (separate process, in the environment built above). The LaBSE step leaves
# about 6 GB cached on GPU 0, so CometKiwi gets the second GPU to itself, with batch 16 (64 ran out of memory, 1 Nov)
import gc
gc.collect(); torch.cuda.empty_cache()
cenv = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
if torch.cuda.device_count() > 1:
    cenv["CUDA_VISIBLE_DEVICES"] = "1"
print("CometKiwi on GPU", cenv.get("CUDA_VISIBLE_DEVICES", "0"))
r = subprocess.run([py, "/tmp/langgap_comet.py", "/kaggle/working/qe/pairs.parquet", "/kaggle/working/qe/comet.parquet",
                    "--batch", "16"], capture_output=True, text=True, env=cenv)
print(r.stdout[-3000:]); print(r.stderr[-3000:])
ok = r.returncode == 0 and Path("/kaggle/working/qe/comet.parquet").exists()
print("CometKiwi:", "OK" if ok else "FAILED")
"""

CHECK = """import pandas as pd
q = pd.read_parquet("/kaggle/working/qe/queries.parquet"); p = pd.read_parquet("/kaggle/working/qe/passages.parquet")
print(q.groupby("lang").cos.describe().round(3)); print(p.groupby("lang").cos.describe().round(3))
if Path("/kaggle/working/qe/comet.parquet").exists():
    k = pd.read_parquet("/kaggle/working/qe/comet.parquet"); print(k.groupby(["kind", "lang"]).comet.describe().round(3))
assert set(q.lang) >= {"hi", "bn", "ta", "te", "ur"} and q.cos.between(-1.001, 1.001).all()
!ls -la /kaggle/working/qe
"""






def build_qe() -> dict:
    src = (ROOT / "langgap/experiments/translation_qe.py").read_text(encoding="utf-8")
    csrc = (ROOT / "langgap/experiments/comet_qe.py").read_text(encoding="utf-8")
    cells = [md(INTRO), code("%%writefile /tmp/langgap_qe.py\n" + src), code("%%writefile /tmp/langgap_comet.py\n" + csrc),
             code(SETUP), code(COMET_ENV), code(RUN), code(COMET), code(CHECK)]
    return {"cells": cells, "metadata": {"accelerator": "nvidiaTeslaT4", "kernelspec": {"display_name": "Python 3",
                                                                                          "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def notebooks() -> dict[str, dict]:
    return {"notebooks/translation_qe.ipynb": build_qe()}


if __name__ == "__main__":
    for rel, nb in notebooks().items():
        (ROOT / rel).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {ROOT / rel}")
