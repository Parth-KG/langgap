"""Write notebooks/followup.ipynb from the repository source, so the notebook always runs the tested code.

    python scripts/build_followup_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_style import code, md  # noqa: E402

INTRO = """# Follow-up runs
"""

PARAMS = """TASKS = ("exact", "geometry", "binary", "ivf", "ivf_seeds", "hnsw", "hnsw_seeds", "timing")
LANGS = None            # None = every attached language; e.g. ["en", "te"] to run only these
"""

RUN = """import glob, shutil, sys, time
from pathlib import Path
sys.path.insert(0, "/tmp")
import langgap_followup as FU
OUT = Path("/kaggle/working/followup"); OUT.mkdir(parents=True, exist_ok=True)
for prev in glob.glob("/kaggle/input/**/followup", recursive=True):       # resume from an earlier session's output
    n = 0
    for f in Path(prev).rglob("*"):
        if f.is_file() and ".tmp" not in f.name:
            dst = OUT / f.relative_to(prev)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); n += 1
    print(f"resumed {n} files from {prev}")
t0 = time.time()
summary = FU.run(["/kaggle/input"], str(OUT), tasks=TASKS, langs=LANGS,
                 log=lambda s: print(f"[{(time.time() - t0) / 60:6.1f} min] {s}", flush=True))
"""

CHECK = """# check: result files per language (unit.json excluded), timing files, geometry
if summary.pop("stopped_early", False):
    print("stopped early")
for k, v in summary.items():
    lat = len(list((OUT / "latency" / k).glob("*.json")))
    print(f"{k:32s} {v:3d} result settings, {lat:2d} timed")
print(len(list(OUT.glob("geom/**/*.json"))), "geometry files")
!du -sh /kaggle/working/followup
"""






def build(t1: str = "about 4.5 hours", t2: str = "about 4 hours", t3: str = "about 15 minutes") -> dict:
    run_py = (ROOT / "langgap/experiments/run.py").read_text(encoding="utf-8")
    fu_py = (ROOT / "langgap/experiments/followup.py").read_text(encoding="utf-8")
    cells = [md(INTRO.format(t1=t1, t2=t2, t3=t3)), code(PARAMS), code("!pip install -q faiss-cpu==1.15.1"),
             code("%%writefile /tmp/langgap_run.py\n" + run_py), code("%%writefile /tmp/langgap_followup.py\n" + fu_py),
             code(RUN), code(CHECK)]
    return {"cells": cells, "metadata": {"accelerator": "None", "kernelspec": {"display_name": "Python 3", "language": "python",
                                                                             "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    nb = build()
    out = ROOT / "notebooks/followup.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
