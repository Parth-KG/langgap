"""Write notebooks/shared_codec.ipynb (batch 6, shared-index codecs) from the repository source.

    python scripts/build_shared_codec_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_style import code, md  # noqa: E402

INTRO = """# Shared codecs
"""

PARAMS = """LANGS = None            # None = every attached language
"""

RUN = """import glob, shutil, sys, time
from pathlib import Path
sys.path.insert(0, "/tmp")
import langgap_shared as SC
OUT = Path("/kaggle/working/shared"); OUT.mkdir(parents=True, exist_ok=True)
for prev in glob.glob("/kaggle/input/**/shared", recursive=True):          # resume from an earlier session's output
    if not (Path(prev) / "res").exists():
        continue
    n = 0
    for f in Path(prev).rglob("*"):
        if f.is_file() and ".tmp" not in f.name:
            dst = OUT / f.relative_to(prev)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); n += 1
    print(f"resumed {n} files from {prev}")
t0 = time.time()
summary = SC.run(["/kaggle/input"], str(OUT), langs=LANGS,
                 log=lambda s: print(f"[{(time.time() - t0) / 60:6.1f} min] {s}", flush=True))
"""

CHECK = """# check: result files per language (unit.json excluded) and what still waits for another run
if summary.pop("stopped_early", False):
    print("stopped early")
left = summary.pop("waiting", [])
for k, v in summary.items():
    print(f"{k:32s} {v:3d} result files")
print("waiting for another run:", ", ".join(left) if left else "nothing; all done")
!du -sh /kaggle/working/shared
"""






def build(t1: str = "about 2-3 hours", t2: str = "about 2-3 hours", t3: str = "about 1 hour") -> dict:
    run_py = (ROOT / "langgap/experiments/run.py").read_text(encoding="utf-8")
    sc_py = (ROOT / "langgap/experiments/shared_codec.py").read_text(encoding="utf-8")
    cells = [md(INTRO.format(t1=t1, t2=t2, t3=t3)), code(PARAMS), code("!pip install -q faiss-cpu==1.15.1"),
             code("%%writefile /tmp/langgap_run.py\n" + run_py), code("%%writefile /tmp/langgap_shared.py\n" + sc_py),
             code(RUN), code(CHECK)]
    return {"cells": cells, "metadata": {"accelerator": "None", "kernelspec": {"display_name": "Python 3", "language": "python",
                                                                             "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = ROOT / "notebooks/shared_codec.ipynb"
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
