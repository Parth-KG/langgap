"""Batch 4 runs on Kaggle CPU (review items M4, B2): the 33-setting grid of ``run.py`` and the binary-code and
geometry pass of ``followup.py`` on the new vector sets, unchanged.

    multilingual-e5-large, 300k, six languages          job "e5l"
    Qwen3-Embedding-0.6B, 300k, six languages           job "qwen"
    BGE-M3, 300k, Assamese and Odia                     job "bge_extra"

``run.py`` and ``followup.py`` are used as they are (both are embedded verbatim in notebooks that already ran);
the new units and vector sets are registered here at run time. Everything lands in one output tree that
``langgap.analysis.score`` reads unchanged:

    {out}/res/{model}/msmarco/300k/{lang}/...    33 settings (run.py) + centred binary variants (followup.py)
    {out}/cand/..., {out}/geom/...               exact-top-10 overlap with the binary candidates; geometry
    {out}/ids/msmarco_300k_{as,or}.txt           passage order of the added languages (for the scorer)

For BGE-M3 at 300k only Assamese and Odia are attached, so the pooled-mean binary code (which needs every
language's corpus mean) is skipped there; the other centred variants run.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

try:                                   # inside the notebook the modules are written to /tmp
    import langgap_run as R
    import langgap_followup as FU
except ImportError:                    # in the repository
    from langgap.experiments import run as R
    from langgap.experiments import followup as FU

SIX = ["en", "hi", "bn", "ta", "te", "ur"]
EXTRA = ["as", "or"]
UNITS = {
    "e5l": [("e5-large", "msmarco", "300k", l, ["300k"]) for l in SIX],
    "qwen": [("qwen3-0.6b", "msmarco", "300k", l, ["300k"]) for l in SIX],
    "bge_extra": [("bge-m3", "msmarco", "300k", l, ["300k"]) for l in EXTRA],
}
TASKS = ("exact", "geometry", "binary")
PLAN = {
    "e5l": (("e5-large", "msmarco", "300k"), {"langs": SIX, "tasks": TASKS}),
    "qwen": (("qwen3-0.6b", "msmarco", "300k"), {"langs": SIX, "tasks": TASKS}),
    # the six BGE-M3 languages are listed but never attached at 300k, so no pooled mean is formed
    "bge_extra": (("bge-m3", "msmarco", "300k"), {"langs": SIX + EXTRA, "tasks": TASKS}),
}


def run(jobs: list[str], inputs: list[str], out_root: str, tmp: str = "/tmp/langgap_b4_tmp",
        lat_flat: int = 30, lat_ann: int = 200, log=print) -> dict:
    out = Path(out_root)
    t0 = time.time()
    for j in jobs:
        if j not in UNITS:
            raise KeyError(f"unknown job {j}; choose from {sorted(UNITS)}")
    R.UNITS.update(UNITS)
    R.run(jobs, inputs, str(out / "res"), tmp=tmp, lat_flat=lat_flat, lat_ann=lat_ann, log=log)
    log(f"grid done in {(time.time() - t0) / 60:.0f} min")
    saved_plan = dict(FU.PLAN)
    try:
        FU.PLAN.clear()
        FU.PLAN.update(dict(PLAN[j] for j in jobs))
        summary = FU.run(inputs, str(out), tasks=TASKS, tmp=tmp + "_fu", log=log)
    finally:
        FU.PLAN.clear()
        FU.PLAN.update(saved_plan)
    # passage order of the added languages, which the local scorer needs (data/results/ids/)
    for model, coll, src_tier, lang, _ in [u for j in jobs for u in UNITS[j]]:
        if lang in EXTRA:
            src = R.find_unit(inputs, model, coll, src_tier, lang)
            dst = out / "ids" / f"{coll}_{src_tier}_{lang}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "ids.txt", dst)
    log(f"batch 4 jobs {jobs} done in {(time.time() - t0) / 60:.0f} min")
    return summary
