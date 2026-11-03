"""Second translation-quality measure for batch 5a: CometKiwi (Unbabel/wmt22-cometkiwi-da), reference-free quality
estimation trained on human direct-assessment ratings; score in [0, 1], 1 = perfect translation.

    python comet_qe.py qe/pairs.parquet qe/comet.parquet [--batch 16] [--gpus 1]

Runs as its own process (notebooks/translation_qe.ipynb starts it in a separate environment), because the
``unbabel-comet`` package pins library versions that can clash with the notebook's; it reads and writes files only.
The model is gated on Hugging Face: accept its conditions there and provide a read token as HF_TOKEN. Licence
CC BY-NC-SA 4.0 (research use). Input: ``pairs.parquet`` from ``translation_qe.py`` (kind, id, lang, src, mt).
Output: ``comet.parquet`` (kind, id, lang, comet).
"""
from __future__ import annotations

import argparse
import json
import time

MODEL = "Unbabel/wmt22-cometkiwi-da"


def comet_predictor(batch: int = 16, gpus: int = 1):
    from comet import download_model, load_from_checkpoint
    model = load_from_checkpoint(download_model(MODEL))

    def predict(src, mt):
        out = model.predict([{"src": s, "mt": m} for s, m in zip(src, mt)], batch_size=batch, gpus=gpus, progress_bar=False)
        return [float(x) for x in out.scores]
    return predict


def score(pairs_path: str, out_path: str, predict=None, log=print, meta: dict | None = None) -> dict:
    import pandas as pd
    t0 = time.time()
    pairs = pd.read_parquet(pairs_path)
    predict = predict or comet_predictor()
    pairs["comet"] = predict(pairs.src.tolist(), pairs.mt.tolist())
    pairs[["kind", "id", "lang", "comet"]].to_parquet(out_path, index=False)
    summ = {"model": MODEL, "pairs": len(pairs), "seconds": round(time.time() - t0, 1),
            "median_by_lang": pairs.groupby("lang").comet.median().round(4).to_dict()}
    log(json.dumps(summ))
    if meta is not None:   # run record beside the scores: batch size, GPU, package versions
        from pathlib import Path
        Path(out_path).with_name("comet_meta.json").write_text(json.dumps({**summ, **meta}, indent=1), encoding="utf-8")
    return summ


def _run_meta(batch: int, gpus: int) -> dict:
    meta = {"batch": batch, "gpus": gpus}
    try:
        import comet, torch
        meta.update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        from importlib.metadata import version
        meta["unbabel_comet"] = version("unbabel-comet")
    except Exception:
        pass
    return meta


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("pairs")
    p.add_argument("out")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--gpus", type=int, default=1)
    a = p.parse_args(argv)
    score(a.pairs, a.out, comet_predictor(a.batch, a.gpus), meta=_run_meta(a.batch, a.gpus))


if __name__ == "__main__":
    main()
