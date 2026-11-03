"""Command line: python -m langgap.data <step> [--config configs/data.yaml] [--langs en hi]

Steps run in this order for ``all``: download, build, select, bm25, tiers, miracl, report.
Each step reads only files on disk, so any step can be re-run on its own.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

from ..config import all_langs, load_config

STEPS = ["download", "build", "select", "bm25", "tiers", "miracl", "report"]


def run_step(step: str, cfg: dict, langs: list[str] | None):
    if step == "download":
        from .download import download_miracl, download_msmarco_xi
        download_msmarco_xi(cfg)
        download_miracl(cfg)
        return "ok"
    if step == "download-msmarco":
        from .download import download_msmarco_xi
        return [str(p) for p in download_msmarco_xi(cfg)]
    if step == "download-miracl":
        from .download import download_miracl
        download_miracl(cfg)
        return "ok"
    if step == "build":
        from .msmarco_xi import build
        return build(cfg)
    if step == "select":
        from .select import select
        return select(cfg)
    if step == "bm25":
        from .bm25 import run
        return run(cfg, langs or all_langs(cfg))
    if step == "tiers":
        from .tiers import build
        return build(cfg)
    if step == "miracl":
        from .miracl import build
        return build(cfg)
    if step == "report":
        from .report import write
        return write(cfg)
    raise SystemExit(f"unknown step {step}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m langgap.data")
    p.add_argument("step", choices=STEPS + ["all", "download-msmarco", "download-miracl"])
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--langs", nargs="*", help="languages for the bm25 step (default: all)")
    p.add_argument("--skip", nargs="*", default=[], help="steps to skip with 'all'")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    steps = [s for s in STEPS if s not in args.skip] if args.step == "all" else [args.step]
    for s in steps:
        t0 = time.time()
        result = run_step(s, cfg, args.langs)
        logging.info("step %s done in %.1fs", s, time.time() - t0)
        if isinstance(result, dict):
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        elif isinstance(result, str) and s == "report":
            print(result)


if __name__ == "__main__":
    main()
