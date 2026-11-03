"""Pack exactly the files the GPU encoding job needs into one upload for Kaggle.

    python -m langgap.embed.package --config configs/data.yaml
writes data/kaggle_upload/langgap-data.zip (stored, not re-compressed: parquet is already compressed).
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from ..config import all_langs, load_config

REPO = Path(__file__).resolve().parents[2]


def files(cfg: dict) -> list[tuple[Path, str]]:
    p = cfg["_paths"]
    out = []
    for lang in all_langs(cfg):
        out += [(p.corpus(lang), f"msmarco/corpus/{lang}.parquet"), (p.queries(lang), f"msmarco/queries/{lang}.parquet")]
    out.append((p.test_queries, "msmarco/test_queries.tsv"))
    for t in sorted(p.tiers.glob("*.txt")):
        if t.stem != "full":
            out.append((t, f"msmarco/tiers/{t.name}"))
    for lang in cfg["miracl"]["languages"]:
        for name in ("corpus.parquet", "queries.parquet", "qrels.tsv"):
            out.append((p.miracl / lang / name, f"miracl/{lang}/{name}"))
    for f in sorted((REPO / "langgap").rglob("*.py")):
        out.append((f, "code/" + f.relative_to(REPO).as_posix()))
    return out


def build_zip(cfg: dict, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for src, arc in files(cfg):
            if not src.exists():
                raise FileNotFoundError(src)
            z.write(src, arc)
    tmp.replace(dest)
    return dest


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--config", default="configs/data.yaml")
    args = a.parse_args(argv)
    cfg = load_config(args.config)
    dest = build_zip(cfg, cfg["_paths"].root / "kaggle_upload" / "langgap-data.zip")
    print(dest, f"{dest.stat().st_size / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
