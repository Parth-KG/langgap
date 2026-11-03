"""Download raw files from Hugging Face (MSMARCO-XI validation files, MIRACL dev)."""
from __future__ import annotations

import logging
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

log = logging.getLogger(__name__)


def download_msmarco_xi(cfg: dict) -> list[Path]:
    paths = cfg["_paths"]
    mx = cfg["msmarco_xi"]
    out: list[Path] = []
    for lang, prefix in mx["languages"].items():
        filename = f"{mx['split_dir']}/{prefix}val.parquet"
        log.info("MSMARCO-XI %s: %s", lang, filename)
        local = hf_hub_download(
            repo_id=mx["repo_id"], filename=filename, repo_type="dataset",
            local_dir=str(paths.raw_msmarco),
        )
        out.append(Path(local))
    return out


def raw_msmarco_file(cfg: dict, lang: str) -> Path:
    mx = cfg["msmarco_xi"]
    prefix = mx["languages"][lang]
    return cfg["_paths"].raw_msmarco / mx["split_dir"] / f"{prefix}val.parquet"


def download_miracl(cfg: dict) -> dict[str, dict[str, list[Path]]]:
    paths = cfg["_paths"]
    mc = cfg["miracl"]
    split = mc["split"]
    result: dict[str, dict[str, list[Path]]] = {}
    corpus_files = list_repo_files(mc["corpus_repo_id"], repo_type="dataset")
    for lang in mc["languages"]:
        base = f"miracl-v1.0-{lang}"
        files = {
            "topics": [f"{base}/topics/topics.{base}-{split}.tsv"],
            "qrels": [f"{base}/qrels/qrels.{base}-{split}.tsv"],
            "corpus": sorted(f for f in corpus_files if f.startswith(f"miracl-corpus-v1.0-{lang}/") and f.endswith(".jsonl.gz")),
        }
        if not files["corpus"]:
            raise RuntimeError(f"no MIRACL corpus shards found for {lang}")
        result[lang] = {}
        for kind, names in files.items():
            repo = mc["corpus_repo_id"] if kind == "corpus" else mc["repo_id"]
            result[lang][kind] = []
            for name in names:
                log.info("MIRACL %s %s: %s", lang, kind, name)
                local = hf_hub_download(repo_id=repo, filename=name, repo_type="dataset",
                                        local_dir=str(paths.raw_miracl))
                result[lang][kind].append(Path(local))
    return result
