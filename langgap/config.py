"""Load the YAML config and resolve the data directory layout."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def raw_msmarco(self) -> Path:
        return self.raw / "msmarco_xi"

    @property
    def raw_miracl(self) -> Path:
        return self.raw / "miracl"

    @property
    def mx(self) -> Path:
        """Processed MSMARCO-XI outputs."""
        return self.root / "processed" / "msmarco_xi"

    @property
    def miracl(self) -> Path:
        return self.root / "processed" / "miracl"

    def corpus(self, lang: str) -> Path:
        return self.mx / "corpus" / f"{lang}.parquet"

    def queries(self, lang: str) -> Path:
        return self.mx / "queries" / f"{lang}.parquet"

    @property
    def qrels(self) -> Path:
        return self.mx / "qrels.tsv"

    @property
    def candidates(self) -> Path:
        return self.mx / "candidates.parquet"

    @property
    def test_queries(self) -> Path:
        return self.mx / "test_queries.tsv"

    def negatives(self, system: str, lang: str) -> Path:
        return self.mx / "negatives" / f"{system}_{lang}.parquet"

    @property
    def tiers(self) -> Path:
        return self.mx / "tiers"

    @property
    def build_stats(self) -> Path:
        return self.mx / "build_stats.json"


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    data_dir = Path(cfg.get("data_dir", "data"))
    if not data_dir.is_absolute():
        # resolve relative to the repo root (the folder holding configs/)
        data_dir = (path.parent.parent / data_dir).resolve()
    cfg["_paths"] = Paths(data_dir)
    return cfg


def all_langs(cfg: dict[str, Any]) -> list[str]:
    """English first, then the Indian languages in config order."""
    return ["en", *cfg["msmarco_xi"]["languages"].keys()]
