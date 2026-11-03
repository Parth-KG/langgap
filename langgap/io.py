"""Small IO helpers: parquet writing in batches, TREC qrels, JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq


class BatchedParquetWriter:
    """Append rows to a parquet file without holding them all in memory."""

    def __init__(self, path: Path, schema: pa.Schema, flush_every: int = 50_000):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.schema = schema
        self.flush_every = flush_every
        self._buf: dict[str, list] = {name: [] for name in schema.names}
        self._writer = pq.ParquetWriter(str(path), schema, compression="zstd")
        self.rows = 0

    def add(self, **row) -> None:
        for name in self.schema.names:
            self._buf[name].append(row[name])
        if len(self._buf[self.schema.names[0]]) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        n = len(self._buf[self.schema.names[0]])
        if n == 0:
            return
        table = pa.table(self._buf, schema=self.schema)
        self._writer.write_table(table)
        self.rows += n
        self._buf = {name: [] for name in self.schema.names}

    def close(self) -> None:
        self.flush()
        self._writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_parquet(path: Path, columns: list[str] | None = None, batch_size: int = 20_000) -> Iterator[pa.RecordBatch]:
    pf = pq.ParquetFile(str(path))
    yield from pf.iter_batches(batch_size=batch_size, columns=columns)


def write_qrels(path: Path, pairs: Iterable[tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for qid, pid in pairs:
            fh.write(f"{qid}\t0\t{pid}\t1\n")
            n += 1
    return n


def read_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, _, pid, rel = parts[:4]
            if int(rel) > 0:
                qrels.setdefault(qid, set()).add(pid)
    return qrels


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
