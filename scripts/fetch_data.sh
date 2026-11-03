#!/usr/bin/env bash
# Download the raw data with plain curl (works on macOS and Linux, no Python needed).
# Run from the repo root:   bash scripts/fetch_data.sh
# Resumable: re-running continues partial downloads and skips finished files.
# Total about 2.6 GB (MSMARCO-XI 5 x ~460 MB, MIRACL hi/bn/te ~230 MB).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
HF="https://huggingface.co/datasets"

get() {  # get <url> <dest>
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest.done" ]; then echo "have  $(basename "$dest")"; return; fi
  echo "fetch $(basename "$dest")"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$dest" "$url"
  touch "$dest.done"
}

# MSMARCO-XI validation split (hi, bn, ta, te, ur; English comes inside each file)
for p in hin ben tam tel urd; do
  get "$HF/ai4bharat/MSMARCO-XI/resolve/main/validation/${p}val.parquet" \
      "$RAW/msmarco_xi/validation/${p}val.parquet"
done

# MIRACL dev topics + qrels
for l in hi bn te; do
  b="miracl-v1.0-$l"
  get "$HF/miracl/miracl/resolve/main/$b/topics/topics.$b-dev.tsv" "$RAW/miracl/$b/topics/topics.$b-dev.tsv"
  get "$HF/miracl/miracl/resolve/main/$b/qrels/qrels.$b-dev.tsv"   "$RAW/miracl/$b/qrels/qrels.$b-dev.tsv"
done

# MIRACL corpora (shard lists checked on Hugging Face, Oct 2026)
for f in hi/docs-0 hi/docs-1 bn/docs-0 te/docs-0 te/docs-1; do
  l="${f%%/*}"; s="${f##*/}"
  get "$HF/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-$l/$s.jsonl.gz" \
      "$RAW/miracl/miracl-corpus-v1.0-$l/$s.jsonl.gz"
done

echo "All files in $RAW"
du -sh "$RAW"/* 2>/dev/null || true
