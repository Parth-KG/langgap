#!/usr/bin/env bash
# Rebuild every analysis table and figure from the released result files, in order, stopping at the first error.
#
#   bash scripts/reproduce.sh            # analysis only: needs the release (data/results/*.zip, data/results/ids/,
#                                        # data/processed/msmarco_xi/{qrels,test_queries}.tsv, miracl qrels)
#   bash scripts/reproduce.sh data       # also rebuild the test collection from the raw downloads first
#   PY=/path/to/python bash scripts/reproduce.sh
#
# The GPU/CPU runs on Kaggle (encoding, index experiments, translation scores) are not run here; REPRODUCE.md lists
# each notebook, its inputs and the output file it produced. Check the inputs first with
# `python scripts/verify_checksums.py`.
set -euo pipefail
PY="${PY:-python}"
R=data/results
cd "$(dirname "$0")/.."

step() {
  local name="$1"; shift
  local t0=$SECONDS
  echo "== ${name}"
  "$@"
  echo "   ${name}: $((SECONDS - t0)) s"
}

need() {
  for f in "$@"; do
    [ -e "$f" ] || { echo "missing input: $f (see REPRODUCE.md)" >&2; exit 1; }
  done
}

if [ "${1:-}" = "data" ]; then
  # raw downloads -> test collection (about 2.6 GB of downloads; hours on a laptop)
  step "data: build, select, bm25, tiers, miracl, report" $PY -m langgap.data all --skip download
  step "ids: passage order of every vector set" $PY -c \
       "from pathlib import Path; from langgap.analysis.score import export_ids; export_ids(Path('data/processed'), Path('$R/ids'))"
  if [ -f data/raw/msmarco_v21/validation-00000-of-00001.parquet ]; then
    step "provenance: MS MARCO v2.1 dev split" $PY -m langgap.data.provenance split \
         --v21 data/raw/msmarco_v21/validation-00000-of-00001.parquet
  fi
  if [ -f data/raw/indicmsmarco/validation-00000-of-00001.parquet ]; then
    step "provenance: IndicMSMARCO join" $PY -m langgap.data.provenance indicmsmarco --ims data/raw/indicmsmarco \
         --v11 data/raw/indicmsmarco/validation-00000-of-00001.parquet
  fi
fi

need data/processed/msmarco_xi/qrels.tsv data/processed/msmarco_xi/test_queries.tsv \
     data/processed/miracl/hi/qrels.tsv data/processed/miracl/bn/qrels.tsv data/processed/miracl/te/qrels.tsv \
     $R/ids $R/run1.zip $R/run2.zip $R/run3.zip $R/trunc_1.zip $R/trunc_2.zip $R/score_2.zip \
     $R/followup.zip $R/batch4_a.zip $R/batch4_b.zip $R/qe.zip $R/shared.zip

# main runs (RQ1-RQ4)
step "score: main runs" $PY -m langgap.analysis.score --runs $R/run1.zip $R/run2.zip $R/run3.zip --ids $R/ids --out $R
step "stats: loss, gap, matched recall" $PY -m langgap.analysis.stats --results $R
step "rq: RQ2-RQ4, rule, figures" $PY -m langgap.analysis.rq --results $R
step "conditional: headroom, drop-out, pooled (M1)" $PY -m langgap.analysis.conditional --results $R
# robustness and mechanism (batch 3)
step "score: truncation reruns" $PY -m langgap.analysis.score --runs $R/trunc_1.zip $R/trunc_2.zip --ids $R/ids \
     --out $R/trunc
step "truncation check" $PY -m langgap.analysis.truncation_check --results $R
step "proxies: label-free measures" $PY -m langgap.analysis.proxies --scores $R/score_2.zip --results $R
step "margins" $PY -m langgap.analysis.margins --results $R
# batch 2: centred binary codes, search effort, build variance, latency
step "score: follow-up runs" $PY -m langgap.analysis.score --runs $R/followup.zip --ids $R/ids --out $R/followup
step "follow-up analysis" $PY -m langgap.analysis.followup --results $R --zip $R/followup.zip
# batch 4: two more encoders, two more languages
step "batch 4: passage order of as/or" $PY -m langgap.analysis.batch4 ids --zips $R/batch4_a.zip $R/batch4_b.zip \
     --ids $R/ids
step "score: batch 4" $PY -m langgap.analysis.score --runs $R/batch4_a.zip $R/batch4_b.zip --ids $R/ids --out $R/batch4
step "batch 4 analysis (H1-H3)" $PY -m langgap.analysis.batch4 analyse --results $R --zips $R/batch4_a.zip $R/batch4_b.zip
# batch 5a: translation quality
step "unpack translation scores" $PY -c "import zipfile; z = zipfile.ZipFile('$R/qe.zip'); z.extractall('$R', [n for n in z.namelist() if n.startswith('qe/')])"
step "translation (H5a, H5a-K, H5b)" $PY -m langgap.analysis.translation --results $R --qe $R/qe \
     --qrels data/processed/msmarco_xi/qrels.tsv
# batch 6: shared-index codecs
step "score: shared-codec runs" $PY -m langgap.analysis.score --runs $R/shared.zip --ids $R/ids --out $R/shared
step "shared codec (H6a, H6b)" $PY -m langgap.analysis.shared_codec --results $R --per-query $R/shared/per_query.parquet
# evidence table for the recommender app (app/recommender_app.py)
step "recommender evidence" $PY -m app.build_evidence --results $R
# the figures shown in README.md, copied to the tracked figures/ folder
step "README figures" mkdir -p figures
for f in joint_gap_bge-m3_950k memory_vs_loss_950k; do cp "$R/figures/$f.png" "figures/$f.png"; done
echo "all analyses rebuilt under $R/; README figures in figures/"
