# Reproducing the results

Three layers, each rebuildable from the one below it:

1. **Raw downloads → test collection** (`langgap.data`, a laptop; hours).
2. **Test collection → vectors → result files** (Kaggle notebooks in `kaggle/`, GPU for encoding, CPU for indexes;
   tens of hours in total). The vectors (about 17 GB) are not released; the result files are.
3. **Result files → every table and figure** (`scripts/reproduce.sh`, a laptop; about 25 minutes on 2 cores).

Every input is listed with its SHA-256 in `data/CHECKSUMS.txt`; `python scripts/verify_checksums.py` checks whatever
part of it you have. Seed 13 everywhere (test-query selection, bootstrap resamples, training samples, k-means).

## Environment

- Analysis (layers 1 and 3): Python 3.13 and `pip install -r requirements.txt` (exact versions of every package
  the code imports, except the GPU-only encoding packages that the Kaggle notebooks install themselves). Every pin
  has a macOS arm64 wheel; `faiss-cpu` needs macOS 14 or later.
- Kaggle (layer 2): Kaggle's "Latest Container Image" at the time of each run (Python 3.13.15, numpy 2.1.3, faiss-cpu
  1.15.1 installed by each notebook). Every result unit records its environment in `unit.json` (`env`: CPU model,
  threads, RAM, library versions, session); encoding and translation-score outputs record theirs in `meta.json`.
  The CometKiwi environment is pinned inside `notebooks/translation_qe.ipynb` and frozen to `qe/comet_env.txt`.

## Layer 1: the test collection

```bash
bash scripts/fetch_data.sh                    # MSMARCO-XI validation (hi, bn, ta, te, ur) and MIRACL dev (hi, bn, te)
python -m langgap.data all --skip download    # build, select, bm25, tiers, miracl, report -> data/processed/
bash scripts/reproduce.sh data                # the same, plus the passage-order lists and the provenance checks
```

Outputs: `data/processed/msmarco_xi/` (corpus and queries per language, `qrels.tsv`, `candidates.parquet`,
`test_queries.tsv`, `tiers/{100k,300k,full}.txt`), `data/processed/miracl/`, `data/results/ids/` (row order of every
vector set), `data/results/provenance/` (MS MARCO v2.1 dev split check; IndicMSMARCO join). The two provenance
checks need two extra downloads (Hugging Face `microsoft/ms_marco` `v2.1/validation-00000-of-00001.parquet` into
`data/raw/msmarco_v21/`; `ai4bharat/IndicMSMARCO` per-language files and `microsoft/ms_marco`
`v1.1/validation-00000-of-00001.parquet` into `data/raw/indicmsmarco/`).

## Layer 2: Kaggle runs → result files

Kaggle attaches only the latest version of a notebook output, so vector sets that came from different notebook
versions were attached through the dataset `langgap-emb-v3`, switched between versions with "New dataset version"
and "Check for updates". Each notebook embeds the repository modules it runs
(`%%writefile`), and tests fail if they differ (`tests/test_reproduce.py`, `test_followup.py`, `test_batch4.py`,
`test_batch5.py`, `test_shared_codec.py`).

| Result file | Notebook | Kaggle inputs | Hardware | What it holds |
|---|---|---|---|---|
| (vectors, not released) | `encode.ipynb` (versions 3, 4, 5) | `langgap-data` (built by `langgap/embed/package.py`) | 2 × T4 GPU | BGE-M3 950k × 6 languages; MIRACL hi/bn/te; mE5-base 300k × 6 |
| `run1.zip`, `run2.zip`, `run3.zip` | `experiments.ipynb` | `langgap-data` + vectors | 4-thread CPU (run 1 AMD EPYC 7B12; runs 2–3 Intel Xeon 2.20 GHz), 32 GB | 33 settings × 3 corpus sizes × 6 languages (BGE-M3), mE5-base 300k, MIRACL |
| `score_2.zip` | `score.ipynb` (2 sessions) | `langgap-data`, run zips, vectors | CPU | score-based agreement measures and exact-search score margins |
| `trunc_1.zip`, `trunc_2.zip` | `truncation.ipynb` | `langgap-data` + vectors | T4 GPU, 4-thread Xeon 2.00 GHz | passages over 512 tokens re-encoded at 8,192; 12 settings rerun |
| `followup.zip` | `followup.ipynb` (3 chained runs) | `langgap-emb-v3`, `Langgap` V5 | 4-thread Xeon 2.20 GHz, 32 GB | centred/rotated binary codes, geometry, IVF/HNSW grids, build variance, latency |
| `batch4_a.zip`, `batch4_b.zip` | `batch4_encode.ipynb` (runs `b4_a`, `b4_b`, `b4_c`), then `batch4_experiments.ipynb` (2 runs) | `langgap-data`, `langgap-extra` | 2 × T4; 4-thread Xeon 2.20 GHz | mE5-large and Qwen3-Embedding-0.6B at 300k; BGE-M3 Assamese and Odia |
| `qe.zip` | `translation_qe.ipynb` | `langgap-data`, `langgap-extra`, `batch4_encode` output; `HF_TOKEN` secret | 2 × T4 (one used) | LaBSE and CometKiwi scores of every translated test query and relevant passage |
| `shared.zip` | `shared_codec.ipynb` (3 chained runs) | `langgap-emb-v3`, `Langgap` V5 | 4-thread Xeon 2.20 GHz, 32 GB | codecs trained on own / English / pooled samples |

Notebooks with a builder script are regenerated from the repository with `python scripts/build_*.py`.

Notebooks that ran in several sessions (a session marked "resumes" also attaches the previous session's output of
the same notebook; `langgap-emb-v3` was switched between the en/hi/bn and ta/te/ur vector sets):

| Notebook | Session 1 | Session 2 | Session 3 |
|---|---|---|---|
| `encode.ipynb` | `JOB = "smoke"`, then `"bge_msmarco_a"` (Langgap V3) | `"bge_msmarco_b"` (V4) | `"bge_miracl_e5"` (V5) |
| `experiments.ipynb` | `JOB = ["bge_en", "bge_hi", "bge_bn"]`, V3 vectors | `["bge_ta", "bge_te", "bge_ur"]`, V4 | `["e5", "miracl"]`, V5 |
| `score.ipynb`, `truncation.ipynb` | `langgap-emb-v3` (ta/te/ur) + `Langgap` V5 | `langgap-emb-v3` (en/hi/bn), resumes | |
| `followup.ipynb`, `shared_codec.ipynb` | `langgap-emb-v3` (en/hi/bn) + `Langgap` V5 | `langgap-emb-v3` (ta/te/ur), resumes | `langgap-emb-v3` (en/hi/bn), resumes |
| `batch4_encode.ipynb` | `JOB = "b4_smoke"`, then `"b4_a"` | `"b4_b"`, resumes | `"b4_c"`, resumes |
| `batch4_experiments.ipynb` | `JOBS = ["bge_extra", "e5l"]` | `["qwen"]` (independent) | |

`encode.ipynb`, `truncation.ipynb`, `batch4_encode.ipynb` and `translation_qe.ipynb` ran on 2 × T4 GPUs; the others
on CPU. All need Internet on (package and model downloads); `translation_qe.ipynb` also needs the Kaggle secret
`HF_TOKEN`.

## Layer 3: result files → tables and figures

`bash scripts/reproduce.sh` runs, in order (times measured on 2 cores, 3 Nov 2026):

| Step | Command | Main outputs (under `data/results/`) | Time |
|---|---|---|---|
| 1 | `score` main runs (`run1–3.zip`) | `per_query.parquet` (1,636,437 rows), `configs.csv` | 44 s |
| 2 | `stats` | `loss.csv`, `gap.csv`, `gap_rel.csv`, `matched.csv`, `RESULTS.md` (RQ1) | 4.6 min |
| 3 | `rq` | `rq/` (RQ2 interaction, RQ3 proxies, RQ4 cost, selection rule, `RULES.md`); figures `abs_vs_rel_950k`, `memory_vs_loss_950k`, `scale_relative_loss` | 2.5 min |
| 4 | `conditional` | `conditional/` (headroom, drop-out on jointly answered queries, pooled, equivalence); figures `decomposition_*`, `joint_gap_*` | 2.6 min |
| 5 | `score` truncation reruns, `truncation_check` | `trunc/` | 46 s |
| 6 | `proxies` (`score_2.zip`) | `scores/` (score-based measures, exact-search margins) | 2.8 min |
| 7 | `margins` | `margins/`; figures `margin_demotion_bge-m3_950k`, `margin_demotion_e5-base_300k` | 32 s |
| 8 | `score` follow-up, `followup` | `followup/` (batch 2: centred binary codes, geometry, effort, build variance, latency, cost); figures `followup_*` | 2.7 min |
| 9 | `batch4 ids`, `score`, `batch4 analyse` | `batch4/` (H1–H3: mE5-large, Qwen3, Assamese, Odia); figure `batch4_dose` | 3.4 min |
| 10 | `translation` (`qe.zip`) | `translation/` (H5a, H5a-K, H5b, decision rule) | 42 s |
| 11 | `score` shared-codec runs, `shared_codec` | `shared/`, `shared_codec/` (H6a, H6b) | 1.6 min |
| 12 | `app.build_evidence` | `app/evidence.csv` (the recommender's evidence table) | 0.5 min |

## Check

Simulated fresh clone (3 Nov 2026): only the files git tracks (`git ls-files -co --exclude-standard`, 87 files),
plus the released data at the paths in `data/CHECKSUMS.txt`, a new virtual environment with
`pip install -r requirements.txt` (Python 3.13.18), then the README's commands:

- `python -m pytest -q`: 70 passed.
- `python scripts/verify_checksums.py --only data/results`: 28 ok, 0 mismatched.
- `bash scripts/reproduce.sh`: finished without error in about 23 minutes on 2 cores (Intel Xeon @ 2.10 GHz,
  8 GB RAM) and regenerated both README figures.
- **Every table is identical byte for byte** to the reported outputs: all CSV, parquet and JSON files, every
  `SUMMARY.md` and `RESULTS.md` under `data/results/` (104 files).
- **Figures redraw from the same numbers but are not pixel-identical** (5–11% of pixels differ): text and tick
  positions move by a few pixels between font and rendering library versions. Compare figures by content and
  tables by bytes.
- Not rebuilt by this step: `data/results/provenance/*.json` (they need the extra downloads; `reproduce.sh data`).
