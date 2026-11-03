# langgap: does vector compression treat all languages equally?

A controlled measurement of how much retrieval quality vector compression and approximate search cost in five
Indian languages compared with English, on the same queries and the same passages.

## Overview

**Problem.** Dense retrieval systems compress their embeddings (scalar and product quantization, binary codes,
RaBitQ) and search them approximately (HNSW, IVF) to save memory and time. Compression settings are usually chosen
and validated on English. If a setting that is safe for English loses more in other languages, a multilingual system
tuned on English is quietly worse for its non-English users.

**Approach.** MSMARCO-XI is MS MARCO v2.1 dev machine-translated into Indian languages, so every query and passage
exists in every language with the same relevance labels. From it we build a parallel test collection: 950,627
passages per language in English, Hindi, Bengali, Tamil, Telugu and Urdu (nested 100k and 300k tiers with BM25 hard
negatives), plus Assamese and Odia at 300k, and 2,000 test queries split into half A (tuning) and half B
(reporting). We encode it with BGE-M3, multilingual-e5-base and -large and Qwen3-Embedding-0.6B, run 33 index and
codec settings with FAISS, and compare each setting with exact search per query. MIRACL dev (native Hindi, Bengali
and Telugu queries) is a check on translated text. Statistics are paired over queries (10,000 bootstrap resamples,
seed 13) with Holm correction. The drop-out analysis below was defined after the first results and is replicated
on the untouched half A; the later analyses (more encoders and languages, translation quality, shared codecs) were
pre-declared in the analysis code before their runs.

**What is here.** The code that builds the collection, the Kaggle notebooks that encoded it and ran the indexes,
the analysis code that turns the result files into every table and figure, and the scripts that rerun it all.

## Key results

Numbers are for BGE-M3 on the 950,627-passage corpus, reporting half B (1,000 queries), unless stated otherwise.

- **Exact search is already worse in the Indian languages**: nDCG@10 is 0.583 in English and 0.334 (Tamil) to
  0.408 (Bengali) in the Indian languages; a relevant passage reaches the exact top 10 for 84% of English queries
  and 51–60% of Indian-language queries.
- **Lossy settings drop answers more often in the Indian languages.** On queries both languages answer with exact
  search, the share whose answer falls out of the top 10 after compression (pooled over the five languages):

  | Setting | English | Indian languages | Difference [95% CI] |
  |---|---|---|---|
  | Binary codes | 4.6% | 13.1% | +8.5 points [+6.6, +10.5] |
  | PQ, 64 bytes | 8.2% | 18.6% | +10.4 [+8.0, +12.7] |
  | RaBitQ 1-bit | 2.8% | 6.8% | +4.0 [+2.6, +5.4] |
  | IVF-FP32, nprobe 128 | 6.2% | 11.8% | +5.6 [+3.7, +7.4] |
  | HNSW-FP32, efSearch 128 | 2.7% | 5.4% | +2.7 [+1.4, +4.0] |
  | Binary + FP16 re-ranking | 0.0% | 0.04% | +0.04 [0.0, +0.1] |

  Half A replicates every row. The averaged nDCG@10 loss hides this, because Indian-language queries have fewer
  answers to lose.

  ![Extra drop-out in the Indian languages, BGE-M3, 950k](figures/joint_gap_bge-m3_950k.png)

- **Some settings are safe everywhere**: FP16, 8-bit scalar quantization, RaBitQ 4-bit and RaBitQ 1-bit with
  re-ranking stay within one nDCG@10 point of exact search (one-sided 95% bound) in every language, both main
  encoders and all corpus sizes; binary codes with re-ranking do so for BGE-M3.

  ![Index memory against nDCG@10 loss, 950k](figures/memory_vs_loss_950k.png)

- **The excess holds across encoders and languages**: for multilingual-e5-large, Qwen3-Embedding-0.6B, and for
  Assamese and Odia (BGE-M3, 300k), with one failed prediction (HNSW on e5-large, from one index build per
  language).
- **It is not explained away by translation quality**: among the best-translated third of queries, scored with
  LaBSE and with CometKiwi, the excess remains for binary, PQ and RaBitQ codes; for IVF it remains under LaBSE
  but not under CometKiwi. It is about twice as large among the worst-translated third, where queries are also
  harder, so translation quality accounts for part of it.
- **Where the codec is trained matters for one encoder, not the other**: training codecs on English instead of
  each language changes BGE-M3's Indian-language drop-out by less than 2.5 points (95% upper bound), but raises
  mE5-base's by 2–14 points for PQ, RaBitQ and IVF-PQ (exploratory).

`REPRODUCE.md` lists the command and output file behind every number.

## Repository structure

```
langgap/
  data/          build the test collection: download, parallel corpora, test queries, BM25 negatives,
                 corpus tiers, MIRACL, Assamese/Odia additions, provenance checks
  embed/         encoding (run on Kaggle GPUs) and packaging of the Kaggle input dataset
  experiments/   index and codec runs (run on Kaggle): the 33-setting grid, follow-up grids, truncation reruns,
                 score-based measures, translation-quality scores, shared-index codecs
  analysis/      scoring, statistics, pre-declared tests and figures, all from the result files
  textnorm.py    passage IDs, Indic-safe tokeniser;  io.py  parquet and qrels helpers;  config.py  settings
notebooks/       the nine Kaggle notebooks that produced the result files; each embeds the code it runs
scripts/         reproduce.sh, verify_checksums.py, fetch_data.sh, and the builders of the notebooks
tests/           tests on synthetic replicas of every step
app/             recommender: suggests an index and compression setting for your encoder, languages and RAM
configs/         data.yaml: seed, languages, tier sizes, BM25 parameters
figures/         the figures shown in this README (copied here by reproduce.sh)
data/            not in git: downloads, the built collection and the result files (CHECKSUMS.txt is)
REPRODUCE.md     every Kaggle run and every analysis step, with inputs, outputs, hardware and run time
```

## Setup

Python 3.13 (tested with 3.13.18).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # about 3 minutes
```

The pins cover what the code imports for building the collection, analysis and tests; all have macOS arm64 wheels
(`faiss-cpu` needs macOS 14 or later). Encoding needs GPUs and ran on Kaggle; those notebooks install their own
packages (torch, transformers, sentence-transformers, unbabel-comet). The recommender adds Streamlit
(`app/requirements.txt`).

## Data and models

Nothing under `data/` is in git. `data/CHECKSUMS.txt` lists the SHA-256 of every file below;
`python scripts/verify_checksums.py` checks whichever of them you have.

- **Result files** (enough to rebuild every table and figure): the 11 result zips (`run1.zip` … `shared.zip`),
  the passage-order lists `ids/*.txt`, and the small collection files
  `processed/msmarco_xi/{qrels.tsv,test_queries.tsv}` and `processed/miracl/{hi,bn,te}/qrels.tsv`. Put them under
  `data/results/` and `data/processed/` at the paths listed in `data/CHECKSUMS.txt`. The release location is to be
  announced; until then they are available from the authors.
- **Raw data** (to rebuild the collection): `bash scripts/fetch_data.sh` downloads the MSMARCO-XI validation files
  (Hindi, Bengali, Tamil, Telugu, Urdu) and MIRACL dev (Hindi, Bengali, Telugu) into `data/raw/` (about 2.6 GB).
  The two provenance checks need three more files from Hugging Face (`microsoft/ms_marco` v2.1 and v1.1
  validation, `ai4bharat/IndicMSMARCO`); `REPRODUCE.md` says where they go.
- **Models** (downloaded inside the Kaggle notebooks from Hugging Face): `BAAI/bge-m3`,
  `intfloat/multilingual-e5-base`, `intfloat/multilingual-e5-large`, `Qwen/Qwen3-Embedding-0.6B`,
  `sentence-transformers/LaBSE`, and `Unbabel/wmt22-cometkiwi-da` (gated: accept its terms and add a read token as
  the Kaggle secret `HF_TOKEN`). The vectors (about 17 GB) are not released; the notebooks regenerate them.

## Reproducing the results

From the result files (about 25 minutes on 2 CPU cores):

```bash
python scripts/verify_checksums.py --only data/results
bash scripts/reproduce.sh
```

This scores every result zip and runs every analysis in order, writing tables to `data/results/` and figures to
`data/results/figures/` (the README's two to `figures/`). To first rebuild the test collection from the raw data:

```bash
bash scripts/fetch_data.sh
bash scripts/reproduce.sh data
```

The recommender reads `data/results/app/evidence.csv`, which `reproduce.sh` builds from the analysis outputs:

```bash
pip install -r app/requirements.txt
streamlit run app/recommender_app.py
```

It chooses a setting on the 1,000 tuning queries (half A) with a safety margin, checks it on the 1,000 reporting
queries (half B), and shows per language the nDCG@10 change and how often answers drop out of the top 10.

The Kaggle runs that produced the result zips (encoding on 2 × T4 GPUs; index runs on 4-thread CPUs) are listed in
`REPRODUCE.md` with each notebook's inputs and run time. Notebooks with a builder in `scripts/` are regenerated
from the repository code with `python scripts/build_<name>.py`.

## License

The code is released under the MIT License (`LICENSE`). The data are not covered by it: MSMARCO-XI and MS MARCO
are for non-commercial research use under the MS MARCO terms; MIRACL is Apache-2.0. The released result files hold
passage IDs, ranks and scores, not passage text.

Authors: Parth Krishan Goswami and Jagrit Goel (MSIT). Data: MSMARCO-XI (IndicRAGSuite, AI4Bharat), MS MARCO,
MIRACL. Encoders: BGE-M3, multilingual-e5, Qwen3-Embedding. Experiments ran on Kaggle.
