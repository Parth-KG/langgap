"""Build every index/codec for each unit and save top-100 results, timings and sizes.

Self-contained (numpy + faiss only) so it can run on Kaggle from a single notebook cell.
Metrics are *not* computed here: the saved top-100 lists are scored locally against the
qrels, which keeps this step simple and lets the analysis change without re-running it.

Unit = (model, collection, source tier, language). Each unit's vectors are loaded once;
smaller corpus tiers are row subsets of the full one. For every tier we save, under
``{out}/{model}/{collection}/{tier}/{lang}/``:

    {config}.npy        int32 [n_queries, 100]  row numbers into the source unit's ids.txt
    {config}.json       build/search timings, index size, parameters
    unit.json           environment (CPU model, versions), query order, sizes

Exact float32 search (``flat_f32``) is the ground truth for ANN recall. All configs of
one tier run in the same session, so their timings are comparable with each other.
"""
from __future__ import annotations

import glob
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

K = 100
SEED = 13
HNSW_M, HNSW_EFC = 32, 100
EF_GRID = [128, 256, 512]            # efSearch < k is raised to k by faiss, so start at 128
NPROBE_GRID = [8, 16, 32, 64, 128]
RR_FACTOR = 10                       # rerank depth = 10 x k

UNITS = {
    **{f"bge_{l}": [("bge-m3", "msmarco", "full", l, ["100k", "300k", "full"])]
       for l in ["en", "hi", "bn", "ta", "te", "ur"]},
    "e5": [("e5-base", "msmarco", "300k", l, ["300k"]) for l in ["en", "hi", "bn", "ta", "te", "ur"]],
    "miracl": [("bge-m3", "miracl", "full", l, ["full"]) for l in ["hi", "bn", "te"]],
    "smoke": [("bge-m3", "msmarco", "full", "en", ["100k"])],
}


# ------------------------------------------------------------------ helpers
def _faiss():
    import faiss
    return faiss


def find_unit(inputs: list[str], model, coll, tier, lang) -> Path:
    pat = f"**/emb/{model}/{coll}/{tier}/{lang}/ids.txt"
    for root in inputs:
        hits = glob.glob(os.path.join(root, pat), recursive=True)
        if hits:
            return Path(hits[0]).parent
    raise FileNotFoundError(f"no input contains emb/{model}/{coll}/{tier}/{lang}; attach the right notebook output")


def find_tier_list(inputs: list[str], name: str) -> Path:
    for root in inputs:
        hits = glob.glob(os.path.join(root, f"**/msmarco/tiers/{name}.txt"), recursive=True)
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"tier list {name}.txt not found; attach the langgap-data dataset")


def load_vectors(d: Path) -> np.ndarray:
    shards = sorted(d.glob("p_*.npy"))
    n = sum(np.load(s, mmap_mode="r").shape[0] for s in shards)
    dim = np.load(shards[0], mmap_mode="r").shape[1]
    x = np.empty((n, dim), dtype=np.float32)
    i = 0
    for s in shards:
        a = np.load(s)
        x[i:i + len(a)] = a
        i += len(a)
    return x


def env_info() -> dict:
    faiss = _faiss()
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    mem = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                mem = int(line.split()[1]) // 1024
    except OSError:
        pass
    return {"faiss": faiss.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "cpu": cpu, "threads": os.cpu_count(), "ram_mb": mem}


def index_bytes(index, tmp: Path) -> int:
    faiss = _faiss()
    path = tmp / "_size.index"
    if isinstance(index, faiss.IndexBinary):
        faiss.write_index_binary(index, str(path))
    else:
        faiss.write_index(index, str(path))
    n = path.stat().st_size
    path.unlink()
    return n


def timed_search(search_fn, xq: np.ndarray, lat_idx: np.ndarray, threads: int) -> tuple[np.ndarray, dict]:
    """Batch search (all threads) for results + throughput, then single-thread latency on ``lat_idx``."""
    faiss = _faiss()
    faiss.omp_set_num_threads(threads)
    t = time.perf_counter()
    I = search_fn(xq)
    batch = time.perf_counter() - t
    faiss.omp_set_num_threads(1)
    lats = []
    for i in lat_idx:
        t = time.perf_counter()
        search_fn(xq[i:i + 1])
        lats.append((time.perf_counter() - t) * 1000)
    faiss.omp_set_num_threads(threads)
    lats = np.array(lats) if lats else np.array([np.nan])
    return I, {"batch_s": batch, "qps_batch": len(xq) / batch, "lat_ms_median": float(np.median(lats)),
               "lat_ms_p95": float(np.percentile(lats, 95)), "lat_n": int(len(lat_idx))}


# ------------------------------------------------------------------ configs
def flat_configs(d: int):
    """(name, builder) for indexes that scan every code (no graph, no clustering)."""
    faiss = _faiss()
    IP, SQ = faiss.METRIC_INNER_PRODUCT, faiss.ScalarQuantizer
    m8, m16 = d // 8, d // 16
    cfgs = [
        ("flat_f32", lambda: faiss.IndexFlatIP(d)),
        ("flat_fp16", lambda: faiss.IndexScalarQuantizer(d, SQ.QT_fp16, IP)),
        ("flat_sq8", lambda: faiss.IndexScalarQuantizer(d, SQ.QT_8bit, IP)),
        ("flat_sq4", lambda: faiss.IndexScalarQuantizer(d, SQ.QT_4bit, IP)),
        (f"flat_pq{m8}", lambda: faiss.IndexPQ(d, m8, 8, IP)),
        (f"flat_pq{m16}", lambda: faiss.IndexPQ(d, m16, 8, IP)),
        (f"flat_pq{m16}_rr{RR_FACTOR}", lambda: faiss.IndexRefine(faiss.IndexPQ(d, m16, 8, IP),
                                                                  faiss.IndexScalarQuantizer(d, SQ.QT_fp16, IP))),
        ("flat_rabitq1", lambda: faiss.IndexRaBitQ(d, IP)),
        (f"flat_rabitq1_rr{RR_FACTOR}", lambda: faiss.IndexRefine(faiss.IndexRaBitQ(d, IP),
                                                                  faiss.IndexScalarQuantizer(d, SQ.QT_fp16, IP))),
        ("flat_rabitq4", lambda: faiss.IndexRaBitQ(d, IP, 4)),
    ]
    return cfgs


def add_chunked(index, x: np.ndarray, bs: int = 8192) -> None:
    """Add in chunks: PQ encoding with >=16 dims per sub-vector allocates n x 256 x M floats at once
    (6.5 GB for 100k x 1024 with M=64), so large single adds run out of memory."""
    for s in range(0, len(x), bs):
        index.add(x[s:s + bs])


def train_sample(x: np.ndarray, n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    if len(x) <= n:
        return x
    return x[np.sort(rng.choice(len(x), n, replace=False))]


def nlist_for(n: int) -> int:
    return int(min(4096, max(64, 2 ** round(np.log2(4 * np.sqrt(n))))))


# ------------------------------------------------------------------ one tier
def run_tier(x: np.ndarray, rows: np.ndarray, xq: np.ndarray, out: Path, tmp: Path, threads: int,
             lat_flat: int, lat_ann: int, only: set[str] | None = None, log=print):
    """x: vectors of this tier (row-subset already applied); rows: their row numbers in the source unit."""
    faiss = _faiss()
    out.mkdir(parents=True, exist_ok=True)
    n, d = x.shape
    nq = len(xq)
    lat_f = np.arange(min(lat_flat, nq))
    lat_a = np.arange(min(lat_ann, nq))
    rows = rows.astype(np.int32)

    def done(name):
        return (out / f"{name}.json").exists()

    def save(name, I, meta):
        I = np.where(I >= 0, rows[np.clip(I, 0, n - 1)], -1).astype(np.int32)
        np.save(out / f"{name}.tmp.npy", I)
        os.replace(out / f"{name}.tmp.npy", out / f"{name}.npy")
        meta.update(name=name, n=n, d=d, nq=nq, k=K)
        tmpj = out / f"{name}.json.tmp"
        tmpj.write_text(json.dumps(meta, indent=1))
        os.replace(tmpj, out / f"{name}.json")
        log(f"  {name:22s} build {meta.get('build_s', 0):7.1f}s  batch {meta['batch_s']:7.2f}s  "
            f"lat {meta['lat_ms_median']:8.2f}ms  size {meta.get('index_bytes', 0) / 2**20:8.1f}MB")

    def want(name):
        return (only is None or any(name.startswith(o) for o in only)) and not done(name)

    sample = train_sample(x, 100_000)

    # ---- flat scans
    for name, make in flat_configs(d):
        if not want(name):
            continue
        t = time.perf_counter()
        idx = make()
        idx.train(sample)
        add_chunked(idx, x)
        build = time.perf_counter() - t
        params = faiss.IndexRefineSearchParameters(k_factor=RR_FACTOR) if "_rr" in name else None
        fn = (lambda q, idx=idx, p=params: idx.search(q, K, params=p)[1]) if params else (lambda q, idx=idx: idx.search(q, K)[1])
        I, meta = timed_search(fn, xq, lat_f, threads)
        meta.update(build_s=build, index_bytes=index_bytes(idx, tmp), family="flat")
        save(name, I, meta)
        del idx

    # ---- binary sign codes (+ rerank on fp16)
    if want("flat_bin") or want(f"flat_bin_rr{RR_FACTOR}"):
        t = time.perf_counter()
        codes = np.packbits(x > 0, axis=1)
        bidx = faiss.IndexBinaryFlat(d)
        add_chunked(bidx, codes)
        build = time.perf_counter() - t
        qcodes = np.packbits(xq > 0, axis=1)
        bsize = index_bytes(bidx, tmp)

        def bsearch(q, k=K):
            return bidx.search(np.packbits(q > 0, axis=1), k)[1]

        if want("flat_bin"):
            I, meta = timed_search(bsearch, xq, lat_f, threads)
            meta.update(build_s=build, index_bytes=bsize, family="flat")
            save("flat_bin", I, meta)
        if want(f"flat_bin_rr{RR_FACTOR}"):
            x16 = x.astype(np.float16)

            def bsearch_rr(q):
                cand = bsearch(q, K * RR_FACTOR)
                res = np.empty((len(q), K), dtype=np.int64)
                for s in range(0, len(q), 64):
                    c = cand[s:s + 64]
                    g = x16[np.clip(c, 0, n - 1)].astype(np.float32)          # [b, k', d]
                    sc = np.matmul(g, q[s:s + 64, :, None])[..., 0]            # exact IP on fp16 vectors
                    sc[c < 0] = -np.inf
                    top = np.argsort(-sc, axis=1)[:, :K]
                    res[s:s + 64] = np.take_along_axis(c, top, axis=1)
                return res

            I, meta = timed_search(bsearch_rr, xq, lat_f, threads)
            meta.update(build_s=build, index_bytes=bsize + n * d * 2, family="flat", note="binary codes + fp16 rerank store")
            save(f"flat_bin_rr{RR_FACTOR}", I, meta)
            del x16
        del bidx, codes, qcodes

    # ---- HNSW
    IP, SQ = faiss.METRIC_INNER_PRODUCT, faiss.ScalarQuantizer
    for base, make in [("hnsw32_f32", lambda: faiss.IndexHNSWFlat(d, HNSW_M, IP)),
                       ("hnsw32_sq8", lambda: faiss.IndexHNSWSQ(d, SQ.QT_8bit, HNSW_M, IP))]:
        names = [f"{base}_ef{ef}" for ef in EF_GRID]
        if not any(want(nm) for nm in names):
            continue
        t = time.perf_counter()
        idx = make()
        idx.hnsw.efConstruction = HNSW_EFC
        idx.train(sample)
        add_chunked(idx, x)
        build = time.perf_counter() - t
        size = index_bytes(idx, tmp)
        for ef, nm in zip(EF_GRID, names):
            if not want(nm):
                continue
            p = faiss.SearchParametersHNSW(efSearch=ef)
            I, meta = timed_search(lambda q, idx=idx, p=p: idx.search(q, K, params=p)[1], xq, lat_a, threads)
            meta.update(build_s=build, index_bytes=size, family="hnsw", efSearch=ef, M=HNSW_M, efConstruction=HNSW_EFC)
            save(nm, I, meta)
        del idx

    # ---- IVF (one spherical k-means shared by all IVF variants)
    nlist = nlist_for(n)
    ivf_specs = [("ivf_f32", lambda q: faiss.IndexIVFFlat(q, d, nlist, IP)),
                 ("ivf_sq8", lambda q: faiss.IndexIVFScalarQuantizer(q, d, nlist, SQ.QT_8bit, IP)),
                 (f"ivf_pq{d // 16}", lambda q: faiss.IndexIVFPQ(q, d, nlist, d // 16, 8, IP))]
    todo = [(b, mk) for b, mk in ivf_specs if any(want(f"{b}_np{p}") for p in NPROBE_GRID)]
    if todo:
        t = time.perf_counter()
        km = faiss.Kmeans(d, nlist, niter=20, spherical=True, seed=SEED, max_points_per_centroid=32)
        km.train(train_sample(x, 32 * nlist))
        km_s = time.perf_counter() - t
        for base, make in todo:
            t = time.perf_counter()
            quant = faiss.IndexFlatIP(d)
            quant.add(km.centroids)
            idx = make(quant)
            idx.train(sample)  # coarse quantizer is already full, so only the codec trains
            add_chunked(idx, x)
            build = km_s + time.perf_counter() - t
            size = index_bytes(idx, tmp)
            for p in NPROBE_GRID:
                nm = f"{base}_np{p}"
                if not want(nm):
                    continue
                sp = faiss.SearchParametersIVF(nprobe=p)
                I, meta = timed_search(lambda q, idx=idx, sp=sp: idx.search(q, K, params=sp)[1], xq, lat_a, threads)
                meta.update(build_s=build, kmeans_s=km_s, index_bytes=size, family="ivf", nlist=nlist, nprobe=p)
                save(nm, I, meta)
            del idx, quant


# ------------------------------------------------------------------ driver
def run(job_names: list[str], inputs: list[str], out_root: str, tmp: str = "/tmp/langgap_tmp",
        lat_flat: int = 30, lat_ann: int = 200, only: set[str] | None = None, log=print):
    faiss = _faiss()
    threads = os.cpu_count() or 4
    faiss.omp_set_num_threads(threads)
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    env = env_info()
    log(f"env: {env}")
    for job in job_names:
        for model, coll, src_tier, lang, tiers in UNITS[job]:
            src = find_unit(inputs, model, coll, src_tier, lang)
            ids = src.joinpath("ids.txt").read_text(encoding="utf-8").split()
            qids = src.joinpath("query_ids.txt").read_text(encoding="utf-8").split()
            xq = np.load(src / "queries.npy").astype(np.float32)
            log(f"== {model}/{coll}/{lang}: {len(ids):,} passages, {len(qids):,} queries (from {src})")
            x_all = None
            for tier in tiers:
                out = Path(out_root) / model / coll / tier / lang
                if tier == src_tier:
                    rows = np.arange(len(ids))
                else:
                    keep = set(find_tier_list(inputs, tier).read_text(encoding="utf-8").split())
                    rows = np.array([i for i, p in enumerate(ids) if p in keep])
                    assert len(rows) == len(keep), (tier, len(rows), len(keep))
                out.mkdir(parents=True, exist_ok=True)
                if not (out / "unit.json").exists():
                    (out / "unit.json").write_text(json.dumps({
                        "model": model, "collection": coll, "tier": tier, "lang": lang, "source_tier": src_tier,
                        "n": int(len(rows)), "dim": int(xq.shape[1]), "query_ids": qids, "env": env}, indent=1))
                if x_all is None:
                    t = time.perf_counter()
                    x_all = load_vectors(src)
                    log(f"   loaded vectors {x_all.shape} in {time.perf_counter() - t:.0f}s")
                x = x_all if tier == src_tier else np.ascontiguousarray(x_all[rows])
                log(f"-- tier {tier}: {len(rows):,} passages")
                run_tier(x, rows, xq, out, tmp, threads, lat_flat, lat_ann, only, log)
                del x
            del x_all
    log("all done")
