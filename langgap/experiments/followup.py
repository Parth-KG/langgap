"""Follow-up runs for the pre-submission review (notebooks/followup.ipynb, CPU).

For every attached vector set listed in ``PLAN`` it runs the tasks below, writing results in the same
format as the main experiments so that ``langgap.analysis.score`` scores them unchanged.

    exact     exact FP32 search (the reference for agreement measures, and a check against the main runs)
    geometry  per-language corpus mean, its norm, mean pairwise cosine, sign-bit balance and the
              participation ratio of the covariance (how anisotropic the vectors are)                 [M3, B3]
    binary    sign codes of raw, centred and rotated vectors, each alone and with FP16 re-ranking of
              the binary top 1,000:                                                                  [M3, B3]
                flat_bin      raw signs (as in the main runs)
                flat_binpool  minus the pooled corpus mean of all languages of the collection
                flat_binmean  minus the language's own corpus mean (what RaBitQ does)
                flat_binmed   thresholded at each dimension's median (100k sample)
                flat_binrot   own mean removed, then a random orthogonal rotation (seed 13, shared)
                flat_binitq   own mean removed, then an ITQ rotation learned on a 100k sample (50 iterations)
              Queries get the same transform (corpus statistics, as RaBitQ does). Per query it also saves
              how many of the exact top 10 are in the binary top 10 / 100 / 1,000 (the re-rank pool).
    ivf       IVF-FP32 at nprobe 32-1,024 on one k-means (seed 13, as the main runs), IVF-8bit and
              IVF-PQ for timing, IVF-PQ + FP16 re-rank at nprobe 32/128/512                           [S3]
    ivf_seeds IVF-FP32 with k-means seeds 14 and 15 (languages in S8_LANGS)                            [S8]
    hnsw      one HNSW-FP32 build (insertion in corpus order, M 32, efConstruction 100) searched at
              efSearch 128-2,048; HNSW-8bit for timing                                           [S3, M2]
    hnsw_seeds three more HNSW-FP32 builds with shuffled insertion order (S8_LANGS)                    [S8]
    timing    latency of the key settings: batch 1 on one thread and batch 32 on all threads, over 1,000
              queries (100 for full scans, whose cost hardly depends on the query). Throughput over all
              queries on all threads is the batch_s of each result file. Full-scan codecs whose results
              already exist from the main runs are timed only, not re-saved.                            [S7]

Output under ``{out}/``:
    res/{model}/{coll}/{tier}/{lang}/{config}.npy|.json, unit.json     score like the main runs
    cand/{model}/{coll}/{tier}/{lang}/{variant}.npz                     exact-top-10 overlap at 10/100/1,000
    geom/{model}/{coll}/{tier}/{lang}.json, {lang}_mean.npy, {lang}_qmean.npy
    latency/{model}/{coll}/{tier}/{lang}/{config}.json
Every file is written atomically and skipped when it already exists, so an interrupted session resumes
where it stopped once its output is attached again.
"""
from __future__ import annotations

import glob
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

try:                                   # inside the notebook the runner is written to /tmp/langgap_run.py
    import langgap_run as R
except ImportError:                    # in the repository
    from langgap.experiments import run as R

K, SEED, RR = R.K, R.SEED, R.RR_FACTOR
NCAND = K * RR                                        # binary re-rank pool: top 1,000
EF_FINE = [128, 160, 192, 256, 384, 512, 768, 1024, 2048]
EF_SEED = [128, 256, 512]
NPROBE_FINE = [32, 128, 256, 512, 1024]
NPROBE_SEED = [32, 128, 512]
NPROBE_PQRR = [32, 128, 512]
KMEANS_SEEDS = [14, 15]
ORDER_SEEDS = [1, 2, 3]
ITQ_ITERS, STAT_SAMPLE, GEOM_SAMPLE = 50, 100_000, 10_000
TIME_N_ANN, TIME_N_FLAT, TIME_WARM, TIME_BATCH = 1000, 100, 20, 32

ALL_TASKS = ("exact", "geometry", "binary", "ivf", "ivf_seeds", "hnsw", "hnsw_seeds", "timing")
PLAN = {   # (model, collection, source tier): languages in run order, tasks, languages pooled for flat_binpool
    ("bge-m3", "msmarco", "full"): {"langs": ["en", "te", "ur", "hi", "bn", "ta"], "tasks": ALL_TASKS},
    ("e5-base", "msmarco", "300k"): {"langs": ["en", "hi", "bn", "ta", "te", "ur"], "tasks": ("exact", "geometry", "binary")},
    ("bge-m3", "miracl", "full"): {"langs": ["hi", "bn", "te"], "tasks": ("exact", "geometry", "binary")},
}
S8_LANGS = ("en", "te", "ur")
BUDGET_H = 11.0                                       # stop cleanly before Kaggle's 12-hour limit
_DEADLINE = [float("inf")]


class OutOfTime(Exception):
    pass


def _check_time(what: str) -> None:
    if time.time() > _DEADLINE[0]:
        raise OutOfTime(what)


BINARY = ["flat_bin", "flat_binpool", "flat_binmean", "flat_binmed", "flat_binrot", "flat_binitq"]


def _faiss():
    import faiss
    return faiss


def _blas1():
    """Limit BLAS to one thread (numpy re-ranking) during single-thread timing."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1)
    except ImportError:
        return nullcontext()


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _atomic_npy(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, a)
    os.replace(tmp, path)


# ------------------------------------------------------------------ discovery
def find_units(inputs: list[str]) -> dict[tuple, dict[str, Path]]:
    """{(model, coll, tier): {lang: dir}} for every PLAN vector set attached (first hit wins)."""
    found: dict[tuple, dict[str, Path]] = {}
    for key in PLAN:
        model, coll, tier = key
        for root in inputs:
            for f in sorted(glob.glob(os.path.join(root, f"**/emb/{model}/{coll}/{tier}/*/ids.txt"), recursive=True)):
                d = Path(f).parent
                found.setdefault(key, {}).setdefault(d.name, d)
    return found


def stream_mean(d: Path) -> tuple[np.ndarray, int]:
    s, n = None, 0
    for f in sorted(d.glob("p_*.npy")):
        a = np.load(f).astype(np.float64)
        s = a.sum(0) if s is None else s + a.sum(0)
        n += len(a)
    return s / n, n


# ------------------------------------------------------------------ helpers
def random_rotation(d: int, seed: int = SEED) -> np.ndarray:
    g = np.random.default_rng(seed).standard_normal((d, d))
    q, r = np.linalg.qr(g)
    return (q * np.sign(np.diag(r))).astype(np.float32)


def itq_rotation(v: np.ndarray, iters: int = ITQ_ITERS, seed: int = SEED) -> np.ndarray:
    """Orthogonal R minimising ||sign(VR) - VR|| (Gong & Lazebnik's ITQ, without PCA: d bits for d dims)."""
    r = random_rotation(v.shape[1], seed)
    v = np.ascontiguousarray(v, dtype=np.float32)
    for _ in range(iters):
        b = np.sign(v @ r)
        b[b == 0] = 1
        u, _, wt = np.linalg.svd((v.T @ b).astype(np.float64))      # d x d: cheap in float64
        r = (u @ wt).astype(np.float32)
    return r


def sign_codes(x: np.ndarray, shift: np.ndarray | None, rot: np.ndarray | None, bs: int = 65536) -> np.ndarray:
    out = np.empty((len(x), (x.shape[1] + 7) // 8), dtype=np.uint8)
    for s in range(0, len(x), bs):
        a = x[s:s + bs]
        if shift is not None:
            a = a - shift
        if rot is not None:
            a = a @ rot
        out[s:s + bs] = np.packbits(a > 0, axis=1)
    return out


def rerank(cand: np.ndarray, q: np.ndarray, x16: np.ndarray, k: int = K) -> np.ndarray:
    n = len(x16)
    res = np.empty((len(q), k), dtype=np.int64)
    for s in range(0, len(q), 64):
        c = cand[s:s + 64]
        g = x16[np.clip(c, 0, n - 1)].astype(np.float32)
        sc = np.matmul(g, q[s:s + 64, :, None])[..., 0]
        sc[c < 0] = -np.inf
        top = np.argsort(-sc, axis=1)[:, :k]
        res[s:s + 64] = np.take_along_axis(c, top, axis=1)
    return res


def overlap(I: np.ndarray, E10: np.ndarray, depth: int) -> np.ndarray:
    a = I[:, :depth]
    return np.array([len(np.intersect1d(a[i][a[i] >= 0], E10[i])) for i in range(len(a))], dtype=np.float32) / E10.shape[1]


def latency(fn, xq: np.ndarray, threads: int, n: int) -> dict:
    faiss = _faiss()
    n = min(n, len(xq))
    q = xq[:n]
    faiss.omp_set_num_threads(1)
    with _blas1():
        for i in range(min(TIME_WARM, n)):
            fn(q[i:i + 1])
        t1 = []
        for i in range(n):
            t = time.perf_counter()
            fn(q[i:i + 1])
            t1.append((time.perf_counter() - t) * 1000)
    faiss.omp_set_num_threads(threads)
    for s in range(0, min(2 * TIME_BATCH, n), TIME_BATCH):
        fn(q[s:s + TIME_BATCH])
    tb = []
    for s in range(0, n - TIME_BATCH + 1, TIME_BATCH):
        t = time.perf_counter()
        fn(q[s:s + TIME_BATCH])
        tb.append((time.perf_counter() - t) * 1000)
    t1, tb = np.array(t1), np.array(tb if tb else [np.nan])
    return {"threads": threads, "b1_n": n, "b1_ms_p50": float(np.median(t1)), "b1_ms_p95": float(np.percentile(t1, 95)),
            "b1_ms_p99": float(np.percentile(t1, 99)), "b1_ms_mean": float(t1.mean()), "b1_qps": float(1000 / t1.mean()),
            "b32_batches": int(np.isfinite(tb).sum()), "b32_ms_p50": float(np.median(tb)), "b32_ms_p95": float(np.percentile(tb, 95)),
            "b32_ms_p99": float(np.percentile(tb, 99)), "b32_qps": float(TIME_BATCH * 1000 / np.nanmean(tb))}


# ------------------------------------------------------------------ one language
class Unit:
    def __init__(self, out: Path, key: tuple, lang: str, src: Path, tasks, pool_mean, rot, env, threads, log, tmp: Path):
        self.model, self.coll, self.tier = key
        self.lang, self.src, self.tasks, self.log = lang, src, set(tasks), log
        self.pool_mean, self.rot, self.env, self.threads = pool_mean, rot, env, threads
        rel = Path(self.model) / self.coll / self.tier / lang
        self.res, self.cand = out / "res" / rel, out / "cand" / rel
        self.lat, self.geom = out / "latency" / rel, out / "geom" / self.model / self.coll / self.tier
        self.tmp = tmp
        self.s8 = lang in S8_LANGS

    # -- bookkeeping
    def done(self, name):
        return (self.res / f"{name}.json").exists()

    def timed(self, name):
        return (self.lat / f"{name}.json").exists()

    def save(self, name, I, meta, order=None):
        I = np.asarray(I)
        if order is not None:
            I = np.where(I >= 0, order[np.clip(I, 0, len(order) - 1)], -1)
        _atomic_npy(self.res / f"{name}.npy", I.astype(np.int32))
        meta.update(name=name, n=self.n, d=self.d, nq=len(self.xq), k=K)
        _atomic_json(self.res / f"{name}.json", meta)
        self.log(f"  {name:28s} build {meta.get('build_s', 0):7.1f}s  batch {meta.get('batch_s', 0):6.2f}s")

    def time_it(self, name, fn, n, size=None, extra=None):
        if "timing" not in self.tasks or self.timed(name):
            return
        r = latency(fn, self.xq, self.threads, n)
        r.update(config=name, index_bytes=size, cpu=self.env.get("cpu"), faiss=self.env.get("faiss"),
                 session=self.env.get("session"), **(extra or {}))
        _atomic_json(self.lat / f"{name}.json", r)
        self.log(f"  timing {name:21s} b1 p50 {r['b1_ms_p50']:8.2f}ms p99 {r['b1_ms_p99']:8.2f}ms  b32 qps {r['b32_qps']:8.0f}")

    def search_save(self, name, fn, extra, order=None):
        I, meta = R.timed_search(fn, self.xq, np.arange(0), self.threads)
        meta.update(extra)
        self.save(name, I, meta, order)
        return I

    # -- driver
    def run(self):
        faiss = _faiss()
        ids = self.src.joinpath("ids.txt").read_text(encoding="utf-8").split()
        qids = self.src.joinpath("query_ids.txt").read_text(encoding="utf-8").split()
        self.xq = np.load(self.src / "queries.npy").astype(np.float32)
        self.dim = int(self.xq.shape[1])
        if not (self.res / "unit.json").exists():
            _atomic_json(self.res / "unit.json", {"model": self.model, "collection": self.coll, "tier": self.tier,
                                                 "lang": self.lang, "source_tier": self.tier, "n": len(ids),
                                                 "dim": int(self.xq.shape[1]), "query_ids": qids, "env": self.env,
                                                 "followup": True})
        if self.complete():
            self.log(f"== {self.model}/{self.coll}/{self.tier}/{self.lang}: complete, skipped")
            return
        t = time.perf_counter()
        self.x = R.load_vectors(self.src)
        self.n, self.d = self.x.shape
        self.log(f"== {self.model}/{self.coll}/{self.tier}/{self.lang}: {self.n:,} x {self.d}, {len(qids):,} queries "
                 f"(loaded in {time.perf_counter() - t:.0f}s)")
        self.sample = R.train_sample(self.x, STAT_SAMPLE)
        _check_time("exact search")
        self.E10 = self.exact()[:, :10]
        if "geometry" in self.tasks:
            self.geometry()
        if "timing" in self.tasks:
            _check_time("full-scan timing")
            self.flat_timing()
        if "binary" in self.tasks:
            self.binary()
        if {"ivf", "ivf_seeds"} & self.tasks:
            self.ivf()
        if {"hnsw", "hnsw_seeds"} & self.tasks:
            self.hnsw()
        del self.x, self.sample
        faiss.omp_set_num_threads(self.threads)

    def complete(self) -> bool:
        need = ["flat_f32"]
        if "binary" in self.tasks:
            need += [b + s for b in BINARY for s in ("", f"_rr{RR}") if b != "flat_binpool" or self.pool_mean is not None]
        if "ivf" in self.tasks:
            need += [f"ivf_f32_np{p}" for p in NPROBE_FINE] + [f"ivf_pq{self.dim // 16}_rr{RR}_np{p}" for p in NPROBE_PQRR]
        if "ivf_seeds" in self.tasks and self.s8:
            need += [f"ivf_f32_seed{s}_np{p}" for s in KMEANS_SEEDS for p in NPROBE_SEED]
        if "hnsw" in self.tasks:
            need += [f"hnsw32_f32_ef{e}" for e in EF_FINE]
        if "hnsw_seeds" in self.tasks and self.s8:
            need += [f"hnsw32_f32_order{s}_ef{e}" for s in ORDER_SEEDS for e in EF_SEED]
        ok = all(self.done(c) for c in need)
        if "geometry" in self.tasks:
            ok &= (self.geom / f"{self.lang}.json").exists()
        if "timing" in self.tasks:
            ok &= (self.lat / "hnsw32_sq8_ef512.json").exists()
        return ok

    # -- exact search
    def exact(self) -> np.ndarray:
        faiss = _faiss()
        if self.done("flat_f32") and ("timing" not in self.tasks or self.timed("flat_f32")):
            return np.load(self.res / "flat_f32.npy").astype(np.int64)
        t = time.perf_counter()
        idx = faiss.IndexFlatIP(self.d)
        R.add_chunked(idx, self.x)
        build = time.perf_counter() - t
        fn = lambda q: idx.search(q, K)[1]
        if self.done("flat_f32"):
            I = np.load(self.res / "flat_f32.npy").astype(np.int64)
        else:
            I = self.search_save("flat_f32", fn, {"build_s": build, "family": "flat"})
        self.time_it("flat_f32", fn, TIME_N_FLAT, self.n * self.d * 4)
        del idx
        return I

    # -- geometry
    def geometry(self):
        out = self.geom / f"{self.lang}.json"
        mu = np.load(self.geom / f"{self.lang}_mean.npy")
        if out.exists():
            return
        qmu = self.xq.mean(0)
        _atomic_npy(self.geom / f"{self.lang}_qmean.npy", qmu)
        rng = np.random.default_rng(SEED)
        s = self.x[np.sort(rng.choice(self.n, min(GEOM_SAMPLE, self.n), replace=False))].astype(np.float64)
        m = len(s)
        tot = s.sum(0)
        cos_pair = float((tot @ tot - (s * s).sum()) / (m * (m - 1)))
        p_pos = (self.sample > 0).mean(0)
        p_cen = ((self.sample - mu.astype(np.float32)) > 0).mean(0)

        def ent(p):
            p = np.clip(p, 1e-9, 1 - 1e-9)
            return float(np.mean(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))))

        c = s - s.mean(0)
        ev = np.clip(np.linalg.eigvalsh(c.T @ c / (m - 1)), 0, None)[::-1]
        g = {"model": self.model, "collection": self.coll, "tier": self.tier, "lang": self.lang, "n": self.n, "d": self.d,
             "mean_norm": float(np.linalg.norm(mu)), "mean_vec_norm_sample": float(np.linalg.norm(s.mean(0))),
             "mean_pair_cos_sample": cos_pair, "sample": m,
             "query_mean_norm": float(np.linalg.norm(qmu)),
             "cos_query_mean_corpus_mean": float(qmu @ mu / (np.linalg.norm(qmu) * np.linalg.norm(mu) + 1e-12)),
             "bits_skewed_raw": float(np.mean((p_pos < 0.4) | (p_pos > 0.6))), "bit_entropy_raw": ent(p_pos),
             "bits_skewed_centred": float(np.mean((p_cen < 0.4) | (p_cen > 0.6))), "bit_entropy_centred": ent(p_cen),
             "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()), "top_eig_share": float(ev[0] / ev.sum()),
             "top10_eig_share": float(ev[:10].sum() / ev.sum())}
        _atomic_json(out, g)
        self.log(f"  geometry: |mean| {g['mean_norm']:.3f}, mean cos {cos_pair:.3f}, skewed bits {g['bits_skewed_raw']:.2f}, "
                 f"participation ratio {g['participation_ratio']:.0f}")

    # -- full-scan codecs: timed only (their results exist from the main runs)
    def flat_timing(self):
        faiss = _faiss()
        want = [(nm, mk) for nm, mk in R.flat_configs(self.d) if nm in (
            "flat_fp16", "flat_sq8", "flat_sq4", f"flat_pq{self.d // 16}", f"flat_pq{self.d // 16}_rr{RR}",
            "flat_rabitq1", f"flat_rabitq1_rr{RR}", "flat_rabitq4")]
        for name, make in want:
            if self.timed(name):
                continue
            _check_time(name)
            t = time.perf_counter()
            idx = make()
            idx.train(self.sample)
            R.add_chunked(idx, self.x)
            build = time.perf_counter() - t
            if "_rr" in name:
                p = faiss.IndexRefineSearchParameters(k_factor=RR)
                fn = lambda q, idx=idx, p=p: idx.search(q, K, params=p)[1]
            else:
                fn = lambda q, idx=idx: idx.search(q, K)[1]
            self.time_it(name, fn, TIME_N_FLAT, R.index_bytes(idx, self.tmp), {"build_s": build})
            del idx

    # -- binary codes
    def binary(self):
        faiss = _faiss()
        mu = np.load(self.geom / f"{self.lang}_mean.npy").astype(np.float32)
        x16 = None
        for name in BINARY:
            rr = f"{name}_rr{RR}"
            if name == "flat_binpool" and self.pool_mean is None:
                continue
            need_time = name == "flat_bin" and "timing" in self.tasks and not (self.timed(name) and self.timed(rr))
            if self.done(name) and self.done(rr) and (self.cand / f"{name}.npz").exists() and not need_time:
                continue
            _check_time(name)
            t = time.perf_counter()
            shift, rot, extra = None, None, {}
            if name == "flat_binpool":
                shift = self.pool_mean
            elif name == "flat_binmean":
                shift = mu
            elif name == "flat_binmed":
                shift = np.median(self.sample, axis=0).astype(np.float32)
            elif name == "flat_binrot":
                shift, rot = mu, self.rot
            elif name == "flat_binitq":
                shift = mu
                rot = itq_rotation(self.sample - mu)
                extra["itq_iters"] = ITQ_ITERS
            codes = sign_codes(self.x, shift, rot)
            bidx = faiss.IndexBinaryFlat(self.d)
            R.add_chunked(bidx, codes)
            build = time.perf_counter() - t
            del codes
            bsize = R.index_bytes(bidx, self.tmp)

            def qcode(q, shift=shift, rot=rot):
                return sign_codes(q, shift, rot)

            def bsearch(q, k=K):
                return bidx.search(qcode(q), k)[1]

            if x16 is None:
                x16 = self.x.astype(np.float16)
            t = time.perf_counter()
            cand = bsearch(self.xq, NCAND)
            cs = time.perf_counter() - t
            meta = {"build_s": build, "index_bytes": bsize, "family": "flat", "binary_variant": name, "batch_s": cs,
                    "note": "top 100 of the top-1,000 candidate search", **extra}
            if not self.done(name):
                self.save(name, cand[:, :K], dict(meta))
            if not self.done(rr):
                t = time.perf_counter()
                I = rerank(cand, self.xq, x16)
                meta_rr = {**meta, "batch_s": cs + time.perf_counter() - t, "index_bytes": bsize + self.n * self.d * 2,
                           "note": "binary top 1,000 re-ranked on FP16 vectors"}
                self.save(rr, I, meta_rr)
            _atomic_npz(self.cand / f"{name}.npz", **{f"r10_at{k}": overlap(cand, self.E10, k) for k in (10, 100, NCAND)})
            if name == "flat_bin":
                self.time_it(name, bsearch, TIME_N_FLAT, bsize)
                self.time_it(rr, lambda q: rerank(bsearch(q, NCAND), q, x16), TIME_N_FLAT, bsize + self.n * self.d * 2)
            del bidx, cand
        del x16

    # -- IVF
    def ivf(self):
        faiss = _faiss()
        IP, SQ = faiss.METRIC_INNER_PRODUCT, faiss.ScalarQuantizer
        nlist = R.nlist_for(self.n)
        m = self.d // 16
        seeds = ([SEED] if "ivf" in self.tasks else []) + (KMEANS_SEEDS if ("ivf_seeds" in self.tasks and self.s8) else [])
        for seed in seeds:
            main = seed == SEED and "ivf" in self.tasks
            tag = "" if seed == SEED else f"_seed{seed}"
            grid = NPROBE_FINE if seed == SEED else NPROBE_SEED
            specs = [("ivf_f32" + tag, lambda q: faiss.IndexIVFFlat(q, self.d, nlist, IP), grid, [32, 128])]
            if main:
                specs += [("ivf_sq8", lambda q: faiss.IndexIVFScalarQuantizer(q, self.d, nlist, SQ.QT_8bit, IP), [32, 128], [32, 128]),
                          (f"ivf_pq{m}", lambda q: faiss.IndexIVFPQ(q, self.d, nlist, m, 8, IP), [32, 128], [32, 128]),
                          (f"ivf_pq{m}_rr{RR}", lambda q: faiss.IndexRefine(
                              faiss.IndexIVFPQ(q, self.d, nlist, m, 8, IP), faiss.IndexScalarQuantizer(self.d, SQ.QT_fp16, IP)),
                           NPROBE_PQRR, [128])]
            todo = [s for s in specs if any(not self.done(f"{s[0]}_np{p}") for p in s[2])
                    or (seed == SEED and any(not self.timed(f"{s[0]}_np{p}") for p in s[3]) and "timing" in self.tasks)]
            if not todo:
                continue
            _check_time(f"IVF seed {seed}")
            t = time.perf_counter()
            km = faiss.Kmeans(self.d, nlist, niter=20, spherical=True, seed=seed, max_points_per_centroid=32)
            km.train(R.train_sample(self.x, 32 * nlist))
            km_s = time.perf_counter() - t
            for base, make, grid, tgrid in todo:
                t = time.perf_counter()
                quant = faiss.IndexFlatIP(self.d)
                quant.add(km.centroids)
                idx = make(quant)
                idx.train(self.sample)
                R.add_chunked(idx, self.x)
                build = km_s + time.perf_counter() - t
                size = R.index_bytes(idx, self.tmp)
                for p in sorted(set(grid) | (set(tgrid) if seed == SEED else set())):
                    nm = f"{base}_np{p}"
                    if "_rr" in base:
                        sp = faiss.IndexRefineSearchParameters(k_factor=RR, base_index_params=faiss.SearchParametersIVF(nprobe=p))
                    else:
                        sp = faiss.SearchParametersIVF(nprobe=p)
                    fn = lambda q, idx=idx, sp=sp: idx.search(q, K, params=sp)[1]
                    if p in grid and not self.done(nm):
                        self.search_save(nm, fn, {"build_s": build, "kmeans_s": km_s, "index_bytes": size, "family": "ivf",
                                                  "nlist": nlist, "nprobe": p, "kmeans_seed": seed})
                    if seed == SEED and p in tgrid:
                        self.time_it(nm, fn, TIME_N_ANN, size, {"nlist": nlist, "nprobe": p})
                del idx, quant
            del km

    # -- HNSW
    def hnsw(self):
        faiss = _faiss()
        IP, SQ = faiss.METRIC_INNER_PRODUCT, faiss.ScalarQuantizer
        builds = []
        if "hnsw" in self.tasks:
            builds += [("hnsw32_f32", None, EF_FINE, lambda: faiss.IndexHNSWFlat(self.d, R.HNSW_M, IP)),
                       ("hnsw32_sq8", None, [], lambda: faiss.IndexHNSWSQ(self.d, SQ.QT_8bit, R.HNSW_M, IP))]
        if "hnsw_seeds" in self.tasks and self.s8:
            builds += [(f"hnsw32_f32_order{s}", s, EF_SEED, lambda: faiss.IndexHNSWFlat(self.d, R.HNSW_M, IP)) for s in ORDER_SEEDS]
        for base, oseed, grid, make in builds:
            tgrid = EF_SEED if oseed is None else []
            if all(self.done(f"{base}_ef{e}") for e in grid) and (
                    "timing" not in self.tasks or all(self.timed(f"{base}_ef{e}") for e in tgrid)):
                continue
            if base == "hnsw32_sq8" and "timing" not in self.tasks:
                continue
            _check_time(base)
            order = None if oseed is None else np.random.default_rng(oseed).permutation(self.n)
            t = time.perf_counter()
            idx = make()
            idx.hnsw.efConstruction = R.HNSW_EFC
            idx.train(self.sample)
            if order is None:
                R.add_chunked(idx, self.x)
            else:
                for s in range(0, self.n, 65536):
                    idx.add(np.ascontiguousarray(self.x[order[s:s + 65536]]))
            build = time.perf_counter() - t
            size = R.index_bytes(idx, self.tmp)
            for e in sorted(set(grid) | set(tgrid)):
                nm = f"{base}_ef{e}"
                p = faiss.SearchParametersHNSW(efSearch=e)
                fn = lambda q, idx=idx, p=p: idx.search(q, K, params=p)[1]
                if e in grid and not self.done(nm):
                    self.search_save(nm, fn, {"build_s": build, "index_bytes": size, "family": "hnsw", "efSearch": e,
                                              "M": R.HNSW_M, "efConstruction": R.HNSW_EFC,
                                              "insertion": "corpus order" if oseed is None else f"shuffled, seed {oseed}"},
                                     order)
                if e in tgrid:
                    self.time_it(nm, fn, TIME_N_ANN, size, {"efSearch": e})
                if base == "hnsw32_sq8" and e in tgrid and not self.done(nm):
                    self.search_save(nm, fn, {"build_s": build, "index_bytes": size, "family": "hnsw", "efSearch": e,
                                              "M": R.HNSW_M, "efConstruction": R.HNSW_EFC, "insertion": "corpus order"})
            del idx


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ------------------------------------------------------------------ cross-session timing reference
CALIB_N, CALIB_D, CALIB_Q = 200_000, 1024, 200


def calibrate(out: Path, env: dict, threads: int, log=print) -> dict:
    """Time a fixed synthetic workload (seed 13) once per session, so latencies measured in different sessions
    can be checked for hardware differences: a full FP32 scan, an HNSW search and a dense matrix product."""
    faiss = _faiss()
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((CALIB_N, CALIB_D), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x[:CALIB_Q] + 0.1 * rng.standard_normal((CALIB_Q, CALIB_D), dtype=np.float32)
    flat = faiss.IndexFlatIP(CALIB_D)
    flat.add(x)
    res = {"session": env.get("session"), "cpu": env.get("cpu"), "threads": threads, "faiss": env.get("faiss")}
    res["flat"] = latency(lambda a: flat.search(a, K)[1], q, threads, 100)
    del flat
    t = time.perf_counter()
    h = faiss.IndexHNSWFlat(CALIB_D, R.HNSW_M, faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction = R.HNSW_EFC
    h.add(x[:50_000])
    res["hnsw_build_50k_s"] = time.perf_counter() - t
    p = faiss.SearchParametersHNSW(efSearch=128)
    res["hnsw_ef128"] = latency(lambda a: h.search(a, K, params=p)[1], q, threads, CALIB_Q)
    del h
    a = rng.standard_normal((2048, 2048), dtype=np.float32)
    t = time.perf_counter()
    for _ in range(5):
        a @ a
    res["matmul_gflops"] = 5 * 2 * 2048 ** 3 / (time.perf_counter() - t) / 1e9
    _atomic_json(out / "latency" / "_calibration" / f"{env.get('session')}.json", res)
    log(f"   timing reference: flat scan b1 p50 {res['flat']['b1_ms_p50']:.2f}ms, HNSW ef128 b1 p50 "
        f"{res['hnsw_ef128']['b1_ms_p50']:.3f}ms, HNSW build (50k) {res['hnsw_build_50k_s']:.1f}s, "
        f"matmul {res['matmul_gflops']:.0f} GFLOP/s")
    return res


# ------------------------------------------------------------------ driver
def run(inputs: list[str], out_root: str, tasks=ALL_TASKS, langs: list[str] | None = None,
        tmp: str = "/tmp/langgap_followup_tmp", budget_h: float = BUDGET_H, log=print) -> dict:
    """Run every PLAN vector set found in ``inputs``. ``langs`` limits the languages (None = all attached)."""
    faiss = _faiss()
    _DEADLINE[0] = time.time() + budget_h * 3600
    out = Path(out_root)
    tmpd = Path(tmp)
    tmpd.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count() or 4
    faiss.omp_set_num_threads(threads)
    env = R.env_info()
    env["session"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    log(f"env: {env}")
    found = find_units(inputs)
    if not found:
        raise FileNotFoundError("no vector sets attached (expected emb/bge-m3/msmarco/full/*, emb/e5-base/msmarco/300k/*, "
                                "emb/bge-m3/miracl/full/*)")
    for key, units in found.items():
        log(f"vector sets: {'/'.join(key)}: {', '.join(sorted(units))}")
    summary = {}
    if "timing" in tasks and any("timing" in PLAN[k]["tasks"] for k in found):
        calibrate(out, env, threads, log)
    for key, units in found.items():
        plan = PLAN[key]
        geom = out / "geom" / Path(*key)
        geom.mkdir(parents=True, exist_ok=True)
        # per-language corpus means (streamed; cheap; carried over from earlier sessions' output), then the
        # pooled mean once every language's mean is known
        for lang, d in units.items():
            f = geom / f"{lang}_mean.npy"
            if not f.exists():
                t = time.perf_counter()
                mu, n = stream_mean(d)
                _atomic_npy(f, mu.astype(np.float32))
                log(f"   mean of {'/'.join(key)}/{lang}: |mean| {np.linalg.norm(mu):.3f} over {n:,} passages "
                    f"({time.perf_counter() - t:.0f}s)")
        missing = [l for l in plan["langs"] if not (geom / f"{l}_mean.npy").exists()]
        if missing:
            pool = None
            log(f"   {'/'.join(key)}: no corpus mean yet for {', '.join(missing)} (not attached in this or an earlier "
                "session), so flat_binpool is skipped for now; it runs in a later session once they are known")
        else:
            if not (geom / "pooled_mean.npy").exists():
                pool = np.mean([np.load(geom / f"{l}_mean.npy") for l in plan["langs"]], axis=0).astype(np.float32)
                _atomic_npy(geom / "pooled_mean.npy", pool)
            pool = np.load(geom / "pooled_mean.npy")
        d = int(np.load(next(iter(units.values())) / "queries.npy", mmap_mode="r").shape[1])
        rot = random_rotation(d)
        task_set = [t for t in plan["tasks"] if t in tasks]
        for lang in plan["langs"]:
            if lang not in units or (langs is not None and lang not in langs):
                continue
            u = Unit(out, key, lang, units[lang], task_set, pool, rot, env, threads, log, tmpd)
            try:
                u.run()
            except OutOfTime as e:
                log(f"time budget of {budget_h:g} h reached before {e} ({'/'.join(key)}/{lang}); stopping cleanly. "
                    "Everything finished so far is saved: attach this output as an input and run again to continue.")
                summary["stopped_early"] = True
                return summary
            summary[f"{'/'.join(key)}/{lang}"] = len(list(u.res.glob("*.json"))) - 1
    log("all done")
    return summary
