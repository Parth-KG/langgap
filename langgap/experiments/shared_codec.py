"""Batch 6 runs on Kaggle CPU (review item B4): trained codecs with three training sources (notebooks/shared_codec.ipynb).

The main runs train every codec on a sample of the same language's corpus. Here each trained setting is rebuilt
with the codec trained on

    own    the language's own sample: exactly the main runs' sample (``run.train_sample``, seed 13), rerun here
           as the in-session reference
    en     English's sample (for English this is "own", so it is not rerun)
    pool   an equal share of each of the six languages' own samples (seeded), the same total size

and applied to the language's own corpus and queries. Settings (d = vector size):

    flat_sq4, flat_sq8          scalar quantizer; trains per-dimension ranges
    flat_pq{d/16}, flat_pq{d/8} product quantizer; trains the codebooks
    flat_rabitq1, flat_rabitq4  RaBitQ; trains the centre
    ivf_f32_np{32,128}          IVF-FP32; trains the k-means centroids (32 x nlist points, seed 13, spherical)
    ivf_pq{d/16}_np128          IVF-PQ; centroids and residual codebooks from the same source

plus flat_f32 (exact search, the reference). IVF result files record the vectors scanned per query
(``ndis_per_query``), because centroids trained on another language change the list sizes.

Kaggle attaches one version of ``langgap-emb-v3`` at a time (BGE-M3 en/hi/bn or ta/te/ur), so training samples are
kept in the output: ``train/{model}/{coll}/{tier}/{lang}_{codec,km}.npy`` (English's whole samples, which the
"en" source needs) and ``..._pool_{codec,km}.npy`` (every language's share of the pooled sample). They are taken
by row index from the memory-mapped shards, without loading the corpus. A setting runs once its source's samples
exist, so three chained runs cover everything (see the notebook); the samples are removed when every planned
result exists. multilingual-e5-base at 300k (all six languages in one input) runs completely in the first run.

Output under ``{out}/``: ``res/{model}/{coll}/{tier}/{lang}/{setting}__{source}.npy|.json`` and ``flat_f32``,
``unit.json``, scored by ``langgap.analysis.score`` unchanged; ``train/`` (temporary, see above).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

try:                                   # inside the notebook the runner is written to /tmp/langgap_run.py
    import langgap_run as R
except ImportError:                    # in the repository
    from langgap.experiments import run as R

K, SEED = R.K, R.SEED
SIX = ["en", "hi", "bn", "ta", "te", "ur"]
SOURCES = ("own", "en", "pool")
CODEC_N = 100_000                      # as run.py's training sample
PLAN = {("bge-m3", "msmarco", "full"): SIX, ("e5-base", "msmarco", "300k"): SIX}
BUDGET_H = 11.0
_DEADLINE = [float("inf")]


class OutOfTime(Exception):
    pass


def _faiss():
    import faiss
    return faiss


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


def settings(d: int) -> list[str]:
    m16, m8 = d // 16, d // 8
    return ["flat_sq4", "flat_sq8", f"flat_pq{m16}", f"flat_pq{m8}", "flat_rabitq1", "flat_rabitq4",
            "ivf_f32_np32", "ivf_f32_np128", f"ivf_pq{m16}_np128"]


def planned(lang: str, d: int) -> list[str]:
    return ["flat_f32"] + [f"{s}__{src}" for src in SOURCES if not (src == "en" and lang == "en") for s in settings(d)]


# ------------------------------------------------------------------ discovery and samples
def find_units(inputs: list[str]) -> dict[tuple, dict[str, Path]]:
    found: dict[tuple, dict[str, Path]] = {}
    for key in PLAN:
        model, coll, tier = key
        for root in inputs:
            for f in sorted(glob.glob(os.path.join(root, f"**/emb/{model}/{coll}/{tier}/*/ids.txt"), recursive=True)):
                d = Path(f).parent
                found.setdefault(key, {}).setdefault(d.name, d)
    return found


def sample_index(n: int, k: int) -> np.ndarray:
    """The rows ``run.train_sample`` takes (same generator, same seed)."""
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(SEED).choice(n, k, replace=False))


def gather_rows(src: Path, rows: np.ndarray) -> np.ndarray:
    """Rows of the corpus (float32), read from the memory-mapped shards in order."""
    shards = sorted(src.glob("p_*.npy"))
    out, start, j = [], 0, 0
    for s in shards:
        a = np.load(s, mmap_mode="r")
        stop = start + len(a)
        k = np.searchsorted(rows, stop, side="left")
        if k > j:
            out.append(np.asarray(a[rows[j:k] - start], dtype=np.float32))
        j, start = k, stop
    return np.concatenate(out) if out else np.empty((0, 0), np.float32)


def corpus_size(src: Path) -> tuple[int, int]:
    shards = sorted(src.glob("p_*.npy"))
    n = sum(np.load(s, mmap_mode="r").shape[0] for s in shards)
    return n, int(np.load(shards[0], mmap_mode="r").shape[1])


def pool_shares(total: int, langs=SIX) -> dict[str, int]:
    base, extra = divmod(total, len(langs))
    return {l: base + (1 if i < extra else 0) for i, l in enumerate(langs)}


def save_samples(train: Path, lang: str, src: Path, log=print) -> None:
    """Own codec and k-means samples of one language: English keeps them whole (for the "en" source); every
    language keeps its seeded share of the pooled sample."""
    n, d = corpus_size(src)
    km_n = 32 * R.nlist_for(n)
    for kind, k in (("codec", CODEC_N), ("km", km_n)):
        whole, share_f = train / f"{lang}_{kind}.npy", train / f"{lang}_pool_{kind}.npy"
        need_whole = lang == "en" and not whole.exists()
        if not need_whole and share_f.exists():
            continue
        x = gather_rows(src, sample_index(n, k))
        if need_whole:
            _atomic_npy(whole, x.astype(np.float16))           # the corpus is stored as FP16, so this is lossless
        if not share_f.exists():
            share = pool_shares(len(x))[lang]
            pick = np.sort(np.random.default_rng(SEED + SIX.index(lang)).permutation(len(x))[:share])
            _atomic_npy(share_f, x[pick].astype(np.float16))
        log(f"   samples {lang}/{kind}: {len(x):,} rows" + (" (kept whole)" if need_whole else ""))


def source_sample(train: Path, source: str, kind: str) -> np.ndarray | None:
    """Training sample of a non-own source, or None while it is not available yet."""
    if source == "en":
        f = train / f"en_{kind}.npy"
        return np.load(f).astype(np.float32) if f.exists() else None
    files = [train / f"{l}_pool_{kind}.npy" for l in SIX]
    if not all(f.exists() for f in files):
        return None
    return np.concatenate([np.load(f).astype(np.float32) for f in files])


# ------------------------------------------------------------------ one language
class Unit:
    def __init__(self, out: Path, key: tuple, lang: str, src: Path, env: dict, threads: int, log):
        self.model, self.coll, self.tier = key
        self.lang, self.src, self.env, self.threads, self.log = lang, src, env, threads, log
        self.res = out / "res" / self.model / self.coll / self.tier / lang
        self.train = out / "train" / self.model / self.coll / self.tier

    def done(self, name: str) -> bool:
        return (self.res / f"{name}.json").exists()

    def save(self, name, I, meta):
        _atomic_npy(self.res / f"{name}.npy", np.asarray(I).astype(np.int32))
        meta.update(name=name, n=self.n, d=self.d, nq=len(self.xq), k=K)
        _atomic_json(self.res / f"{name}.json", meta)
        extra = f"  scanned {meta['ndis_per_query']:,.0f}/q" if "ndis_per_query" in meta else ""
        self.log(f"  {name:26s} build {meta.get('build_s', 0):7.1f}s  batch {meta.get('batch_s', 0):6.2f}s{extra}")

    def check_time(self, what):
        if time.time() > _DEADLINE[0]:
            raise OutOfTime(what)

    def todo(self) -> dict[str, list[str]]:
        """Missing settings per source whose training samples exist now."""
        out = {}
        for src in SOURCES:
            if src == "en" and self.lang == "en":
                continue
            if src != "own" and (source_sample(self.train, src, "codec") is None):
                continue
            miss = [s for s in settings(self.dim) if not self.done(f"{s}__{src}")]
            if miss:
                out[src] = miss
        return out

    def run(self) -> None:
        qids = self.src.joinpath("query_ids.txt").read_text(encoding="utf-8").split()
        self.xq = np.load(self.src / "queries.npy").astype(np.float32)
        self.dim = int(self.xq.shape[1])
        if not (self.res / "unit.json").exists():
            ids = self.src.joinpath("ids.txt").read_text(encoding="utf-8").split()
            _atomic_json(self.res / "unit.json", {"model": self.model, "collection": self.coll, "tier": self.tier,
                                                 "lang": self.lang, "source_tier": self.tier, "n": len(ids),
                                                 "dim": self.dim, "query_ids": qids, "env": self.env,
                                                 "shared_codec": True})
        todo = self.todo()
        if not todo and self.done("flat_f32"):
            self.log(f"== {self.model}/{self.coll}/{self.tier}/{self.lang}: nothing to do now")
            return
        t = time.perf_counter()
        x = R.load_vectors(self.src)
        self.n, self.d = x.shape
        self.log(f"== {self.model}/{self.coll}/{self.tier}/{self.lang}: {self.n:,} x {self.d} (loaded in "
                 f"{time.perf_counter() - t:.0f}s); sources now: {', '.join(todo) or 'none'}")
        if not self.done("flat_f32"):
            self.flat(x, "flat_f32", None)
        for src, names in todo.items():
            if src == "own":
                codec = R.train_sample(x, CODEC_N)
                km = R.train_sample(x, 32 * R.nlist_for(self.n))
            else:
                codec, km = source_sample(self.train, src, "codec"), source_sample(self.train, src, "km")
            for s in names:
                if s.startswith("flat_"):
                    self.check_time(f"{s}__{src}")
                    self.flat(x, f"{s}__{src}", codec, src)
            ivf = [s for s in names if s.startswith("ivf_")]
            if ivf:
                self.check_time(f"ivf__{src}")
                self.ivf(x, ivf, src, codec, km)
        del x

    def flat(self, x, name, codec, src=None):
        faiss = _faiss()
        IP, SQ, d = faiss.METRIC_INNER_PRODUCT, faiss.ScalarQuantizer, self.d
        base = name.split("__")[0]
        make = {"flat_f32": lambda: faiss.IndexFlatIP(d),
                "flat_sq4": lambda: faiss.IndexScalarQuantizer(d, SQ.QT_4bit, IP),
                "flat_sq8": lambda: faiss.IndexScalarQuantizer(d, SQ.QT_8bit, IP),
                f"flat_pq{d // 16}": lambda: faiss.IndexPQ(d, d // 16, 8, IP),
                f"flat_pq{d // 8}": lambda: faiss.IndexPQ(d, d // 8, 8, IP),
                "flat_rabitq1": lambda: faiss.IndexRaBitQ(d, IP),
                "flat_rabitq4": lambda: faiss.IndexRaBitQ(d, IP, 4)}[base]
        t = time.perf_counter()
        idx = make()
        if codec is not None:
            idx.train(codec)
        R.add_chunked(idx, x)
        build = time.perf_counter() - t
        I, meta = R.timed_search(lambda q: idx.search(q, K)[1], self.xq, np.arange(0), self.threads)
        meta.update(build_s=build, family="flat", setting=base, source=src, train_n=None if codec is None else len(codec))
        self.save(name, I, meta)

    def ivf(self, x, names, src, codec, km_sample):
        faiss = _faiss()
        IP, d = faiss.METRIC_INNER_PRODUCT, self.d
        nlist = R.nlist_for(self.n)
        t = time.perf_counter()
        km = faiss.Kmeans(d, nlist, niter=20, spherical=True, seed=SEED, max_points_per_centroid=32)
        km.train(km_sample)
        km_s = time.perf_counter() - t
        groups = {}
        for s in names:
            base, np_ = s.rsplit("_np", 1)
            groups.setdefault(base, []).append(int(np_))
        for base, probes in groups.items():
            t = time.perf_counter()
            quant = faiss.IndexFlatIP(d)
            quant.add(km.centroids)
            idx = (faiss.IndexIVFFlat(quant, d, nlist, IP) if base == "ivf_f32"
                   else faiss.IndexIVFPQ(quant, d, nlist, d // 16, 8, IP))
            idx.train(codec)                  # the coarse quantizer is full, so only the codec (if any) trains
            R.add_chunked(idx, x)
            build = km_s + time.perf_counter() - t
            sizes = np.array([idx.invlists.list_size(i) for i in range(nlist)])
            for p in probes:
                sp = faiss.SearchParametersIVF(nprobe=p)
                faiss.cvar.indexIVF_stats.reset()
                I, meta = R.timed_search(lambda q, sp=sp: idx.search(q, K, params=sp)[1], self.xq, np.arange(0), self.threads)
                ndis = faiss.cvar.indexIVF_stats.ndis / len(self.xq)
                meta.update(build_s=build, kmeans_s=km_s, family="ivf", nlist=nlist, nprobe=p, setting=f"{base}_np{p}",
                            source=src, train_n=len(codec), km_train_n=len(km_sample), ndis_per_query=float(ndis),
                            list_size_max=int(sizes.max()), list_size_cv=float(sizes.std() / max(sizes.mean(), 1e-9)),
                            empty_lists=int((sizes == 0).sum()))
                self.save(f"{base}_np{p}__{src}", I, meta)
            del idx, quant


# ------------------------------------------------------------------ driver
def waiting(out: Path) -> list[str]:
    """PLAN languages whose planned results are not all there yet (the vector size is read from unit.json)."""
    left = []
    for key, langs in PLAN.items():
        for lang in langs:
            res = out / "res" / Path(*key) / lang
            u = res / "unit.json"
            if not u.exists() or not all((res / f"{n}.json").exists()
                                         for n in planned(lang, int(json.loads(u.read_text())["dim"]))):
                left.append(f"{'/'.join(key)}/{lang}")
    return left


def run(inputs: list[str], out_root: str, langs: list[str] | None = None, budget_h: float = BUDGET_H,
        cleanup: bool = True, log=print) -> dict:
    faiss = _faiss()
    _DEADLINE[0] = time.time() + budget_h * 3600
    out = Path(out_root)
    threads = os.cpu_count() or 4
    faiss.omp_set_num_threads(threads)
    env = R.env_info()
    env["session"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    log(f"env: {env}")
    found = find_units(inputs)
    if not found:
        raise FileNotFoundError("no vector sets attached (expected emb/bge-m3/msmarco/full/* or emb/e5-base/msmarco/300k/*)")
    for key, units in found.items():
        log(f"vector sets: {'/'.join(key)}: {', '.join(sorted(units))}")
    # samples first, for every attached language, so the "en" and "pool" sources are ready before any run
    for key, units in found.items():
        train = out / "train" / Path(*key)
        for lang in [l for l in PLAN[key] if l in units]:
            save_samples(train, lang, units[lang], log)
    summary = {}
    for key, units in found.items():
        for lang in PLAN[key]:
            if lang not in units or (langs is not None and lang not in langs):
                continue
            u = Unit(out, key, lang, units[lang], env, threads, log)
            try:
                u.run()
            except OutOfTime as e:
                log(f"time budget of {budget_h:g} h reached before {e} ({'/'.join(key)}/{lang}); stopping cleanly. "
                    "Everything finished so far is saved: attach this output as an input and run again to continue.")
                summary["stopped_early"] = True
                return summary
            summary[f"{'/'.join(key)}/{lang}"] = len([p for p in u.res.glob("*.json") if p.name != "unit.json"])
    left = waiting(out)
    summary["waiting"] = left
    if cleanup and not left and (out / "train").exists():
        shutil.rmtree(out / "train")
        log("every planned result exists: training samples removed from the output")
    log("waiting for another session: " + (", ".join(left) if left else "nothing; all done"))
    return summary
