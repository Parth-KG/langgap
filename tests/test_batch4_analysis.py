"""Batch-4 analysis (langgap.analysis.batch4) on synthetic scores with known drop-out and quality ratios."""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

from langgap.analysis import batch4 as B
from langgap.analysis import conditional as C

N = 400                                  # queries; halves alternate, so 200 per half
LANGS6 = ["en", "hi", "bn", "ta", "te", "ur"]
# answered share per unit (= exact quality ratio to English, which answers every query); all distinct
A = {("bge-m3", l): a for l, a in zip(LANGS6[1:], [0.80, 0.78, 0.66, 0.76, 0.72])}
A.update({("e5-base", l): a for l, a in zip(LANGS6[1:], [0.70, 0.62, 0.50, 0.60, 0.54])})
A.update({("e5-large", l): a for l, a in zip(LANGS6[1:], [0.74, 0.68, 0.56, 0.64, 0.58])})
A.update({("qwen3-0.6b", l): a for l, a in zip(LANGS6[1:], [0.82, 0.70, 0.52, 0.46, 0.84])})
A.update({("bge-m3", "as"): 0.48, ("bge-m3", "or"): 0.44})


def drop_share(a: float) -> float:
    """Share of jointly answered queries whose answer drops out: falls as quality rises (dose-response)."""
    return 0.5 * (1 - a)


def configs(model):
    # both PQ sizes, as in the real grid (d/8 and d/16 bytes); only d/16 belongs to the family
    pq = ["flat_pq96", "flat_pq48"] if model == "e5-base" else ["flat_pq128", "flat_pq64"]
    return ["flat_f32", "flat_bin", *pq, "flat_rabitq1", "flat_bin_rr10", "hnsw32_f32_ef128", "ivf_f32_np128"]


def unit_rows(model, lang):
    a = 1.0 if lang == "en" else A[(model, lang)]
    rows = []
    for i in range(N):
        half, k = "AB"[i % 2], i // 2                       # k: position within the half, 0..199
        answered = k < round(a * 200)
        for c in configs(model):
            if c == "flat_f32":
                v = 1.0 if answered else 0.0
            elif c in ("flat_bin_rr10", "hnsw32_f32_ef128") or lang == "en":
                v = 1.0 if answered else 0.0                # no drop-out
            else:
                v = 1.0 if answered and k >= round(drop_share(a) * round(a * 200)) else 0.0
            rows.append((model, "msmarco", "300k", lang, c, f"q{i}", half, v))
    return rows


def frame(rows):
    df = pd.DataFrame(rows, columns=["model", "collection", "tier", "lang", "config", "qid", "half", "ndcg10"])
    df["mrr10"] = df.ndcg10
    df["r100"] = df.ndcg10
    df["ann_r10"] = df["ann_r100"] = 1.0
    return df


@pytest.fixture(scope="module")
def data():
    main = frame([r for m in ("bge-m3", "e5-base") for l in LANGS6 for r in unit_rows(m, l)])
    b4 = frame([r for m in ("e5-large", "qwen3-0.6b") for l in LANGS6 for r in unit_rows(m, l)]
               + [r for l in ("as", "or") for r in unit_rows("bge-m3", l)])
    return main, b4, B.panel(main, b4)


def test_panel_and_headroom(data):
    main, b4, p = data
    assert set(p.model) == set(B.ALL_MODELS) and set(p.lang) == set(B.LANGS)
    with pytest.raises(AssertionError, match="both the main and the batch-4"):
        B.panel(main, main[(main.tier == "300k")])
    h = B.headroom(p).set_index(["model", "half", "lang"])
    for (m, l), a in A.items():
        assert h.loc[(m, "B", l), "ratio_to_en"] == pytest.approx(round(a * 200) / 200)
    assert (h.xs("en", level="lang").ratio_to_en == 1).all()


def test_h1_and_h2_families(data):
    _, _, p = data
    j1, pool1 = B.h1(p)
    fam = j1[j1.in_family]
    assert set(fam.model) == set(B.NEW_MODELS)
    assert fam.groupby(["model", "half"]).size().eq(30).all()            # 6 settings x 5 languages
    assert (fam.dropout_p_holm >= fam.dropout_p - 1e-12).all()
    r = fam[(fam.model == "e5-large") & (fam.lang == "ta") & (fam.config == "flat_bin") & (fam.half == "B")].iloc[0]
    n_ans = round(0.56 * 200)
    assert r.n == n_ans and r.dropout_diff == pytest.approx(round(drop_share(0.56) * n_ans) / n_ans)
    assert fam[fam.config.isin(["flat_bin_rr10", "hnsw32_f32_ef128"])].dropout_diff.abs().max() == 0
    j2, pool2 = B.h2(p)
    fam2 = j2[j2.in_family]
    assert set(fam2.lang) == {"as", "or"} and fam2.groupby("half").size().eq(12).all()
    assert set(pool2.config) >= {"flat_bin", "flat_pq64"} and (pool2.estimand == "dropout").all()


def test_dose_response_recovers_the_built_in_relation(data):
    _, _, p = data
    head = B.headroom(p)
    j1, _ = B.h1(p)
    j2, _ = B.h2(p)
    units, d = B.dose(p, head, j1, j2)
    assert units[(units.half == "B") & (units.setting == "flat_bin")].shape[0] == 22
    assert set(units.setting) == set(B.SETTINGS)                             # PQ48 and PQ64 map to one setting
    pq = units[(units.half == "B") & (units.setting == "flat_pq")]
    assert len(pq) == 22 and set(pq.config) == {"flat_pq48", "flat_pq64"}   # d/16 only, never d/8
    r = d[(d.half == "B") & (d.setting == "flat_bin")].iloc[0]
    assert r.spearman < -0.95 and r.sign_as_predicted and r.perm_p_two_sided < 0.01
    assert r.slope_encoder_fe < 0
    assert np.isnan(d[(d.half == "B") & (d.setting == "hnsw32_f32_ef128")].sign_as_predicted.iloc[0]) or \
        d[(d.half == "B") & (d.setting == "hnsw32_f32_ef128")].shape[0] == 1


def test_analyse_end_to_end_and_ids(data, tmp_path):
    main, b4, _ = data
    res = tmp_path / "results"
    (res / "batch4").mkdir(parents=True)
    main.to_parquet(res / "per_query.parquet")
    b4.to_parquet(res / "batch4" / "per_query.parquet")
    cfg = b4[["model", "collection", "tier", "lang", "config"]].drop_duplicates().assign(index_bytes=1)
    cfg.to_csv(res / "batch4" / "configs.csv", index=False)
    t = B.analyse(str(res), [], log=lambda s: None)
    for name in ("headroom", "h1_joint", "h2_joint", "dose", "safe", "SUMMARY"):
        assert (res / "batch4" / (f"{name}.md" if name == "SUMMARY" else f"{name}.csv")).exists()
    s = (res / "batch4" / "SUMMARY.md").read_text()
    assert "Assamese" in s and "Qwen3-0.6B" in s and "H3" in s
    assert (res / "figures" / "batch4_dose.png").exists()
    assert set(t["safe"].model) == set(B.ALL_MODELS)
    # passage-order lists come out of the result zips
    z = tmp_path / "batch4_a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("b4/ids/msmarco_300k_as.txt", "p1\np2\n")
        f.writestr("b4/res/bge-m3/msmarco/300k/as/flat_f32.json", "{}")
    out = B.copy_ids([str(z)], str(tmp_path / "ids"))
    assert [p.name for p in out] == ["msmarco_300k_as.txt"] and (tmp_path / "ids" / "msmarco_300k_as.txt").read_text() == "p1\np2\n"


def test_conditional_defaults_unchanged():
    import inspect
    assert inspect.signature(C.joint_and_rank1).parameters["langs"].default == C.INDIC
    assert inspect.signature(C.pooled).parameters["langs_pool"].default == C.INDIC
