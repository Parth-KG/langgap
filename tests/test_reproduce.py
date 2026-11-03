"""Reproducibility package: checksum verification, the driver script, and the lock file."""
from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_checksums(tmp_path):
    V = _load("verify_checksums")
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.txt").write_text("changed")
    good = hashlib.sha256(b"hello").hexdigest()
    listing = tmp_path / "CHECKSUMS.txt"
    listing.write_text(f"# comment\n{good}  a.txt\n{good}  b.txt\n{good}  c.txt\n")
    lines = []
    c = V.verify(listing, root=tmp_path, log=lines.append)
    assert c == {"ok": 1, "mismatch": 1, "missing": 1}
    assert any(l.startswith("MISMATCH  b.txt") for l in lines)
    assert V.verify(listing, root=tmp_path, only="a", log=lambda s: None) == {"ok": 1, "mismatch": 0, "missing": 0}


def test_checksum_listing_covers_the_release():
    rows = _load("verify_checksums").read_list(ROOT / "data" / "CHECKSUMS.txt")
    names = {n for _, n in rows}
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d, _ in rows)
    for z in ("run1", "run2", "run3", "score_2", "trunc_1", "trunc_2", "followup", "batch4_a", "batch4_b", "qe", "shared"):
        assert f"data/results/{z}.zip" in names


def test_reproduce_script_runs_every_analysis_module():
    s = (ROOT / "scripts" / "reproduce.sh").read_text()
    assert s.startswith("#!/usr/bin/env bash") and "set -euo pipefail" in s
    analysis = {p.stem for p in (ROOT / "langgap" / "analysis").glob("*.py")} - {"__init__", "conditional_figs"}
    called = set(re.findall(r"langgap\.analysis\.(\w+)", s))
    assert analysis <= called, f"not in reproduce.sh: {sorted(analysis - called)}"
    for z in ("run1", "trunc_1", "score_2", "followup", "batch4_a", "qe", "shared"):
        assert f"$R/{z}.zip" in s


def test_requirements_pin_every_package_exactly():
    lines = [l for l in (ROOT / "requirements.txt").read_text().splitlines() if l and not l.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.\-]+==[0-9][A-Za-z0-9.+\-]*", l) for l in lines)
    pins = dict(l.split("==") for l in lines)
    assert pins["faiss-cpu"] == "1.15.1"


def test_older_notebooks_embed_the_repository_code():
    """Notebooks without a builder script embed repository modules verbatim with %%writefile."""
    import json
    expect = {"experiments": {"/tmp/langgap_run.py": "langgap/experiments/run.py"},
              "score": {"/tmp/langgap_score.py": "langgap/experiments/score.py"},
              "truncation": {"/tmp/langgap_run.py": "langgap/experiments/run.py",
                             "/tmp/langgap_trunc.py": "langgap/experiments/truncation.py"}}
    for nb, files in expect.items():
        cells = ["".join(c["source"]) for c in json.loads((ROOT / "notebooks" / f"{nb}.ipynb").read_text())["cells"]]
        for target, repo in files.items():
            body = [c.split("\n", 1)[1] for c in cells if c.startswith(f"%%writefile {target}\n")]
            assert body == [(ROOT / repo).read_text(encoding="utf-8")], f"{nb}.ipynb: {target} differs from {repo}"
    # the encoding notebook runs the package from the langgap-data dataset (code/), so it embeds no module
    enc = "".join("".join(c["source"]) for c in json.loads((ROOT / "notebooks" / "encode.ipynb").read_text())["cells"])
    assert "langgap.embed" in enc or "encode" in enc


def test_score_notebook_qrels_are_the_test_queries_qrels():
    import json
    cells = ["".join(c["source"]) for c in json.loads((ROOT / "notebooks" / "score.ipynb").read_text())["cells"]]
    body = [c.split("\n", 1)[1] for c in cells if c.startswith("%%writefile /tmp/msmarco_test_qrels.tsv\n")][0]
    qrels = ROOT / "data" / "processed" / "msmarco_xi" / "qrels.tsv"
    tq = ROOT / "data" / "processed" / "msmarco_xi" / "test_queries.tsv"
    if not qrels.exists() or not tq.exists():
        import pytest
        pytest.skip("test collection not built here")
    test = {l.split("\t")[0] for l in tq.read_text().splitlines()[1:] if l.strip()}
    want = sorted(l for l in qrels.read_text().splitlines() if l.split("\t")[0] in test)
    assert sorted(l for l in body.splitlines() if l.strip()) == want
