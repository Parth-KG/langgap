"""Provenance checks: split join (v2.1 dev) and the IndicMSMARCO join, on tiny synthetic files."""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from langgap.data import provenance as P
from langgap.textnorm import passage_id


def _ms(path, rows):
    """MS MARCO-style file: query_id, query, passages{is_selected, passage_text, url}."""
    pq.write_table(pa.table({
        "query_id": [r[0] for r in rows], "query": [r[1] for r in rows],
        "passages": [{"is_selected": [int(i == r[3]) for i in range(len(r[2]))], "passage_text": r[2],
                      "url": [""] * len(r[2])} for r in rows]}), path)


def _data(tmp_path):
    d = tmp_path / "msx"
    (d / "queries").mkdir(parents=True)
    pd.DataFrame({"qid": ["1", "2", "3"], "text": ["what is a cat?", "How tall is Everest", "define tomato"]}) \
        .to_parquet(d / "queries" / "en.parquet")
    pas = {"1": ["cats are animals", "a cat purrs"], "2": ["everest is 8849 m", "k2 is high"],
           "3": ["a tomato is a fruit", "tomatoes are red"]}
    pd.DataFrame([(q, passage_id(t), i) for q, ts in pas.items() for i, t in enumerate(ts)],
                 columns=["qid", "pid", "rank"]).to_parquet(d / "candidates.parquet")
    # query 3 has no relevant passage in our build (as for 37 real queries)
    pd.DataFrame([("1", "0", passage_id("a cat purrs"), "1"), ("2", "0", passage_id("everest is 8849 m"), "1")]) \
        .to_csv(d / "qrels.tsv", sep="\t", header=False, index=False)
    pd.DataFrame({"qid": ["1", "2"], "split": ["A", "B"]}).to_csv(d / "test_queries.tsv", sep="\t", index=False)
    return d, pas


def test_split_check(tmp_path):
    d, pas = _data(tmp_path)
    _ms(tmp_path / "v21.parquet", [(1, "What is a cat", pas["1"], 1), (2, "how tall is everest?", pas["2"], 0),
                                    (3, "define tomato", pas["3"], 0), (9, "not ours", ["x"], 0)])
    r = P.split_check(str(tmp_path / "v21.parquet"), str(d))
    assert r["ours_in_v21_dev"] == 3 and r["v21_dev_not_ours"] == 1
    assert r["same_english_text"] == 3 and r["same_candidate_set"] == 3
    assert r["same_relevant_set"] == 2 and r["relevant_set_differences"] == {"v21=1 ours=0 shared=0": 1}
    assert r["test_in_v21_dev"] == 2


def test_indicmsmarco_join(tmp_path):
    d, pas = _data(tmp_path)
    ims = tmp_path / "ims"
    ims.mkdir()
    for lang in ("hi", "ta"):
        pd.DataFrame({"query_id": ["10", "11"], "language": [lang, lang]}).to_parquet(ims / f"train-{lang}.parquet")
    _ms(tmp_path / "v11.parquet", [(10, "what is a cat", ["cats are animals", "dogs bark"], 0),
                                    (11, "unrelated question", ["nothing here"], 0), (12, "define tomato", ["y"], 0)])
    r = P.indicmsmarco_join(str(ims), str(tmp_path / "v11.parquet"), str(d))
    assert r["queries"] == 2 and r["queries_same_in_every_file"] and r["found_in_v11_dev"] == 2
    assert r["matched_to_ours_by_english_text"] == 1 and r["matched_in_test"] == 1
    assert r["all_v11_dev_matched_to_ours"] == 2
    assert r["candidate_passages"] == 3 and r["candidate_passages_in_our_corpus"] == 1
    assert r["selected_passages"] == 2 and r["selected_passages_in_our_corpus"] == 1
