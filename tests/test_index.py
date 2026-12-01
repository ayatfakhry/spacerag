import numpy as np

from spacerag.index import BM25, rrf, top_k


def test_bm25_prefers_matching_document():
    bm = BM25(["star tracker pointing", "solar cell efficiency", "latchup in cmos"])
    scores = bm.scores("solar efficiency")
    assert int(np.argmax(scores)) == 1


def test_bm25_unknown_terms_score_zero():
    assert BM25(["a b c"]).scores("zzz").sum() == 0


def test_top_k_orders_descending():
    assert top_k(np.array([0.1, 0.9, 0.5]), 2) == [1, 2]


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [1, 3, 2]])
    assert fused[0][0] == 1


def test_all_modes_find_the_validation_chunk(index):
    for mode in ("bm25", "dense", "hybrid", "rerank"):
        hits = index.search("What does validation relate back to?", k=1, mode=mode)
        assert hits[0][0].doc_id == "sehb" and "Validation" in hits[0][0].text, mode


def test_unknown_mode_rejected(index):
    import pytest

    with pytest.raises(ValueError):
        index.search("x y", mode="nonsense")
