from fastapi.testclient import TestClient

from spacerag.answer import Assistant, valid_citations
from spacerag.api import create_app
from spacerag.evaluate import abstention_metrics, pick_threshold


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, user):
        return self.reply


def test_extractive_answer_cites_and_quotes_source(index):
    ans = Assistant(index, threshold=1.0).ask("What does validation relate back to?")
    assert not ans.abstained and ans.generator == "extractive"
    assert "ConOps" in ans.answer and "[1]" in ans.answer
    assert ans.citations[0].doc_id == "sehb"


def test_abstains_below_threshold(index):
    ans = Assistant(index, threshold=50.0).ask("What does validation relate back to?")
    assert ans.abstained and not ans.citations


def test_valid_citations_rejects_phantom_references():
    assert valid_citations("Fact [1] and [2].", 2)
    assert not valid_citations("Fact [3].", 2)
    assert not valid_citations("No citation at all.", 2)


def test_llm_answer_used_only_with_valid_citations(index):
    good = Assistant(index, threshold=1.0, llm=FakeLLM("Validation relates to the ConOps [1]."))
    assert good.ask("What does validation relate back to?").generator == "llm"
    bad = Assistant(index, threshold=1.0, llm=FakeLLM("Made up claim [9]."))
    assert bad.ask("What does validation relate back to?").generator == "extractive"


def test_llm_can_abstain(index):
    ans = Assistant(index, threshold=1.0, llm=FakeLLM("INSUFFICIENT EVIDENCE")).ask("What does validation relate back to?")
    assert ans.abstained


def test_llm_failure_falls_back(index):
    class Broken:
        def complete(self, *a):
            raise OSError("down")

    ans = Assistant(index, threshold=1.0, llm=Broken()).ask("What does validation relate back to?")
    assert ans.generator == "extractive" and not ans.abstained


def test_api_endpoints(index):
    with TestClient(create_app(Assistant(index, threshold=1.0))) as client:
        assert client.get("/health").json()["chunks"] == 4
        r = client.post("/ask", json={"question": "What does validation relate back to?"})
        assert r.status_code == 200 and r.json()["citations"][0]["doc_id"] == "sehb"
        assert "total" in r.json()["timings_ms"]
        s = client.post("/search", json={"query": "star tracker", "k": 2, "mode": "bm25"})
        assert s.json()[0]["doc_id"] == "soa"
        assert client.post("/ask", json={"question": "x"}).status_code == 422
        assert client.post("/search", json={"query": "star", "mode": "bad"}).status_code == 422


def test_threshold_selection_separates_clean_scores():
    scored = [(8.0, True), (7.0, True), (1.0, False), (0.0, False)]
    t = pick_threshold(scored)
    m = abstention_metrics(scored, t)
    assert m["answered_when_answerable"] == 1.0 and m["abstained_when_unanswerable"] == 1.0


def test_long_table_sentence_is_windowed():
    from spacerag.answer import _windows

    long = " ".join(f"w{i}" for i in range(130))
    wins = _windows(long)
    assert all(len(w.split()) <= 40 for w in wins) and "w129" in wins[-1].split()
    assert _windows("short sentence") == ["short sentence"]


def test_overlap_detects_repeated_text():
    from spacerag.answer import _overlap

    assert _overlap("a b c d e", "a b c d x") == 0.8
    assert _overlap("a b", "c d") == 0


def test_demo_page_served(index):
    with TestClient(create_app(Assistant(index, threshold=1.0))) as client:
        r = client.get("/")
        assert r.status_code == 200 and "Ask NASA technical documents" in r.text
