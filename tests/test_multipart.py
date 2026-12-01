from spacerag.answer import Assistant
from spacerag.multipart import split_question


def test_single_question_unchanged():
    q = "What is the purpose of a Preliminary Design Review?"
    assert split_question(q) == [q]


def test_two_part_question_splits_at_new_question_word():
    parts = split_question("What does verification testing relate back to, and what does validation testing relate back to?")
    assert parts == ["What does verification testing relate back to?", "What does validation testing relate back to?"]


def test_and_inside_a_noun_phrase_does_not_split():
    q = "What are the margins for power and mass on a small spacecraft?"
    assert split_question(q) == [q]


def test_short_fragments_are_not_split():
    q = "What is a PDR and how?"
    assert split_question(q) == [q]


def test_multiple_question_marks():
    parts = split_question("What does verification testing relate back to? What does validation testing relate back to?")
    assert len(parts) == 2


def test_max_parts():
    q = "What is X in space, and what is Y in space, and what is Z in space, and what is W in space?"
    assert len(split_question(q, max_parts=3)) == 3


def test_multipart_answer_merges_citations(index):
    a = Assistant(index, threshold=1.0)
    ans = a.ask("What does validation relate back to, and what are star trackers pointing knowledge?")
    assert not ans.abstained
    assert {c.doc_id for c in ans.citations} >= {"sehb", "soa"}
    assert "[1]" in ans.answer and any(f"[{c.n}]" in ans.answer for c in ans.citations if c.n > 1)


def test_unsupported_part_is_called_out(index):
    ans = Assistant(index, threshold=2.5).ask("What does validation relate back to, and what is the capital of Egypt today?")
    assert "do not contain enough evidence for this part" in ans.answer
