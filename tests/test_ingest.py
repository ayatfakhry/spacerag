from spacerag.ingest import chunk_page, clean_page, is_low_value, load_chunks, save_chunks, Chunk


def test_short_page_is_low_value():
    assert is_low_value("too short")


def test_dot_leader_toc_is_low_value():
    toc = "\n".join(f"Chapter {i} ........ {i}" for i in range(12)) + " word" * 30
    assert is_low_value(toc)


def test_clean_page_rejoins_hyphenated_breaks():
    assert clean_page("verifi-\ncation matters") == "verification matters"


def test_chunk_page_overlaps_and_covers_all_words():
    text = " ".join(f"w{i}" for i in range(600))
    chunks = chunk_page(text, target_words=170, overlap_words=40)
    assert len(chunks) >= 4
    assert chunks[0].split()[-40:] == chunks[1].split()[:40]
    assert "w599" in chunks[-1].split()


def test_chunk_roundtrip(tmp_path):
    c = [Chunk("d:p1:0", "d", "Doc", 1, "hello world " * 20)]
    save_chunks(c, tmp_path / "c.jsonl")
    assert load_chunks(tmp_path / "c.jsonl") == c
