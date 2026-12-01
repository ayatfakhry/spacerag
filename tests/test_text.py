from spacerag.text import split_sentences, stem, tokenize


def test_tokenize_drops_stopwords_and_stems_plurals():
    assert tokenize("The reaction wheels are tested") == ["reaction", "wheel", "test"]


def test_hyphenated_terms_keep_whole_and_parts():
    toks = tokenize("Risk-Informed decision")
    assert "risk-inform" in toks and "risk" in toks and "inform" in toks


def test_stem_leaves_short_words():
    assert stem("gas") == "gas"


def test_split_sentences():
    out = split_sentences("Star trackers give arcsec knowledge. Sun sensors are coarser than that.")
    assert len(out) == 2
