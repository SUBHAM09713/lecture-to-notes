from src.notes import bullets
from src.text import basic_normalise, sentences, tedlium_clean


def test_tedlium_clean_joins_contractions_and_drops_unk():
    assert tedlium_clean("it 's a <unk> thing they do n't") == "it's a thing they don't"


def test_basic_normalise():
    assert basic_normalise("Hello, World!  It's 5.") == "hello world it's 5"


def test_sentences_split_punctuated_and_chunk_unpunctuated():
    assert sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    s = sentences(" ".join(["w"] * 60))
    assert [len(x.split()) for x in s] == [25, 25, 10]


def test_bullets_extracts_list_items_only():
    md = "# Title\n## Key points\n- first point\n* second point\nplain line\n  - nested\n"
    assert bullets(md) == ["first point", "second point", "nested"]
