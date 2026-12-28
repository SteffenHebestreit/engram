"""Keywords and filler words when texts come in several languages."""

import pytest

from engram.config import Settings
from engram.core.keywords import extract_keywords, without_filler

BOTH = ("de", "en")
GERMAN = (
    "Die Gleitringdichtung für die Pumpe liegt in Regal 14. "
    "Der Mindestbestand beträgt zwei Stück, und die Lieferung dauert eine Woche. "
    "Nach jedem Austausch wird die Leckage der Pumpe geprüft."
)
ENGLISH = (
    "The turbine housing is inspected by the maintenance crew every six months. "
    "If the bearing temperature exceeds the limit, the controller stops the rotor. "
    "Spare filters are stored next to the compressor."
)
FILLER = {"die", "der", "für", "und", "in", "eine", "wird", "the", "is", "by", "if", "are", "to"}


def _words(keywords: list[str]) -> set[str]:
    return {word for keyword in keywords for word in keyword.split()}


@pytest.mark.parametrize(("text", "language"), [(GERMAN, "de"), (ENGLISH, "en")])
def test_each_text_is_read_in_its_own_language(text, language):
    # a corpus with German and English documents: no setting per document, and the
    # second language changes nothing for a text that is in one
    assert extract_keywords(text, BOTH) == extract_keywords(text, (language,))
    assert extract_keywords(text, BOTH[::-1]) == extract_keywords(text, (language,))
    assert not _words(extract_keywords(text, BOTH)) & FILLER


@pytest.mark.parametrize("separator", [" ", "\n\n"])
def test_a_text_in_two_languages_gets_keywords_from_both(separator):
    keywords = extract_keywords(GERMAN + separator + ENGLISH, BOTH)
    words = _words(keywords)
    german, english = (_words([t.lower().replace(".", "").replace(",", "")]) for t in (GERMAN, ENGLISH))
    assert len(words & (german - english)) >= 3
    assert len(words & (english - german)) >= 3
    assert not words & FILLER
    assert len(keywords) == len(set(keywords)) <= 8


def test_places_follow_the_share_of_the_text():
    # one English sentence does not take half of a German chunk's keywords
    keywords = extract_keywords(GERMAN + " " + GERMAN.replace("Pumpe", "Anlage") + " " + ENGLISH.split(". ")[0] + ".", BOTH)
    english = [k for k in keywords if set(k.split()) & {"turbine", "housing", "maintenance", "crew", "inspected", "months"}]
    assert 1 <= len(english) <= 2


def test_short_filler_of_one_language_is_not_evidence_for_another():
    # the English list has every single letter, the Polish one lacks its "w" and "z"
    polish = "W mieście i w okolicy, a także z daleka, był widoczny pożar. Ale nie było ofiar."
    assert extract_keywords(polish, ("en", "pl")) == extract_keywords(polish, ("pl",))


def test_text_without_any_filler_counts_as_the_first_language():
    table = "Artikel 4711 | Pumpe | 14 Stück"
    assert extract_keywords(table, BOTH) == extract_keywords(table, ("de",))
    assert extract_keywords("", BOTH) == extract_keywords("   ", BOTH) == []


@pytest.mark.parametrize(
    ("query", "kept"),
    [
        ("Wie oft wird die Leckage der Pumpe geprüft?", "Leckage Pumpe geprüft?"),
        ("How often is the turbine housing inspected?", "turbine housing inspected?"),
        # only whole words go
        ("is it.example.com down", "it.example.com"),
        # nothing but filler: better a poor search than none
        ("der die das", "der die das"),
        ("", ""),
    ],
)
def test_without_filler(query, kept):
    assert without_filler(query, BOTH) == kept


@pytest.mark.parametrize(
    ("value", "languages"),
    [("de,en", ("de", "en")), (" DE , en-US,de-AT,", ("de", "en")), (",", ("en",)), ("cs", ("cz",)), ("nb", ("no",))],
)
def test_language_list(value, languages):
    # cs and nb are the ISO codes, YAKE names its lists otherwise
    assert Settings(keyword_language=value).keyword_languages == languages


def test_one_unknown_language_in_the_list_is_named():
    with pytest.raises(ValueError, match="unknown KEYWORD_LANGUAGE 'xx'"):
        Settings(keyword_language="de,xx")
