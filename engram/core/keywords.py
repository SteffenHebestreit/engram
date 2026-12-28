"""Statistical keywords without an LLM (YAKE), in the languages of the texts.

YAKE tells content words from filler by a stopword list per language. With the
wrong list the filler becomes keywords ("die", "der pumpe"), and since shared
keywords are edges of the graph, chunks get linked that have nothing in common.

`KEYWORD_LANGUAGE` names the languages that occur. With more than one, the same
lists tell which of them a text is in: each has filler of its own in almost every
sentence. A chunk in two languages is taken apart by sentence.
"""

from __future__ import annotations

import importlib.util
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_LANGUAGE = "en"
# keywords per chunk
TOP = 8
# YAKE names some of its lists differently from the ISO code
_ALIASES = {"cs": "cz", "nb": "no"}

_PUNCTUATION = ".,;:!?\"'()[]„“”‚‘’«»¿¡…।،؟"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


@lru_cache
def available_languages() -> tuple[str, ...]:
    """The language codes the installed YAKE has a stopword list for; empty when it
    is not installed. Read from its files, since importing it is slow."""
    spec = importlib.util.find_spec("yake")
    if spec is None or not spec.submodule_search_locations:
        return ()
    codes = {
        path.stem.removeprefix("stopwords_")
        for folder in spec.submodule_search_locations
        for path in Path(folder).rglob("stopwords_*.txt")
    }
    # "noLang" is YAKE's language-neutral list, not a language
    return tuple(sorted(c for c in codes if len(c) == 2))


def parse_keyword_languages(value: str) -> str:
    """The language codes in `value` ("de", "DE, en", "de-AT") as "de,en"; blank
    means the default. Unknown ones are an error: YAKE itself would quietly use a
    language-neutral list."""
    known = available_languages()
    codes: list[str] = []
    for part in value.split(","):
        code = part.strip().lower().replace("_", "-").split("-")[0]
        code = _ALIASES.get(code, code)
        if not code or code in codes:
            continue
        if known and code not in known:
            raise ValueError(
                f"unknown KEYWORD_LANGUAGE {part.strip()!r}; valid codes: {', '.join(known)}"
            )
        codes.append(code)
    return ",".join(codes) or DEFAULT_LANGUAGE


@lru_cache
def _extractor(language: str) -> Any:
    """The YAKE extractor for a language code (built once, it loads its list)."""
    try:
        import yake
    except ImportError as e:  # yake is the default extractor, so required
        raise RuntimeError(
            "The default METADATA_EXTRACTOR='yake' needs the 'yake' package "
            "(pip install yake, or it ships in requirements.txt). Or set "
            "METADATA_EXTRACTOR=default (LLM) / 'none' to avoid it."
        ) from e

    return yake.KeywordExtractor(lan=language, n=2, top=TOP)


def _bare(word: str) -> str:
    """The word as it is in a filler list: without punctuation and case."""
    return word.strip(_PUNCTUATION).casefold()


@lru_cache
def _filler_words(language: str) -> frozenset[str]:
    return frozenset(w.casefold() for w in _extractor(language).stopword_set)


@lru_cache
def _filler_owners(languages: tuple[str, ...]) -> dict[str, list[str]]:
    """Filler word -> those of the languages it is filler in. Without single
    letters: the English list has all of them, the Polish one lacks its "w" and "z"."""
    owners: dict[str, list[str]] = {}
    for language in languages:
        for word in _filler_words(language):
            if len(word) > 1:
                owners.setdefault(word, []).append(language)
    return owners


def _evidence(text: str, languages: tuple[str, ...]) -> Counter[str]:
    """How much filler of each language is in the text. A word that several
    languages share ("in", "die") counts for each of them in part."""
    owners = _filler_owners(languages)
    found: Counter[str] = Counter()
    for word in text.split():
        for language in (shared := owners.get(_bare(word), ())):
            found[language] += 1 / len(shared)
    return found


def _main_language(text: str, languages: tuple[str, ...]) -> str:
    """The language with the most filler in the text; the first one configured when
    there is none (tables, code, a list of names)."""
    found = _evidence(text, languages)
    return max(languages, key=lambda language: found[language])


def _parts_by_language(text: str, languages: tuple[str, ...]) -> dict[str, str]:
    """The text, taken apart by sentence when more than one of the languages occurs.
    A sentence that does not clearly say otherwise counts as the main language."""
    main = _main_language(text, languages)
    sentences: dict[str, list[str]] = {}
    for sentence in _SENTENCE_END.split(text):
        found = _evidence(sentence, languages)
        language = max(languages, key=lambda code: found[code])
        if found[language] < found[main] + 1:
            language = main
        sentences.setdefault(language, []).append(sentence)
    if len(sentences) == 1:
        return {main: text}
    return {language: "\n".join(part) for language, part in sentences.items()}


def extract_keywords(text: str, languages: tuple[str, ...]) -> list[str]:
    """Up to `TOP` lowercase keywords of a text in any of the languages. In a text
    with several, each gets places by its share: extracted together, the one with
    more capitalized words (German nouns) would take nearly all of them."""
    one = len(languages) == 1
    parts = {languages[0]: text} if one else _parts_by_language(text, languages)
    total = sum(map(len, parts.values())) or 1
    keywords: list[str] = []
    for language, part in sorted(parts.items(), key=lambda item: -len(item[1])):
        places = round(TOP * len(part) / total)
        found = _extractor(language).extract_keywords(part) if places else []
        keywords += [keyword.lower() for keyword, _ in found[:places]]
    return list(dict.fromkeys(keywords))[:TOP]


def without_filler(query: str, languages: tuple[str, ...]) -> str:
    """The query without the filler words of its language, or unchanged if nothing
    else is in it. Only whole words go: "it" stays in "it.example.com"."""
    filler = _filler_words(_main_language(query, languages))
    kept = [word for word in query.split() if _bare(word) not in filler]
    return " ".join(kept) or query
