"""Statistical keywords without an LLM (YAKE), in the language of the texts.

YAKE tells content words from filler by a stopword list per language. With the
wrong list the filler becomes keywords ("die", "der pumpe"), and since shared
keywords are edges of the graph, chunks get linked that have nothing in common.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_LANGUAGE = "en"


@lru_cache
def keyword_languages() -> tuple[str, ...]:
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


def parse_keyword_language(value: str) -> str:
    """The language code in `value` ("de", "DE", "de-AT"); blank means the default.
    Unknown ones are an error: YAKE itself would quietly use a language-neutral list."""
    code = value.strip().lower().replace("_", "-").split("-")[0] or DEFAULT_LANGUAGE
    known = keyword_languages()
    if known and code not in known:
        raise ValueError(f"unknown KEYWORD_LANGUAGE {value!r}; valid codes: {', '.join(known)}")
    return code


@lru_cache
def keyword_extractor(language: str) -> Any:
    """The YAKE extractor for a language code (built once, it loads its list)."""
    try:
        import yake
    except ImportError as e:  # yake is the default extractor, so required
        raise RuntimeError(
            "The default METADATA_EXTRACTOR='yake' needs the 'yake' package "
            "(pip install yake, or it ships in requirements.txt). Or set "
            "METADATA_EXTRACTOR=default (LLM) / 'none' to avoid it."
        ) from e

    return yake.KeywordExtractor(lan=language, n=2, top=8)
