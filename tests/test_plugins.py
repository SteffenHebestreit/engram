import pytest

from engram.config import Settings
from engram.core.chunking import CHUNKERS, get_chunker
from engram.core.llm import EXTRACTORS, extract_metadata, get_extractor
from engram.core.registry import Registry, load_entrypoints


def test_registry_register_and_get():
    reg: Registry[int] = Registry("thing")
    reg.register("a", 1)

    @reg.register("b")
    def _b():  # decorator form returns the object unchanged
        return 2

    assert reg.get("a") == 1
    assert reg.get("b") is _b
    assert reg.names() == ["a", "b"]
    assert "a" in reg and "z" not in reg


def test_registry_unknown_key_lists_options():
    reg: Registry[int] = Registry("widget")
    reg.register("only", 1)
    with pytest.raises(KeyError, match="unknown widget 'missing'.*only"):
        reg.get("missing")


def test_a_failing_plugin_is_counted_and_does_not_stop_the_others(monkeypatch):
    """It may have registered a strategy before it raised, and /health tells clients
    whether any plugin could send text somewhere."""
    calls = []

    class EntryPoint:
        def __init__(self, name, hook):
            self.name, self.load = name, lambda: hook

    def broken():
        raise RuntimeError("boom")

    points = [EntryPoint("broken", broken), EntryPoint("fine", lambda: calls.append(1))]
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: points)
    assert load_entrypoints() == 2
    assert calls == [1]


def test_default_chunker_matches_fixed_window():
    settings = Settings(chunk_target_chars=1800, chunk_overlap_chars=200)
    chunker = get_chunker("fixed")
    assert chunker("First paragraph.\n\nSecond paragraph.", settings) == [
        "First paragraph.\n\nSecond paragraph."
    ]


def test_custom_chunker_is_selectable():
    @CHUNKERS.register("one-per-line")
    def _lines(text, settings):
        return [ln for ln in text.splitlines() if ln.strip()]

    try:
        chunker = get_chunker("one-per-line")
        assert chunker("a\nb\n\nc", Settings()) == ["a", "b", "c"]
    finally:
        CHUNKERS._items.pop("one-per-line", None)


def test_default_extractor_is_registered():
    assert get_extractor("default") is extract_metadata
    assert "default" in EXTRACTORS


async def test_none_extractor_makes_no_llm_call():
    # client=None proves no HTTP request is attempted
    result = await get_extractor("none")(None, "some chunk text")
    assert result.summary == ""
    assert result.keywords == []


async def test_yake_extractor_pulls_keywords_without_an_llm():
    # client=None proves no HTTP request; YAKE is purely statistical
    text = (
        "Apollo 11 was the spaceflight that first landed humans on the Moon. "
        "Neil Armstrong and Buzz Aldrin landed the lunar module Eagle."
    )
    result = await get_extractor("yake")(None, text)
    assert result.keywords  # extracted something
    assert all(isinstance(k, str) for k in result.keywords)
    assert result.summary.startswith("Apollo 11")  # first sentence


GERMAN = (
    "Die Gleitringdichtung für die Pumpe liegt in Regal 14. "
    "Der Mindestbestand beträgt zwei Stück, und die Lieferung dauert eine Woche."
)
GERMAN_FILLER = {"die", "der", "für", "und", "in", "eine"}


async def _german_keyword_words(monkeypatch, language: str) -> set[str]:
    monkeypatch.setattr("engram.core.llm.get_settings", lambda: Settings(keyword_language=language))
    result = await get_extractor("yake")(None, GERMAN)
    assert "gleitringdichtung" in " ".join(result.keywords)
    return {word for keyword in result.keywords for word in keyword.split()}


async def test_keyword_language_keeps_filler_words_out_of_the_graph(monkeypatch):
    # shared keywords are graph edges: "die" would link every German chunk
    assert await _german_keyword_words(monkeypatch, "en") & GERMAN_FILLER
    assert not await _german_keyword_words(monkeypatch, "de") & GERMAN_FILLER


async def test_llm_extractor_falls_back_in_the_keyword_language(monkeypatch):
    # the LLM extractor hands short chunks (and failed calls) to yake
    settings = Settings(keyword_language="de", extraction_min_chars=10_000)
    monkeypatch.setattr("engram.core.llm.get_settings", lambda: settings)
    result = await get_extractor("default")(None, GERMAN)
    assert not {w for k in result.keywords for w in k.split()} & GERMAN_FILLER


@pytest.mark.parametrize(
    ("value", "code"), [("de", "de"), (" DE ", "de"), ("de-AT", "de"), ("pt_BR", "pt"), ("", "en")]
)
def test_keyword_language_is_normalized(value, code):
    assert Settings(keyword_language=value).keyword_language == code


@pytest.mark.parametrize("value", ["german", "xx", "nolang"])
def test_unknown_keyword_language_is_refused_at_start(value):
    # yake itself would silently switch to a language-neutral list
    with pytest.raises(ValueError, match="unknown KEYWORD_LANGUAGE.*de.*en"):
        Settings(keyword_language=value)


class _FakeResp:
    def __init__(self, content: str):
        self._content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [{"message": {"content": self._content}}],
            "usage": {"completion_tokens": 5},
        }


class _FakeClient:
    """Records outbound /chat/completions requests instead of sending them."""

    def __init__(self, content='{"keywords": ["a", "b", "c"], "summary": "A summary."}'):
        self.calls: list[dict] = []
        self._content = content

    async def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return _FakeResp(self._content)


async def test_extract_metadata_uses_shared_endpoint_by_default(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings",
        lambda: Settings(llm_api_base="http://shared/v1", llm_model="big"),
    )
    client = _FakeClient()
    result = await extract_metadata(client, "a reasonably long chunk of text to extract")
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["url"] == "http://shared/v1/chat/completions"
    assert call["json"]["model"] == "big"
    assert "max_tokens" not in call["json"]  # uncapped by default (byte-identical)
    assert call["json"]["response_format"] == {"type": "json_object"}  # inherits llm_json_mode
    assert result.keywords == ["a", "b", "c"]


async def test_extract_metadata_json_schema_and_extra_body(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings",
        lambda: Settings(
            llm_api_base="http://x/v1", llm_model="m",
            extraction_response_format="json_schema",
            extraction_extra_body={"reasoning_effort": "none"},
        ),
    )
    client = _FakeClient()
    await extract_metadata(client, "a reasonably long chunk of text to extract")
    body = client.calls[0]["json"]
    assert body["response_format"]["type"] == "json_schema"  # LM Studio / constrained-decode path
    assert body["response_format"]["json_schema"]["name"] == "extraction"
    assert body["reasoning_effort"] == "none"  # extra_body merged at the top level


def test_extraction_response_format_branches():
    from engram.core.llm import _extraction_response_format

    assert _extraction_response_format(Settings())["type"] == "json_object"  # inherit json_mode
    assert _extraction_response_format(Settings(llm_json_mode=False)) is None
    assert _extraction_response_format(
        Settings(extraction_response_format="json_schema")
    )["type"] == "json_schema"
    assert _extraction_response_format(
        Settings(extraction_response_format="json_object")
    ) == {"type": "json_object"}
    assert _extraction_response_format(Settings(extraction_response_format="text")) is None
    assert _extraction_response_format(Settings(extraction_response_format="none")) is None


async def test_extract_metadata_degrades_to_yake_on_endpoint_error(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings",
        lambda: Settings(llm_api_base="http://x/v1", llm_model="m"),
    )

    class _BoomResp:
        def raise_for_status(self):
            raise RuntimeError("400 unsupported response_format")

        def json(self):  # pragma: no cover - not reached
            return {}

    class _BoomClient:
        async def post(self, *a, **k):
            return _BoomResp()

    # a flaky/misconfigured endpoint must NOT abort ingest — degrade to yake
    result = await extract_metadata(_BoomClient(), "Apollo 11 landed on the Moon in 1969.")
    assert result.keywords  # yake produced statistical keywords, no exception
    assert result.summary.startswith("Apollo 11")  # first-sentence fallback


async def test_extract_metadata_handles_null_message_content(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings",
        lambda: Settings(llm_api_base="http://x/v1", llm_model="m"),
    )
    # a reasoning model that exhausts max_tokens returns content: null
    client = _FakeClient()
    client._content = None  # type: ignore[assignment]

    class _NullResp(_FakeResp):
        def json(self):
            return {"choices": [{"message": {"content": None}}]}

    async def post(url, json=None, headers=None, timeout=None):
        client.calls.append({"url": url, "json": json, "headers": headers})
        return _NullResp("")

    client.post = post  # type: ignore[method-assign]
    result = await extract_metadata(client, "Some chunk text here.")
    assert result.summary  # degraded to first sentence, no AttributeError


async def test_separate_extraction_endpoint_does_not_leak_primary_key(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings",
        lambda: Settings(
            llm_api_base="http://shared/v1", llm_api_key="sk-paid-provider",
            extraction_llm_api_base="http://lab-box/v1",  # separate host, no key
        ),
    )
    client = _FakeClient()
    await extract_metadata(client, "a reasonably long chunk of text to extract")
    call = client.calls[0]
    assert call["url"].startswith("http://lab-box/")
    # the paid provider's bearer token must NOT be sent to the separate host
    assert "Authorization" not in call["headers"]


async def test_extraction_extra_body_drops_reserved_keys(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings",
        lambda: Settings(
            llm_api_base="http://x/v1", llm_model="m",
            extraction_extra_body={
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "HIJACK"}],  # must be ignored
                "model": "evil-model",  # must be ignored
            },
        ),
    )
    client = _FakeClient()
    await extract_metadata(client, "a reasonably long chunk of text to extract")
    body = client.calls[0]["json"]
    assert body["reasoning_effort"] == "none"  # safe key merged
    assert body["model"] == "m"  # reserved `model` not clobbered
    # the real prompt survived — `messages` from extra_body was dropped
    assert body["messages"][-1]["content"] == "a reasonably long chunk of text to extract"


async def test_extract_metadata_prefers_separate_extraction_endpoint(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings",
        lambda: Settings(
            llm_api_base="http://shared/v1", llm_model="big",
            extraction_llm_api_base="http://small/v1", extraction_llm_model="small",
            extraction_llm_api_key="sk-x", extraction_max_tokens=96,
        ),
    )
    client = _FakeClient()
    await extract_metadata(client, "a reasonably long chunk of text to extract")
    call = client.calls[0]
    assert call["url"] == "http://small/v1/chat/completions"  # extraction endpoint wins
    assert call["json"]["model"] == "small"
    assert call["json"]["max_tokens"] == 96
    assert call["headers"]["Authorization"] == "Bearer sk-x"


async def test_extract_metadata_length_gate_skips_the_llm(monkeypatch):
    from engram.core import llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "get_settings", lambda: Settings(extraction_min_chars=100)
    )
    client = _FakeClient()
    result = await extract_metadata(client, "short header")
    assert client.calls == []  # no LLM round trip for a sub-threshold chunk
    assert result.summary == "short header"  # yake fallback: first sentence
