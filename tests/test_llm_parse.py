from engram.core.llm import _parse_json_object


def test_plain_json():
    assert _parse_json_object('{"keywords": ["a"], "summary": "s"}') == {
        "keywords": ["a"],
        "summary": "s",
    }


def test_json_in_code_fence():
    text = 'Here you go:\n```json\n{"keywords": ["a", "b"], "summary": "s"}\n```'
    assert _parse_json_object(text)["keywords"] == ["a", "b"]


def test_json_with_surrounding_chatter():
    text = 'Sure! {"keywords": ["x"], "summary": "y"} Hope that helps.'
    assert _parse_json_object(text) == {"keywords": ["x"], "summary": "y"}


def test_garbage_returns_empty_dict():
    assert _parse_json_object("not json at all") == {}


def test_bare_array_returns_empty_dict():
    # small extraction models love replying with a bare `["kw1","kw2"]`; the parser
    # must NOT leak a list to callers' .get() (that AttributeError aborts ingest).
    assert _parse_json_object('["kw1", "kw2"]') == {}


def test_bare_string_or_number_returns_empty_dict():
    assert _parse_json_object('"just a summary sentence"') == {}
    assert _parse_json_object("42") == {}


def test_object_wrapped_in_array_is_recovered():
    # the brace-slice fallback still salvages a real object from an array wrapper
    assert _parse_json_object('[{"keywords": ["a"], "summary": "s"}]') == {
        "keywords": ["a"],
        "summary": "s",
    }
