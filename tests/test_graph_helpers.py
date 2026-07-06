from engram.stores.graph import fulltext_search
from engram.stores.store_common import sanitize_fulltext_query


def test_sanitize_strips_lucene_syntax():
    assert sanitize_fulltext_query('foo AND (bar:baz)^2 ~"qux"') == "foo AND  bar baz  2   qux"
    assert sanitize_fulltext_query("plain words stay") == "plain words stay"
    assert sanitize_fulltext_query("umlauts häßlich okay") == "umlauts häßlich okay"


def test_sanitize_empty_results():
    assert sanitize_fulltext_query("???") == ""
    assert sanitize_fulltext_query("  ") == ""


async def test_fulltext_search_skips_db_for_empty_query():
    # driver=None proves no session is opened when nothing remains to search
    assert await fulltext_search(None, "?!*", 5) == []
