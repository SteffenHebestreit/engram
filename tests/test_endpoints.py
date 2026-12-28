"""GET /health reports where engram sends text: every configured model endpoint, never a credential."""

from engram.config import Settings
from engram.core.endpoints import model_endpoints, public_url
from engram.interfaces import main


def test_lists_every_configured_endpoint_with_its_role_and_model():
    settings = Settings(
        embedding_api_base="http://models.lan:1234/v1",
        embedding_model="qwen3-embedding",
        sparse_api_base="",
        llm_api_base="http://models.lan:1234/v1/",
        llm_model="qwen3-35b",
        extraction_llm_api_base="http://small.lan:8000/v1",
        extraction_llm_model="",
        reranker_api_base="http://reranker:80",
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        colbert_api_base="   ",
    )
    assert model_endpoints(settings) == [
        {"role": "embedding", "base_url": "http://models.lan:1234/v1", "model": "qwen3-embedding"},
        {"role": "llm", "base_url": "http://models.lan:1234/v1/", "model": "qwen3-35b"},
        # Its own endpoint, with the main LLM's model when it names none (core/llm.py falls back the same way).
        {"role": "extraction_llm", "base_url": "http://small.lan:8000/v1", "model": "qwen3-35b"},
        {"role": "reranker", "base_url": "http://reranker:80", "model": "Qwen/Qwen3-Reranker-0.6B"},
    ]


def test_the_defaults_are_listed_too():
    roles = [row["role"] for row in model_endpoints(Settings(_env_file=None))]
    assert roles == ["embedding", "llm", "reranker"]


def test_never_reports_a_credential():
    assert public_url("https://user:secret@api.example.com:8443/v1?api_key=abc#frag") == "https://api.example.com:8443/v1"
    assert public_url("http://[fd00::5]:1234/v1") == "http://[fd00::5]:1234/v1"
    assert public_url("http://models.lan:notaport/v1") == "http://models.lan/v1"
    for broken in ("user:secret@host.lan/v1", "//", "models.lan:1234/v1", "http://[secret", "secret"):
        assert public_url(broken) == "invalid url"
    rows = model_endpoints(Settings(embedding_api_base="https://k:s@emb.example.com/v1", embedding_api_key="sk-secret"))
    assert "secret" not in repr(rows) and "sk-" not in repr(rows)


class _ReachableStore:
    async def verify_connectivity(self):
        return None


async def test_health_reports_the_endpoints_and_the_plugin_count(monkeypatch):
    monkeypatch.setattr(main.app.state, "store", _ReachableStore(), raising=False)
    monkeypatch.setattr(main.app.state, "plugins", 2, raising=False)
    monkeypatch.setattr(main, "get_settings", lambda: Settings(llm_api_base="http://llm.lan/v1", reranker_api_base=""))
    body = await main.health()
    assert body["status"] == "ok"
    assert body["plugins"] == 2
    assert [row["role"] for row in body["model_endpoints"]] == ["embedding", "llm"]
    assert body["model_endpoints"][1]["base_url"] == "http://llm.lan/v1"
