"""The model endpoints this engram sends text to, as a client that must judge them needs them.

engram embeds, extracts metadata, rewrites queries and reranks with model servers of its own, configured
in its own environment. A client that may only send data to approved hosts (a deployment that keeps
model traffic on its own network) has to know where that text goes next: GET /health reports every
configured endpoint, with its role and model, and never a credential.
"""

from urllib.parse import urlsplit, urlunsplit

from ..config import Settings


def public_url(url: str) -> str:
    """scheme://host[:port]/path of ``url``: no user info, query or fragment (they may carry a secret).

    A URL without a readable host ("user:secret@host/v1", its scheme forgotten) is reported as
    "invalid url": which part of it is a secret cannot be told."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
    except ValueError:
        host = None
    if not host:
        return "invalid url"
    if ":" in host:  # an IPv6 literal goes back into brackets
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:  # a malformed port: report the host alone rather than fail the health check
        port = None
    netloc = host if port is None else f"{host}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def model_endpoints(settings: Settings) -> list[dict[str, str]]:
    """Every model endpoint engram is configured to call, whether or not the current settings use it.

    An endpoint left blank is not called and is not listed. The per-chunk extraction LLM falls back to
    the main LLM when its own base URL is blank (core/llm.py), so it is listed only when set. A
    request's ``tuning`` cannot change an endpoint, so this is the whole set for the process.
    """
    rows = [
        ("embedding", settings.embedding_api_base, settings.embedding_model),
        ("sparse_embedding", settings.sparse_api_base, settings.sparse_model),
        ("llm", settings.llm_api_base, settings.llm_model),
        ("extraction_llm", settings.extraction_llm_api_base, settings.extraction_llm_model or settings.llm_model),
        ("reranker", settings.reranker_api_base, settings.reranker_model),
        ("colbert", settings.colbert_api_base, settings.colbert_model),
    ]
    return [
        {"role": role, "base_url": public_url(base), "model": model}
        for role, base, model in rows
        if base and base.strip()
    ]
