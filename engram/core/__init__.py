"""Layer 1 — the core: engram's base RAG + agent-memory logic.

Everything here is store-agnostic (a `Store` instance is injected per call)
and server-free: this package plus `engram.stores.store_engramdb` is the whole
base-layer-only mode (`ENGRAM_MODE=base`), importable as a library with the
requirements-core.txt dependency set.
"""
