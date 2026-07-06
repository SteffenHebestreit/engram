"""Layer 2 — the store: pluggable persistence backends.

`store.py` holds the `Store` protocol + the `STORES` registry/factory; the
backends (embedded engramdb — the default, neo4j, pgvector) register there.
Selected by `ENGRAM_MODE` / `STORE_BACKEND`; each backend's driver is an
optional dependency, guarded at import.
"""
