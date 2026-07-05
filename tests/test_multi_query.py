"""Unit tests for the B6 multi-query probe's pure functions (RRF fusion + Rocchio
PRF expansion). The GPU retrieval/rerank is measured offline; this pins the logic."""

import numpy as np
import pytest

# bench/ is dev-only tooling: not shipped in the docker test image (and its
# heavy deps aren't either), so skip there — runs in a repo checkout.
_mq = pytest.importorskip("bench.multi_query_probe")
rocchio, rrf_fuse = _mq.rocchio, _mq.rrf_fuse


def test_rrf_rewards_items_ranked_high_across_lists():
    # item 2 is top of both lists -> highest fused score; item 1 only in list A
    a = [2, 1, 3]
    b = [2, 3, 4]
    fused = rrf_fuse([a, b], k=60)
    assert fused[0] == 2  # corroborated at rank 0 in both
    # 3 (ranks 2 and 1) beats 1 (rank 1 in one list only) and 4 (rank 2, one list)
    assert fused.index(3) < fused.index(1)
    assert fused.index(3) < fused.index(4)
    assert set(fused) == {1, 2, 3, 4}


def test_rrf_k_damps_low_ranks():
    # with a huge k, rank differences flatten; a single top-1 vs many low ranks
    a = [1]
    b = [2, 3, 4, 5, 1]
    # item 1: 1/(60+0) + 1/(60+4); item 2: 1/(60+0). 1 corroborated -> ahead of 2
    fused = rrf_fuse([a, b], k=60)
    assert fused[0] == 1


def test_rrf_empty():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_rocchio_moves_toward_prf_centroid():
    qv = np.array([1.0, 0.0], dtype=np.float32)
    prf = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)  # centroid (0,1)
    out = rocchio(qv, prf, alpha=1.0, beta=1.0)
    # expanded = (1,1) normalized -> both components equal and positive
    assert out[1] > 0  # gained the PRF direction
    assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-5)  # renormalized
    assert np.isclose(out[0], out[1], atol=1e-5)


def test_rocchio_no_prf_returns_query():
    qv = np.array([1.0, 0.0], dtype=np.float32)
    out = rocchio(qv, np.empty((0, 2), dtype=np.float32))
    assert np.allclose(out, qv)


def test_rocchio_beta_zero_is_identity_direction():
    qv = np.array([0.6, 0.8], dtype=np.float32)  # already unit norm
    out = rocchio(qv, np.array([[0.0, 1.0]], dtype=np.float32), alpha=1.0, beta=0.0)
    assert np.allclose(out, qv, atol=1e-6)  # beta=0 -> unchanged (already normalized)
