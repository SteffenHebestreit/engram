"""Unit tests for the reranker fine-tune triple miner (B5). The GPU training
path is exercised offline; this pins the pure hard-negative selection logic."""

import pytest

# bench/ is dev-only tooling: not shipped in the docker test image (and its
# heavy deps aren't either), so skip there — runs in a repo checkout.
_ft = pytest.importorskip("bench.finetune_reranker")
mine_triples = _ft.mine_triples


def test_hard_negatives_are_top_ranked_non_positives():
    positives = {"q": [("d_pos", "the relevant passage")]}
    ranked = {
        "q": [
            ("d_pos", "the relevant passage"),   # positive -> skipped as a negative
            ("d1", "top non-positive"),          # hardest negative (ranked highest)
            ("d2", "next non-positive"),
            ("d3", "third non-positive"),
        ]
    }
    triples = mine_triples(positives, ranked, negs_per_query=2, max_rank=50)
    # one positive x two hardest negatives
    assert triples == [
        ("q", "the relevant passage", "top non-positive"),
        ("q", "the relevant passage", "next non-positive"),
    ]


def test_positive_never_appears_as_its_own_negative():
    positives = {"q": [("d_pos", "P")]}
    ranked = {"q": [("d_pos", "P"), ("d_pos", "P"), ("d_neg", "N")]}
    triples = mine_triples(positives, ranked, negs_per_query=4, max_rank=50)
    assert all(neg != "P" for _, _, neg in triples)
    assert triples == [("q", "P", "N")]


def test_max_rank_bounds_the_negative_search():
    positives = {"q": [("d_pos", "P")]}
    # the only non-positive sits beyond max_rank -> no negative in range
    ranked = {"q": [("d_pos", "P"), ("d_far", "far negative")]}
    assert mine_triples(positives, ranked, negs_per_query=4, max_rank=1) == []


def test_query_without_positives_or_candidates_yields_nothing():
    # no positives
    assert mine_triples({"q": []}, {"q": [("d", "x")]}) == []
    # positives but the ranking has only positives (no negative to pair)
    assert mine_triples({"q": [("d", "x")]}, {"q": [("d", "x")]}) == []
    # positive with no ranking at all
    assert mine_triples({"q": [("d", "x")]}, {}) == []


def test_multiple_positives_each_get_the_same_hard_negatives():
    positives = {"q": [("p1", "first"), ("p2", "second")]}
    ranked = {"q": [("p1", "first"), ("n1", "neg one"), ("p2", "second"), ("n2", "neg two")]}
    triples = mine_triples(positives, ranked, negs_per_query=2, max_rank=50)
    # 2 positives x 2 negatives, negatives are the non-positive rows in rank order
    assert len(triples) == 4
    assert {(p, n) for _, p, n in triples} == {
        ("first", "neg one"), ("first", "neg two"),
        ("second", "neg one"), ("second", "neg two"),
    }
