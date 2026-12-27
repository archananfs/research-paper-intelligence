import numpy as np
import pytest

from src.search.hybrid_search import HybridSearchEngine


@pytest.fixture(scope="module")
def engine():

    return HybridSearchEngine()


@pytest.fixture(scope="module")
def query():

    return "Transformer-based object detection"


def test_engine_loading(engine):

    assert len(engine.papers) > 0


def test_paper_alignment(engine):

    semantic_ids = (
        engine.semantic_engine.papers["paper_id"]
        .astype(str)
        .tolist()
    )

    lexical_ids = (
        engine.lexical_engine.papers["paper_id"]
        .astype(str)
        .tolist()
    )

    assert semantic_ids == lexical_ids


def test_normalization():

    scores = np.array([0.2, 0.4, 0.6, 0.8])

    normalized = HybridSearchEngine.normalize_scores(
        scores
    )

    assert np.isclose(normalized.min(), 0)

    assert np.isclose(normalized.max(), 1)


def test_constant_score_normalization():

    scores = np.array([0.5, 0.5, 0.5])

    normalized = HybridSearchEngine.normalize_scores(
        scores
    )

    assert np.allclose(
        normalized,
        np.zeros(3)
    )


def test_hybrid_results(engine, query):

    results = engine.search(
        query=query,
        top_k=10
    )

    assert len(results) == 10


def test_hybrid_score_range(engine, query):

    results = engine.search(
        query=query,
        top_k=10
    )

    assert results["hybrid_score"].between(
        0,
        1
    ).all()


def test_hybrid_score_calculation(engine, query):

    alpha = 0.8

    results = engine.search(
        query=query,
        top_k=10,
        alpha=alpha
    )

    expected_scores = (
        alpha * results["semantic_normalized"]
        + (1 - alpha)
        * results["lexical_normalized"]
    )

    assert np.allclose(
        results["hybrid_score"],
        expected_scores
    )


def test_results_sorted(engine, query):

    results = engine.search(
        query=query,
        top_k=10
    )

    assert results[
        "ranking_score"
    ].is_monotonic_decreasing


def test_category_filter(engine, query):

    results = engine.search(
        query=query,
        top_k=5,
        category="cs.CV"
    )

    assert not results.empty

    assert (
        results["primary_category"] == "cs.CV"
    ).all()


def test_semantic_only_weight(engine, query):

    results = engine.search(
        query=query,
        top_k=10,
        alpha=1.0
    )

    assert np.allclose(
        results["hybrid_score"],
        results["semantic_normalized"]
    )


def test_lexical_only_weight(engine, query):

    results = engine.search(
        query=query,
        top_k=10,
        alpha=0.0
    )

    assert np.allclose(
        results["hybrid_score"],
        results["lexical_normalized"]
    )

    assert (
        results["lexical_score"] > 0
    ).all()


def test_lexical_search_method(engine, query):

    results = engine.search(
        query=query,
        method="lexical",
        top_k=5
    )

    assert not results.empty

    assert (
        results["lexical_score"] > 0
    ).all()


def test_semantic_search_method(engine, query):

    results = engine.search(
        query=query,
        method="semantic",
        top_k=5
    )

    assert len(results) == 5

    assert results[
        "semantic_score"
    ].is_monotonic_decreasing


def test_no_duplicate_results(engine, query):

    results = engine.search(
        query=query,
        top_k=20
    )

    assert not results["paper_id"].duplicated().any()


def test_empty_query(engine):

    with pytest.raises(ValueError):

        engine.search("")


def test_invalid_alpha(engine, query):

    with pytest.raises(ValueError):

        engine.search(
            query=query,
            alpha=1.5
        )


def test_invalid_method(engine, query):

    with pytest.raises(ValueError):

        engine.search(
            query=query,
            method="invalid"
        )


def test_invalid_top_k(engine, query):

    with pytest.raises(ValueError):

        engine.search(
            query=query,
            top_k=0
        )


def test_unknown_lexical_query(engine):

    results = engine.search(
        query="zzzzunknownwordzzzz",
        method="lexical"
    )

    assert results.empty