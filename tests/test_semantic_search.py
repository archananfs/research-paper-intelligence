import pytest
import numpy as np

from src.search.semantic_search import SemanticSearchEngine

@pytest.fixture(scope="module")
def engine():

    return SemanticSearchEngine()

def test_embedding_dimensions(engine):

    assert engine.embeddings.ndim == 2

    assert engine.embeddings.shape[1] == 384

def test_paper_embedding_alignment(engine):

    assert len(engine.papers) == len(engine.embeddings)

def test_normalized_embeddings(engine):

    norms = np.linalg.norm(
        engine.embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5
    )

def test_search_returns_results(engine):

    results = engine.search(
        "Machine learning for healthcare",
        top_k=5
    )

    assert len(results) == 5

def test_results_sorted_by_similarity(engine):

    results = engine.search(
        "Object detection using deep learning",
        top_k=10
    )

    scores = results["similarity_score"]

    assert scores.is_monotonic_decreasing

def test_category_filter(engine):

    results = engine.search(
        "Autonomous navigation",
        top_k=5,
        category="cs.RO"
    )

    assert not results.empty

    assert all(
        results["primary_category"] == "cs.RO"
    )

def test_similarity_range(engine):

    results = engine.search(
        "Artificial intelligence",
        top_k=10
    )

    scores = results["similarity_score"]

    assert scores.between(
        -1.00001,
        1.00001
    ).all()

def test_empty_query(engine):

    with pytest.raises(ValueError):

        engine.search("")