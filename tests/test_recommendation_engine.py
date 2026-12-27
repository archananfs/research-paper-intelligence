import numpy as np
import pytest

from src.search.recommendation_engine import RecommendationEngine


@pytest.fixture(scope="module")
def engine():

    return RecommendationEngine()


@pytest.fixture(scope="module")
def selected_paper(engine):

    return engine.papers.iloc[0]


def test_engine_loading(engine):

    assert len(engine.papers) > 0

    assert len(engine.papers) == len(
        engine.embeddings
    )


def test_embedding_dimensions(engine):

    assert engine.embeddings.ndim == 2

    assert engine.embeddings.shape[1] == 384


def test_get_paper(engine, selected_paper):

    paper = engine.get_paper(
        selected_paper["paper_id"]
    )

    assert paper["paper_id"] == (
        selected_paper["paper_id"]
    )


def test_recommendation_count(engine, selected_paper):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=5
    )

    assert len(recommendations) == 5


def test_selected_paper_excluded(engine, selected_paper):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=10
    )

    assert selected_paper["paper_id"] not in (
        recommendations["paper_id"].values
    )


def test_similarity_sorting(engine, selected_paper):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=10
    )

    assert recommendations[
        "similarity_score"
    ].is_monotonic_decreasing


def test_same_category(engine, selected_paper):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=10,
        same_category=True
    )

    assert not recommendations.empty

    assert all(
        recommendations["primary_category"]
        == selected_paper["primary_category"]
    )


def test_specific_category(engine, selected_paper):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=5,
        category="cs.RO"
    )

    assert not recommendations.empty

    assert all(
        recommendations["primary_category"]
        == "cs.RO"
    )


def test_similarity_range(engine, selected_paper):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=10
    )

    assert recommendations[
        "similarity_score"
    ].between(
        -1.00001,
        1.00001
    ).all()


def test_invalid_paper_id(engine):

    with pytest.raises(ValueError):

        engine.recommend(
            paper_id="invalid-paper-id"
        )


def test_invalid_top_k(engine, selected_paper):

    with pytest.raises(ValueError):

        engine.recommend(
            paper_id=selected_paper["paper_id"],
            top_k=0
        )


def test_no_duplicate_recommendations(
    engine,
    selected_paper
):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=20
    )

    assert not recommendations[
        "paper_id"
    ].duplicated().any()


def test_similarity_calculation(engine, selected_paper):

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=1
    )

    recommended_paper = recommendations.iloc[0]

    source_index = engine.paper_index[
        selected_paper["paper_id"]
    ]

    target_index = engine.paper_index[
        recommended_paper["paper_id"]
    ]

    source_vector = engine.embeddings[source_index]

    target_vector = engine.embeddings[target_index]

    expected_similarity = (
        np.dot(source_vector, target_vector)
        / (
            np.linalg.norm(source_vector)
            * np.linalg.norm(target_vector)
        )
    )

    assert np.isclose(
        recommended_paper["similarity_score"],
        expected_similarity,
        atol=1e-5
    )