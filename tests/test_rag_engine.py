import pandas as pd
import pytest

from unittest.mock import MagicMock

from src.rag.citation_validator import validate_citations

from src.rag.context_builder import build_context

from src.rag.rag_engine import RAGEngine


@pytest.fixture
def sample_papers():

    return pd.DataFrame([
        {
            "paper_id": "2501.12345",
            "title": "Machine Learning for Robotics",
            "abstract": "Research on robot navigation.",
            "primary_category": "cs.RO",
            "authors": "Example Author",
            "published": "2025-01-01",
            "hybrid_score": 0.85
        }
    ])


def test_valid_citation():

    result = validate_citations(
        "Research findings [1].",
        [{"reference_id": 1}]
    )

    assert result["valid"] is True


def test_invalid_citation():

    result = validate_citations(
        "Research findings [5].",
        [{"reference_id": 1}]
    )

    assert result["valid"] is False
    assert result["invalid_citations"] == [5]


def test_missing_citations():

    result = validate_citations(
        "No references.",
        []
    )

    assert result["has_citations"] is False


def test_context_builder(sample_papers):

    context, references = build_context(
        sample_papers
    )

    assert len(references) == 1
    assert "[1]" in context
    assert "Robotics" in context


def test_context_limit(sample_papers):

    context, references = build_context(
        sample_papers,
        max_characters=5
    )

    assert context == ""
    assert references == []


def test_empty_question():

    engine = RAGEngine(
        search_engine=MagicMock()
    )

    with pytest.raises(ValueError):

        engine.ask("")


def test_rag_generation(sample_papers):

    search_engine = MagicMock()

    search_engine.search.return_value = sample_papers

    engine = RAGEngine(
        search_engine=search_engine
    )

    engine.llm.generate = MagicMock(
        return_value="Robot navigation research [1]."
    )

    result = engine.ask(
        "How do robots navigate?"
    )

    assert result["citation_check"]["valid"]
    assert len(result["references"]) == 1


def test_empty_retrieval():

    search_engine = MagicMock()

    search_engine.search.return_value = pd.DataFrame()

    engine = RAGEngine(
        search_engine=search_engine
    )

    with pytest.raises(ValueError):

        engine.ask("Research question")