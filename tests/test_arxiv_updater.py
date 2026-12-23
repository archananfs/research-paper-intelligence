import pandas as pd

from src.collection.arxiv_updater import (
    normalize_paper_id,
    find_new_papers,
    clean_text
)


def test_normalize_paper_id():

    paper_id = "https://arxiv.org/abs/2501.12345v1"

    assert normalize_paper_id(
        paper_id
    ) == "2501.12345"


def test_multiple_versions():

    first = normalize_paper_id(
        "https://arxiv.org/abs/2501.12345v1"
    )

    second = normalize_paper_id(
        "https://arxiv.org/abs/2501.12345v3"
    )

    assert first == second


def test_clean_text():

    text = "Machine    learning\nresearch"

    assert clean_text(
        text
    ) == "Machine learning research"


def test_duplicate_removal():

    existing = pd.DataFrame({
        "paper_id": [
            "2501.12345v1",
            "2501.12346v1"
        ]
    })

    recent = pd.DataFrame({
        "paper_id": [
            "2501.12345v2",
            "2501.12347v1"
        ]
    })

    result = find_new_papers(
        existing,
        recent
    )

    assert len(result) == 1

    assert result.iloc[0]["paper_id"] == (
        "2501.12347v1"
    )


def test_no_new_papers():

    existing = pd.DataFrame({
        "paper_id": ["2501.12345v1"]
    })

    recent = pd.DataFrame({
        "paper_id": ["2501.12345v2"]
    })

    result = find_new_papers(
        existing,
        recent
    )

    assert result.empty


def test_incoming_duplicates():

    existing = pd.DataFrame({
        "paper_id": ["2501.12345v1"]
    })

    recent = pd.DataFrame({
        "paper_id": [
            "2501.12346v1",
            "2501.12346v2",
            "2501.12346v3"
        ]
    })

    result = find_new_papers(
        existing,
        recent
    )

    assert len(result) == 1