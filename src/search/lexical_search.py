from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from src.shared.catalog import get_tfidf_directory


BASE_DIR = Path(__file__).resolve().parents[1]

#TFIDF_DIR = BASE_DIR / "data" / "tfidf"

#VECTORIZER_PATH = TFIDF_DIR / "tfidf_vectorizer.pkl"
#MATRIX_PATH = TFIDF_DIR / "tfidf_matrix.npz"
#METADATA_PATH = TFIDF_DIR / "paper_metadata.csv"


class LexicalSearchEngine:

    def __init__(self):
        tfidf_dir = get_tfidf_directory()

        VECTORIZER_PATH = (
                tfidf_dir / "tfidf_vectorizer.pkl"
        )

        MATRIX_PATH = (
                tfidf_dir / "tfidf_matrix.npz"
        )

        METADATA_PATH = (
                tfidf_dir / "paper_metadata.csv"
        )

        required_files = [
            VECTORIZER_PATH,
            MATRIX_PATH,
            METADATA_PATH
        ]

        for path in required_files:

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing file: {path}. "
                    "Run generate_tfidf.py first."
                )

        self.vectorizer = joblib.load(
            VECTORIZER_PATH
        )

        self.tfidf_matrix = load_npz(
            MATRIX_PATH
        )

        self.papers = pd.read_csv(
            METADATA_PATH,
            dtype={"paper_id": str}
        ).reset_index(drop=True)

        if len(self.papers) != self.tfidf_matrix.shape[0]:

            raise ValueError(
                "TF-IDF matrix and paper metadata "
                "do not match."
            )

        print("Lexical search engine loaded.")


    def get_scores(self, query):

        query = query.strip()

        if not query:

            raise ValueError(
                "Search query cannot be empty."
            )

        # Transform query using existing vocabulary
        query_vector = self.vectorizer.transform(
            [query]
        )

        # Cosine similarity for normalized vectors
        scores = (
            self.tfidf_matrix @ query_vector.T
        ).toarray().ravel()

        return scores


    def search(
        self,
        query,
        top_k=10,
        category=None
    ):

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        scores = self.get_scores(query)

        results = self.papers.copy()

        results["lexical_score"] = scores

        # Remove papers with no matching terms
        results = results[
            results["lexical_score"] > 0
        ]

        if category and category != "All Categories":

            results = results[
                results["primary_category"] == category
            ]

        results = results.sort_values(
            by="lexical_score",
            ascending=False
        )

        return results.head(top_k).reset_index(drop=True)


def main():

    engine = LexicalSearchEngine()

    while True:

        query = input(
            "\nEnter keyword query (or exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = engine.search(
            query=query,
            top_k=5
        )

        if results.empty:

            print("No matching papers found.")
            continue

        for index, paper in results.iterrows():

            print(f"\nRank: {index + 1}")
            print(f"Title: {paper['title']}")
            print(f"Category: {paper['primary_category']}")

            print(
                f"Lexical score: "
                f"{paper['lexical_score']:.4f}"
            )

            print("-" * 60)


if __name__ == "__main__":
    main()