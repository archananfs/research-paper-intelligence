from pathlib import Path

import numpy as np
import pandas as pd
from src.shared.catalog import get_embedding_directory



# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

# EMBEDDING_DIR = BASE_DIR / "data" / "embeddings"

#EMBEDDING_PATH = EMBEDDING_DIR / "paper_embeddings.npy"

# PAPER_PATH = EMBEDDING_DIR / "paper_metadata.csv"


class RecommendationEngine:

    def __init__(self):
        embedding_dir = get_embedding_directory()

        EMBEDDING_PATH = (
                embedding_dir / "paper_embeddings.npy"
        )

        PAPER_PATH = (
                embedding_dir / "paper_metadata.csv"
        )

        # Check whether required files exist
        if not EMBEDDING_PATH.exists():
            raise FileNotFoundError(
                "Paper embeddings not found. "
                "Run generate_embeddings.py first."
            )

        if not PAPER_PATH.exists():
            raise FileNotFoundError(
                "Paper metadata not found."
            )

        # Load embeddings and paper metadata
        self.embeddings = np.load(EMBEDDING_PATH)

        self.papers = pd.read_csv(
            PAPER_PATH,
            dtype={"paper_id": str}
        ).reset_index(drop=True)

        # Validate data
        if self.embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array."
            )

        if len(self.papers) != len(self.embeddings):
            raise ValueError(
                "Paper metadata and embeddings do not match."
            )

        if self.papers["paper_id"].duplicated().any():
            raise ValueError(
                "Duplicate paper IDs detected."
            )

        # Map paper IDs to embedding indices
        self.paper_index = {
            paper_id: index
            for index, paper_id
            in enumerate(self.papers["paper_id"])
        }

        print("Recommendation engine loaded.")
        print(f"Available papers: {len(self.papers)}")
        print(f"Embedding shape: {self.embeddings.shape}")


    def get_paper(self, paper_id):

        paper_id = str(paper_id)

        if paper_id not in self.paper_index:
            raise ValueError(
                f"Paper ID not found: {paper_id}"
            )

        index = self.paper_index[paper_id]

        return self.papers.iloc[index].copy()


    def recommend(
        self,
        paper_id,
        top_k=10,
        same_category=False,
        category=None
    ):

        paper_id = str(paper_id)

        if paper_id not in self.paper_index:
            raise ValueError(
                f"Paper ID not found: {paper_id}"
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        # Find selected paper index
        selected_index = self.paper_index[paper_id]

        selected_paper = self.papers.iloc[selected_index]

        # Retrieve selected paper embedding
        selected_embedding = self.embeddings[
            selected_index
        ]

        # Calculate cosine similarity
        similarity_scores = (
            self.embeddings @ selected_embedding
        )

        # Copy paper metadata
        results = self.papers.copy()

        results["similarity_score"] = similarity_scores

        # Exclude selected paper
        results = results[
            results["paper_id"] != paper_id
        ]

        # Recommend papers from the same category
        if same_category:

            selected_category = selected_paper[
                "primary_category"
            ]

            results = results[
                results["primary_category"]
                == selected_category
            ]

        # Optional category filter
        if category and category != "All Categories":

            results = results[
                results["primary_category"] == category
            ]

        # Sort recommendations
        results = results.sort_values(
            by="similarity_score",
            ascending=False
        )

        # Return top K recommendations
        return results.head(top_k).reset_index(drop=True)


def main():

    engine = RecommendationEngine()

    # Select first paper for demonstration
    selected_paper = engine.papers.iloc[0]

    print("\nSelected Research Paper")
    print("=" * 70)

    print(f"Title: {selected_paper['title']}")

    print(
        f"Category: "
        f"{selected_paper['primary_category']}"
    )

    print(f"Paper ID: {selected_paper['paper_id']}")

    recommendations = engine.recommend(
        paper_id=selected_paper["paper_id"],
        top_k=5
    )

    print("\nRecommended Research Papers")
    print("=" * 70)

    for index, paper in recommendations.iterrows():

        print(f"\nRank: {index + 1}")
        print(f"Title: {paper['title']}")
        print(f"Category: {paper['primary_category']}")

        print(
            f"Similarity: "
            f"{paper['similarity_score']:.4f}"
        )

        print("-" * 70)


if __name__ == "__main__":
    main()