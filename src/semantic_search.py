import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]

EMBEDDING_DIR = BASE_DIR / "data" / "embeddings"

EMBEDDING_PATH = EMBEDDING_DIR / "paper_embeddings.npy"
PAPER_PATH = EMBEDDING_DIR / "paper_metadata.csv"
METADATA_PATH = EMBEDDING_DIR / "embedding_metadata.json"

class SemanticSearchEngine:

    def __init__(self):

        if not EMBEDDING_PATH.exists():
            raise FileNotFoundError(
                "Embeddings not found. Run "
                "python src/generate_embeddings.py first."
            )

        with open(
            METADATA_PATH, "r", encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        self.model = SentenceTransformer(
            self.metadata["model_name"]
        )

        self.embeddings = np.load(EMBEDDING_PATH)

        self.papers = pd.read_csv(PAPER_PATH)

        if len(self.papers) != len(self.embeddings):
            raise ValueError(
                "Paper metadata and embeddings do not match."
            )

        print("Semantic search engine loaded.")
        print(f"Available papers: {len(self.papers)}")

    def search(self, query, top_k=10, category=None):

        query = query.strip()

        if not query:
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        # Convert the query into an embedding
        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Cosine similarity for normalized vectors
        similarity_scores = (
            self.embeddings @ query_embedding
        )

        # Create a copy of the paper dataset
        results = self.papers.copy()

        results["similarity_score"] = similarity_scores

        # Optional category filtering
        if category and category != "All Categories":

            results = results[
                results["primary_category"] == category
            ]

        # Sort from highest to lowest similarity
        results = results.sort_values(
            by="similarity_score",
            ascending=False
        )

        return results.head(top_k).reset_index(drop=True)

def main():

    engine = SemanticSearchEngine()

    while True:

        query = input(
            "\nEnter your research query (or 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Please enter a query.")
            continue

        results = engine.search(
            query=query,
            top_k=5
        )

        for index, paper in results.iterrows():

            print(f"\nRank: {index + 1}")
            print(f"Title: {paper['title']}")
            print(f"Category: {paper['primary_category']}")
            print(
                f"Similarity: "
                f"{paper['similarity_score']:.4f}"
            )

            print("-" * 60)

if __name__ == "__main__":
    main()