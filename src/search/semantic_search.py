import json

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.shared.catalog import get_embedding_directory


class SemanticSearchEngine:
    def __init__(self):

        print("\nInitializing Semantic Search Engine...", flush=True)

        # Load active embedding directory
        self.embedding_dir = get_embedding_directory()

        print(
            f"Embedding directory: {self.embedding_dir}",
            flush=True
        )

        self.embedding_path = (
                self.embedding_dir / "paper_embeddings.npy"
        )

        self.paper_path = (
                self.embedding_dir / "paper_metadata.csv"
        )

        self.metadata_path = (
                self.embedding_dir / "embedding_metadata.json"
        )

        # Validate required files
        required_files = [
            self.embedding_path,
            self.paper_path,
            self.metadata_path
        ]

        for file_path in required_files:

            print(f"Checking: {file_path}", flush=True)

            if not file_path.exists():
                raise FileNotFoundError(
                    f"Missing file: {file_path}"
                )

        # Load metadata
        print("Loading metadata...", flush=True)

        with open(
                self.metadata_path,
                "r",
                encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        # Load embeddings
        print("Loading embeddings...", flush=True)

        self.embeddings = np.load(
            self.embedding_path
        )

        # Load paper metadata
        print("Loading research papers...", flush=True)

        self.papers = pd.read_csv(
            self.paper_path,
            dtype={"paper_id": str}
        ).reset_index(drop=True)

        # Validate alignment
        if len(self.papers) != len(self.embeddings):
            raise ValueError(
                "Paper metadata and embeddings do not match."
            )

        if self.embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array."
            )

        if (
                self.embeddings.shape[1]
                != self.metadata["embedding_dimension"]
        ):
            raise ValueError(
                "Embedding dimension mismatch."
            )

        # Load transformer from local cache
        print("Loading Sentence Transformer...", flush=True)

        print(
            f"Model: {self.metadata['model_name']}",
            flush=True
        )

        self.model = SentenceTransformer(
            self.metadata["model_name"],
            device="cpu",
            local_files_only=True
        )

        print("Sentence Transformer loaded.", flush=True)

        print(
            f"Available papers: {len(self.papers)}",
            flush=True
        )

        print(
            f"Embedding shape: {self.embeddings.shape}",
            flush=True
        )

        print(
            "Semantic search engine ready.",
            flush=True
        )

    def search(
        self,
        query,
        top_k=10,
        category=None
    ):

        query = query.strip()

        if not query:

            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k < 1:

            raise ValueError(
                "top_k must be at least 1."
            )

        # Convert query into embedding
        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Calculate cosine similarity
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

        if results.empty:

            print("No matching papers found.")
            continue

        for index, paper in results.iterrows():

            print(f"\nRank: {index + 1}")

            print(f"Title: {paper['title']}")

            print(
                f"Category: {paper['primary_category']}"
            )

            print(
                f"Similarity: "
                f"{paper['similarity_score']:.4f}"
            )

            print("-" * 60)


if __name__ == "__main__":

    main()