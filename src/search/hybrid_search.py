import numpy as np

from src.search.lexical_search import LexicalSearchEngine
from src.search.semantic_search import SemanticSearchEngine


class HybridSearchEngine:

    def __init__(
        self,
        semantic_engine=None,
        lexical_engine=None
    ):

        print("Loading hybrid search engine...")

        self.semantic_engine = (
            semantic_engine
            if semantic_engine is not None
            else SemanticSearchEngine()
        )

        self.lexical_engine = (
            lexical_engine
            if lexical_engine is not None
            else LexicalSearchEngine()
        )

        self.papers = (
            self.lexical_engine.papers
            .copy()
            .reset_index(drop=True)
        )

        self.validate_alignment()

        print("Hybrid search engine loaded.")

        print(f"Available papers: {len(self.papers)}")


    def validate_alignment(self):

        semantic_ids = (
            self.semantic_engine.papers["paper_id"]
            .astype(str)
            .tolist()
        )

        lexical_ids = (
            self.lexical_engine.papers["paper_id"]
            .astype(str)
            .tolist()
        )

        if semantic_ids != lexical_ids:

            raise ValueError(
                "Semantic and lexical paper IDs "
                "are not aligned. Regenerate TF-IDF "
                "using the embedding metadata."
            )


    @staticmethod
    def normalize_scores(scores):

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        if not np.isfinite(scores).all():

            raise ValueError(
                "Scores contain invalid values."
            )

        minimum = scores.min()
        maximum = scores.max()

        # Handle identical scores
        if np.isclose(maximum, minimum):

            return np.zeros_like(scores)

        normalized = (
            (scores - minimum)
            / (maximum - minimum)
        )

        return normalized


    def get_semantic_scores(self, query):

        query_embedding = (
            self.semantic_engine.model.encode(
                query,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
        )

        scores = (
            self.semantic_engine.embeddings
            @ query_embedding
        )

        return scores


    def search(
        self,
        query,
        top_k=10,
        alpha=0.8,
        category=None,
        method="hybrid"
    ):

        query = query.strip()

        if not query:

            raise ValueError(
                "Search query cannot be empty."
            )

        if not 0 <= alpha <= 1:

            raise ValueError(
                "Alpha must be between 0 and 1."
            )

        if top_k < 1:

            raise ValueError(
                "top_k must be at least 1."
            )

        valid_methods = [
            "hybrid",
            "semantic",
            "lexical"
        ]

        if method not in valid_methods:

            raise ValueError(
                f"Invalid search method: {method}"
            )

        # Calculate both types of similarity
        semantic_scores = self.get_semantic_scores(
            query
        )

        lexical_scores = (
            self.lexical_engine.get_scores(query)
        )

        # Normalize scores
        semantic_normalized = self.normalize_scores(
            semantic_scores
        )

        lexical_normalized = self.normalize_scores(
            lexical_scores
        )

        # Weighted score fusion
        hybrid_scores = (
            alpha * semantic_normalized
            + (1 - alpha) * lexical_normalized
        )

        results = self.papers.copy()

        # Preserve original scores
        results["semantic_score"] = semantic_scores

        results["lexical_score"] = lexical_scores

        # Store normalized scores
        results["semantic_normalized"] = (
            semantic_normalized
        )

        results["lexical_normalized"] = (
            lexical_normalized
        )

        results["hybrid_score"] = hybrid_scores

        # Select ranking method
        score_columns = {
            "hybrid": "hybrid_score",
            "semantic": "semantic_score",
            "lexical": "lexical_score"
        }

        ranking_column = score_columns[method]

        results["ranking_score"] = (
            results[ranking_column]
        )

        # Apply optional category filter
        if category and category != "All Categories":

            results = results[
                results["primary_category"] == category
            ]

        # Avoid zero-match lexical results
        if method == "lexical" or (
            method == "hybrid" and alpha == 0
        ):

            results = results[
                results["lexical_score"] > 0
            ]

        results = results.sort_values(
            by="ranking_score",
            ascending=False,
            kind="stable"
        )

        return results.head(top_k).reset_index(drop=True)


def main():

    engine = HybridSearchEngine()

    while True:

        query = input(
            "\nEnter research query (or exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = engine.search(
            query=query,
            top_k=5,
            alpha=0.8
        )

        for index, paper in results.iterrows():

            print(f"\nRank: {index + 1}")

            print(f"Title: {paper['title']}")

            print(
                f"Category: "
                f"{paper['primary_category']}"
            )

            print(
                f"Semantic score: "
                f"{paper['semantic_score']:.4f}"
            )

            print(
                f"Lexical score: "
                f"{paper['lexical_score']:.4f}"
            )

            print(
                f"Hybrid score: "
                f"{paper['hybrid_score']:.4f}"
            )

            print("-" * 60)


if __name__ == "__main__":
    main()