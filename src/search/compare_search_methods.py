from pathlib import Path

import pandas as pd

from src.search.hybrid_search import HybridSearchEngine


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports"


def main():

    engine = HybridSearchEngine()

    queries = [
        "Transformer-based object detection",
        "SLAM for autonomous robots",
        "Few-shot learning",
        "Predicting future weather conditions",
        "Large language model reasoning",
        "Medical image segmentation",
        "Reinforcement learning for robot control",
        "Neural machine translation"
    ]

    methods = [
        "lexical",
        "semantic",
        "hybrid"
    ]

    records = []

    for query in queries:

        print("\n" + "=" * 70)
        print(f"Query: {query}")
        print("=" * 70)

        for method in methods:

            results = engine.search(
                query=query,
                top_k=5,
                alpha=0.8,
                method=method
            )

            print(f"\nMethod: {method.upper()}")

            for index, paper in results.iterrows():

                print(
                    f"{index + 1}. {paper['title']}"
                )

                records.append({
                    "query": query,
                    "method": method,
                    "rank": index + 1,
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "category": paper["primary_category"],
                    "semantic_score": paper["semantic_score"],
                    "lexical_score": paper["lexical_score"],
                    "hybrid_score": paper["hybrid_score"],
                    "ranking_score": paper["ranking_score"]
                })

    comparison_df = pd.DataFrame(records)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        REPORT_DIR / "search_method_comparison.csv"
    )

    comparison_df.to_csv(
        output_path,
        index=False
    )

    print("\nComparison saved successfully.")

    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()