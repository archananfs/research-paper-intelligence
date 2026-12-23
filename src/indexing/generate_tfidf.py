import joblib
import pandas as pd

from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.shared.catalog import get_catalog_directory


# ==================================================
# 1. LOAD RESEARCH PAPERS
# ==================================================

def load_papers(data_path):

    if not data_path.exists():

        raise FileNotFoundError(
            f"Paper metadata not found: {data_path}. "
            "Run generate_embeddings.py first."
        )

    df = pd.read_csv(
        data_path,
        dtype={"paper_id": str}
    )

    df = df.reset_index(drop=True)

    # Validate required columns
    required_columns = [
        "paper_id",
        "title",
        "abstract",
        "primary_category"
    ]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Validate dataset
    if df.empty:

        raise ValueError(
            "Research paper dataset is empty."
        )

    if df["paper_id"].isna().any():

        raise ValueError(
            "Missing paper IDs detected."
        )

    if df["paper_id"].duplicated().any():

        raise ValueError(
            "Duplicate paper IDs detected."
        )

    print(f"Loaded {len(df)} research papers.")
    print(f"Source: {data_path}")

    return df


# ==================================================
# 2. PREPARE TEXT
# ==================================================

def prepare_text(df):

    texts = (
        df["title"].fillna("")
        + ". "
        + df["abstract"].fillna("")
    ).tolist()

    return texts


# ==================================================
# 3. GENERATE TF-IDF VECTORS
# ==================================================

def generate_tfidf(texts):

    print("\nGenerating TF-IDF vectors...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=40000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        norm="l2"
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    print(
        f"TF-IDF matrix shape: {tfidf_matrix.shape}"
    )

    return vectorizer, tfidf_matrix


# ==================================================
# 4. SAVE TF-IDF ARTIFACTS
# ==================================================

def save_artifacts(
    df,
    vectorizer,
    tfidf_matrix,
    tfidf_dir
):

    tfidf_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    vectorizer_path = (
        tfidf_dir / "tfidf_vectorizer.pkl"
    )

    matrix_path = (
        tfidf_dir / "tfidf_matrix.npz"
    )

    metadata_path = (
        tfidf_dir / "paper_metadata.csv"
    )

    # Validate matrix alignment
    if len(df) != tfidf_matrix.shape[0]:

        raise ValueError(
            "TF-IDF matrix and paper metadata mismatch."
        )

    # Save trained vectorizer
    joblib.dump(
        vectorizer,
        vectorizer_path
    )

    # Save sparse matrix
    save_npz(
        matrix_path,
        tfidf_matrix
    )

    # Save corresponding metadata
    df.to_csv(
        metadata_path,
        index=False
    )

    print("\nTF-IDF artifacts saved successfully.")

    print(
        f"Number of papers: {len(df)}"
    )

    print(
        f"Matrix shape: {tfidf_matrix.shape}"
    )

    print(
        f"Vocabulary size: "
        f"{len(vectorizer.vocabulary_)}"
    )

    print(
        f"Non-zero values: {tfidf_matrix.nnz}"
    )

    # Calculate matrix sparsity
    total_elements = (
        tfidf_matrix.shape[0]
        * tfidf_matrix.shape[1]
    )

    sparsity = (
        1 - tfidf_matrix.nnz / total_elements
    ) * 100

    print(f"Matrix sparsity: {sparsity:.2f}%")

    print(f"Saved to: {tfidf_dir}")


# ==================================================
# 5. MAIN EXECUTION
# ==================================================

def main():

    print("\n" + "=" * 60)
    print("TF-IDF INDEX GENERATION")
    print("=" * 60)

    # Resolve active collection once
    catalog_dir = get_catalog_directory()

    data_path = (
        catalog_dir
        / "embeddings"
        / "paper_metadata.csv"
    )

    tfidf_dir = catalog_dir / "tfidf"

    print(f"Active collection: {catalog_dir}")

    # Load dataset
    df = load_papers(data_path)

    # Prepare text
    texts = prepare_text(df)

    # Generate TF-IDF matrix
    vectorizer, tfidf_matrix = generate_tfidf(
        texts
    )

    # Save artifacts
    save_artifacts(
        df,
        vectorizer,
        tfidf_matrix,
        tfidf_dir
    )

    print("\nTF-IDF generation completed successfully.")


if __name__ == "__main__":
    main()