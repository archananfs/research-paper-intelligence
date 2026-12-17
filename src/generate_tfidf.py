from pathlib import Path

import joblib
import pandas as pd

from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "embeddings"
    / "paper_metadata.csv"
)

TFIDF_DIR = BASE_DIR / "data" / "tfidf"

VECTORIZER_PATH = TFIDF_DIR / "tfidf_vectorizer.pkl"
MATRIX_PATH = TFIDF_DIR / "tfidf_matrix.npz"
METADATA_PATH = TFIDF_DIR / "paper_metadata.csv"


def load_papers():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Paper metadata not found. "
            "Run generate_embeddings.py first."
        )

    df = pd.read_csv(
        DATA_PATH,
        dtype={"paper_id": str}
    )

    df = df.reset_index(drop=True)

    print(f"Loaded {len(df)} research papers.")

    return df


def prepare_text(df):

    texts = (
        df["title"].fillna("")
        + ". "
        + df["abstract"].fillna("")
    ).tolist()

    return texts


def generate_tfidf(texts):

    print("Generating TF-IDF vectors...")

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

    return vectorizer, tfidf_matrix


def save_artifacts(df, vectorizer, tfidf_matrix):

    TFIDF_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        vectorizer,
        VECTORIZER_PATH
    )

    save_npz(
        MATRIX_PATH,
        tfidf_matrix
    )

    df.to_csv(
        METADATA_PATH,
        index=False
    )

    print("\nTF-IDF artifacts saved successfully.")

    print(f"Matrix shape: {tfidf_matrix.shape}")

    print(
        f"Vocabulary size: "
        f"{len(vectorizer.vocabulary_)}"
    )

    print(f"Non-zero values: {tfidf_matrix.nnz}")

    print(f"Saved to: {TFIDF_DIR}")


def main():

    df = load_papers()

    texts = prepare_text(df)

    vectorizer, tfidf_matrix = generate_tfidf(texts)

    save_artifacts(
        df,
        vectorizer,
        tfidf_matrix
    )


if __name__ == "__main__":
    main()