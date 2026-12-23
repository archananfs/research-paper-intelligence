import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "raw"
    / "arxiv_classification_dataset.csv"
)

EMBEDDING_DIR = BASE_DIR / "data" / "embeddings"

EMBEDDING_PATH = EMBEDDING_DIR / "paper_embeddings.npy"
PAPER_PATH = EMBEDDING_DIR / "paper_metadata.csv"
METADATA_PATH = EMBEDDING_DIR / "embedding_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_papers():

    print("Loading research papers...")

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(
        subset=["paper_id", "title", "abstract"]
    )

    df = df.drop_duplicates(
        subset=["paper_id"]
    ).reset_index(drop=True)

    print(f"Total papers: {len(df)}")

    return df

def prepare_text(df):

    print("Preparing paper text...")

    texts = (
        df["title"].astype(str)
        + ". "
        + df["abstract"].astype(str)
    ).tolist()

    return texts

def generate_embeddings(texts):

    print("Loading Sentence Transformer model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings

def save_embeddings(df, embeddings):

    EMBEDDING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(EMBEDDING_PATH, embeddings)

    # Preserve the exact row order of embeddings
    df.to_csv(PAPER_PATH, index=False)

    metadata = {
        "model_name": MODEL_NAME,
        "number_of_papers": len(df),
        "embedding_dimension": embeddings.shape[1],
        "normalized": True,
        "text_features": ["title", "abstract"]
    }

    with open(
        METADATA_PATH, "w", encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nEmbeddings saved successfully!")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Saved to: {EMBEDDING_PATH}")

def main():

    df = load_papers()

    texts = prepare_text(df)

    embeddings = generate_embeddings(texts)

    save_embeddings(df, embeddings)

if __name__ == "__main__":
    main()