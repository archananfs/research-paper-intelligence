import json
import os
import shutil
import uuid

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import save_npz
from sentence_transformers import SentenceTransformer

from src.collection.arxiv_updater import (
    fetch_recent_papers,
    find_new_papers
)

from src.shared.catalog import (
    LIVE_DIR,
    CURRENT_FILE,
    get_embedding_directory
)

from src.indexing.generate_tfidf import generate_tfidf


def run_update(max_results=50):

    print("\nStarting research paper update...")

    LIVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load current collection
    embedding_dir = get_embedding_directory()

    existing_df = pd.read_csv(
        embedding_dir / "paper_metadata.csv",
        dtype={"paper_id": str}
    )

    existing_embeddings = np.load(
        embedding_dir / "paper_embeddings.npy"
    )

    with open(
        embedding_dir / "embedding_metadata.json",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if len(existing_df) != len(existing_embeddings):

        raise ValueError(
            "Existing embeddings and metadata mismatch."
        )

    if not metadata.get("normalized"):

        raise ValueError(
            "Expected normalized embeddings."
        )

    print(f"Existing papers: {len(existing_df)}")

    # Retrieve new research papers
    recent_df = fetch_recent_papers(
        max_results=max_results
    )

    print(f"Recent papers: {len(recent_df)}")

    new_df = find_new_papers(
        existing_df,
        recent_df
    )

    print(f"New unique papers: {len(new_df)}")

    if new_df.empty:

        print("No new papers found.")

        return {
            "new_papers": 0,
            "total_papers": len(existing_df)
        }

    # Combine existing and new papers
    combined_df = pd.concat(
        [existing_df, new_df],
        ignore_index=True
    )

    # Prepare new paper text
    new_texts = (
        new_df["title"].fillna("")
        + ". "
        + new_df["abstract"].fillna("")
    ).tolist()

    # Load original embedding model
    model = SentenceTransformer(
        metadata["model_name"]
    )

    print("Generating new embeddings...")

    new_embeddings = model.encode(
        new_texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    # Append new embeddings
    combined_embeddings = np.vstack([
        existing_embeddings,
        new_embeddings
    ])

    # Regenerate complete TF-IDF matrix
    print("Rebuilding TF-IDF index...")

    all_texts = (
        combined_df["title"].fillna("")
        + ". "
        + combined_df["abstract"].fillna("")
    ).tolist()

    vectorizer, tfidf_matrix = generate_tfidf(
        all_texts
    )

    # Validate row alignment
    if not (
        len(combined_df)
        == combined_embeddings.shape[0]
        == tfidf_matrix.shape[0]
    ):

        raise ValueError(
            "Search index alignment failed."
        )

    if not np.isfinite(combined_embeddings).all():

        raise ValueError(
            "Invalid embedding values detected."
        )

    # Create a new collection version
    timestamp = datetime.now(timezone.utc)

    version = (
        timestamp.strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    version_dir = LIVE_DIR / version

    new_embedding_dir = version_dir / "embeddings"

    new_tfidf_dir = version_dir / "tfidf"

    try:

        new_embedding_dir.mkdir(
            parents=True
        )

        new_tfidf_dir.mkdir(
            parents=True
        )

        # Save semantic search artifacts
        np.save(
            new_embedding_dir / "paper_embeddings.npy",
            combined_embeddings
        )

        combined_df.to_csv(
            new_embedding_dir / "paper_metadata.csv",
            index=False
        )

        metadata["number_of_papers"] = len(
            combined_df
        )

        metadata["last_updated"] = (
            timestamp.isoformat()
        )

        with open(
            new_embedding_dir / "embedding_metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        # Save lexical search artifacts
        joblib.dump(
            vectorizer,
            new_tfidf_dir / "tfidf_vectorizer.pkl"
        )

        save_npz(
            new_tfidf_dir / "tfidf_matrix.npz",
            tfidf_matrix
        )

        combined_df.to_csv(
            new_tfidf_dir / "paper_metadata.csv",
            index=False
        )

        # Save newly discovered papers
        new_df.to_csv(
            version_dir / "new_papers.csv",
            index=False
        )

        # Save update information
        update_info = {
            "version": version,
            "updated_at": timestamp.isoformat(),
            "previous_papers": len(existing_df),
            "new_papers": len(new_df),
            "total_papers": len(combined_df),
            "embedding_shape": list(
                combined_embeddings.shape
            ),
            "tfidf_shape": list(
                tfidf_matrix.shape
            )
        }

        with open(
            version_dir / "update_info.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                update_info,
                file,
                indent=4
            )

        # Publish only after successful generation
        temp_file = LIVE_DIR / f"{version}.tmp"

        temp_file.write_text(
            version,
            encoding="utf-8"
        )

        os.replace(
            temp_file,
            CURRENT_FILE
        )

    except Exception:

        shutil.rmtree(
            version_dir,
            ignore_errors=True
        )

        raise

    print("\nUpdate completed successfully.")
    print(f"New papers: {len(new_df)}")
    print(f"Total papers: {len(combined_df)}")
    print(f"Collection version: {version}")

    return update_info


if __name__ == "__main__":

    run_update(max_results=50)