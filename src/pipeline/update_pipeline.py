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


def run_update(max_results=50, *, candidates=None):
    """Keep normal updates and selected imports on the same publishing path."""
    import sqlite3
    from contextlib import closing
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(LIVE_DIR / ".publish.sqlite3", timeout=1)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("Cannot lock catalog. Check for another updater or a read-only data folder.") from exc
        return _publish(max_results, candidates)


def _publish(max_results, candidates):
    from src.collection.domain_collector import canonical, COLUMNS

    print("\nStarting research paper update...")

    LIVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )