from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

LIVE_DIR = DATA_DIR / "live"

CURRENT_FILE = LIVE_DIR / "current.txt"


def get_catalog_directory():

    if CURRENT_FILE.exists():

        version = CURRENT_FILE.read_text(
            encoding="utf-8"
        ).strip()

        directory = LIVE_DIR / version

        if directory.is_dir():
            return directory

        raise FileNotFoundError(
            "Active research collection is missing."
        )

    # Original collection before first update
    return DATA_DIR


def get_embedding_directory():

    return get_catalog_directory() / "embeddings"


def get_tfidf_directory():

    return get_catalog_directory() / "tfidf"


def get_paper_metadata():

    return (
        get_embedding_directory()
        / "paper_metadata.csv"
    )