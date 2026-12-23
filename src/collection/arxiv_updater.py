import re
import time
import requests
import pandas as pd
import xml.etree.ElementTree as ET


API_URL = "https://export.arxiv.org/api/query"

CATEGORIES = [
    "cs.AI",
    "cs.LG",
    "cs.CV",
    "cs.CL",
    "cs.RO"
]

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom"
}


def clean_text(text):

    return " ".join((text or "").split())


def normalize_paper_id(paper_id):

    paper_id = str(paper_id).strip()

    # Remove arXiv URL prefix
    paper_id = paper_id.split("/abs/")[-1]

    # Remove version numbers such as v1 and v2
    paper_id = re.sub(r"v\d+$", "", paper_id)

    return paper_id


def parse_entry(entry):

    def get_text(path):

        return clean_text(
            entry.findtext(
                path,
                default="",
                namespaces=NS
            )
        )

    primary = entry.find(
        "arxiv:primary_category",
        NS
    )

    if primary is None:
        return None

    primary_category = primary.attrib.get(
        "term", ""
    )

    authors = [
        clean_text(
            author.findtext(
                "atom:name",
                default="",
                namespaces=NS
            )
        )
        for author in entry.findall(
            "atom:author", NS
        )
    ]

    categories = [
        item.attrib.get("term", "")
        for item in entry.findall(
            "atom:category", NS
        )
    ]

    paper = {
        "paper_id": get_text("atom:id"),
        "title": get_text("atom:title"),
        "abstract": get_text("atom:summary"),
        "authors": ", ".join(authors),
        "published": get_text("atom:published"),
        "primary_category": primary_category,
        "categories": ", ".join(categories)
    }

    if not all([
        paper["paper_id"],
        paper["title"],
        paper["abstract"]
    ]):
        return None

    return paper


def fetch_recent_papers(max_results=50):

    papers = []

    headers = {
        "User-Agent": "ResearchPaperIntelligence/1.0"
    }

    with requests.Session() as session:

        for category in CATEGORIES:

            print(f"Fetching papers from {category}")

            params = {
                "search_query": f"cat:{category}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "submittedDate",
                "sortOrder": "descending"
            }

            response = session.get(
                API_URL,
                params=params,
                headers=headers,
                timeout=60
            )

            response.raise_for_status()

            root = ET.fromstring(response.content)

            entries = root.findall(
                "atom:entry",
                NS
            )

            if not entries:
                raise RuntimeError(
                    f"No entries returned for {category}."
                )

            for entry in entries:

                paper = parse_entry(entry)

                if paper is None:
                    continue

                if paper["primary_category"] != category:
                    continue

                papers.append(paper)

            time.sleep(3.1)

    if not papers:
        raise RuntimeError(
            "No valid research papers retrieved."
        )

    return pd.DataFrame(papers)


def find_new_papers(existing_df, recent_df):

    existing_ids = set(
        existing_df["paper_id"].map(
            normalize_paper_id
        )
    )

    recent_df = recent_df.copy()

    recent_df["_normalized_id"] = (
        recent_df["paper_id"].map(
            normalize_paper_id
        )
    )

    recent_df = recent_df.drop_duplicates(
        subset="_normalized_id"
    )

    new_papers = recent_df[
        ~recent_df["_normalized_id"].isin(
            existing_ids
        )
    ]

    return (
        new_papers
        .drop(columns="_normalized_id")
        .reset_index(drop=True)
    )


if __name__ == "__main__":

    papers = fetch_recent_papers(
        max_results=10
    )

    print("\nResearch papers retrieved:")

    print(
        papers[
            ["title", "primary_category"]
        ].head(10)
    )

    print(f"\nTotal papers: {len(papers)}")