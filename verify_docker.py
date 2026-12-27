"""Check the local Research Paper Intelligence services. Python 3.10+, standard library."""
import argparse
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

API = "http://127.0.0.1:8000"
UI = "http://127.0.0.1:8501"
QUESTION = "How can a robot navigate an unfamiliar indoor environment?"
CATEGORIES = {"cs.RO", "cs.LG", "cs.AI", "cs.CL", "cs.CV"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def request(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        with exc:
            detail = exc.read(400).decode(errors="replace")
        raise RuntimeError(f"{path} HTTP {exc.code}: {detail}") from exc


def ready(url, api=False):
    end = time.monotonic() + 60
    while True:
        try:
            with urlopen(url, timeout=4) as response:
                if api:
                    require(json.load(response).get("status") == "ok", "Unexpected health response")
                else:
                    require(response.read().strip().lower() == b"ok", "Unexpected Streamlit response")
            return
        except (OSError, ValueError):
            if time.monotonic() >= end:
                raise
            time.sleep(2)


def main(ollama=False):
    failures = []
    def check(name, run):
        print(f"Checking {name} ... ", end="", flush=True)
        try:
            result = run()
            print("PASS")
            return result
        except Exception as exc:
            failures.append(name)
            print(f"FAIL - {exc}")
            return None

    check("Streamlit health", lambda: ready(UI + "/_stcore/health"))
    check("FastAPI health", lambda: ready(API + "/health", True))
    if "FastAPI health" in failures:
        print("API requests skipped. Check docker compose logs --tail 80 api encoder")
        return 1

    def papers():
        page = request("/papers?limit=1")
        require(page["total"] > 0 and len(page["papers"]) == 1, "No paper returned")
        paper = page["papers"][0]
        require(paper.get("paper_id") and paper.get("abstract"), "Missing paper ID or abstract")
        require(paper["primary_category"] in CATEGORIES, "Unknown primary category")
        return paper

    paper = check("Paper catalog", papers)
    if paper:
        def classify():
            result = request("/classify", {"title": paper.get("title", ""), "abstract": paper["abstract"]})
            require(result["primary_category"] in CATEGORIES, "Invalid prediction")
        check("Saved classifier", classify)

        def recommend():
            pid = str(paper["paper_id"])
            rows = request("/recommend", {"paper_id": pid, "top_k": 3})["results"]
            require(0 < len(rows) <= 3, "Expected 1 to 3 recommendations")
            require(all(str(row["paper_id"]) != pid for row in rows), "Source paper recommended itself")
        check("Recommendations", recommend)

    def search(method):
        result = request("/search", {"query": QUESTION, "method": method, "top_k": 3})
        require(result["method"] == method, "Unexpected search method")
        rows = result["results"]
        require(0 < len(rows) <= 3 and all(row.get("title") for row in rows), "Expected 1 to 3 titled papers")

    for method in ("lexical", "semantic", "hybrid"):
        check(method + " search", lambda: search(method))

    if ollama:
        def ask():
            answer = request("/ask", {"question": QUESTION, "top_k": 3}, timeout=300)["answer"]
            require(isinstance(answer, str) and answer.strip(), "Empty answer")
        check("Research assistant response", ask)
    else:
        print("Ollama skipped. Add --ollama to request an answer.")

    if failures:
        print("Failed checks:", ", ".join(failures))
        print("Inspect docker compose ps -a and docker compose logs --tail 80")
        return 1
    print("All requested checks passed.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama", action="store_true", help="Also test /ask (up to five minutes)")
    raise SystemExit(main(parser.parse_args().ollama))
