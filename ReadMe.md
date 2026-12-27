# Research Paper Intelligence

Search arXiv by meaning or keyword, save papers to a reading list and compare uploaded PDFs with page-level evidence. A Streamlit interface and a FastAPI service share the same Python search and classification modules. Ollama runs the optional language model locally.

[Quick start](#quick-start) · [Walkthrough](#a-research-workflow) · [Architecture](#system-architecture) · [Model results](#classification-results) · [Retrieval](#retrieval-evaluation) · [PDF tools](#pdf-research-tools) · [API](#fastapi-backend) · [Docker](#docker-on-windows) · [Release checks](#release-checks)

| Training snapshot | Search representation | Best baseline accuracy | Assistant evidence |
| --- | --- | --- | --- |
| 1,500 papers · 5 categories | TF-IDF + 384-dimensional embeddings | 72.33% · 217 of 300 | Abstracts or uploaded PDFs |

> **Version 1 release candidate.** The last reported live PDF literature review returned no validated draft. The revised prompts passed simulated tests. A [live retest](#pdf-review-retest) is pending.

<!-- product-screenshots -->

## Product screenshots

![Dashboard with collection statistics and paper cards](docs/screenshots/dashboard.png)

![Hybrid search results with relevance scores](docs/screenshots/search.png)

![PDF reader with a page and its cited evidence](docs/screenshots/pdf.png)

<!-- end-product-screenshots -->

## Quick start

Use Python 3.11 or 3.12. In the PyCharm PowerShell terminal, open the repository root containing `manage.py`, `app/` and `src/`. Activate the project environment if you already have one.

```powershell
python manage.py setup
python manage.py start
```

Open [the dashboard](http://127.0.0.1:8501) or [the API explorer](http://127.0.0.1:8000/docs). On later launches, run **only** `python manage.py start`. Press **Ctrl+C** in that terminal to stop both local processes.

| Command | When to use it |
| --- | --- |
| `python manage.py setup` | On first use or to repair the initial indexes. Creates or reuses a Python environment, checks dependencies, prepares missing artifacts and verifies encoder dimensions. |
| `python manage.py check` | Validate the classifier, paper ID order, embedding dimensions and TF-IDF matrix. Also reports whether Ollama is available. |
| `python manage.py start` | Validate local artifacts, launch Streamlit and FastAPI, and wait for both health endpoints. |
| `python manage.py start --docker` | Build and start the [configured Compose services](#run-the-project-with-compose) in the background. Stop with `docker compose stop`. |

First setup may need internet access for Python packages, arXiv and the embedding model. When the classifier and indexes are valid, setup reuses them. It stages repairs and keeps displaced outputs under `.setup-backups/`. For a broken live snapshot, restore a consistent collection before retrying. Keep the scheduled updater separate from startup.

**Optional AI features.** [Connect Ollama](#connect-ollama) for generated answers and literature reviews. Browsing, search, classification and evidence-only comparison work independently of Ollama.

## A research workflow

Start with the question *How can a robot navigate an unfamiliar indoor environment?*

1. In **Explore Papers**, select Robotics (`cs.RO`). Leave the title and abstract fields blank to browse the whole category.
2. In **Hybrid Search**, enter the question. Compare the results with a keyword search for `SLAM`. The two searches may surface different approaches to the same problem.
3. Choose **Find similar** on a result. Compare approaches from robotics and computer vision.
4. Choose **Save paper**. In **Saved Papers**, enter a collection name such as *Indoor navigation*, set the status to *Reading* and add a note.
5. Ask **AI Research Assistant** which methods the abstracts describe. Check a citation against its source. For full-text evidence, open the [PDF tools](#pdf-research-tools).

### What persists

| Data | Location and lifetime |
| --- | --- |
| Bookmarks, collections, reading status and notes | `data/personal/reading.sqlite3` survives restarts. This is a shared local database for one installation. Anyone with access to the app can view the saved items. |
| PDF uploads, extracted passages and chat history | Held in the Streamlit session. Download answers, CSV comparisons or Markdown reviews before clearing the session. |
| Classifier and training snapshot | `models/` and `data/raw/`. Preserve these to reproduce the original experiment. |
| Search collection | Initial indexes under `data/embeddings/` and `data/tfidf/`. A live update selects a versioned snapshot through `data/live/current.txt`. |

Use **Settings** in the Streamlit menu to switch light and dark themes. Custom palettes require Streamlit 1.51+ and `.streamlit/config.toml`.

## First-time setup

The [launcher](#quick-start) is the default. Use the individual steps below to inspect a stage or debug setup. Stop any running services before rebuilding indexes.

### 1. Configure Python on Windows

Use Python 3.11 and open the folder containing `app/`, `src/` and `requirements.txt` in PyCharm. Skip environment creation if you already have a project interpreter.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Select `.venv\Scripts\python.exe` as the PyCharm interpreter. If PowerShell blocks activation, use that executable in place of `python` in the commands below.

The project uses pandas, NumPy, SciPy, scikit-learn, joblib, requests, Matplotlib, Plotly, Streamlit, Sentence Transformers and pytest. Initial paper collection and model downloads require internet access. Local search uses the saved indexes and cached embedding model.

### 2. Collect papers and train the classifier

Run the collector only when you need a new dataset. It writes to the original training CSV, so preserve your experimental snapshot before rerunning it.

```powershell
python -m src.collection.build_classification_dataset
python -m src.validation.verify_classification_data
python -m src.classification.train_classifier
```

The collector targets 300 papers in each of five primary categories. Check the actual counts, duplicate IDs and missing fields before training. The model pipeline is saved as `models/best_research_classifier.pkl`. The optimization script also writes `models/model_metadata.json` to identify whether the model expects an abstract alone or a title and abstract.

### 3. Build the initial search indexes

```powershell
python -m src.indexing.generate_embeddings
python -m src.indexing.generate_tfidf
python -m streamlit run app/app.py
```

Build embeddings first. The TF-IDF generator reads the corresponding paper metadata so that row positions refer to the same paper in both indexes. For an existing live collection use the [update pipeline](#live-updates) instead of rebuilding individual files.

## FastAPI backend

The launcher already runs FastAPI. For API-only development, stop the launcher and run the following from the project root. Keep `research_api.py` and `test_research_api.py` beside `src/` and `app/`. If the additional packages are missing from `requirements.txt`, install them in the same environment.

```powershell
python -m pip install fastapi uvicorn python-multipart httpx pymupdf
python -m uvicorn research_api:app --reload
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to send requests, [ReDoc](http://127.0.0.1:8000/redoc) to read the schema or [health](http://127.0.0.1:8000/health) to check the process. Use a second terminal for Streamlit on port 8501. Both processes can load their own models, so running both can increase memory use.

```mermaid
flowchart TD
    Browser["Browser"] --> UI["Streamlit · 8501"]
    Client["Swagger or Python client"] --> API["FastAPI · 8000"]
    UI --> Bookmarks["SQLite reading list"]
    UI --> Session["PDFs and chat in session"]
    UI --> Core["Shared Python modules"]
    API --> Core
    Core --> C["Classifier and search indexes"]
    Core --> D["PDF extraction and retrieval"]
    Core --> L["Ollama · 11434"]
    style API fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    style UI fill:#dbeafe,stroke:#2563eb,color:#172554
    style Core fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
```

### Why GET / returns 404

The root route is optional. Check [health](http://127.0.0.1:8000/health) and [Swagger UI](http://127.0.0.1:8000/docs). A successful health response confirms the API process is reachable. Use the release checks to exercise the models.

### Endpoint reference

| Method and route | Input | What to check |
| --- | --- | --- |
| `GET /health` | None | Returns `{"status":"ok"}`. Checks the process only. |
| `GET /papers` | Optional `category`, `offset`, `limit` (1–100) | The total counts all matching papers before pagination. |
| `POST /classify` | JSON with `abstract` and optional `title` | Include both for a title-plus-abstract classifier. |
| `POST /search` | JSON with `query`, optional `method`, `category`, `top_k` (1–50), `alpha` (0–1) | Choose `lexical`, `semantic` or `hybrid`. Omit category to search all fields. |
| `POST /recommend` | JSON with full `paper_id`, optional `same_category` and `top_k` (1–30) | Copy the exact ID returned by `/papers`. An unknown ID returns 404. |
| `POST /ask` | JSON with `question`, optional `mode`, `category`, `alpha`, `top_k` (1–10) | Uses arXiv abstracts. Each question is independent. |
| `POST /compare` | Multipart `files` (2–4 PDFs), optional `summarize` | Default is evidence only. Set `summarize=true` to request Ollama findings. |
| `POST /literature-review` | Multipart `files` (2–5 PDFs) and `topic` | Inspect the status, quotations, source pages and Markdown draft. |

Upload distinct, unlocked PDFs with selectable text. Each API request accepts up to 30 MiB of PDF data in total. Streamlit uploads stay in their own session. Attach the files again for API requests.

### First API checks

1. Run the nine API tests with the server stopped or in another terminal. They use generated PDFs and simulated model responses.
2. While the server is running, check health, read one paper and run hybrid search with your local indexes.

```powershell
python -m unittest test_research_api -v
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"
$sample = Invoke-RestMethod "$base/papers?category=cs.RO&limit=1"
$sample.papers | Select-Object paper_id, title
$body = @{query="robot navigation"; method="hybrid"; top_k=5; alpha=0.8} | ConvertTo-Json
$hits = Invoke-RestMethod "$base/search" -Method Post -ContentType "application/json" -Body $body
$hits.results | Select-Object title, primary_category, ranking_score
```

3. In Swagger, expand **POST /ask**, select **Try it out**, paste the example and select **Execute**. If your installed chat model differs, run `ollama list` and set `$env:OLLAMA_MODEL` to its exact name before starting Uvicorn.

```json
{
  "question": "How do robots navigate unfamiliar indoor environments?",
  "category": "cs.RO",
  "top_k": 5
}
```

4. Verify one answer against its cited abstracts. Then try two PDFs with `/compare` before using the same pair with `/literature-review`. A `no_validated_draft` result means the evidence or generated sections failed the checks. Inspect the excerpts before changing the question.

## PDF research tools

In **PDF Research Assistant**, upload the papers together and choose **Index PDFs**. PyMuPDF extracts selectable text. Overlapping passages retain their one-based PDF page positions. Scanned pages may need OCR, and complex tables and equations can lose formatting.

- **PDF Research Assistant** retrieves passages for a question and lets you inspect the text behind the numbered references.
- **Paper Comparison** retrieves evidence independently for each document. Compare objectives, methods, data, evaluation, results and limitations. Download a CSV with the findings and passages.
- **Literature Review** retrieves up to four passages per paper. The app checks quotations against extracted text and requires matching evidence from at least two papers before synthesis. Download the draft and supporting excerpts as Markdown.

Enable **Show original PDF** to inspect the numbered page. Replacing the collection resets the previous PDF conversation, comparison and review after successful indexing.

Keep the same browser session when moving between these pages. An exact quotation match verifies the wording. A reader still needs to check whether the interpretation follows from the source.

## System architecture

| Path | Inputs and processing | Result |
| --- | --- | --- |
| Classification | Fixed arXiv snapshot → train Linear SVM | Primary category prediction |
| Discovery | Initial papers and updates → TF-IDF and MiniLM → hybrid ranking | Ranked results and evidence for the assistant |
| Recommendations | MiniLM embeddings → similarity ranking | Related papers |

The initial collection serves two purposes. A fixed snapshot supports classifier experiments. A separate, growing collection powers discovery and question answering.

```mermaid
flowchart TD
    AX["arXiv API"] --> DS["Initial collection"]
    DS --> ML["Train classifier"]
    ML --> P["Predict primary category"]
    DS --> C["Search collection"]
    AX --> U["Incremental updates"]
    U --> C
    C --> L["TF-IDF index"]
    C --> V["MiniLM embeddings"]
    L --> H["Hybrid search"]
    V --> H
    V --> R["Similar papers"]
    H --> A["Research assistant"]
    P --> UI["Streamlit views"]
    H --> UI
    R --> UI
    A --> UI
    classDef data fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef output fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class DS,C,L,V data
    class ML,H,A model
    class P,R,UI output
```

### Where to find the code

| Package | Responsibility |
| --- | --- |
| `manage.py` | Check dependencies, validate and prepare artifacts, and start local or Docker services |
| `release_check.py` and `fix_review.py` | Exercise the release candidate and isolate PDF review failures |
| `app/views/saved_papers.py` | Save reading lists, notes and progress in SQLite |
| `app/views/pdf_workspace.py` | Share a PDF index and page preview across three tools |
| `research_api.py` and `test_research_api.py` | API requests, validation and endpoint tests |
| `app/app.py` and `app/views/` | Navigation, shared resources and individual Streamlit pages |
| `src/collection/` and `src/validation/` | Collect metadata and verify labels, IDs and text |
| `src/classification/` | Train and save the primary-category classifier |
| `src/indexing/` and `src/search/` | Build indexes, rank queries and recommend papers |
| `src/shared/` and `src/pipeline/` | Resolve the active collection and publish updates |
| `src/rag/` | Build prompts, call Ollama and check citation numbers |
| `src/evaluation/` and `milestone8/` | Compare rankings and evaluate retrieval |
| `tests/` | Exercise search, updates and research assistant behavior |

### How each feature works

| Component | How it works |
| --- | --- |
| Classification | A scikit-learn pipeline converts text to TF-IDF features and predicts a primary arXiv category. |
| Lexical search | Matches indexed words and two-word phrases. A query with no matching vocabulary can return zero results. |
| Semantic search | Encodes queries and papers with `all-MiniLM-L6-v2`. The dot product of normalized 384-dimensional vectors gives cosine similarity. |
| Recommendations | Ranks papers by similarity to a selected paper and excludes its own ID. |
| Hybrid search | Combines normalized lexical and semantic scores, with optional category filtering. |
| Research assistant | Sends retrieved titles and abstracts to Ollama and checks that detected citation numbers point to retrieved sources. |

The classifier and lexical search use separate TF-IDF vectorizers. Updating the search index does not retrain the classifier.

## Classification results

The initial experiment used **1,500 unique papers** across Artificial Intelligence, Computation and Language, Computer Vision, Machine Learning and Robotics. Each category contributed 300 papers. A stratified split with seed 42 allocated 1,200 papers to training and 300 to testing.

| Abstract-only baseline | Correct predictions | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Logistic Regression | 216 / 300 | 72.00% | 0.72 |
| Linear SVM | 217 / 300 | 72.33% | 0.72 |

The SVM classified **one additional paper** correctly. The per-category scores show a larger difference. Compared with logistic regression, the SVM gained three F1 points in Robotics and lost three in Machine Learning.

### Which fields were easiest to classify?

**Linear SVM · F1 by primary category**

| Primary category | SVM F1 | 0–100% |
| --- | ---: | --- |
| Robotics | **86%** | `█████████████████▎` |
| Computer vision | **82%** | `████████████████▍` |
| Machine learning | **69%** | `█████████████▊` |
| Computation and language | **66%** | `█████████████▎` |
| Artificial intelligence | **58%** | `███████████▋` |

Each category contributed 60 test papers. Precision and recall below are for the SVM. Both F1 columns use the rounded scores from the original reports.

| Primary category | SVM precision | SVM recall | SVM F1 | Logistic F1 |
| --- | ---: | ---: | ---: | ---: |
| `cs.AI` · Artificial Intelligence | 64% | 53% | 58% | 56% |
| `cs.CL` · Computation and Language | 65% | 67% | 66% | 68% |
| `cs.LG` · Machine Learning | 68% | 70% | 69% | 72% |
| `cs.CV` · Computer Vision and Pattern Recognition | 82% | 82% | 82% | 80% |
| `cs.RO` · Robotics | 82% | 90% | 86% | 83% |

### Where did the SVM make mistakes?

**83 incorrect predictions · Both directions combined**

| Category pair | Errors | 0–40 errors |
| --- | ---: | --- |
| AI ↔ Language | **24** | `████████████` |
| Language ↔ ML | **15** | `███████▌` |
| AI ↔ ML | **10** | `█████` |
| All other pairs combined | **34** | `█████████████████` |

The chart counts both directions for each pair. The model assigned 13 AI papers to Language and 11 Language papers to AI. Together, those **24 errors accounted for 29% of all mistakes**. A useful next experiment is to check whether the predicted category appears among each paper’s secondary labels.

These figures describe the original run. The same test set was inspected during error analysis, so later tuning results need a fresh evaluation set for an independent estimate. A new arXiv download can also change the sample.

## Retrieval evaluation

The search engine normalizes each set of scores independently across the collection for the current query. If all scores are identical, that component contributes zero.

```mermaid
flowchart TD
    Q["Research question"] --> T["TF-IDF query vector"]
    Q --> E["MiniLM query embedding"]
    T --> L["Lexical cosine similarity"]
    E --> S["Semantic cosine similarity"]
    L --> NL["Normalize lexical scores"]
    S --> NS["Normalize semantic scores"]
    NL -->|"20% default"| F["Weighted sum"]
    NS -->|"80% default"| F
    F --> C["Optional category filter"]
    C --> K["Top K papers"]
    classDef lex fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef sem fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class T,L,NL lex
    class E,S,NS sem
```


```text
hybrid = alpha × semantic_normalized + (1 − alpha) × lexical_normalized
```

The default alpha of 0.8 puts 80% of the weight on semantic similarity. It is a starting point. Scores are relative to the query and should not be read as probabilities.

For a new evaluation, run the following against the original indexed collection before switching to live data. If a review already exists, skip preparation and run the report directly.

```powershell
python -m milestone8 prepare
python -m milestone8 report
```

The evaluation compares pure lexical and semantic search with four hybrid weights. Five development queries select a hybrid weight by nDCG@5. Five held-out queries compare it with both baselines. Reports appear under `reports/milestone8/run_1/category_proxy/`.

Automatic scores measure category agreement. A primary match earns 2, a secondary match 1 and other matches 0. Even a perfect category match can miss the question. Use `python -m milestone8 rate` for an optional human check, with prior judgments counting toward the 30-pair budget. Human ratings are reported separately. See the [evaluation guide](milestone8/README.md) for metric definitions and additional runs.

## Live updates

Run a manual refresh from **Live Research Updates** or from the terminal.

```powershell
python -m src.pipeline.update_pipeline
```

The updater checks recent results in each category, removes known arXiv IDs after stripping version suffixes, embeds new papers and rebuilds TF-IDF over the combined collection. It writes a new snapshot under `data/live/` and switches `current.txt` after the files are saved. The original training dataset remains separate.

### How updates reach the app

```mermaid
flowchart TD
    A["Streamlit or Task Scheduler"] --> B["Fetch recent submissions"]
    B --> C{"New arXiv IDs?"}
    C -->|No| D["Keep current collection"]
    C -->|Yes| E["Append new embeddings"]
    E --> F["Rebuild TF-IDF over all papers"]
    F --> G{"Indexes pass checks?"}
    G -->|No| D
    G -->|Yes| H["Write versioned snapshot"]
    H --> I["Switch current.txt"]
    style D fill:#fef3c7,stroke:#d97706,color:#78350f
    style I fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

For daily Windows updates, test `.\run_update.bat` first. In Task Scheduler choose `cmd.exe`, arguments `/d /c run_update.bat`, and the project root as **Start in**. Set a daily trigger and prevent overlapping instances. Check `logs/update.log` after a run. Restart Streamlit after an external update to refresh cached engines.

The updater checks a bounded batch of recent submissions. Gaps between runs can leave papers undiscovered. Revisions of known IDs are skipped, and old snapshots consume disk space.

## Local research assistant

Use **Research Q&A** for a focused question, **Summarization** for a short digest, **Literature Review** to compare approaches, or **Research Gap Analysis** to explore open questions. Each mode draws on the retrieved subset. A missing result cannot establish that an entire field has overlooked a topic.

```mermaid
sequenceDiagram
    participant U as Streamlit
    participant H as Hybrid search
    participant R as RAG engine
    participant O as Local Ollama
    U->>R: Question, mode and optional previous question
    R->>H: Retrieve passages from abstracts
    H-->>R: Ranked papers
    R->>R: Number sources within context budget
    R->>O: Instructions, question and abstracts
    O-->>R: Answer with numbered citations
    R->>R: Check references against source IDs
    R-->>U: Answer, sources, warnings and timings
```

The assistant retrieves ranked abstracts, numbers the sources that fit the context window and sends them to Ollama. It checks the returned citations against those source IDs before displaying an answer and any warnings.

### Connect Ollama

Install [Ollama for Windows](https://ollama.com/download/windows), open Ollama and check the available models. The command-line example uses Llama 3.2 3B. Skip the download if it is already installed.

```powershell
ollama list
ollama pull llama3.2:3b
python -m src.rag.ollama_client
python -m src.rag.rag_engine
```

The assistant uses `OLLAMA_MODEL` (default `llama3.2:3b`). Set it before launching if your installed model differs. Select **View sources** to inspect the evidence. Follow-up mode can include the previous question. Each answer retrieves papers again.

The assistant works from abstracts. A citation number identifies a source, but the original paper may qualify or contradict the generated claim.

## Release checks

Run these in a second PowerShell terminal with the same project interpreter. If the launcher created the environment, activate it with `.\.venv\Scripts\Activate.ps1` or use `.\.venv\Scripts\python.exe` in place of `python`.

| Scope | Command |
| --- | --- |
| Unit tests with synthetic data and mocked model calls | `python -m unittest -v test_research_api milestone8.test_evaluation` |
| Local files, unit tests, isolated SQLite and model checks | `python release_check.py --offline` |
| Add running services, search methods, recommendations and PDF evidence | `python release_check.py` |
| Also exercise live answer generation and PDF synthesis | `python release_check.py --ollama` |

Read the timestamped JSON under `reports/release/`. **SKIP** means a check did not run. The offline command still needs prepared model files. A healthy Streamlit process does not test the visible interface.

The [GitHub Actions workflow](.github/workflows/research-ci.yml) checks Python syntax and runs the API and evaluation suites on Python 3.11 and 3.12. It uses generated PDFs and simulated model responses. Run the live checks locally before tagging a release.

### PDF review retest

With the API and Ollama running, execute `python fix_review.py --test` from the project root. This sends two generated PDFs and prints the number of accepted quotes per paper and the accepted section names.

- If fewer than two papers supply matching quotes, inspect the extracted text and passage IDs.
- If both supply quotes but no section survives, inspect the generated JSON and quote references.
- After a successful retest, rerun `python release_check.py --ollama`. Review the evidence yourself before relying on the synthesis.

### Manual acceptance checks

- Browse one category with the title field empty. Compare semantic and hybrid results for the same query.
- Save a paper, edit its notes and restart the app. Verify that the changes persist.
- Switch themes, inspect a numbered PDF page and download a comparison.
- Restart without Ollama and confirm that browsing and search still work.

## Tests and troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot import `src` | Run module commands from the project root using the PyCharm project interpreter. |
| Missing classifier or index | Finish the first-time setup in order. Check that the selected collection contains both search indexes. |
| Paper IDs do not align | Verify that both engines read the same snapshot. Avoid mixing metadata and matrices from different runs. |
| Dashboard shows the previous paper count | Restart Streamlit after a scheduled update. |
| Ollama is unavailable | Open Ollama, run `ollama list` and confirm that `llama3.2:3b` is installed. |

## Data and models

- [arXiv API](https://info.arxiv.org/help/api/) and [category taxonomy](https://arxiv.org/category_taxonomy)
- [Sentence Transformers · all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Ollama · Llama 3.2](https://ollama.com/library/llama3.2)

## Docker on Windows

### Check Docker Desktop

Start Docker Desktop from the Windows Start menu. If PyCharm was open during installation, exit it completely and reopen it. Run these checks in a new PowerShell terminal. They work before the project has a Compose file.

```powershell
docker --version
docker compose version
docker version
docker run --rm hello-world
```

The first two commands check the Docker CLI and Compose. Look for both **Client** and **Server** in the third command. The last command downloads a small test image on first use and should print **Hello from Docker!**.

### If PowerShell cannot find docker

Try `docker --version` in a fresh Windows PowerShell window outside PyCharm. If that works, restart PyCharm. If both terminals fail, check the two default Docker Desktop locations.

```powershell
$folders = @(
    "$env:ProgramFiles\Docker\Docker\resources\bin"
    "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin"
)
$bin = $folders | Where-Object { Test-Path (Join-Path $_ 'docker.exe') } | Select-Object -First 1
if ($bin) {
    Write-Output "Docker CLI folder: $bin"
    $env:Path = "$bin;$env:Path"
    docker --version
} else {
    Write-Output "Check the Docker Desktop installation folder for docker.exe."
}
```

This changes PATH only in the current terminal. If it works, search Windows for **Edit environment variables for your account**. Under **User variables → Path → Edit → New**, add the printed directory without `docker.exe`. Keep existing entries and restart PyCharm. If neither folder contains the executable, check for a custom installation or finish [installing Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/).

If the CLI prints a version but cannot reach the server, wait for Docker Desktop to finish starting and retry `docker version`.

### Run the project with Compose

Run `python manage.py setup` first. Use either local startup or Compose because both use ports 8000 and 8501. If `compose.yaml` already exists, keep it. For a first Docker setup with the project generator and `requirements-docker.txt` available, run `python prepare_containers.py` once from the project environment.

The usual Docker launch command is `python manage.py start --docker`. The commands below help diagnose Compose directly.

From the project root, check the configuration and list the services.

```powershell
docker compose config --quiet
docker compose config --services
```

If Docker reports **no configuration file provided**, check the working directory for `compose.yaml`, `compose.yml`, `docker-compose.yaml` or `docker-compose.yml`. If none exists, continue with the local Python setup.

After validation succeeds, build the images and start the services in the background.

```powershell
docker compose up --build -d
docker compose ps
docker compose logs --tail 50
```

Check the published ports in `docker compose ps`. With the default port mappings, open [Streamlit](http://127.0.0.1:8501) and [FastAPI docs](http://127.0.0.1:8000/docs). Test the API from PowerShell with `Invoke-RestMethod http://127.0.0.1:8000/health`.

| Task | PowerShell command |
| --- | --- |
| Start again with existing images | `docker compose up -d` |
| Rebuild after changing dependencies or code copied into the image | `docker compose up --build -d` |
| Follow logs until Ctrl+C | `docker compose logs -f` |
| Stop containers and keep them for later | `docker compose stop` |
| Remove project containers and networks | `docker compose down` |

### Container configuration

The encoder service populates a shared model cache and exits. The UI and API start after it succeeds. Check `docker compose ps -a` for the encoder exit code.

- Bind the UI and API to host loopback only. The development API has no authentication.
- The Compose configuration mounts `data/`, `models/`, `reports/` and `logs/`. The model directory is read-only. Keep `data/personal/` out of Git.
- From the containers, the Windows Ollama endpoint is `http://host.docker.internal:11434`. The generated client patch reads `OLLAMA_BASE_URL`. Check the model name separately with `ollama list`.

[Docker Compose command reference](https://docs.docker.com/reference/cli/docker/compose/)

## View charts in PyCharm

Open this file and select **Editor and Preview** or **Preview** in the upper-right corner. The two classification charts below use ordinary Markdown and work offline.

For the five architecture and workflow diagrams, press **Ctrl+Alt+S**, open **Plugins → Marketplace**, search for **Mermaid** and install it. Restart PyCharm if prompted and reopen the preview. If the preview controls are missing, check that the bundled **Markdown** plugin is enabled. See [JetBrains Markdown help](https://www.jetbrains.com/help/pycharm/markdown.html).

## Roadmap

| Stage | Remaining work |
| --- | --- |
| Version 1 release | Confirm live PDF review, verify a fresh checkout, review exclusions for personal data and publish the tested release. |
| Version 2 · Physics and photonics | Add domain selection for optics, atomic physics and quantum research. Evaluate retrieval on domain questions before expanding the classifier. |
| Version 2 · Experimental comparison | Compare wavelengths, pulse durations and materials while retaining reported units and PDF page references. |
