# Research Paper Intelligence

**Find related arXiv papers, compare search methods and ask questions about the evidence in their abstracts.** This local Streamlit app combines a five-category classifier, hybrid retrieval and a research assistant powered by Ollama.

[Quick start](#quick-start) · [Architecture](#system-architecture) · [Results](#classification-results) · [Evaluation](#retrieval-evaluation) · [Research assistant](#local-research-assistant) · [Roadmap](#roadmap)

| Training snapshot | Search representation | Best baseline accuracy | Assistant evidence |
| --- | --- | --- | --- |
| 1,500 papers · 5 categories | TF-IDF + 384-dimensional embeddings | 72.33% · 217 of 300 | Titles and abstracts |

> **Version 1 · Milestone 10** covers computer science research. Full-text PDF analysis is the next milestone. Physics, optics and photonics are planned for Version 2.

## A research workflow

Start with the question *How can a robot navigate an unfamiliar indoor environment?*

1. In **Explore Papers**, select Robotics (`cs.RO`). Leave the title and abstract fields blank to browse the whole category.
2. In **Hybrid Search**, enter the question. Compare the results with a keyword search for `SLAM`. The two searches may surface different approaches to the same problem.
3. Open an abstract and select **Find Similar Papers**. Choose **Other Categories Only** to discover related work in computer vision or machine learning.
4. With the optional **AI Research Assistant** enabled, ask which methods the retrieved abstracts describe. Check the cited abstracts and follow the arXiv links before relying on a claim.

The dashboard describes the local collection. The classifier predicts one primary label, even when a paper spans multiple fields.

## Quick start

If the trained model and indexes are already available, run this command from the project root in the PyCharm terminal with your project environment active.

```powershell
python -m streamlit run app/app.py
```

Open [localhost:8501](http://localhost:8501). For a fresh checkout, complete the setup below first.

## First-time setup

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

## System architecture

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

```mermaid
xychart-beta
    title "Linear SVM • F1 by primary category"
    x-axis ["AI", "Language", "ML", "Vision", "Robotics"]
    y-axis "F1 (%)" 0 --> 100
    bar [58, 66, 69, 82, 86]
```

Each category contributed 60 test papers. Precision and recall below are for the SVM. Both F1 columns use the rounded scores from the original reports.

| Primary category | SVM precision | SVM recall | SVM F1 | Logistic F1 |
| --- | ---: | ---: | ---: | ---: |
| `cs.AI` · Artificial Intelligence | 64% | 53% | 58% | 56% |
| `cs.CL` · Computation and Language | 65% | 67% | 66% | 68% |
| `cs.LG` · Machine Learning | 68% | 70% | 69% | 72% |
| `cs.CV` · Computer Vision and Pattern Recognition | 82% | 82% | 82% | 80% |
| `cs.RO` · Robotics | 82% | 90% | 86% | 83% |

### Where did the SVM make mistakes?

```mermaid
pie showData
    title Category pairs behind 83 incorrect predictions
    "AI and Language" : 24
    "Language and ML" : 15
    "AI and ML" : 10
    "All other pairs" : 34
```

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
    U->>R: Question, mode and optional history
    R->>H: Retrieve passages from abstracts
    H-->>R: Ranked papers
    R->>R: Number sources within context budget
    R->>O: Instructions, question and abstracts
    O-->>R: Answer with numbered citations
    R->>R: Check references against source IDs
    R-->>U: Answer, sources, warnings and timings
```

### Connect Ollama

Install [Ollama for Windows](https://ollama.com/download/windows), open Ollama and check the available models. The command-line example uses Llama 3.2 3B. Skip the download if it is already installed.

```powershell
ollama list
ollama pull llama3.2:3b
python -m src.rag.ollama_client
python -m src.rag.rag_engine
```

In Streamlit, select an installed text-generation model. Use **Research Sources** to inspect retrieved abstracts or **Download Answer** to export the response and source list. Clear the conversation when switching topics to avoid carrying an earlier question into retrieval.

The client connects to `http://localhost:11434`. The assistant uses abstracts and may omit details available only in the full paper. A valid citation number identifies a retrieved source but cannot establish that the source supports the claim. Verify findings in the original paper.

## Tests and troubleshooting

```powershell
python -m pytest tests/ -v
python -m unittest milestone8.test_evaluation
```

Retrieval integration tests require the generated indexes and embedding model. The Milestone 8 tests use synthetic examples.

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

## Roadmap

| Stage | Planned work |
| --- | --- |
| **Next · Milestone 10.1** | Extract selectable text from uploaded PDFs, index overlapping passages and cite the source page. |
| **Version 1 · Research tools** | Compare selected papers side by side and extend the abstract-based literature review to full documents. |
| **Version 1 · Release** | Validate claims against source text, expose retrieval through FastAPI, package with Docker and automate tests in GitHub Actions. |
| **Version 2 · Physics, optics and photonics** | Add domain selection, beginning with optics, atomic physics and quantum physics. Evaluate scientific embeddings and extend the five-class classifier with new labelled data. |
| **Version 2 · Experimental comparison** | Compare wavelengths, pulse durations and materials across papers while keeping the original units and source pages. |
