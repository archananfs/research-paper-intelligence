"""Local FastAPI adapter. Place beside app/ and src/. Run python -m uvicorn research_api:app."""
import json
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
app = FastAPI(title="Research Paper Intelligence", version="0.11.0",
              description="Local research API. PDFs must be uploaded with each document request.")
Category = Literal["cs.AI","cs.CL","cs.CV","cs.LG","cs.RO"]
LOCK = RLock()
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
log = logging.getLogger("uvicorn.error")

@app.get("/", tags=["Home"])
def root():

    return {
        "application": "Research Paper Intelligence",
        "version": app.version,
        "status": "Running",
        "description": "AI-powered scientific research assistant",
        "documentation": "/docs",
        "health": "/health",
        "endpoints": [
            "/papers",
            "/classify",
            "/search",
            "/recommend",
            "/ask",
            "/compare",
            "/literature-review"
        ]
    }


class Body(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class Classification(Body):
    abstract: str = Field(min_length=1, max_length=30000)
    title: str = Field(default="", max_length=1000)


class Search(Body):
    query: str = Field(min_length=1, max_length=1500)
    method: Literal["hybrid","semantic","lexical"] = "hybrid"
    category: Category | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    alpha: float = Field(default=0.8, ge=0, le=1)


class Recommendation(Body):
    paper_id: str = Field(min_length=1, max_length=300)
    top_k: int = Field(default=5, ge=1, le=30)
    same_category: bool = False


class Question(Body):
    question: str = Field(min_length=1, max_length=1500)
    mode: Literal["Research Q&A","Summarization","Literature Review","Research Gap Analysis"] = "Research Q&A"
    category: Category | None = None
    top_k: int = Field(default=5, ge=1, le=10)
    alpha: float = Field(default=.8, ge=0, le=1)


@app.exception_handler(Exception)
async def backend_error(request, exc):
    log.exception("Backend failure on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail":"Backend failed. See the PyCharm terminal for details."})


def version():
    from src.shared.catalog import get_catalog_directory
    return str(get_catalog_directory())


@lru_cache(maxsize=1)
def papers_for(directory):
    return pd.read_csv(Path(directory)/"embeddings"/"paper_metadata.csv",dtype={"paper_id":str})


@lru_cache(maxsize=1)
def classifier():
    folder = ROOT/"models"
    meta = folder/"model_metadata.json"
    experiment = json.loads(meta.read_text(encoding="utf-8"))["experiment"] if meta.exists() else "Abstract Only"
    return joblib.load(folder/"best_research_classifier.pkl"), experiment


@lru_cache(maxsize=1)
def engine_for(directory):
    from src.search.hybrid_search import HybridSearchEngine
    return HybridSearchEngine()


@lru_cache(maxsize=1)
def recommender_for(directory):
    from src.search.recommendation_engine import RecommendationEngine
    return RecommendationEngine()


def make_rag(engine):
    from src.rag.rag_engine import RAGEngine
    return RAGEngine(search_engine=engine, model=MODEL)


def client():
    from src.rag.ollama_client import OllamaClient
    return OllamaClient(model=MODEL)


def rows(frame):
    return json.loads(frame.to_json(orient="records"))


@app.get("/health")
def health():
    """Process liveness only. No model or Ollama calls."""
    return {"status":"ok"}


@app.get("/papers")
def papers(category: Category | None = None, offset: int = Query(0,ge=0), limit: int = Query(20,ge=1,le=100)):
    data = papers_for(version())
    if category:
        data = data[data.primary_category == category]
    return {"total":len(data),"offset":offset,"papers":rows(data.iloc[offset:offset+limit])}


@app.post("/classify")
def classify(body: Classification):
    model, experiment = classifier()
    text = body.abstract
    if experiment == "Title + Abstract":
        if not body.title:
            raise HTTPException(422,"The trained model requires a title.")
        text = body.title+" "+text
    return {"primary_category":str(model.predict([text])[0]),"input_mode":experiment}


@app.post("/search")
def search(body: Search):
    with LOCK:
        frame = engine_for(version()).search(**body.model_dump())
    return {"method":body.method,"results":rows(frame)}


@app.post("/recommend")
def recommend(body: Recommendation):
    engine = recommender_for(version())
    if body.paper_id not in engine.paper_index:
        raise HTTPException(404,"Unknown paper ID. Copy the full paper_id from /papers.")
    return {"results":rows(engine.recommend(**body.model_dump()))}


@app.post("/ask")
def ask(body: Question):
    """Answer from indexed arXiv abstracts. Independent questions only."""
    with LOCK:
        try:
            return make_rag(engine_for(version())).ask(**body.model_dump())
        except RuntimeError as exc:
            raise HTTPException(503,"Check Ollama, the installed model and search resources.") from exc
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc


def index_uploads(files, maximum):
    if not 2 <= len(files) <= maximum:
        raise HTTPException(422,f"Upload 2 to {maximum} different PDF files.")
    budget = 30*1024*1024
    docs = []
    for f in files:
        data = f.file.read(budget+1)
        budget -= len(data)
        if budget < 0:
            raise HTTPException(413,"Combined PDF size exceeds 30 MiB.")
        if b"%PDF-" not in data[:1024]:
            raise HTTPException(422,"Expected PDF files.")
        if any(data == prior for _,prior in docs):
            raise HTTPException(422,"Duplicate file. Choose distinct papers.")
        docs.append((f.filename or "paper.pdf",data))
    from views.pdf_assistant import build_index
    import pymupdf
    encoder = engine_for(version()).semantic_engine.model
    try:
        index = build_index(docs,encoder)
    except (ValueError,pymupdf.FileDataError) as exc:
        raise HTTPException(422,"Provide readable, unlocked PDFs with selectable text.") from exc
    return index,encoder


@app.post("/compare")
def compare(files:list[UploadFile]=File(...), summarize:bool=Form(False)):
    """Retrieve evidence per field. Optional summaries require Ollama."""
    from views import paper_comparison as pc
    with LOCK:
        index,encoder = index_uploads(files,4)
        groups = list(pc.group_documents(index))
        evidence = pc.retrieve(index,encoder,groups,list(pc.FIELDS))
        llm = client() if summarize else None
        result = []
        for (paper,field), passages in evidence.items():
            summary = pc.summarize(llm,field,passages) if llm else None
            result.append(dict(paper=paper,field=field,summary=summary,
                               passages=[dict(source=s,text=t) for s,t in passages]))
    return {"comparison":result,"skipped_pages":index[3]}


@app.post("/literature-review")
def literature_review(files:list[UploadFile]=File(...), topic:str=Form(...,min_length=1,max_length=500)):
    """Draft from uploaded PDFs only. Check quotations before relying on findings."""
    from views import literature_review as lr
    topic = topic.strip()
    if not topic:
        raise HTTPException(422,"Enter a review question.")
    with LOCK:
        index,encoder = index_uploads(files,5)
        docs = list(lr.group_documents(index))
        records = lr.collect(index,encoder,docs,topic)
        llm = client()
        notes = []
        for doc in docs:
            notes.extend(lr.notes_for(llm,topic,[r for r in records if r["doc"]==doc]))
        sections = lr.synthesize(llm,topic,notes)
        report = dict(topic=topic,docs=docs,model=MODEL,notes=notes,sections=sections)
        return {**report,"status":"draft" if sections else "no_validated_draft",
                "markdown":lr.export(report),"skipped_pages":index[3]}
