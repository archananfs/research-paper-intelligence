"""Generate Docker files for Research Paper Intelligence. Run in the PyCharm venv."""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent

DOCKERFILE = """ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim
WORKDIR /workspace
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace HF_HOME=/opt/hf
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-docker.txt docker-constraints.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -c docker-constraints.txt torch && python -m pip install --no-cache-dir -c docker-constraints.txt -r requirements-docker.txt pydantic && python -m pip check
COPY src/ src/
COPY app/ app/
COPY research_api.py docker_client_patch.py ./
RUN python docker_client_patch.py && python -m compileall -q src app research_api.py
"""

PATCH = '''"""Adapt only the code inside the image. Windows source files stay unchanged."""
import ast
from pathlib import Path
p = Path("src/rag/ollama_client.py")
s = p.read_text(encoding="utf-8-sig") + chr(10)
tree = ast.parse(s)
lines = s.splitlines(keepends=True)
for node in ast.walk(tree):
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
        isinstance(t, ast.Attribute) and t.attr=="base_url" and isinstance(t.value,ast.Name)
        and t.value.id=="self" for t in (node.targets if isinstance(node,ast.Assign) else [node.target])
    ):
        lines.insert(node.end_lineno, " "*node.col_offset + 'self.base_url = __import__("os").getenv("OLLAMA_BASE_URL", self.base_url).rstrip("/")' + chr(10))
        break
else:
    if "OLLAMA_BASE_URL" not in s:
        raise RuntimeError("Expected self.base_url in OllamaClient. Check your client implementation.")
p.write_text("".join(lines), encoding="utf-8")
'''

COMPOSE = """name: research-paper-intelligence
x-common: &common
  image: research-paper-intelligence:local
  environment:
    OLLAMA_BASE_URL: "${OLLAMA_BASE_URL:-http://host.docker.internal:11434}"
    OLLAMA_MODEL: "${OLLAMA_MODEL:-llama3.2:3b}"
    HF_HUB_OFFLINE: "1"
  init: true
  volumes:
    - ./data:/workspace/data
    - ./models:/workspace/models:ro
    - ./reports:/workspace/reports
    - ./logs:/workspace/logs
    - encoder_cache:/opt/hf

services:
  encoder:
    <<: *common
    pull_policy: never
    build:
      context: .
      dockerfile: Dockerfile.research
      args:
        PYTHON_VERSION: "PY_MINOR"
    environment:
      HF_HUB_OFFLINE: "0"
      ENCODER_NAME: ENCODER_VALUE
    command:
      - python
      - -c
      - |
        import os
        from sentence_transformers import SentenceTransformer
        name = os.environ["ENCODER_NAME"]
        try:
            model = SentenceTransformer(name, local_files_only=True)
        except OSError:
            model = SentenceTransformer(name)
        print("Encoder ready", model.get_sentence_embedding_dimension())
  api:
    <<: *common
    pull_policy: never
    depends_on:
      encoder:
        condition: service_completed_successfully
    command: ["python", "-m", "uvicorn", "research_api:app", "--host", "0.0.0.0", "--port", "8000"]
    ports: ["127.0.0.1:8000:8000"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"]
      interval: 15s
      timeout: 6s
      retries: 5
      start_period: 45s
  ui:
    <<: *common
    pull_policy: never
    depends_on:
      encoder:
        condition: service_completed_successfully
    command: ["python", "-m", "streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
    ports: ["127.0.0.1:8501:8501"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=4)"]
      interval: 15s
      timeout: 6s
      retries: 5
      start_period: 45s
volumes:
  encoder_cache:
"""
IGNORE = """**
!src/
!src/*/
!src/**/*.py
!app/
!app/*/
!app/**/*.py
!app/**/*.css
!app/**/*.png
!app/**/*.jpg
!app/**/*.svg
!research_api.py
!docker_client_patch.py
!requirements-docker.txt
!docker-constraints.txt
"""

def generate():
    data = ROOT / "data"
    marker = data/"live/current.txt"
    current = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
    if current and (current in (".","..") or not re.fullmatch(r"[a-zA-Z0-9_.-]+",current)):
        raise SystemExit("Check data/live/current.txt before continuing.")
    active = data/"live"/current if current else data
    needed = [ROOT / p for p in ("requirements-docker.txt","app/app.py","research_api.py","src/rag/ollama_client.py",
                                  "models/best_research_classifier.pkl")]
    needed += [active / p for p in ("embeddings/paper_embeddings.npy","embeddings/embedding_metadata.json",
                                     "embeddings/paper_metadata.csv","tfidf/tfidf_vectorizer.pkl",
                                     "tfidf/tfidf_matrix.npz","tfidf/paper_metadata.csv")]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.is_file()]
    if missing:
        raise SystemExit("Missing project files: "+", ".join(missing))
    model = json.loads((active/"embeddings/embedding_metadata.json").read_text(encoding="utf-8"))["model_name"]
    if not re.fullmatch(r"[\w.-]+(/[\w.-]+)?",model):
        raise SystemExit("Expected a Hugging Face model ID in embedding_metadata.json.")
    packages = ("numpy pandas scipy scikit-learn joblib sentence-transformers transformers "
                "pymupdf streamlit plotly matplotlib requests fastapi pydantic uvicorn python-multipart httpx")
    deps = []
    for package in (packages+" torch huggingface-hub").split():
        try:
            deps.append(package+"=="+version(package).split("+")[0])
        except PackageNotFoundError:
            print("No local version for", package, "- using pip resolution")
    minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    compose = COMPOSE.replace("PY_MINOR",minor).replace("ENCODER_VALUE",json.dumps(model))
    return {"Dockerfile.research":DOCKERFILE, "Dockerfile.research.dockerignore":IGNORE,
            "docker_client_patch.py":PATCH,"docker-constraints.txt":"\n".join(deps)+"\n",
            "compose.yaml":compose}


if __name__=="__main__":
    files = generate()
    for name in [*files,"docker-compose.yml","docker-compose.yaml","compose.yml"]:
        if (ROOT/name).exists():
            raise SystemExit(f"Preserving existing {name}. No changes made. Review it before generating files.")
    for name,text in files.items():
        with (ROOT/name).open("x",encoding="utf-8",newline="\n") as f:
            f.write(text)
        print("Created",name)
    print("Next: docker compose config --quiet")
