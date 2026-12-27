"""Research Paper Intelligence launcher. Run from a trusted checkout (Python 3.11+)."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = Path("data/raw/arxiv_classification_dataset.csv")
MODEL = Path("models/best_research_classifier.pkl")
META = Path("models/model_metadata.json")
PY = sys.executable
HOST = "127.0.0.1"
URLS = ("http://127.0.0.1:8000/health", "http://127.0.0.1:8501/_stcore/health")
DEPS = {"pandas":"pandas", "numpy":"numpy", "scipy":"scipy", "sklearn":"scikit-learn",
        "joblib":"joblib", "streamlit":"streamlit>=1.51,<2","plotly":"plotly",
        "sentence_transformers":"sentence-transformers","fastapi":"fastapi","uvicorn":"uvicorn",
        "python_multipart":"python-multipart","pymupdf":"pymupdf","requests":"requests",
        "httpx":"httpx","arxiv":"arxiv","feedparser":"feedparser","matplotlib":"matplotlib",
        "seaborn":"seaborn","dotenv":"python-dotenv"}


def log(*args):
    print(*args, flush=True)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def execute(*args, cwd=ROOT):
    log(">", *args)
    sp.run(args, cwd=cwd, check=True)


def environment(command):
    if sys.prefix != sys.base_prefix or os.getenv("CONDA_PREFIX"):
        return
    env = ROOT / ".venv"
    exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not exe.exists() and command == "setup":
        require(not env.exists(), "Incomplete .venv. Select a working project interpreter.")
        execute(PY, "-m", "venv", str(env))
    require(exe.exists(), "Activate the project environment or run python manage.py setup.")
    os.execv(str(exe), [str(exe), str(Path(__file__).resolve()), *sys.argv[1:]])


def dependencies(install):
    missing = [pkg for mod,pkg in DEPS.items() if importlib.util.find_spec(mod) is None]
    if not install:
        required={"numpy","pandas","scipy","scikit-learn","joblib","streamlit>=1.51,<2","plotly","sentence-transformers","fastapi","uvicorn","pymupdf","requests","python-multipart"}
        missing=[pkg for pkg in missing if pkg in required]
    if install and missing:
        req = ROOT/"requirements.txt"
        cmd = [PY,"-m","pip","install"]
        if req.is_file():
            cmd += ["-r",str(req)]
        execute(*cmd,*missing)
    elif missing:
        raise RuntimeError("Missing packages: "+", ".join(missing))
    from importlib.metadata import version
    if tuple(map(int,version("streamlit").split(".")[:2])) < (1,51):
        require(install, "Streamlit 1.51+ is needed for the themes.")
        execute(PY,"-m","pip","install","streamlit>=1.51,<2")


def catalog():
    marker=DATA/"live/current.txt"
    if marker.is_file():
        value=marker.read_text(encoding="utf-8-sig").strip()
        require(value and Path(value).name==value and value not in (".",".."),"Invalid live collection marker.")
    if (ROOT/"src/shared/catalog.py").exists():
        from src.shared.catalog import get_catalog_directory
        path=Path(get_catalog_directory()).resolve()
    else:
        path=(marker.parent/value if marker.exists() else DATA).resolve()
    if marker.exists():
        require(path.is_relative_to((DATA/"live").resolve()) and path.is_dir(),
                "The active collection is missing. Restore the live snapshot or current.txt before continuing.")
    else:
        require(path==DATA.resolve(),f"Unexpected catalog directory: {path}")
    return path


def papers(path, training=False):
    import pandas as pd
    df=pd.read_csv(path,dtype={"paper_id":str})
    required=["paper_id","title","abstract","primary_category"]
    if training:
        required+=["authors","published","categories"]
    require(len(df)>0 and set(required)<=set(df),f"Empty or incomplete dataset: {path}")
    for col in required:
        require(df[col].fillna("").astype(str).str.strip().ne("").all(), f"Empty {col} in {path}")
    require(df.paper_id.is_unique,f"Duplicate paper IDs in {path}")
    if training:
        require(set(df.primary_category)=={"cs.AI","cs.LG","cs.CL","cs.CV","cs.RO"},
                "Expected the five Version 1 training categories. Original CSV preserved.")
    return df


def classifier(root):
    import joblib
    model=joblib.load(root/MODEL)
    model.predict(["Vision and machine learning for robot navigation"])
    if (root/META).exists():
        json.loads((root/META).read_text(encoding="utf-8-sig"))["experiment"]


def embeddings(folder):
    import numpy as np
    frame=papers(folder/"paper_metadata.csv")
    model=json.loads((folder/"embedding_metadata.json").read_text(encoding="utf-8-sig"))["model_name"]
    vectors=np.load(folder/"paper_embeddings.npy",mmap_mode="r",allow_pickle=False)
    require(model and vectors.ndim==2 and vectors.shape[0]==len(frame) and vectors.shape[1]>0,
            "Embedding dimensions do not match paper metadata.")
    require(np.isfinite(vectors).all(),"Embeddings contain invalid values.")
    return frame,model,vectors.shape[1]


def lexical(folder,frame):
    from scipy.sparse import load_npz
    import joblib
    import numpy as np
    other=papers(folder/"paper_metadata.csv")
    require(other.paper_id.tolist()==frame.paper_id.tolist(),"TF-IDF and embedding paper IDs differ in content or order.")
    matrix=load_npz(folder/"tfidf_matrix.npz")
    vec=joblib.load(folder/"tfidf_vectorizer.pkl")
    require(matrix.shape==(len(frame),vec.transform(["robotics"]).shape[1]) and np.isfinite(matrix.data).all(),
            "Invalid TF-IDF matrix or vocabulary size.")


def issue(fn,*args):
    try:
        fn(*args)
    except Exception as exc:
        log(f"{fn.__name__}: {exc}")
        return True
    log(f"Reusing {fn.__name__}.")
    return False


def publish(pairs):
    """Keep displaced outputs outside the catalog and roll back failed replacements."""
    backup=ROOT/".setup-backups"/uuid.uuid4().hex
    moved=[]
    try:
        for src,dst in pairs:
            dst.parent.mkdir(parents=True,exist_ok=True)
            old=backup/dst.relative_to(ROOT)
            if dst.exists():
                old.parent.mkdir(parents=True,exist_ok=True)
                dst.rename(old)
                log("Previous output:",old)
            moved.append((src,dst,old))
            if src is not None:
                src.rename(dst)
    except BaseException:
        for src,dst,old in reversed(moved):
            if dst.exists() and src is not None:
                dst.rename(src)
            if old.exists():
                old.rename(dst)
        raise


def setup():
    active=catalog()
    live=active!=DATA
    needs_training=issue(classifier,ROOT)
    needs_embeddings=issue(embeddings,active/"embeddings")
    if live and needs_embeddings:
        raise RuntimeError("Live embeddings are incomplete. Restore the affected snapshot. No live files changed.")
    needs_lexical=needs_embeddings
    if not needs_embeddings:
        frame,_,_=embeddings(active/"embeddings")
        needs_lexical=issue(lexical,active/"tfidf",frame)
    if live and needs_lexical:
        raise RuntimeError("Live indexes do not match. Restore a consistent live snapshot. No live files changed.")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix=".setup-") as tmp:
        stage=Path(tmp)
        def run(name):
            if not (stage/"src").exists():
                shutil.copytree(ROOT/"src",stage/"src",ignore=shutil.ignore_patterns("__pycache__"))
                for d in ("data/raw","data/processed","models","reports","logs"):
                    (stage/d).mkdir(parents=True,exist_ok=True)
            execute(PY,"-m","src."+name,cwd=stage)
        if needs_training or needs_embeddings:
            (stage/RAW).parent.mkdir(parents=True,exist_ok=True)
            if (ROOT/RAW).exists():
                shutil.copy2(ROOT/RAW,stage/RAW)
            else:
                log("Collecting the initial training sample from arXiv…")
                run("collection.build_classification_dataset")
            df=papers(stage/RAW,True)
            log("Training snapshot:",len(df),"papers")
            for name in ("verify_classification_data","verify_classification_dataset"):
                if (ROOT/f"src/validation/{name}.py").exists():
                    run("validation."+name)
                    break
            if not (ROOT/RAW).exists():
                snapshot=stage/"initial.csv"
                shutil.copy2(stage/RAW,snapshot)
                publish([(snapshot,ROOT/RAW)])
        elif (ROOT/RAW).exists():
            log("Training snapshot:",len(papers(ROOT/RAW,True)),"papers")
        if needs_training:
            run("classification.train_classifier")
            classifier(stage)
            pairs=[(stage/MODEL,ROOT/MODEL)]
            if (stage/META).exists() or (ROOT/META).exists():
                pairs.append((stage/META if (stage/META).exists() else None, ROOT/META))
            publish(pairs)
            if any((stage/"reports").iterdir()):
                report=ROOT/"reports"/("setup-"+uuid.uuid4().hex[:8])
                publish([(stage/"reports",report)])
        if needs_lexical:
            if needs_embeddings:
                run("indexing.generate_embeddings")
            else:
                shutil.copytree(active/"embeddings",stage/"data/embeddings")
            staged,_,_=embeddings(stage/"data/embeddings")
            run("indexing.generate_tfidf")
            lexical(stage/"data/tfidf",staged)
            require(active==catalog(),"Active collection changed during setup. Retry.")
            names=["embeddings","tfidf"] if needs_embeddings else ["tfidf"]
            publish([(stage/"data"/name,active/name) for name in names])
    return validate()


def validate():
    classifier(ROOT)
    active=catalog()
    frame,name,width=embeddings(active/"embeddings")
    lexical(active/"tfidf",frame)
    log("Validated",len(frame),"papers in",active)
    return name,width


def encoder(name,width):
    from sentence_transformers import SentenceTransformer
    try:
        model=SentenceTransformer(name, local_files_only=True)
    except (OSError,ValueError):
        log("Downloading the search encoder…")
        model=SentenceTransformer(name)
    require(model.get_sentence_embedding_dimension()==width,"Encoder dimensions differ from the index.")


def ollama():
    base=os.getenv("OLLAMA_BASE_URL","http://127.0.0.1:11434").rstrip("/")
    model=os.getenv("OLLAMA_MODEL","llama3.2:3b")
    try:
        with urllib.request.urlopen(base+"/api/tags",timeout=2) as r:
            available=[m["name"] for m in json.load(r)["models"]]
        log("Ollama:",model,"available" if model in available else "not found. Chat may be unavailable.")
    except Exception:
        log("Ollama unavailable. You can still browse and search.")


def wait_ready(processes,seconds=120):
    pending=set(URLS)
    deadline=time.monotonic()+seconds
    while pending:
        for proc in processes:
            require(proc.poll() is None,"A service exited during startup. Check the log above.")
        for url in tuple(pending):
            try:
                with urllib.request.urlopen(url,timeout=1) as r:
                    ok=json.load(r).get("status")=="ok" if url==URLS[0] else r.read().strip().lower()==b"ok"
                    if ok:
                        pending.remove(url)
            except (OSError,ValueError,AttributeError):
                pass
        if pending:
            require(time.monotonic()<deadline,"Service timeout: "+", ".join(pending))
            time.sleep(.5)
    log("Streamlit  http://127.0.0.1:8501")
    log("API docs   http://127.0.0.1:8000/docs")


def start():
    for port in (8000,8501):
        with socket.socket() as sock:
            if os.name!="nt":
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:
                sock.bind((HOST,port))
            except OSError as exc:
                raise RuntimeError(f"Port {port} is busy. Stop the previous app or Docker services first.") from exc
    processes=[]
    try:
        commands=[["uvicorn","research_api:app","--host",HOST,"--port","8000"],
                  ["streamlit","run","app/app.py","--server.address",HOST,"--server.port","8501","--server.headless=true"]]
        for cmd in commands:
            processes.append(sp.Popen([PY,"-m",*cmd],cwd=ROOT))
        wait_ready(processes)
        log("Press Ctrl+C to stop both local services.")
        while all(p.poll() is None for p in processes):
            time.sleep(.5)
        raise RuntimeError("A service exited. See logs above.")
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=8)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["setup","check","start"])
    parser.add_argument("--docker",action="store_true",help="Start existing Compose configuration in the background.")
    args=parser.parse_args()
    if args.docker and args.command!="start":
        parser.error("--docker applies to start only")
    os.chdir(ROOT)
    require((ROOT/"app/app.py").is_file() and (ROOT/"research_api.py").is_file(),"Place manage.py in the project root.")
    environment(args.command)
    dependencies(args.command=="setup")
    if args.command=="setup":
        encoder(*setup())
    else:
        validate()
    ollama()
    if args.command=="start":
        if args.docker:
            execute("docker","compose","config","--quiet")
            execute("docker","compose","up","--build","-d")
            log("Compose runs in the background. Stop with docker compose stop.")
            wait_ready([],180)
        else:
            start()
    elif args.command=="setup":
        log("Setup complete. Run python manage.py start")


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Interrupted.")
    except Exception as exc:
        sys.exit(f"Stopped: {exc}\nFor missing dependencies or initial indexes run python manage.py setup.")
