"""Version 1 release checks. Run from the project root using the project Python."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:8000"
UI = "http://127.0.0.1:8501/_stcore/health"
QUERY = "How do robots navigate unfamiliar indoor environments?"
LABELS = {"cs.AI","cs.LG","cs.CL","cs.CV","cs.RO"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def syntax():
    files = [ROOT / name for name in ("manage.py","research_api.py","app/app.py")]
    for folder in ("app/views","src","milestone8"):
        require((ROOT/folder).is_dir(), f"Missing {folder}")
        files.extend((ROOT/folder).rglob("*.py"))
    for path in files:
        compile(path.read_bytes(), str(path), "exec")
    return f"{len(files)} Python files"


def run(*args):
    result = subprocess.run([sys.executable,*args], cwd=ROOT, capture_output=True,
                            encoding="utf-8", errors="replace", timeout=300)
    log = result.stderr + "\n" + result.stdout
    if result.returncode:
        print((result.stderr or result.stdout)[-2400:])
        raise RuntimeError("Command failed. See terminal output.")
    if "unittest" in args:
        count = re.search(r"Ran (\d+) tests?",log)
        require(count and int(count[1])>0,"No tests discovered")
        require("skipped=" not in log,"Suite includes skipped tests. Check unittest output.")
        return count[1]+" tests"
    return "Classifier and active indexes validated"


def bookmarks():
    path = ROOT/"app/views/saved_papers.py"
    spec = importlib.util.spec_from_file_location("test_bookmarks_only",path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as tmp, patch.object(mod,"DB",Path(tmp)/"test.sqlite3"):
        doc=dict(paper_id="test-id",title="Test paper",primary_category="cs.RO")
        mod.save(doc)
        mod.edit("test-id","Robotics","Reading","Reader's note")
        mod.save(doc)
        saved=mod.records()
        require(len(saved)==1,"Duplicate bookmark")
        require((saved[0]["collection"],saved[0]["status"],saved[0]["notes"])==
                ("Robotics","Reading","Reader's note"),"Edits did not persist")
        mod.remove("test-id")
        require(not mod.records(),"Bookmark removal failed")
    return "Temporary SQLite database"


def upload(i):
    import pymupdf
    with pymupdf.open() as pdf:
        text=(f"Study {i} evaluated robot navigation in indoor rooms. "
              f"We recorded response times in {i*10} trials. "
              f"Median response time was {i*100} milliseconds. The small sample limits generalization.")
        pdf.new_page().insert_textbox(pymupdf.Rect(45,50,530,350),text,fontsize=12)
        return ("files",(f"study{i}.pdf",pdf.tobytes(),"application/pdf"))


def api_checks(check, client, ollama):
    def get(path, **kw):
        r=client.post(path,**kw) if kw else client.get(path)
        r.raise_for_status()
        return r.json()

    def catalog():
        page=get("/papers?limit=1")
        require(page["total"]>0 and len(page["papers"])==1,"No papers")
        paper=page["papers"][0]
        require(paper.get("paper_id") and paper.get("abstract") and paper["primary_category"] in LABELS,
                "Invalid paper record")
        return paper

    sample={}
    def first():
        sample.update(catalog())
        return "One catalog record loaded"
    check("Catalog",first)

    def classify():
        result=get("/classify",json={"title":sample["title"],"abstract":sample["abstract"]})
        require(result["primary_category"] in LABELS,"Unknown classification label")

    def recommend():
        pid=str(sample["paper_id"])
        rows=get("/recommend",json={"paper_id":pid,"top_k":3})["results"]
        ids=[str(r["paper_id"]) for r in rows]
        require(0<len(ids)<=3 and pid not in ids and len(set(ids))==len(ids),"Invalid recommendations")

    for label, fn in [("Classifier",classify),("Recommendations",recommend)]:
        check(label,fn,"Catalog unavailable" if not sample else "")

    def search(method):
        result=get("/search",json={"method":method,"top_k":3,"query":QUERY})
        rows=result["results"]
        require(result["method"]==method and 0<len(rows)<=3,"Unexpected method or count")
        require(all(r.get("title") and r.get("paper_id") for r in rows),"Missing paper identity")
        return f"{len(rows)} results"
    for method in ("lexical","semantic","hybrid"):
        check(method.capitalize()+" search",lambda:search(method))

    def filtered():
        cat=sample["primary_category"]
        rows=get("/papers?category="+cat+"&limit=10")["papers"]
        require(rows and all(p["primary_category"]==cat for p in rows),"Category-only filter failed")
    check("Category-only browsing",filtered,"Catalog unavailable" if not sample else "")

    def validation():
        for payload in ({"query":" "},{"query":"robot","top_k":0},{"query":"robot","alpha":2}):
            require(client.post("/search",json=payload).status_code==422,"Expected HTTP 422")
    check("Reject invalid searches",validation)

    def compare():
        rows=get("/compare",files=[upload(1),upload(2)],data={"summarize":"false"})["comparison"]
        require(len({r["paper"] for r in rows})==2,"Expected two PDF sources")
        require(all(r["passages"] and "PDF page 1" in r["passages"][0]["source"] for r in rows),
                "Missing PDF evidence or incorrect page")
        return f"{len(rows)} findings with page references"
    check("PDF evidence",compare)

    def ask():
        text=get("/ask",json={"question":QUERY,"top_k":3})["answer"]
        require(isinstance(text,str) and text.strip(),"Empty answer")
        return "Response received. Verify claims manually."

    def review():
        result=get("/literature-review",files=[upload(1),upload(2)],
                   data={"topic":"Compare the measured response times."})
        require(result.get("status")=="draft" and result.get("sections") and result.get("markdown"),
                "No validated draft. Inspect the model response and citation checks.")
    for name,fn in [("Ollama answer",ask),("PDF literature review",review)]:
        check(name,fn,"" if ollama else "Use --ollama to include local generation")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--ollama",action="store_true",help="Include live local model calls")
    mode.add_argument("--offline",action="store_true",help="Only run source, unit, artifact and SQLite checks")
    args=parser.parse_args()
    rows=[]
    def check(label,fn,skip=""):
        print(label+" ... ",end="",flush=True)
        status,detail="SKIP",skip
        if not skip:
            try:
                detail=fn() or ""
                status="PASS"
            except Exception as exc:
                status,detail="FAIL",f"{type(exc).__name__}: {exc}"[:350]
        print(status,detail)
        rows.append(dict(check=label,status=status,detail=detail))
        return status=="PASS"

    check("Python syntax",syntax)
    check("API unit tests",lambda:run("-m","unittest","test_research_api"))
    check("Retrieval evaluation tests",lambda:run("-m","unittest","milestone8.test_evaluation"))
    check("Saved papers",bookmarks)
    check("Local models and indexes",lambda:run("manage.py","check"))
    if args.offline:
        check("All running services",None,"Offline mode")
    else:
        import httpx
        with httpx.Client(base_url=API,timeout=300 if args.ollama else 120,trust_env=False) as client:
            def health(ui):
                r=client.get(UI if ui else "/health",timeout=5)
                r.raise_for_status()
                require(r.text.strip().lower()=="ok" if ui else r.json().get("status")=="ok","Unexpected health response")
            check("Streamlit health",lambda:health(True))
            if check("FastAPI health",lambda:health(False)):
                api_checks(check,client,args.ollama)
            else:
                check("Live API requests",None,"Start the services with python manage.py start")
    counts={key:sum(r["status"]==key for r in rows) for key in ("PASS","FAIL","SKIP")}
    now=datetime.now(timezone.utc)
    folder=ROOT/"reports"/"release"
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/now.strftime("checks-%Y%m%d-%H%M%S-%f.json")
    file.write_text(json.dumps(dict(utc=now.isoformat(),counts=counts,checks=rows),indent=2),encoding="utf-8")
    print(" | ".join(f"{n} {status}" for status,n in counts.items()))
    print("Report:",file)
    return int(bool(counts["FAIL"]))


if __name__=="__main__":
    sys.exit(main())
