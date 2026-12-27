"""Research Paper Intelligence repository audit. Only --apply-ignore edits .gitignore."""
import argparse
import ast
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys

ROOT = Path(__file__).resolve().parent
RULES = """# Research Paper Intelligence - local files
/.venv/
/venv/
/.idea/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
.env
.env.*
!.env.example
.streamlit/secrets.toml
/data/personal/
*.sqlite3
*.sqlite3-*
*.sqlite
*.sqlite-*
*.db
*.db-*
/data/raw/
/data/processed/
/data/live/
/data/embeddings/
/data/tfidf/
/models/*.pkl
/models/*.joblib
/models/model_metadata.json
/logs/
/reports/release/
/reports/setup-*/
/.setup-backups/
/.setup-*/
/.ui-install.sha256
*.bak
*.before-ui.bak
*.log
"""
TOOLS = {"upgrade_ui.py","collection_dashboard.py","collection_dashbord.py","organize_src.py",
         "organize_app.py","setup_docker.py","install_themes.py","add_screenshots.py"}
REQUIRED = """README.md .gitignore manage.py requirements.txt app/app.py research_api.py
test_research_api.py release_check.py milestone8/test_evaluation.py .github/workflows/research-ci.yml
src/shared/catalog.py app/views/saved_papers.py app/views/pdf_workspace.py
app/views/search_workspace.py app/views/research_chat.py .streamlit/config.toml""".split()


def git(*args):
    return sp.run(["git",*args],cwd=ROOT,stdout=sp.PIPE,stderr=sp.PIPE,check=True).stdout


def paths(*args):
    return {p.decode("utf-8","surrogateescape") for p in git(*args,"-z").split(b"\0") if p}


def local(name):
    s=name.lower()
    p=Path(s)
    if s.startswith("data/personal/") or re.search(r"\.(sqlite3?|db)(-.*)?$",s):
        return "personal database"
    if (p.name==".env" or (p.name.startswith(".env.") and p.name!=".env.example")
        or p.name=="secrets.toml" or p.suffix in (".key",".p12",".pem",".pfx")):
        return "possible secret"
    if s.startswith(("data/live/","data/embeddings/","data/tfidf/","data/raw/","data/processed/",
                     ".setup-","reports/release/","reports/setup-","logs/","models/")):
        return "data, report or model"
    if p.suffix in (".bak",".pyc",".log") or p.name==".ui-install.sha256" or any(
        x in p.parts for x in (".idea","__pycache__",".venv","venv",".pytest_cache")):
        return "backup or local cache"
    return ""


def add_rules():
    path=ROOT/".gitignore"
    if path.is_symlink():
        raise ValueError("Refusing to edit a symlinked .gitignore.")
    previous=path.read_bytes() if path.exists() else b""
    text=previous.decode("utf-8-sig")
    if RULES.strip() in text.replace("\r\n","\n"):
        print("Ignore block already installed.")
        return
    newline="\r\n" if "\r\n" in text else "\n"
    with path.open("ab") as out:
        out.write(((newline if previous else "")+RULES.replace("\n",newline)).encode())
    print("Appended ignore rules. Existing entries preserved.")


def report(title, rows):
    print(f"\n{title} ({len(rows)})")
    for row in sorted(rows)[:30]:
        print("  "+row)
    if len(rows)>30:
        print(f"  ... {len(rows)-30} more")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-ignore",action="store_true",help="Append project exclusions and rescan")
    args=parser.parse_args()
    root=Path(git("rev-parse","--show-toplevel").decode().strip()).resolve()
    if root!=ROOT or not (root/"app/app.py").is_file() or not (root/"manage.py").is_file():
        raise ValueError("Put repo_check.py beside manage.py in the Git repository root.")
    if args.apply_ignore:
        add_rules()
    tracked=paths("ls-files","--cached")
    new=paths("ls-files","--others","--exclude-standard")
    staged=paths("diff","--cached","--name-only","--diff-filter=ACMR")
    files=tracked|new
    def status(f):
        return "STAGED" if f in staged else "TRACKED" if f in tracked else "UNTRACKED"
    print(f"Git index: {len(tracked)} paths | Visible untracked files: {len(new)}")
    sensitive=[]; generated=[]; large=[]; hashes=defaultdict(list); helpers=[]
    sizes={}
    for line in git("ls-files","-s","-z").split(b"\0"):
        if not line: continue
        meta,filename=line.split(b"\t",1)
        if meta.startswith(b"100"):
            sizes[filename.decode("utf-8","surrogateescape")]=meta.split()[1]
    if sizes:
        res=sp.run(["git","cat-file","--batch-check=%(objectsize)"],cwd=root,
                   input=b"\n".join(sizes.values())+b"\n",stdout=sp.PIPE,check=True)
        for key,val in zip(sizes,res.stdout.splitlines()):
            sizes[key]=int(val) if val.isdigit() else 0
    for f in files:
        p=root/f
        kind=local(f)
        row=f"[{status(f)}] {f}"
        if kind in ("personal database","possible secret"):
            sensitive.append(row+" - "+kind)
        elif kind:
            generated.append(row+" - "+kind)
        if f in TOOLS:
            helpers.append(row)
        if p.is_symlink(): continue
        size=p.stat().st_size if p.is_file() else 0
        largest=max(size,sizes.get(f,0))
        if largest>=10*1024**2:
            large.append(f"{largest/1024**2:.1f} MiB {row}")
        if f.endswith(".py") and 64<size<5_000_000 and not kind:
            hashes[hashlib.sha256(p.read_bytes()).digest()].append(f)
    needed=set(REQUIRED)
    for f in ["app/app.py","app/views/pdf_workspace.py","research_api.py"]:
        p=root/f
        if not p.exists(): continue
        for node in ast.walk(ast.parse(p.read_bytes())):
            if isinstance(node,ast.ImportFrom):
                if node.module=="views" or (node.level==1 and node.module is None):
                    needed.update("app/views/"+a.name+".py" for a in node.names if a.name!="*")
                elif node.module and node.module.startswith(("src.","views.")):
                    rel=node.module.replace(".","/")+".py"
                    if rel.startswith("views/"):rel="app/"+rel
                    if not (root/rel[:-3]).is_dir():needed.add(rel)
    if (root/"compose.yaml").exists():
        needed.update("compose.yaml Dockerfile.research Dockerfile.research.dockerignore docker_client_patch.py docker-constraints.txt requirements-docker.txt".split())
    readme=root/"README.md"
    if readme.exists():
        needed.update(re.findall(r"!\[[^\]]*\]\((docs/screenshots/[^)]+)\)",readme.read_text(encoding="utf-8-sig")))
    missing=[f for f in needed if not (root/f).is_file()]
    absent=[f for f in needed-tracked if (root/f).is_file()]
    report("Review before publishing: personal or secret-like paths",sensitive)
    report("Generated files or backups still visible to Git",generated)
    report("Large files in working tree or Git index (10 MiB+)",large)
    report("Missing expected paths (check for renamed files)",missing)
    report("Expected files present but absent from Git index, including ignored files",absent)
    report("Identical Python files (verify imports before removal)",[" = ".join(sorted(v)) for v in hashes.values() if len(v)>1])
    report("One-time or optional tools for manual review",helpers)
    print("\nPath-based review only. File contents are not scanned for credentials. Git history is not checked.")
    print("No files staged, untracked, moved or deleted.")
    return int(bool(sensitive or missing or absent))


if __name__=="__main__":
    try:
        sys.exit(main())
    except sp.CalledProcessError as e:
        sys.exit(e.stderr.decode(errors="replace").strip() or "Git command failed.")
    except (OSError,SyntaxError,ValueError) as e:
        sys.exit(str(e))
