"""Place in app/views/saved_papers.py. Run with --install once from project root."""
import ast
import re
import sqlite3
import sys
from contextlib import contextmanager, closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "personal" / "reading.sqlite3"
STATES = ("To read", "Reading", "Read")


@contextmanager
def database():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS bookmarks (
            paper_id TEXT PRIMARY KEY, title TEXT NOT NULL, authors TEXT, abstract TEXT,
            category TEXT, collection TEXT NOT NULL DEFAULT 'Inbox',
            status TEXT NOT NULL DEFAULT 'To read', notes TEXT NOT NULL DEFAULT '',
            saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        yield db


def save(record):
    with database() as db:
        db.execute("""INSERT INTO bookmarks(paper_id,title,authors,abstract,category)
            VALUES(?,?,?,?,?) ON CONFLICT(paper_id) DO NOTHING""",
            tuple(str(record.get(k,"")) for k in ("paper_id","title","authors","abstract","primary_category")))


def edit(pid, collection, status, notes):
    if status not in STATES:
        raise ValueError("Invalid reading status")
    with database() as db:
        db.execute("UPDATE bookmarks SET collection=?,status=?,notes=? WHERE paper_id=?",
                   (collection.strip() or "Inbox",status,notes,pid))


def remove(pid):
    with database() as db:
        db.execute("DELETE FROM bookmarks WHERE paper_id=?", (pid,))


def records():
    with database() as db:
        return [dict(r) for r in db.execute("SELECT * FROM bookmarks ORDER BY saved_at DESC,rowid DESC")]


def save_button(target, row, key):
    import streamlit as st
    item = row if isinstance(row,dict) else row._asdict()
    pid = str(item.get("paper_id","")).strip()
    if not pid or pid in ("nan","None","<NA>"):
        return
    try:
        with database() as db:
            exists = db.execute("SELECT 1 FROM bookmarks WHERE paper_id=?", (pid,)).fetchone()
        if target.button("✓ Saved" if exists else "Save paper", disabled=bool(exists),
                         key="save_"+key+"_"+pid,use_container_width=True):
            save(item)
            st.rerun()
    except (OSError,sqlite3.Error) as exc:
        st.warning(f"Cannot access saved papers. Check write access to data/personal. {exc}")


def render():
    import streamlit as st
    st.caption("LIBRARY   /   READING LIST")
    st.title("Saved papers")
    try:
        rows = records()
    except (OSError,sqlite3.Error) as exc:
        st.error(f"Cannot read the library. {exc}")
        return
    if not rows:
        st.info("Select Save paper on the dashboard or in search results to start your reading list.")
        return
    for col,name in zip(st.columns(3),STATES):
        col.metric(name, sum(r["status"]==name for r in rows))
    labels=sorted({r["collection"] for r in rows},key=str.casefold)
    a,b,c=st.columns([2,1,1])
    q=a.text_input("Search saved papers",placeholder="Title, author or notes").strip().casefold()
    group=b.selectbox("Collection",[None]+labels,format_func=lambda x:x or "All collections")
    status=c.selectbox("Reading status",[None,*STATES],format_func=lambda x:x or "All statuses")
    matches=[r for r in rows if (not group or group==r["collection"]) and
             (not status or status==r["status"]) and
             q in " ".join(r[k] or "" for k in ("title","authors","notes")).casefold()]
    if not matches:
        st.info("No matches. Try clearing a filter.")
        return
    n=(len(matches)+9)//10
    page=st.selectbox("Page",range(1,n+1),format_func=lambda i:f"{i} of {n}") if n>1 else 1
    st.caption(f"{len(matches)} matching papers · Saved locally on this installation")
    for row in matches[(page-1)*10:page*10]:
        pid=row["paper_id"]
        with st.container(border=True):
            st.caption(f'{row["category"]}  ·  {row["collection"]}  ·  {row["status"]}  ·  Saved {row["saved_at"][:10]}')
            st.subheader(row["title"])
            st.caption(row["authors"])
            with st.expander("Abstract"):
                st.text(row["abstract"] or "No abstract available.")
            match=re.fullmatch(r"(?:https?://arxiv\.org/abs/)?(\d{4}\.\d{4,5}(?:v\d+)?)",pid)
            if match:
                st.link_button("Open on arXiv ↗","https://arxiv.org/abs/"+match[1])
            with st.form("reading_"+pid):
                x,y=st.columns(2)
                name=x.text_input("Collection name",value=row["collection"],max_chars=90,
                                  help="Use the same name to group papers. Change Inbox to create a collection.")
                progress=y.selectbox("Status",STATES,index=STATES.index(row["status"]))
                notes=st.text_area("Private notes",value=row["notes"],height=100)
                if st.form_submit_button("Save changes"):
                    edit(pid,name,progress,notes)
                    st.rerun()
            with st.expander("Remove bookmark"):
                st.caption("This removes the bookmark and notes only. The catalog paper stays available.")
                if st.button("Confirm removal",key="remove_"+pid):
                    remove(pid)
                    st.rerun()


def patch(text, main):
    tree=ast.parse(text)
    lines=text.splitlines(keepends=True)
    if "saved_papers" in text or "Saved Papers" in text:
        raise ValueError("Saved Papers already present")
    def unique(nodes,what):
        if len(nodes)!=1:
            raise ValueError(f"Expected one {what}, found {len(nodes)}")
        return nodes[0]
    nodes=list(ast.walk(tree))
    if main:
        pair=unique([n for n in nodes if isinstance(n,ast.Tuple) and len(n.elts)==2 and
                     getattr(n.elts[0],"value",None)=="Dashboard"],"Dashboard menu item")
        idx=pair.end_lineno-1
        raw=lines[idx].encode()
        lines[idx]=(raw[:pair.end_col_offset]+b', ("Saved Papers","bookmark")'+raw[pair.end_col_offset:]).decode()
        branch=unique([n for n in nodes if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
                       and isinstance(n.test.left,ast.Name) and n.test.left.id=="page"
                       and getattr(n.test.comparators[0],"value",None)=="Dashboard"],"Dashboard route")
        ix=branch.lineno-1
        pad=" "*branch.col_offset
        if not lines[ix].startswith(pad+"if "):
            raise ValueError("Expected Dashboard to be first in the route list")
        lines[ix]=pad+'from views import saved_papers\n'+pad+'if page == "Saved Papers":\n'+pad+'    saved_papers.render()\n'+pad+'el'+lines[ix].lstrip()
    button=unique([n for n in nodes if isinstance(n,ast.Call) and getattr(n.func,"attr","")=="button"
                   and n.args and getattr(n.args[0],"value",None)=="Find similar"],"Find similar button")
    columns=unique([n for n in nodes if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                    and getattr(n.value.func,"attr","")=="columns" and n.lineno<button.lineno
                    and button.lineno-n.lineno<15 and isinstance(n.targets[0],ast.Tuple)
                    and len(n.targets[0].elts)==2],"two-column paper actions")
    names=[v.id for v in columns.targets[0].elts]
    ix=columns.lineno-1
    pad=" "*columns.col_offset
    if columns.lineno!=columns.end_lineno:
        raise ValueError("Expected a single-line columns call")
    key='f"dash_{start+i}"' if main else 'f"{key}_{rank}"'
    lines[ix]=pad+'from views import saved_papers as _saves\n'+pad+', '.join(names)+', save_col = st.columns(3)\n'+pad+f'_saves.save_button(save_col, row, {key})\n'
    result="".join(lines)
    compile(result,"patched","exec")
    return result


def install():
    files=[ROOT/"app/app.py", ROOT/"app/views/search_workspace.py"]
    plans=[]
    for i,path in enumerate(files):
        raw=path.read_bytes()
        new=patch(raw.decode("utf-8-sig"),i==0).encode("utf-8")
        backup=path.with_suffix(".before14e.bak")
        if backup.exists():
            raise ValueError(f"Backup exists: {backup}")
        plans.append((path,raw,new,backup))
    for path,raw,new,backup in plans:
        with backup.open("xb") as f:
            f.write(raw)
    changed=[]
    try:
        for path,raw,new,backup in plans:
            if path.read_bytes()!=raw:
                raise ValueError(f"File changed while installing: {path}")
            changed.append((path,raw))
            path.write_bytes(new)
    except BaseException:
        for path,raw in changed:
            path.write_bytes(raw)
        raise
    print("Saved Papers installed. Original files backed up beside each edited file.")


if __name__=="__main__":
    if sys.argv[1:]!=["--install"]:
        raise SystemExit("Run python app/views/saved_papers.py --install from the project root.")
    try:
        install()
    except (ValueError,SyntaxError,OSError) as exc:
        raise SystemExit(f"Installation stopped: {exc}")
