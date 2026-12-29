"""Milestone 17. Install at src/collection/domain_collector.py."""
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json
import re
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0,str(ROOT))
from src.shared import domains

DB = ROOT / "data/personal/arxiv_queue.sqlite3"
API = "https://export.arxiv.org/api/query"
COLUMNS = ["paper_id","title","abstract","authors","published","primary_category","categories"]
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
MAX_CALLS = 5


def canonical(value):
    x = re.sub(r"^(?:https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|arxiv:)","",str(value).strip(),flags=re.I)
    return re.sub(r"v\d+$","",x.removesuffix(".pdf")).casefold()


def parse(data):
    feed=ET.fromstring(data)
    if feed.tag!=ATOM+"feed":
        raise ValueError("arXiv did not return an Atom feed.")
    rows=[]
    entries=feed.findall(ATOM+"entry")
    for e in entries:
        def text(name):
            return " ".join((e.findtext(ATOM+name) or "").split())
        if text("title").lower()=="error" or "/api/errors" in text("id"):
            raise ValueError("arXiv rejected the query. "+text("summary")[:300])
        pid=text("id").split("/abs/")[-1]
        if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-zA-Z.-]+/\d{7})(?:v\d+)?",pid):
            continue
        cats=[c.get("term") for c in e.findall(ATOM+"category") if c.get("term")]
        primary=e.find(ARXIV+"primary_category")
        category=primary.get("term") if primary is not None else (cats[0] if cats else "")
        authors=", ".join(" ".join(a.split()) for author in e.findall(ATOM+"author")
                          if (a:=author.findtext(ATOM+"name")))
        row=dict(zip(COLUMNS,[pid,text("title"),text("summary"),authors,text("published"),
                              category,", ".join(dict.fromkeys([category or "",*cats]))]))
        if all(row.values()):
            rows.append(row)
    if entries and not rows:
        raise ValueError("The feed contained no usable metadata. Retry with another range.")
    return rows,len(entries)


def queries(rules,key,start,end):
    if start>end:
        raise ValueError("Select a start date before or equal to the end date.")
    clauses=[]
    for uid in domains.descendants(rules,key):
        r=rules[uid]
        code=" OR ".join("cat:"+c for c in r.codes)
        phrases=[]
        for term in r.terms:
            term=" ".join(re.sub(r'[^\w\s.-]'," ",term).split())
            if not term:
                raise ValueError("Use searchable words in each keyword phrase.")
            phrases.append(f'(ti:"{term}" OR abs:"{term}")')
        if r.both:
            clauses.extend(f"(({code}) AND {part})" for part in phrases)
        else:
            clauses.extend(["cat:"+c for c in r.codes]+phrases)
    dates=f" AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
    batches=[]
    group=[]
    for clause in dict.fromkeys(clauses):
        if len(urlencode({"search_query":"("+" OR ".join(group+[clause])+")"+dates}))>1550:
            if not group:
                raise ValueError("Rule too long. Use fewer category codes.")
            batches.append("("+" OR ".join(group)+")"+dates)
            group=[]
        group.append(clause)
    if group:
        batches.append("("+" OR ".join(group)+")"+dates)
    if not batches or len(batches)>MAX_CALLS or any(len(urlencode({"search_query":q}))>1550 for q in batches):
        raise ValueError("Choose a narrower field or specialization for this preview.")
    return batches


def connect(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=60)
    db.execute("""CREATE TABLE IF NOT EXISTS queue(
        base_id TEXT PRIMARY KEY, domain_id TEXT NOT NULL, label TEXT NOT NULL,
        metadata TEXT NOT NULL, saved_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE TABLE IF NOT EXISTS throttle(id INTEGER PRIMARY KEY,last_call REAL)")
    return db


def fetch(query,offset,size):
    params=dict(search_query=query,start=offset,max_results=size,sortBy="submittedDate",sortOrder="descending")
    req=Request(API+"?"+urlencode(params),headers={"User-Agent":"ResearchPaperIntelligence/2.0 (local research catalog)"})
    # Serialize requests from local Streamlit sessions, including after HTTP errors.
    with closing(connect(DB)) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            last=db.execute("SELECT last_call FROM throttle WHERE id=1").fetchone()
            if last:
                time.sleep(min(3.2,max(0,last[0]+3.2-time.time())))
            with urlopen(req,timeout=30) as reply:
                return parse(reply.read())
        finally:
            db.execute("INSERT OR REPLACE INTO throttle VALUES (1,?)",(time.time(),))
            db.commit()


def preview(rules,key,start,end,limit,existing,include=True,request=fetch):
    compiled=domains.compile_rules(rules,key)
    tasks=[(q,0) for q in queries(rules,key,start,end)]
    seen={canonical(pid) for pid in existing}
    found=[]
    scanned=0
    size=min(100,max(25,limit))
    for _ in range(MAX_CALLS):
        if not tasks:
            break
        q,offset=tasks.pop(0)
        rows,count=request(q,offset,size)
        scanned+=count
        for row in rows:
            pid=canonical(row["paper_id"])
            if pid in seen or not start<=date.fromisoformat(row["published"][:10])<=end:
                continue
            content=domains.norm(row["title"])+"\n"+domains.norm(row["abstract"])
            if domains.hit(compiled,row["primary_category"],row["categories"],content,include):
                found.append(row)
                seen.add(pid)
        if count==size:
            tasks.append((q,offset+size))
        if len(found)>=limit and not any(o==0 for _,o in tasks):
            break
    return sorted(found,key=lambda r:r["published"],reverse=True)[:limit],scanned


def queued(path=DB):
    with closing(connect(path)) as db:
        return [(pid,label,json.loads(data)) for pid,label,data in db.execute(
            "SELECT base_id,label,metadata FROM queue ORDER BY rowid DESC")]


def stage(rows,key,label,existing,path=DB):
    active={canonical(pid) for pid in existing}
    with closing(connect(path)) as db,db:
        before=db.total_changes
        for row in rows:
            pid=canonical(row["paper_id"])
            if pid and pid not in active:
                db.execute("INSERT OR IGNORE INTO queue(base_id,domain_id,label,metadata) VALUES(?,?,?,?)",
                           (pid,key,label,json.dumps(row,ensure_ascii=False)))
        return db.total_changes-before


def render(st,frame):
    try:
        _panel(st,frame)
    except Exception as exc:
        st.error(f"Could not complete the collection request. {exc}")


def _panel(st, frame):
    import pandas as pd
    from src.collection import dataset_balance

    collection_mode = st.radio(
        "Collection mode",
        [
            "Manual collection",
            "Automatic dataset balancing"
        ],
        horizontal=True,
        key="collection_mode_20"
    )

    if collection_mode == "Automatic dataset balancing":
        dataset_balance.render(st)
        return

    st.subheader("Collect from arXiv")
    st.caption("Preview by submission date (UTC). Queue selected papers, then open Pending papers to import them into search.")
    rules=domains.registry()
    active=frame["paper_id"].astype(str).tolist()
    ids={canonical(p) for p in active}
    saved=queued()
    pending=[(label,row) for pid,label,row in saved if pid not in ids]
    notice=st.session_state.pop("collector_notice",None)
    if notice:
        st.success(notice)
    with st.expander(f"Pending papers · {len(pending)}"):
        if pending:
            table=pd.DataFrame([dict(domain=label,**row) for label,row in pending])
            table.insert(0,"Import",True)
            picked=st.data_editor(table[["Import","domain","title","primary_category","published","paper_id"]],
                disabled=["domain","title","primary_category","published","paper_id"],hide_index=True,
                key="pending_"+str(len(table))+"_"+str(table.iloc[0]["paper_id"]))
            checked=set(picked.loc[picked["Import"],"paper_id"])
            to_import=[row for _,row in pending if row["paper_id"] in checked]
            st.caption("Import adds embeddings and rebuilds TF-IDF. The classifier and training CSV stay unchanged.")
            if st.button(f"Import {len(to_import)} into search",type="primary",disabled=not to_import,key="publish_queue"):
                from src.pipeline.update_pipeline import run_update
                with st.spinner("Building and validating a new search snapshot…"):
                    result=run_update(candidates=to_import)
                st.cache_data.clear()
                st.cache_resource.clear()
                st.session_state.pop("collector_result",None)
                for cachekey in ("workspace_semantic","workspace_hybrid"):
                    st.session_state.pop(cachekey,None)
                st.session_state["collector_notice"]=f"Imported {result['new_papers']} new papers. Active collection: {result['total_papers']}."
                st.rerun()
            st.download_button("Download pending metadata (JSON)",table.to_json(orient="records",force_ascii=False,indent=2),
                               file_name="pending_papers.json",mime="application/json")
        else:
            st.caption("No pending papers.")
    choices=sorted(rules,key=lambda k:domains.path_label(rules,k))
    default=st.session_state.get("rpi_domain","optics")
    if default not in choices:
        default="optics"
    key=st.selectbox("Collection rule",choices,index=choices.index(default),
                     format_func=lambda k:domains.path_label(rules,k),key="collect_rule")
    st.caption("Optional recurring preview command for this rule (queues only)")
    st.code(f"python -m src.collection.domain_collector --collect {key} --days 7 --limit 25",language="powershell")
    today=datetime.now(timezone.utc).date()
    a,b,c=st.columns(3)
    start=a.date_input("From",today-timedelta(days=29),max_value=today,key="collect_begin")
    end=b.date_input("Through",today,max_value=today,key="collect_end")
    limit=c.selectbox("Maximum new papers",[5,10,25,50,100],index=1,key="collect_limit")
    include=st.checkbox("Include secondary arXiv categories",True,key="collect_secondary")
    st.caption("At most five API requests per preview. Results may be fewer after filtering and duplicate removal.")
    signature=(key,start,end,limit,include,tuple((k,repr(rules[k])) for k in domains.descendants(rules,key)))
    if st.button("Preview papers",key="collect_preview",type="primary"):
        st.session_state.pop("collector_result",None)
        with st.spinner("Checking arXiv and removing duplicates…"):
            rows,scanned=preview(rules,key,start,end,limit,active+[p for p,_,_ in saved],include)
        st.session_state["collector_result"]=(signature,rows,scanned)
    last=st.session_state.get("collector_result")
    if not last or last[0]!=signature:
        return
    _,rows,scanned=last
    st.caption(f"{len(rows)} new matches from {scanned} entries scanned")
    if not rows:
        st.info("Try a wider date range or a different rule.")
        return
    table=pd.DataFrame(rows)
    table.insert(0,"Save",True)
    edited=st.data_editor(table[["Save","title","primary_category","published","paper_id"]],
                          disabled=["title","primary_category","published","paper_id"],hide_index=True,
                          key="collect_select_"+"_".join(table.paper_id))
    selected_ids=set(edited.loc[edited["Save"],"paper_id"])
    selected=[r for r in rows if r["paper_id"] in selected_ids]
    with st.expander("Inspect selected abstracts"):
        for r in selected:
            st.text(r["title"])
            st.caption(r["authors"])
            st.text(r["abstract"])
            st.markdown("[Open on arXiv](https://arxiv.org/abs/"+r["paper_id"]+")")
    if st.button(f"Queue selected papers ({len(selected)})",disabled=not selected,key="collect_save"):
        n=stage(selected,key,domains.path_label(rules,key),active)
        st.session_state["collector_notice"]=f"{n} papers added to the pending queue."
        st.session_state.pop("collector_result",None)
        st.rerun()


def test():
    import tempfile
    rules=dict(domains.BUILTINS)
    xml="""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
    <entry><id>http://arxiv.org/abs/2502.12345v2</id><title>Nonlinear optics</title>
    <summary>Four wave mixing</summary><published>2025-02-02T00:00:00Z</published>
    <author><name>Test Author</name></author><category term="cs.LG"/><category term="physics.optics"/>
    <arxiv:primary_category term="cs.LG"/></entry></feed>"""
    start=end=date(2025,2,2)
    def mock(*args):
        return parse(xml)
    rows,_=preview(rules,"optics",start,end,5,[],True,mock)
    assert len(rows)==1
    def secondary_only(*args):
        return parse(xml.replace("Nonlinear optics","Test title").replace("Four wave mixing","Test abstract"))
    assert preview(rules,"optics",start,end,5,[],True,secondary_only)[0]
    assert not preview(rules,"optics",start,end,5,[],False,secondary_only)[0]
    assert not preview(rules,"optics",start,end,5,["https://arxiv.org/abs/2502.12345v1"],True,mock)[0]
    assert preview(rules,"nonlinear",start,end,5,[],False,mock)[0]
    rules["custom"]=domains.Rule("Test","physics",("physics.optics",),("four wave mixing",),True)
    assert preview(rules,"custom",start,end,5,[],True,mock)[0]
    assert not preview(rules,"custom",start,end,5,[],False,mock)[0]
    assert not preview(rules,"optics",date(2024,1,1),date(2024,2,1),5,[],True,mock)[0]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"test.db"
        assert stage(rows,"optics","Optics",[],path)==1
        assert stage(rows,"optics","Optics",[],path)==0
        assert queued(path)[0][2]==rows[0]
    print("PASS: offline arXiv parsing, domain rules, dates, duplicate checks and SQLite queue.")


def install():
    import ast
    entry=ROOT/"app/app.py"
    if not entry.is_file() or not (ROOT/"src/shared/catalog.py").is_file():
        raise ValueError("Place this file at src/collection/domain_collector.py.")
    pipeline=(ROOT/"src/pipeline/update_pipeline.py").read_text(encoding="utf-8-sig")
    if "candidates=None" not in pipeline:
        raise ValueError("Install the updated src/pipeline/update_pipeline.py first.")
    raw=entry.read_bytes()
    source=raw.decode("utf-8-sig")
    if "domain_collector.render(" in source:
        print("Collector already installed.")
        return
    matches=[]
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node,ast.If) and isinstance(node.test,ast.Compare)
                and isinstance(node.test.left,ast.Name) and node.test.left.id=="page"
                and getattr(node.test.comparators[0],"value",None)=="Live Research Updates"):
            matches.append(node)
    if len(matches)!=1 or len(matches[0].body)!=1:
        raise ValueError("Expected one Live Research Updates branch with one render call.")
    node=matches[0].body[0]
    if not isinstance(node,ast.Expr) or not isinstance(node.value,ast.Call):
        raise ValueError("Unrecognized updater. No changes made.")
    lines=source.splitlines(keepends=True)
    indent=" "*node.col_offset
    original=lines[node.lineno-1:node.end_lineno]
    block=[indent+'from src.collection import domain_collector\n',
           indent+'section = st.radio("Update source", ["Recent papers", "Domain collection"], horizontal=True, key="rpi_update_section")\n',
           indent+'if section == "Domain collection":\n',
           indent+'    domain_collector.render(st, df)\n',indent+'else:\n']
    lines[node.lineno-1:node.end_lineno]=block+["    "+line for line in original]
    result="".join(lines)
    compile(result,str(entry),"exec")
    backup=entry.with_suffix(".before17.bak")
    with backup.open("xb") as f:
        f.write(raw)
    temp=entry.with_suffix(".before17.tmp")
    with temp.open("x",encoding="utf-8",newline="\n") as f:
        f.write(result)
    if entry.read_bytes()!=raw:
        raise ValueError("app.py changed while installing. Check the backup.")
    temp.replace(entry)
    print("Installed under Live Research Updates. Backup:",backup)


def scheduled(key,days,limit):
    import pandas as pd
    from src.shared.catalog import get_paper_metadata
    rules=domains.registry()
    if key not in rules or not 1<=days<=3650 or not 1<=limit<=100:
        raise ValueError("Use a valid rule ID, 1–3650 days and 1–100 papers.")
    active=pd.read_csv(get_paper_metadata(),dtype={"paper_id":str})["paper_id"].tolist()
    end=datetime.now(timezone.utc).date()
    existing=active+[pid for pid,_,_ in queued()]
    rows,scanned=preview(rules,key,end-timedelta(days=days-1),end,limit,existing)
    count=stage(rows,key,domains.path_label(rules,key),active)
    print(f"Scanned {scanned} entries. Queued {count} papers for review.")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install",action="store_true")
    mode.add_argument("--test",action="store_true")
    mode.add_argument("--collect",metavar="RULE_ID")
    parser.add_argument("--days",type=int,default=7)
    parser.add_argument("--limit",type=int,default=25)
    args=parser.parse_args()
    if args.collect:
        scheduled(args.collect,args.days,args.limit)
    else:
        test()
        if args.install:
            install()
