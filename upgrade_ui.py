"""Run once from the project root. No web server is started."""
from pathlib import Path
import ast
import os
import re
import sys
import hashlib

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app" / "app.py"
VIEW = APP.parent / "views" / "research_overview_ui.py"
BACKUP = ROOT / "app.py.before-ui.bak"
STAMP = ROOT / ".ui-install.sha256"
VIEW_CODE = r'''
from pathlib import Path
import re
import pandas as pd

FIELDS = {"cs.AI": "Artificial Intelligence", "cs.CL": "Computation and Language",
          "cs.CV": "Computer Vision and Pattern Recognition", "cs.LG": "Machine Learning",
          "cs.RO": "Robotics"}


def prepare(frame):
    required = {"paper_id", "title", "primary_category", "published"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    papers = frame.dropna(subset=["paper_id"]).drop_duplicates("paper_id").copy()
    for col in ["title", "authors", "abstract", "primary_category"]:
        if col not in papers:
            papers[col] = ""
        papers[col] = papers[col].fillna("").astype(str).str.strip()
    papers["primary_category"] = papers["primary_category"].replace("", "Unknown")
    papers["date"] = pd.to_datetime(papers["published"], errors="coerce", utc=True)
    return papers.sort_values("date", ascending=False, na_position="last")


def select(papers, fields, title):
    if fields:
        papers = papers[papers.primary_category.isin(fields)]
    return papers[papers.title.str.contains(title.strip(), case=False, regex=False)]


def paper_url(value):
    match = re.fullmatch(r"(?:https?://arxiv\.org/abs/)?(\d{4}\.\d{4,5}(?:v\d+)?)", str(value))
    return "https://arxiv.org/abs/" + match[1] if match else None


def apply_style(st):
    st.markdown("""
    <style>
    .block-container {max-width: 1440px; padding-top: 3.8rem; padding-bottom: 4rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #8194ad35;}
    [data-testid="stSidebar"] [role="radiogroup"] {gap: .35rem;}
    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: .48rem .7rem; border-radius: .65rem; width:100%;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#0d948812;}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background:#0d948822; box-shadow:inset 3px 0 #0d9488;
    }
    [data-testid="stMain"] h1 {letter-spacing:-.035em; line-height:1.15;}
    [data-testid="stMain"] h3 {letter-spacing:-.018em; line-height:1.28;}
    [data-testid="stMetric"] {
        border:1px solid #8194ad44; border-radius:1rem;
        padding:1rem 1.15rem; background:linear-gradient(115deg,#0d948810,transparent);
    }
    [data-testid="stMetricValue"] {font-variant-numeric:tabular-nums; font-weight:600;}
    [data-testid="stButton"] button, [data-testid="stLinkButton"] a {
        border-radius:.65rem; font-weight:550;
    }
    [data-testid="stPlotlyChart"] {border:1px solid #8194ad35; border-radius:1rem; overflow:hidden;}
    @media(max-width:700px){.block-container{padding-inline:1.1rem;}}
    </style>
    """, unsafe_allow_html=True)

def render_dashboard(frame=None):
    import streamlit as st
    import plotly.express as px

    st.caption("RESEARCH PAPER INTELLIGENCE   /   COLLECTION")
    st.title("Research overview")
    if frame is None:
        try:
            from src.shared.catalog import get_catalog_directory
            path = Path(get_catalog_directory()) / "embeddings" / "paper_metadata.csv"
            frame = pd.read_csv(path, dtype={"paper_id": str})
        except (ImportError, OSError, ValueError) as exc:
            st.error(f"Cannot load the local catalog. Check the project root and search indexes. {exc}")
            return
    try:
        papers = prepare(frame)
    except ValueError as exc:
        st.error(str(exc))
        return
    left, right = st.columns(2)
    fields = left.multiselect("Primary categories", sorted(papers.primary_category.unique()),
        format_func=lambda key: FIELDS.get(key, key), placeholder="All categories", key="overview_fields")
    title = right.text_input("Title contains (optional)", placeholder="e.g. robot navigation", key="overview_title")
    subset = select(papers, fields, title)
    if subset.empty:
        st.info("No matching papers. Clear the title or select another category.")
        return
    dates = subset.date.dropna()
    a, b, c = st.columns(3)
    a.metric("Matching papers", f"{len(subset):,} / {len(papers):,}")
    b.metric("Primary categories", subset.primary_category.nunique())
    c.metric("Latest publication", dates.max().strftime("%d %b %Y") if len(dates) else "Unknown")
    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Papers by field")
        counts = subset.primary_category.value_counts().sort_values()
        fig = px.bar(x=counts.values, y=counts.index, orientation="h", text=counts.values,
                     color_discrete_sequence=["#0D9488"])
        fig.update_layout(height=300, margin=dict(t=10,b=10,l=0,r=20), xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
        for key in counts.index[::-1]:
            st.caption(f"{key} · {FIELDS.get(key, key)}")
    with right:
        st.subheader("Publication dates")
        if len(dates):
            monthly = st.toggle("Group by month", key="overview_monthly")
            history = dates.dt.normalize().value_counts().sort_index()
            history = history.resample("MS" if monthly else "D").sum()
            fig = px.bar(x=history.index, y=history.values, color_discrete_sequence=["#6366F1"])
            fig.update_layout(height=300, margin=dict(t=10,b=10,l=0,r=20), xaxis_title=None, yaxis_title=None)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"UTC publication dates for {len(dates):,} papers in this selection. Counts reflect the local sample.")
        else:
            st.info("No valid publication dates in this selection.")
    st.divider()
    st.subheader("Recent papers")
    st.caption("Sorted by publication date · Newest first")
    size = 5
    pages = (len(subset) + size - 1) // size
    page = st.selectbox("Page", range(1, pages + 1), format_func=lambda n: f"{n} of {pages}",
                        key="overview_page") if pages > 1 else 1
    for row in subset.iloc[(page-1)*size:page*size].itertuples():
        with st.container(border=True):
            day = row.date.strftime("%d %b %Y") if pd.notna(row.date) else "Date unknown"
            st.caption(f"{row.primary_category}   ·   {day}")
            st.subheader(row.title or "Untitled")
            if row.authors:
                st.caption(row.authors)
            with st.expander("Read abstract"):
                st.write(row.abstract or "Abstract unavailable.")
            url = paper_url(row.paper_id)
            if url:
                st.link_button("Open on arXiv", url)


'''

def stop(message):
    raise SystemExit(message)


def patch(source):
    tree = ast.parse(source)
    if 'research_overview_ui' in source:
        stop("The UI upgrade is already installed.")
    candidates = []
    for root in tree.body:
        if not isinstance(root, ast.If):
            continue
        node = root
        route = []
        while isinstance(node, ast.If):
            t = node.test
            if not (isinstance(t, ast.Compare) and len(t.ops)==1 and isinstance(t.ops[0],ast.Eq)
                    and isinstance(t.left,ast.Name) and t.left.id == "page"
                    and isinstance(t.comparators[0],ast.Constant) and isinstance(t.comparators[0].value,str)):
                break
            route.append(t.comparators[0].value)
            if len(node.orelse)!=1:
                break
            node=node.orelse[0]
        if len(route)>=2:
            candidates.append((root,route))
    if len(candidates)!=1:
        stop("No unique page menu found. No changes made. Share app/app.py for a tailored edit.")
    root, labels = candidates[0]
    def clean(label):
        return re.sub(r"[^a-z ]","",label.lower()).strip()
    options = [v for v in labels if "dashboard" in clean(v) or clean(v) in ("overview","home","research overview")]
    if not options:
        options=[v for v in labels if clean(v) in ("explore papers","explore research papers")]
    if len(options)!=1:
        stop("Cannot identify a unique dashboard or Explore page. No changes made.")
    name=options[0]
    explore=clean(name).startswith("explore")
    lines=source.splitlines(keepends=True)
    pos=root.lineno-1
    if not lines[pos].startswith("if "):
        stop("Unexpected menu formatting. No changes made.")
    prefix = """from views import research_overview_ui as _overview_ui
_overview_ui.apply_style(st)
"""
    if "from views" not in source:
        prefix = """import sys as _ui_sys
from pathlib import Path as _UiPath
_ui_sys.path.insert(0, str(_UiPath(__file__).resolve().parent))
""" + prefix
    prefix += f'if page == {name!r} and st.toggle("Research overview", value={not explore}, key="research_overview_v14"):\n    _overview_ui.render_dashboard()\n'
    lines[pos]=prefix+"el"+lines[pos]
    output="".join(lines)
    compile(output,str(APP),"exec")
    compile(VIEW_CODE,str(VIEW),"exec")
    return output, name


def digest(a,b):
    return hashlib.sha256(a+b"\0"+b).hexdigest()


def main():
    if sys.argv[1:]==["--undo"]:
        if not all(p.is_file() for p in (APP,VIEW,STAMP,BACKUP)):
            stop("Incomplete backup. No changes made.")
        if STAMP.read_text()!=digest(APP.read_bytes(),VIEW.read_bytes()+BACKUP.read_bytes()):
            stop("Files changed since installation. Review the backup manually.")
        os.replace(BACKUP,APP)
        VIEW.unlink()
        STAMP.unlink()
        print("Original app restored.")
        return
    if sys.argv[1:]:
        stop("Use python upgrade_ui.py or python upgrade_ui.py --undo")
    if not APP.is_file():
        stop("Place upgrade_ui.py beside the app folder in the project root.")
    tmp=APP.with_suffix(".ui.tmp")
    for p in (BACKUP,VIEW,STAMP,tmp):
        if p.exists():
            stop(f"Preserving existing file {p}. No changes made.")
    original=APP.read_bytes()
    output,name=patch(original.decode("utf-8-sig"))
    changed=output.encode("utf-8")
    view=VIEW_CODE.encode("utf-8")
    VIEW.parent.mkdir(exist_ok=True)
    created=[]
    try:
        for path,data in [(BACKUP,original),(VIEW,view),(tmp,changed),(STAMP,digest(changed,view+original).encode())]:
            with path.open("xb") as f:
                created.append(path)
                f.write(data)
        if APP.read_bytes()!=original:
            stop("App changed during installation.")
        os.replace(tmp,APP)
    except BaseException:
        if tmp.exists() or APP.read_bytes()==original:
            for path in created:
                path.unlink(missing_ok=True)
        raise
    print(f"Updated {name}. Toggle Research overview to switch views on the same page.")
    print("Keep app.py.before-ui.bak and .ui-install.sha256 local for rollback.")

if __name__=="__main__":
    main()
