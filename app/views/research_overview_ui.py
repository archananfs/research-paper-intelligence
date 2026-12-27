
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


