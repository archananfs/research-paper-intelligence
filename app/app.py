"""Research Paper Intelligence · Streamlit entry point."""
import json
import sys
import time
from views import research_chat
from html import escape
from pathlib import Path
from urllib.parse import quote
import re
from views import search_workspace

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "app"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import inspect
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.shared.catalog import LIVE_DIR, get_catalog_directory, get_paper_metadata
from src.pipeline.update_pipeline import run_update
from src.search.semantic_search import SemanticSearchEngine
from src.search.lexical_search import LexicalSearchEngine
from src.search.hybrid_search import HybridSearchEngine
from src.search.recommendation_engine import RecommendationEngine
from views import pdf_workspace
from views import (classification, explore, semantic_search, recommendations, hybrid_search,
                   live_updates, about, research_assistant, pdf_assistant,
                   paper_comparison, literature_review, dashboard)

MODEL_PATH = ROOT / "models/best_research_classifier.pkl"
METADATA_PATH = ROOT / "models/model_metadata.json"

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


CATEGORY_NAMES = dict(FIELDS, **{"cs.CV": "Computer Vision"})
COLORS = {"cs.AI": "#097e79", "cs.CL": "#8873c9", "cs.CV": "#d07738", "cs.LG": "#376cd5", "cs.RO": "#ba537e"}
GROUPS = {
    "Library": [
        ("Dashboard", "space_dashboard"), ("Saved Papers","bookmark"), ("Explore Papers", "library_books"),
        ("Paper Recommendations", "bookmarks"), ("Live Research Updates", "sync")],
    "Search & analysis": [
        ("AI Semantic Search", "travel_explore"), ("Hybrid Search", "manage_search"),
        ("Paper Classification", "category"), ("AI Research Assistant", "forum")],
    "Reading room": [
        ("PDF Research Assistant", "picture_as_pdf"), ("Paper Comparison", "compare_arrows"),
        ("Literature Review", "article")],
    "Project": [("About the Project", "info")]
}
from src.classification import model_management
GROUPS["Model management"] = list(zip(model_management.PAGES, ["model_training","bar_chart","history","check_circle"]))


def category_description(category):
    return CATEGORY_NAMES.get(category, "Other Research Area")


@st.cache_resource
def load_model():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {
        "experiment": "Abstract Only", "classifier": "Unknown"}
    return joblib.load(MODEL_PATH), metadata


@st.cache_data(show_spinner=False, max_entries=3)
def _read_papers(path, modified):
    return pd.read_csv(path, dtype={"paper_id": str})


@st.cache_data(show_spinner=False, max_entries=3)
def load_dataset():
    path = Path(get_paper_metadata())
    return _read_papers(str(path), path.stat().st_mtime_ns)


@st.cache_resource(show_spinner="Loading semantic search model…")
def load_search_engine():
    return SemanticSearchEngine()


@st.cache_resource(show_spinner="Loading lexical search index…")
def load_lexical_engine():
    return LexicalSearchEngine()


@st.cache_resource(show_spinner="Initializing hybrid search…")
def load_hybrid_engine():
    return HybridSearchEngine(semantic_engine=load_search_engine(), lexical_engine=load_lexical_engine())


@st.cache_resource(show_spinner="Loading recommendation engine…")
def load_recommendation_engine():
    return RecommendationEngine()


def open_recommendations(paper_id):
    st.session_state.update(selected_recommendation_paper=str(paper_id),
                            recommendation_source_category="All Categories", recommendation_title_search="",
                            navigation="Paper Recommendations")


def go(label):
    st.session_state["navigation"] = label


def markup(html):
    st.markdown("".join(line.strip() for line in html.splitlines()), unsafe_allow_html=True)


def style():
    st.markdown("""<style>
    .block-container {max-width:1390px;padding-top:3.75rem;padding-bottom:4rem}
    [data-testid="stSidebar"] {border-right:1px solid #8096ab30}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.15rem}
    [data-testid="stSidebar"] button[kind] [data-testid="stSidebar"] button[kind] {
    display: flex !important;
    justify-content: flex-start !important;
    text-align: left !important;
    width: 100%;
    border: 0;
    border-radius: 8px;
    min-height: 37px;
    padding: 6px 11px;
    background: transparent;
    color: inherit;
    }

    [data-testid="stSidebar"] button[kind] div {
    justify-content: flex-start !important;
    text-align: left !important;
    }

    [data-testid="stSidebar"] button[kind] p {
    text-align: left !important;
    margin: 0;
    }
    [data-testid="stSidebar"] button[kind]:hover{background:#7398ac1a}
    [data-testid="stSidebar"] button[kind="primary"]{background:#115c5b;color:white}
    [data-testid="stSidebar"] button[kind] p {font-size:14px;line-height:1.35}
    .ri-brand{display:flex;align-items:center;gap:12px;margin:0 0 15px;font-size:17px;font-weight:680;line-height:1.2}
    .ri-logo{background:#115c5b;border-radius:12px;width:42px;height:42px;display:flex;align-items:center;justify-content:center;gap:3px}
    .ri-logo i{width:4px;height:19px;border-radius:4px;background:#bcf5dc;transform:rotate(21deg)}
    .ri-logo i:nth-child(2){height:27px}.ri-logo i:last-child{height:13px}
    .ri-group,.ri-kicker{font-size:11px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase}
    .ri-group{opacity:.68;margin:19px 0 6px 10px}
    .ri-hero{position:relative;overflow:hidden;background:#102e39;color:#fff;padding:28px 32px;border-radius:18px}
    .ri-kicker{color:#8ce5ce;margin-bottom:12px}
    .ri-heading{font-size:clamp(25px,3vw,39px);line-height:1.14;font-weight:650;letter-spacing:-1.3px}
    .ri-desc{color:#c3d6dc;font-size:14px;margin-top:9px}
    .ri-main{position:relative;z-index:1}
    .ri-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
    .ri-box,.paper-card,.prediction-card,[data-testid="stMetric"]{padding:18px 20px;border:1px solid #8798ad45;border-radius:14px;min-width:0}
    .ri-muted{opacity:.74;font-size:13px}
    .ri-number,.prediction-category{font-size:clamp(21px,2.1vw,30px);font-weight:650;letter-spacing:-.7px;line-height:1.25;margin-top:5px}
    .ri-charts{display:grid;grid-template-columns:1.03fr 1fr;gap:14px;margin-top:14px}
    .ri-head{font-size:17px;letter-spacing:-.35px;font-weight:650;margin-bottom:4px}
    .ri-line{display:grid;grid-template-columns:minmax(0,1.8fr) 1fr 48px;align-items:center;gap:10px;font-size:13px;margin:14px 0 0}
    .ri-track{background:#97a9bb30;height:7px;border-radius:8px;overflow:hidden}
    .ri-bar{height:100%;border-radius:8px}
    .ri-spark{display:flex;gap:4px;align-items:end;height:128px;border-bottom:1px solid #8798ad50;
      background:repeating-linear-gradient(to top,#8294ac20 0px,#8294ac20 1px,transparent 1px,transparent 32px);margin-top:15px}
    .ri-spark i{flex:1;background:#38998d;min-width:1px;border-radius:4px 4px 0 0}
    .ri-spark i:hover{background:#e2a861}
    .ri-axis{display:flex;justify-content:space-between;font-size:12px;opacity:.73;margin-top:7px}
    .ri-badge{display:inline-block;font-size:12px;font-weight:650;padding:4px 9px;border-radius:7px;margin-right:10px}
    .ri-paper{font-size:19px;font-weight:630;line-height:1.35;letter-spacing:-.35px;margin:11px 0 5px}
    [data-testid="stMain"] h1,[data-testid="stMain"] h2{letter-spacing:-.035em}
    [data-testid="stMain"] button[kind="primary"]{background:#115c5b;border-color:#115c5b;color:white}
    .subtitle{opacity:.72}.main-title{font-size:2rem;font-weight:700}
    @media(max-width:850px){.ri-charts{grid-template-columns:1fr}.ri-grid{gap:7px}.ri-box{padding:14px}.ri-hero{padding:23px}}
    @media(max-width:520px){.ri-grid{grid-template-columns:1fr}.ri-art{opacity:.22}.ri-line{grid-template-columns:1.8fr 1fr 39px}}
    /* Sidebar spacing */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.3rem !important;
    }
    
    /* Section headings */
    .ri-group {
        font-size: 11px !important;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #64748b;
        margin: 0 !important;
        padding: 18px 0 8px 12px !important;
        line-height: 1.5 !important;
        display: block;
    }
    
    /* Navigation buttons */
    [data-testid="stSidebar"] button[kind] {
        justify-content: flex-start !important;
        text-align: left !important;
        border: none !important;
        box-shadow: none !important;
        background: transparent !important;
        border-radius: 8px !important;
        padding: 10px 12px !important;
        min-height: 42px !important;
        transition: background-color 0.2s ease;
    }
    
    /* Hover effect */
    [data-testid="stSidebar"] button[kind]:hover {
        background: #e2eeed !important;
        color: #115c5b !important;
    }
    
    /* Selected page */
    [data-testid="stSidebar"] button[kind="primary"] {
        background: #115c5b !important;
        color: white !important;
        border: none !important;
        box-shadow: none !important;
    }
    
    /* Keyboard focus */
    [data-testid="stSidebar"] button[kind]:focus-visible {
        outline: 2px solid #39988d !important;
        outline-offset: 2px;
    }
    
    /* Reading room theme adjustments */
    [data-testid="stSidebar"] .ri-group {color:inherit!important;opacity:.78;
      margin:0!important;padding:18px 0 8px 12px!important;line-height:1.5!important}
    [data-testid="stSidebar"] button[kind]:hover {
      background:rgba(52,165,148,.16)!important;color:inherit!important}
    [data-testid="stSidebar"] button[kind="primary"],
    [data-testid="stSidebar"] button[kind="primary"]:hover {
      background:#115c5b!important;color:white!important}
    [data-testid="stSidebar"] button[kind]:focus-visible{
      outline:2px solid #39988d!important;outline-offset:2px}
    .ri-box,.paper-card,.prediction-card {border-color:rgba(126,149,169,.36)}
    .ri-muted {opacity:.82}
    .ri-hero .ri-heading {color:#fff}
    .ri-hero .ri-desc {color:#c3d6dc}
    </style>""", unsafe_allow_html=True)


def hero():
    paths = ''.join(f'<path d="M0 {130 + i * 3} C170 {120 - i * 8} 250 {270 - i * 5} 530 {5 + i * 4}"/>'
                    for i in range(25))
    svg = quote(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="530" height="180"><g fill="none" stroke="#73e8c5" opacity=".53">{paths}</g></svg>')
    return f"""<div class="ri-hero"><div class="ri-art" style="position:absolute;inset:0 0 0 42%;background:url(data:image/svg+xml,{svg}) right center / cover no-repeat"></div>
        <div class="ri-main"><div class="ri-kicker">arXiv &nbsp; / &nbsp; Personal library</div>
        <div class="ri-heading" role="heading" aria-level="1">Research overview</div>
        <div class="ri-desc">Explore your collection and find papers to read next.</div></div></div>"""


def charts(data, total):
    counts = data.primary_category.value_counts()
    dates = data.date.dropna()
    latest = dates.max().strftime("%d %b %Y") if len(dates) else "Undated"
    tiles = [("Matching papers", f"{len(data):,} / {total:,}"), ("Research fields", len(counts)),
             ("Latest publication", latest)]
    stats = "".join(
        f'<div class="ri-box"><div class="ri-muted">{k}</div><div class="ri-number">{v}</div></div>' for k, v in tiles)
    lines = ""
    for key, n in counts.items():
        name = escape(CATEGORY_NAMES.get(key, key))
        lines += f"""<div class="ri-line"><span title="{escape(key)}">{name}</span>
            <div class="ri-track"><div class="ri-bar" style="width:{100 * n / len(data):.2f}%;background:{COLORS.get(key, '#7291ac')}"></div></div>
            <strong style="text-align:right">{n:,}</strong></div>"""
    trend = '<div class="ri-muted">No publication dates available</div>'
    if len(dates):
        days = dates.dt.normalize()
        end = days.max()
        series = days.value_counts().reindex(pd.date_range(end=end, periods=30), fill_value=0)
        bars = "".join(
            f'<i title="{d:%d %b %Y} · {n} papers" style="height:{100 * n / series.max():.2f}%"></i>' for d, n in
            series.items())
        trend = f"""<div class="ri-muted">{series.sum():,} papers in 30 days ending {end:%d %b %Y}</div>
            <div class="ri-spark" role="img" aria-label="Daily publications, peak {series.max()} papers">{bars}</div>
            <div class="ri-axis"><span>{series.index[0]:%d %b}</span><span>Peak {series.max():,} per day</span><span>{end:%d %b}</span></div>"""
    return f"""<div class="ri-grid">{stats}</div><div class="ri-charts">
        <div class="ri-box"><div class="ri-head">Research fields</div><div class="ri-muted">Share of matching papers by primary category</div>{lines}</div>
        <div class="ri-box"><div class="ri-head">Publication activity</div>{trend}</div></div>"""


def card(row):
    field = row.primary_category
    date = row.date.strftime("%d %b %Y") if pd.notna(row.date) else "Undated"
    color = COLORS.get(field, "#7291ac")
    return f"""<div><span class="ri-badge" style="background:{color}20;border-left:3px solid {color}">{escape(CATEGORY_NAMES.get(field, field))}</span>
        <span class="ri-muted">{date}</span><div class="ri-paper">{escape(row.title or 'Untitled')}</div>
        <div class="ri-muted">{escape(row.authors[:175])}{'…' if len(row.authors) > 175 else ''}</div></div>"""


def overview(df):
    markup(hero())
    try:
        papers = prepare(df)
    except ValueError as exc:
        st.error(str(exc))
        return
    a, b, c = st.columns([4, 4, 2])
    fields = a.multiselect("Research fields", sorted(papers.primary_category.unique()),
                           format_func=lambda key: CATEGORY_NAMES.get(key, key), placeholder="All fields",
                           key="ri_fields")
    title = b.text_input("Search titles", placeholder="Optional title or keyword", key="ri_title")
    order = c.selectbox("Sort by", ["Newest", "Oldest", "Title A–Z"], key="ri_sort")
    data = select(papers, fields, title)
    if data.empty:
        st.info("No matching papers. Clear the title or select another field.")
        return
    if order == "Oldest":
        data = data.sort_values("date")
    elif order == "Title A–Z":
        data = data.sort_values("title", key=lambda x: x.str.casefold())
    markup(charts(data, len(papers)))
    st.subheader("Papers")
    signature = (tuple(fields), title, order, len(data))
    if st.session_state.get("ri_signature") != signature:
        st.session_state.update(ri_signature=signature, ri_page=0)
    page = st.session_state["ri_page"]
    start = page * 5
    for i, row in enumerate(data.iloc[start:start + 5].itertuples()):
        with st.container(border=True):
            markup(card(row))
            with st.expander("Read abstract"):
                st.write(row.abstract or "No abstract available.")
            from views import saved_papers as _saves
            x, y, save_col = st.columns(3)
            _saves.save_button(save_col, row, f"dash_{start+i}")
            url = paper_url(row.paper_id)
            if url:
                x.link_button("Open on arXiv ↗", url, use_container_width=True)
            else:
                x.caption(str(row.paper_id))
            y.button("Find similar", key=f"ri_similar_{start + i}", on_click=open_recommendations,
                     args=(row.paper_id,), use_container_width=True)
    if len(data) > 5:
        a, b, c = st.columns([1, 2, 1])
        a.button("Previous", disabled=page == 0, on_click=change_page, args=(-1,), use_container_width=True)
        b.caption(f"Showing {start + 1}–{min(start + 5, len(data))} of {len(data):,} papers")
        c.button("Next", disabled=start + 5 >= len(data), on_click=change_page, args=(1,), use_container_width=True)


def change_page(delta):
    st.session_state["ri_page"] += delta


def navigation():
    current = st.session_state.setdefault("navigation", "Dashboard")
    with st.sidebar:
        markup(
            '<div class="ri-brand"><span class="ri-logo"><i></i><i></i><i></i></span>Research Paper<br>Intelligence</div>')
        for group, items in GROUPS.items():
            markup(f'<div class="ri-group">{escape(group)}</div>')
            for label, icon in items:
                type_icon = {"icon": f":material/{icon}:"} if "icon" in inspect.signature(st.button).parameters else {}
                st.button(label, **type_icon, key="ri_nav_" + label,
                          type="primary" if label == current else "secondary",
                          on_click=go, args=(label,), use_container_width=True)
        st.divider()
        st.caption("Local workspace · arXiv")
    return current


def main():
    st.set_page_config(page_title="Research Paper Intelligence", page_icon="📚", layout="wide",
                       initial_sidebar_state="expanded")
    style()
    page = navigation()
    if page in model_management.PAGES:
        model_management.render(st, page)
        return
    try:
        path = Path(get_paper_metadata())
        df = _read_papers(str(path), path.stat().st_mtime_ns)
        categories = sorted(df["primary_category"].dropna().unique())
    except Exception as exc:
        st.error(f"Unable to read the paper catalog: {exc}")
        return
    from views import saved_papers
    from src.shared import domains
    CATEGORY_NAMES.update(domains.LABELS)
    if page in ("Dashboard", "Explore Papers"):
        df = domains.browse(st, df)
        if df.empty:
            return
        categories = sorted(df["primary_category"].dropna().unique())

    def browse_dataset():
        return df.copy()

    if hasattr(load_dataset, "clear"):
        browse_dataset.clear = load_dataset.clear

    if page == "Saved Papers":
        saved_papers.render()
    elif page == "Dashboard":
        overview(df)
        with st.expander("Additional dashboard statistics"):
            if st.checkbox("Load original dashboard", key="ri_original"):
                dashboard.render(categories, category_description, df, pd, st)
    elif page in ("Paper Classification", "About the Project"):
        try:
            model, metadata = load_model()
        except Exception as exc:
            st.error(f"Unable to load the classifier: {exc}")
            return
        if page == "Paper Classification":
            mode = st.radio("Classifier", ["Primary category", "Multiple categories"], horizontal=True, key="rpi_classifier_mode")
            if mode == "Multiple categories":
                from src.classification import multilabel
                model_management.classify(st)
            else:
                classification.render(category_description, df, metadata, model, pd, st)
        else:
            about.render(CATEGORY_NAMES, metadata, st)
    elif page == "Explore Papers":
        explore.render(categories, df, browse_dataset, open_recommendations, st)

    elif page == "AI Semantic Search":
        search_workspace.render(
            categories,
            load_search_engine,
            open_recommendations,
            st,
            mode="semantic"
        )

    elif page == "Paper Recommendations":
        recommendations.render(categories, load_recommendation_engine, np, st)

    elif page == "Hybrid Search":
        search_workspace.render(
            categories,
            load_hybrid_engine,
            open_recommendations,
            st,
            mode="hybrid"
        )
    elif page == "Live Research Updates":
        from src.collection import domain_collector
        section = st.radio("Update source", ["Recent papers", "Domain collection", "Scientific text"], horizontal=True, key="rpi_update_section")
        if section == "Scientific text":
            from src.shared import scientific_text
            scientific_text.render(st)
        elif section == "Domain collection":
            domain_collector.render(st, df)
        else:
            live_updates.render(LIVE_DIR, df, get_catalog_directory, json, pd, run_update, st)

    # elif page=="AI Research Assistant":
    # research_assistant.render(load_hybrid_engine)

    elif page == "AI Research Assistant":
        research_chat.render(load_hybrid_engine)

    elif page in (
        "PDF Research Assistant",
        "Paper Comparison",
        "Literature Review"
    ):
        pdf_workspace.render(
        page,
        load_search_engine
    )

    else:
        go("Dashboard")
        st.rerun()

if __name__ == "__main__":
    main()
