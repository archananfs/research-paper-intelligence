

import streamlit as st

import pandas as pd

import joblib

import json

from src.search.recommendation_engine import RecommendationEngine

import sys

from pathlib import Path

import numpy as np
from views.literature_review import (
    render as _render_view_literature_review
)
from src.search.lexical_search import LexicalSearchEngine

from src.search.hybrid_search import HybridSearchEngine
from views.research_assistant import (
    render as _render_view_research_assistant
)
from views.pdf_assistant import (
    render as _render_view_pdf_assistant
)

import time

import plotly.express as px

from src.pipeline.update_pipeline import run_update
from views.paper_comparison import (
    render as _render_view_paper_comparison
)


from src.shared.catalog import (

    LIVE_DIR,

    get_catalog_directory,

    get_paper_metadata

)



PROJECT_ROOT = Path(__file__).resolve().parents[1]



if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(0, str(PROJECT_ROOT))



from src.search.semantic_search import SemanticSearchEngine



# =====================================================

# 1. PROJECT CONFIGURATION

# =====================================================



PROJECT_ROOT = Path(__file__).resolve().parent.parent



MODEL_PATH = (

    PROJECT_ROOT / "models" / "best_research_classifier.pkl"

)



METADATA_PATH = (

    PROJECT_ROOT / "models" / "model_metadata.json"

)



DATA_PATH = (

    PROJECT_ROOT

    / "data"

    / "raw"

    / "arxiv_classification_dataset.csv"

)



CATEGORY_NAMES = {

    "cs.LG": "Machine Learning",

    "cs.AI": "Artificial Intelligence",

    "cs.CV": "Computer Vision",

    "cs.CL": "Computation and Language",

    "cs.RO": "Robotics"

}



st.set_page_config(

    page_title="Research Paper Intelligence",

    page_icon="📚",

    layout="wide",

    initial_sidebar_state="expanded"

)





# =====================================================

# 2. CUSTOM CSS

# =====================================================



st.markdown("""

<style>

    .main-title {

        font-size: 2.4rem;

        font-weight: 700;

        margin-bottom: 0;

    }



    .subtitle {

        color: #888888;

        font-size: 1rem;

        margin-bottom: 2rem;

    }



    .prediction-card {

        padding: 22px;

        border-radius: 12px;

        background-color: rgba(80, 140, 200, 0.10);

        border: 1px solid rgba(80, 140, 200, 0.35);

        margin-top: 15px;

    }



    .prediction-category {

        font-size: 2rem;

        font-weight: bold;

    }



    .paper-card {

        padding: 15px;

        border: 1px solid rgba(128,128,128,0.25);

        border-radius: 10px;

        margin-bottom: 12px;

    }



    div[data-testid="stMetric"] {

        background-color: rgba(128,128,128,0.07);

        padding: 15px;

        border-radius: 10px;

    }

</style>

""", unsafe_allow_html=True)





# =====================================================

# 3. LOAD MODEL AND DATA

# =====================================================



@st.cache_resource

def load_model():



    if not MODEL_PATH.exists():

        raise FileNotFoundError(

            f"Model not found: {MODEL_PATH}"

        )



    model = joblib.load(MODEL_PATH)



    if METADATA_PATH.exists():

        with open(

            METADATA_PATH,

            "r",

            encoding="utf-8"

        ) as file:

            metadata = json.load(file)

    else:

        # Fallback for the original abstract-only baseline

        metadata = {

            "experiment": "Abstract Only",

            "classifier": "Unknown"

        }



    return model, metadata


@st.cache_data

def load_dataset():

    return pd.read_csv(

           get_paper_metadata(),

           dtype={"paper_id": str}

       )





try:

    model, metadata = load_model()

    df = load_dataset()



except Exception as error:

    st.error(f"Unable to load project files: {error}")

    st.stop()



@st.cache_resource(show_spinner="Loading semantic search model...")
def load_search_engine():

    return SemanticSearchEngine()


@st.cache_resource(show_spinner="Loading lexical search index...")
def load_lexical_engine():

    return LexicalSearchEngine()


@st.cache_resource(show_spinner="Initializing hybrid search...")
def load_hybrid_engine():

    semantic_engine = load_search_engine()

    lexical_engine = load_lexical_engine()

    return HybridSearchEngine(
        semantic_engine=semantic_engine,
        lexical_engine=lexical_engine
    )


@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_recommendation_engine():

    return RecommendationEngine()
# =====================================================

# 4. APPLICATION HEADER

# =====================================================



st.markdown(

    '<p class="main-title">📚 Research Paper Intelligence</p>',

    unsafe_allow_html=True

)



st.markdown(

    '<p class="subtitle">'

    'Explore scientific research and classify papers '

    'using machine learning.'

    '</p>',

    unsafe_allow_html=True

)



####

def open_recommendations(paper_id):



    st.session_state[

        "selected_recommendation_paper"

    ] = str(paper_id)



    st.session_state[

        "recommendation_source_category"

    ] = "All Categories"



    st.session_state[

        "recommendation_title_search"

    ] = ""



    st.session_state[

        "navigation"

    ] = "Paper Recommendations"







# =====================================================

# 5. SIDEBAR NAVIGATION

# =====================================================



page = st.sidebar.radio(

    "Navigation",

    [
        "Dashboard",
        "Paper Classification",
        "Explore Papers",
        "AI Semantic Search",
        "Paper Recommendations",
        "Hybrid Search",
        "Live Research Updates",
        "AI Research Assistant",
        "PDF Research Assistant",
        "Paper Comparison",
        "Literature Review",
        "About the Project"
    ],

    key="navigation"

)



st.sidebar.divider()



st.sidebar.caption("Research Paper Intelligence")

st.sidebar.caption("Powered by TF-IDF and Machine Learning")





# =====================================================

# 6. PREPARE CATEGORY LABELS

# =====================================================



categories = sorted(df["primary_category"].dropna().unique())



def category_description(category):



    return CATEGORY_NAMES.get(

        category,

        "Other Research Area"

    )





# =====================================================

# PAGE 1: DASHBOARD

# =====================================================




from pathlib import Path as _ViewPath
import sys as _view_sys
_view_dir = str(_ViewPath(__file__).resolve().parent)
if _view_dir not in _view_sys.path:
    _view_sys.path.insert(0, _view_dir)
from views.dashboard import render as _render_view_dashboard
from views.classification import render as _render_view_classification
from views.explore import render as _render_view_explore
from views.semantic_search import render as _render_view_semantic_search
from views.recommendations import render as _render_view_recommendations
from views.hybrid_search import render as _render_view_hybrid_search
from views.live_updates import render as _render_view_live_updates
from views.about import render as _render_view_about

if page == 'Dashboard':
    _render_view_dashboard(categories, category_description, df, pd, st)
elif page == 'Paper Classification':
    _render_view_classification(category_description, df, metadata, model, pd, st)
elif page == 'Explore Papers':
    _render_view_explore(categories, df, load_dataset, open_recommendations, st)
elif page == 'AI Semantic Search':
    _render_view_semantic_search(categories, load_search_engine, st)
elif page == 'Paper Recommendations':
    _render_view_recommendations(categories, load_recommendation_engine, np, st)
elif page == 'Hybrid Search':
    _render_view_hybrid_search(categories, load_hybrid_engine, open_recommendations, px, st, time)
elif page == 'Live Research Updates':
    _render_view_live_updates(LIVE_DIR, df, get_catalog_directory, json, pd, run_update, st)
elif page == 'About the Project':
    _render_view_about(CATEGORY_NAMES, metadata, st)
elif page == "AI Research Assistant":
    _render_view_research_assistant(
        load_hybrid_engine
    )
elif page == "PDF Research Assistant":
    _render_view_pdf_assistant(
        load_search_engine
    )
elif page == "Paper Comparison":

    _render_view_paper_comparison(
        load_search_engine
    )
elif page == "Literature Review":

    _render_view_literature_review(
        load_search_engine
    )
