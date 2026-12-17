
import streamlit as st
import pandas as pd
import joblib
import json
from src.recommendation_engine import RecommendationEngine
import sys
from pathlib import Path
import numpy as np
from src.lexical_search import LexicalSearchEngine
from src.hybrid_search import HybridSearchEngine

import time
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic_search import SemanticSearchEngine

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

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


try:
    model, metadata = load_model()
    df = load_dataset()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()

@st.cache_resource
def load_search_engine():

    return SemanticSearchEngine()

@st.cache_resource
def load_recommendation_engine():

    return RecommendationEngine()

@st.cache_resource
def load_lexical_engine():

    return LexicalSearchEngine()


@st.cache_resource
def load_hybrid_engine():

    return HybridSearchEngine(
        semantic_engine=load_search_engine(),
        lexical_engine=load_lexical_engine()
    )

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

if page == "Dashboard":

    st.header("Research Dashboard")

    total_papers = len(df)

    total_categories = df["primary_category"].nunique()

    total_authors = (
        df["authors"]
        .dropna()
        .str.split(", ")
        .explode()
        .nunique()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Papers",
        f"{total_papers:,}"
    )

    col2.metric(
        "Research Categories",
        total_categories
    )

    col3.metric(
        "Unique Authors",
        f"{total_authors:,}"
    )

    st.divider()

    st.subheader("Research Category Distribution")

    category_counts = (
        df["primary_category"]
        .value_counts()
        .sort_values(ascending=False)
    )

    chart_data = category_counts.rename_axis(
        "Category"
    ).reset_index(name="Papers")

    st.bar_chart(
        chart_data,
        x="Category",
        y="Papers"
    )

    st.subheader("Research Categories")

    cols = st.columns(3)

    for index, category in enumerate(categories):

        count = (
            df["primary_category"] == category
        ).sum()

        with cols[index % 3]:

            st.metric(
                category,
                count,
                category_description(category)
            )

    st.divider()

    st.subheader("Latest Papers in Your Dataset")

    latest_papers = df.copy()

    if "published" in latest_papers.columns:

        latest_papers["published"] = pd.to_datetime(
            latest_papers["published"],
            errors="coerce",
            utc=True
        )

        latest_papers = latest_papers.sort_values(
            "published",
            ascending=False
        )

    for _, paper in latest_papers.head(5).iterrows():

        st.markdown(
            f"**{paper['title']}**"
        )

        st.caption(
            f"{paper['primary_category']} | "
            f"{category_description(paper['primary_category'])}"
        )

        st.write(paper["abstract"][:300] + "...")

        st.divider()


# =====================================================
# PAGE 2: PAPER CLASSIFICATION
# =====================================================

elif page == "Paper Classification":

    st.header("Research Paper Classification")

    st.write(
        "Enter a research paper title and abstract. "
        "The trained machine learning model will predict "
        "its primary research category."
    )

    title = st.text_input(
        "Research Paper Title",
        placeholder="Enter your research paper title..."
    )

    abstract = st.text_area(
        "Research Paper Abstract",
        placeholder="Paste the research paper abstract here...",
        height=250
    )

    classify_button = st.button(
        "Classify Research Paper",
        type="primary",
        use_container_width=True
    )

    if classify_button:

        if not abstract.strip():

            st.warning(
                "Please enter a research paper abstract."
            )

        else:

            # Match the representation used during training
            experiment = metadata.get(
                "experiment",
                "Abstract Only"
            )

            if experiment == "Title + Abstract":

                if not title.strip():

                    st.warning(
                        "This model was trained with titles "
                        "and abstracts. Please enter a title too."
                    )

                    st.stop()

                input_text = title.strip() + " " + abstract.strip()

            else:

                input_text = abstract.strip()

            # Predict category
            prediction = model.predict([input_text])[0]

            predicted_name = category_description(
                prediction
            )

            st.success("Classification completed!")

            st.markdown(
                f"""
                <div class="prediction-card">
                    <p>Predicted Research Category</p>
                    <div class="prediction-category">
                        {prediction}
                    </div>
                    <h4>{predicted_name}</h4>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Show decision scores, not probabilities
            if hasattr(model, "decision_function"):

                scores = model.decision_function(
                    [input_text]
                )[0]

                classes = model.classes_

                score_df = pd.DataFrame({
                    "Category": classes,
                    "Decision Score": scores
                })

                score_df = score_df.sort_values(
                    "Decision Score",
                    ascending=False
                )

                st.subheader("Alternative Category Scores")

                st.caption(
                    "These are classifier decision scores, "
                    "not probabilities or calibrated confidence."
                )

                st.bar_chart(
                    score_df,
                    x="Category",
                    y="Decision Score"
                )

                st.dataframe(
                    score_df,
                    use_container_width=True,
                    hide_index=True
                )

            # Show similar papers from predicted category
            st.subheader("Explore Papers in This Category")

            matching_papers = df[
                df["primary_category"] == prediction
            ].head(5)

            for _, paper in matching_papers.iterrows():

                with st.expander(paper["title"]):

                    st.write(paper["abstract"])

                    st.caption(
                        f"Paper ID: {paper['paper_id']}"
                    )


# =====================================================
# PAGE 3: EXPLORE PAPERS
# =====================================================

elif page == "Explore Papers":
    st.title("Explore Research Papers")
    st.write("Browse research papers by category. You can optionally search by title or abstract.")

    df = load_dataset()

    # Category filter
    categories = ["All Categories"] + sorted(df["primary_category"].dropna().unique().tolist())

    selected_category = st.selectbox(
        "Filter by Research Category",
        options=categories
    )

    # Optional title search
    search_title = st.text_input(
        "Search by Title (Optional)",
        placeholder="Enter a paper title or keyword..."
    )

    # Optional abstract search
    search_abstract = st.text_input(
        "Search by Abstract (Optional)",
        placeholder="Enter keywords from the abstract..."
    )

    # Apply category filter
    filtered_df = df.copy()

    if selected_category != "All Categories":
        filtered_df = filtered_df[
            filtered_df["primary_category"] == selected_category
        ]

    # Apply title search only when entered
    if search_title.strip():
        filtered_df = filtered_df[
            filtered_df["title"].str.contains(
                search_title.strip(),
                case=False,
                na=False
            )
        ]

    # Apply abstract search only when entered
    if search_abstract.strip():
        filtered_df = filtered_df[
            filtered_df["abstract"].str.contains(
                search_abstract.strip(),
                case=False,
                na=False
            )
        ]

    st.divider()

    st.subheader("Research Papers")

    st.write(f"**{len(filtered_df)} papers found**")

    if filtered_df.empty:
        st.info("No papers found. Try changing the category or search terms.")

    else:
        # Pagination
        page_size = 20
        total_pages = (len(filtered_df) - 1) // page_size + 1

        selected_page = st.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1
        )

        start_index = (selected_page - 1) * page_size
        end_index = start_index + page_size

        display_df = filtered_df.iloc[start_index:end_index]

        for _, paper in display_df.iterrows():
            with st.expander(paper["title"]):

                st.markdown(
                    f"**Category:** {paper['primary_category']}"
                )

                st.markdown(
                    f"**Published:** {paper['published']}"
                )

                st.markdown(
                    f"**Authors:** {paper['authors']}"
                )

                st.markdown("**Abstract:**")
                st.write(paper["abstract"])

                st.markdown(
                    f"**arXiv ID:** {paper['paper_id']}"
                )

                st.button(
                    "Find Similar Papers",
                    key=f"similar_{paper['paper_id']}",
                    on_click=open_recommendations,
                    args=(paper["paper_id"],)
                )

        st.caption(
            f"Showing {start_index + 1}–"
            f"{min(end_index, len(filtered_df))} of {len(filtered_df)} papers"
        )

    # Download filtered results
    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Papers (CSV)",
        data=csv,
        file_name="filtered_research_papers.csv",
        mime="text/csv"
    )

elif page == "AI Semantic Search":

    st.title("AI Semantic Research Search")

    st.write(
        "Discover research papers using natural language "
        "instead of exact keyword matching."
    )

    try:
        engine = load_search_engine()

    except FileNotFoundError:

        st.error(
            "Embeddings not found. Run "
            "python src/generate_embeddings.py first."
        )

        st.stop()

    category_names = {
        "cs.AI": "Artificial Intelligence",
        "cs.LG": "Machine Learning",
        "cs.CV": "Computer Vision",
        "cs.CL": "Computation and Language",
        "cs.RO": "Robotics"
    }

    categories = ["All Categories"] + sorted(
        engine.papers["primary_category"]
        .dropna()
        .unique()
        .tolist()
    )

    with st.form("semantic_search_form"):

        query = st.text_area(
            "What would you like to research?",
            placeholder=(
                "Example: How can machine learning "
                "help predict climate change?"
            ),
            height=100
        )

        col1, col2 = st.columns(2)

        with col1:

            selected_category = st.selectbox(
                "Research Category",
                options=categories,
                format_func=lambda category: (
                    category_names.get(category, category)
                )
            )

        with col2:

            top_k = st.slider(
                "Number of Results",
                min_value=5,
                max_value=30,
                value=10,
                step=5
            )

        submitted = st.form_submit_button(
            "Search Research Papers",
            type="primary"
        )

    if submitted:

        if not query.strip():

            st.warning("Please enter a research query.")

        else:

            with st.spinner(
                "Finding semantically relevant papers..."
            ):

                results = engine.search(
                    query=query,
                    top_k=top_k,
                    category=selected_category
                )

            st.session_state["semantic_results"] = results

            st.session_state["semantic_query"] = query

    if "semantic_results" in st.session_state:

        results = st.session_state["semantic_results"]

        st.divider()

        st.subheader("Search Results")

        st.caption(
            f"Query: {st.session_state['semantic_query']}"
        )

        st.write(
            f"**{len(results)} relevant papers retrieved**"
        )

        if results.empty:

            st.info("No papers found in this category.")

        for index, paper in results.iterrows():

            score = float(paper["similarity_score"])

            category = category_names.get(
                paper["primary_category"],
                paper["primary_category"]
            )

            with st.container():

                st.markdown(
                    f"### {index + 1}. {paper['title']}"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.caption(f"Category: {category}")

                with col2:

                    st.caption(
                        f"Cosine similarity: {score:.3f}"
                    )

                st.caption(
                    f"Published: {paper['published']}"
                )

                st.write(
                    f"**Authors:** {paper['authors']}"
                )

                with st.expander("Read Abstract"):

                    st.write(paper["abstract"])

                paper_id = str(paper["paper_id"])

                if paper_id.startswith(
                    ("https://arxiv.org/", "http://arxiv.org/")
                ):

                    paper_url = paper_id

                else:

                    paper_url = (
                        f"https://arxiv.org/abs/{paper_id}"
                    )

                st.markdown(
                    f"[View Original Paper]({paper_url})"
                )

                st.divider()

        if not results.empty:

            csv = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Search Results",
                data=csv,
                file_name="semantic_search_results.csv",
                mime="text/csv"
            )

# =========
# page recommendation
# =========
elif page == "Paper Recommendations":

    st.title("Research Paper Recommendations")

    st.write(
        "Discover related research papers using "
        "AI-powered content-based recommendations."
    )

    try:

        engine = load_recommendation_engine()

    except (FileNotFoundError, ValueError) as error:

        st.error(str(error))
        st.stop()

    category_names = {
        "cs.AI": "Artificial Intelligence",
        "cs.LG": "Machine Learning",
        "cs.CV": "Computer Vision",
        "cs.CL": "Computation and Language",
        "cs.RO": "Robotics"
    }

    papers = engine.papers.copy()

    # Category filter for selecting a source paper
    categories = ["All Categories"] + sorted(
        papers["primary_category"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_category = st.selectbox(
        "Filter Source Papers by Category",
        options=categories,
        format_func=lambda category: (
            category_names.get(category, category)
        ),
        key="recommendation_source_category"
    )

    if selected_category != "All Categories":

        papers = papers[
            papers["primary_category"]
            == selected_category
        ]

    # Optional title search
    title_search = st.text_input(
        "Search Paper Title (Optional)",
        placeholder="Enter a title or keyword...",
        key="recommendation_title_search"
    )

    if title_search.strip():

        papers = papers[
            papers["title"].str.contains(
                title_search.strip(),
                case=False,
                na=False,
                regex=False
            )
        ]

    st.caption(
        f"{len(papers)} papers available for selection"
    )

    if papers.empty:

        st.info("No matching papers found.")
        st.stop()

    # Map paper IDs to titles
    paper_titles = dict(
        zip(papers["paper_id"], papers["title"])
    )

    paper_ids = papers["paper_id"].tolist()

    # Support navigation from Explore Papers
    requested_id = st.session_state.pop(
        "selected_recommendation_paper",
        None
    )

    if requested_id in paper_ids:

        st.session_state[
            "recommendation_paper_selector"
        ] = requested_id

    selected_paper_id = st.selectbox(
        "Select a Research Paper",
        options=paper_ids,
        format_func=lambda paper_id: (
            paper_titles[paper_id]
        ),
        key="recommendation_paper_selector"
    )

    selected_paper = engine.get_paper(
        selected_paper_id
    )

    # Display selected paper
    st.divider()

    st.subheader("Selected Research Paper")

    with st.container(border=True):

        st.markdown(
            f"### {selected_paper['title']}"
        )

        st.write(
            "**Category:** "
            + category_names.get(
                selected_paper["primary_category"],
                selected_paper["primary_category"]
            )
        )

        st.write(
            f"**Authors:** {selected_paper['authors']}"
        )

        st.caption(
            f"Published: {selected_paper['published']}"
        )

        with st.expander("Read Abstract"):

            st.write(selected_paper["abstract"])

    # Recommendation settings
    st.subheader("Recommendation Settings")

    col1, col2 = st.columns(2)

    with col1:

        top_k = st.slider(
            "Number of Recommendations",
            min_value=5,
            max_value=30,
            value=10,
            step=5
        )

    with col2:

        recommendation_scope = st.selectbox(
            "Recommendation Scope",
            [
                "All Research Categories",
                "Same Category Only",
                "Other Categories Only",
                "Specific Category"
            ]
        )

    target_category = None

    if recommendation_scope == "Specific Category":

        target_category = st.selectbox(
            "Target Research Category",
            options=categories[1:],
            format_func=lambda category: (
                category_names.get(category, category)
            )
        )

    # Generate recommendations
    if st.button(
        "Find Similar Papers",
        type="primary"
    ):

        with st.spinner(
            "Finding similar research papers..."
        ):

            if recommendation_scope == "Other Categories Only":

                # Retrieve all candidates before filtering
                recommendations = engine.recommend(
                    paper_id=selected_paper_id,
                    top_k=len(engine.papers)
                )

                recommendations = recommendations[
                    recommendations["primary_category"]
                    != selected_paper["primary_category"]
                ].head(top_k).reset_index(drop=True)

            else:

                recommendations = engine.recommend(
                    paper_id=selected_paper_id,
                    top_k=top_k,
                    same_category=(
                        recommendation_scope
                        == "Same Category Only"
                    ),
                    category=target_category
                )

            st.session_state[
                "paper_recommendations"
            ] = recommendations

            st.session_state[
                "recommendation_settings"
            ] = (
                selected_paper_id,
                top_k,
                recommendation_scope,
                target_category
            )

    # Display results only for the current settings
    current_settings = (
        selected_paper_id,
        top_k,
        recommendation_scope,
        target_category
    )

    if (
        "paper_recommendations" in st.session_state
        and st.session_state.get(
            "recommendation_settings"
        ) == current_settings
    ):

        recommendations = st.session_state[
            "paper_recommendations"
        ]

        st.divider()

        st.subheader("Recommended Research Papers")

        st.write(
            f"**{len(recommendations)} papers retrieved**"
        )

        if recommendations.empty:

            st.info(
                "No recommendations found for "
                "the selected filters."
            )

        for index, paper in recommendations.iterrows():

            score = float(
                paper["similarity_score"]
            )

            category = category_names.get(
                paper["primary_category"],
                paper["primary_category"]
            )

            with st.container(border=True):

                st.markdown(
                    f"### {index + 1}. {paper['title']}"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.caption(
                        f"Category: {category}"
                    )

                with col2:

                    st.caption(
                        f"Cosine similarity: {score:.3f}"
                    )

                # Progress bar is limited to 0–1
                st.progress(
                    float(np.clip(score, 0, 1))
                )

                st.write(
                    f"**Authors:** {paper['authors']}"
                )

                st.caption(
                    f"Published: {paper['published']}"
                )

                with st.expander("Read Abstract"):

                    st.write(paper["abstract"])

                paper_id = str(paper["paper_id"])

                if paper_id.startswith(
                    (
                        "https://arxiv.org/",
                        "http://arxiv.org/"
                    )
                ):

                    paper_url = paper_id

                else:

                    paper_url = (
                        f"https://arxiv.org/abs/{paper_id}"
                    )

                st.markdown(
                    f"[View Original Paper]({paper_url})"
                )

        # Download recommendations
        if not recommendations.empty:

            csv = recommendations.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Recommendations",
                data=csv,
                file_name="recommended_papers.csv",
                mime="text/csv"
            )

### hybrid search
elif page == "Hybrid Search":

    st.title("Hybrid Research Paper Search")

    st.write(
        "Combine keyword matching and semantic "
        "understanding to discover research papers."
    )

    try:

        engine = load_hybrid_engine()

    except (FileNotFoundError, ValueError) as error:

        st.error(str(error))
        st.stop()

    category_names = {
        "cs.AI": "Artificial Intelligence",
        "cs.LG": "Machine Learning",
        "cs.CV": "Computer Vision",
        "cs.CL": "Computation and Language",
        "cs.RO": "Robotics"
    }

    categories = ["All Categories"] + sorted(
        engine.papers["primary_category"]
        .dropna()
        .unique()
        .tolist()
    )

    # Search query
    query = st.text_area(
        "Enter Research Query",
        placeholder=(
            "Example: Transformer-based object "
            "detection in autonomous vehicles"
        ),
        height=100,
        key="hybrid_query"
    )

    col1, col2 = st.columns(2)

    with col1:

        search_method = st.selectbox(
            "Search Method",
            [
                "Hybrid Search",
                "Semantic Search",
                "Lexical Search"
            ],
            key="hybrid_method"
        )

    with col2:

        selected_category = st.selectbox(
            "Research Category",
            options=categories,
            format_func=lambda category: (
                category_names.get(category, category)
            ),
            key="hybrid_category"
        )

    top_k = st.slider(
        "Number of Results",
        min_value=5,
        max_value=30,
        value=10,
        step=5,
        key="hybrid_top_k"
    )

    alpha = 0.8

    if search_method == "Hybrid Search":

        st.subheader("Search Weights")

        alpha = st.slider(
            "Semantic Search Weight",
            min_value=0.0,
            max_value=1.0,
            value=0.8,
            step=0.05,
            key="hybrid_alpha"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Semantic Weight",
                f"{alpha * 100:.0f}%"
            )

        with col2:

            st.metric(
                "Lexical Weight",
                f"{(1 - alpha) * 100:.0f}%"
            )

        st.caption(
            "Higher semantic weight prioritizes meaning. "
            "Higher lexical weight prioritizes keywords."
        )

    method_mapping = {
        "Hybrid Search": "hybrid",
        "Semantic Search": "semantic",
        "Lexical Search": "lexical"
    }

    method = method_mapping[search_method]

    current_settings = (
        query.strip(),
        method,
        selected_category,
        top_k,
        alpha
    )

    if st.button(
        "Search Research Papers",
        type="primary",
        key="run_hybrid_search"
    ):

        if not query.strip():

            st.warning(
                "Please enter a research query."
            )

        else:

            with st.spinner(
                "Searching research papers..."
            ):

                start_time = time.perf_counter()

                results = engine.search(
                    query=query,
                    top_k=top_k,
                    alpha=alpha,
                    category=selected_category,
                    method=method
                )

                elapsed_time = (
                    time.perf_counter() - start_time
                )

            st.session_state["hybrid_results"] = results

            st.session_state["hybrid_settings"] = (
                current_settings
            )

            st.session_state["hybrid_elapsed"] = (
                elapsed_time
            )

    # Display results for current settings only
    if (
        "hybrid_results" in st.session_state
        and st.session_state.get("hybrid_settings")
        == current_settings
    ):

        results = st.session_state["hybrid_results"]

        st.divider()

        st.subheader("Search Results")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Papers Retrieved",
                len(results)
            )

        with col2:

            st.metric(
                "Search Method",
                search_method
            )

        with col3:

            st.metric(
                "Query Time",
                f"{st.session_state['hybrid_elapsed']:.3f}s"
            )

        if results.empty:

            st.info(
                "No matching papers found. "
                "Try another query or category."
            )

        else:

            # Score comparison visualization
            st.subheader("Search Score Comparison")

            chart_data = results.head(10).copy()

            chart_data["paper"] = [
                f"Paper {i + 1}"
                for i in range(len(chart_data))
            ]

            fig = px.bar(
                chart_data,
                x="paper",
                y=[
                    "semantic_normalized",
                    "lexical_normalized",
                    "hybrid_score"
                ],
                barmode="group",
                labels={
                    "paper": "Research Paper",
                    "value": "Normalized Score",
                    "variable": "Score Type"
                },
                title="Lexical vs Semantic vs Hybrid Scores"
            )

            fig.update_layout(
                yaxis_range=[0, 1],
                legend_title_text="Search Score"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Scores are normalized within the "
                "current query and are not probabilities."
            )

            # Individual search results
            st.subheader("Retrieved Research Papers")

            for index, paper in results.iterrows():

                with st.container(border=True):

                    st.markdown(
                        f"### {index + 1}. "
                        f"{paper['title']}"
                    )

                    category = category_names.get(
                        paper["primary_category"],
                        paper["primary_category"]
                    )

                    st.caption(
                        f"Category: {category}"
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Semantic",
                            f"{paper['semantic_score']:.3f}"
                        )

                    with col2:

                        st.metric(
                            "Lexical",
                            f"{paper['lexical_score']:.3f}"
                        )

                    with col3:

                        st.metric(
                            "Hybrid",
                            f"{paper['hybrid_score']:.3f}"
                        )

                    st.write(
                        f"**Authors:** {paper['authors']}"
                    )

                    st.caption(
                        f"Published: {paper['published']}"
                    )

                    with st.expander("Read Abstract"):

                        st.write(paper["abstract"])

                    paper_id = str(paper["paper_id"])

                    if paper_id.startswith(
                        (
                            "https://arxiv.org/",
                            "http://arxiv.org/"
                        )
                    ):

                        paper_url = paper_id

                    else:

                        paper_url = (
                            f"https://arxiv.org/abs/{paper_id}"
                        )

                    st.markdown(
                        f"[View Original Paper]({paper_url})"
                    )

                    st.button(
                        "Find Similar Papers",
                        key=f"hybrid_similar_{paper_id}",
                        on_click=open_recommendations,
                        args=(paper_id,)
                    )

            # Export results
            csv = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Search Results",
                data=csv,
                file_name="hybrid_search_results.csv",
                mime="text/csv"
            )
# =====================================================
# PAGE 4: ABOUT THE PROJECT
# =====================================================

elif page == "About the Project":

    st.header("About This Project")

    st.write("""
    Research Paper Intelligence is a machine-learning
    application designed to classify and explore scientific
    research papers using their titles and abstracts.
    """)

    st.subheader("Machine Learning Architecture")

    st.code("""
    Scientific Papers
          |
          v
    Text Preprocessing
          |
          v
    TF-IDF Vectorization
          |
          v
    Machine Learning Classifier
          |
          v
    Predicted Research Category
          |
          v
    Streamlit Application
    """)

    st.subheader("Model Information")

    st.write(
        "**Selected experiment:**",
        metadata.get("experiment", "Not specified")
    )

    st.write(
        "**Classifier:**",
        metadata.get("classifier", "Not specified")
    )

    if "test_accuracy" in metadata:

        st.write(
            "**Test accuracy:**",
            f"{metadata['test_accuracy']:.2%}"
        )

    if "test_macro_f1" in metadata:

        st.write(
            "**Test macro F1:**",
            f"{metadata['test_macro_f1']:.2%}"
        )

    st.subheader("Research Categories")

    for category, description in CATEGORY_NAMES.items():

        st.write(f"**{category}** — {description}")

    st.divider()

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF
    - Logistic Regression
    - Linear Support Vector Machine
    - Streamlit
    """)
