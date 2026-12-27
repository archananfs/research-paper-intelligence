def render(categories, load_search_engine, st):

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
