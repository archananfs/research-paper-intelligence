def render(categories,  load_recommendation_engine, np, st):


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
