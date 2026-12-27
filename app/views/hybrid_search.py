def render(categories, load_hybrid_engine, open_recommendations, px, st, time):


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
