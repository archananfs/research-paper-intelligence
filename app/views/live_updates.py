def render(LIVE_DIR, df,  get_catalog_directory, json, pd, run_update, st):


    st.title("Live Research Updates")



    st.write(

        "Discover newly submitted research papers "

        "and update your search indexes."

    )



    current_dir = get_catalog_directory()



    col1, col2 = st.columns(2)



    with col1:



        st.metric(

            "Research Papers",

            f"{len(df):,}"

        )



    with col2:



        st.metric(

            "Research Categories",

            df["primary_category"].nunique()

        )



    st.divider()



    st.subheader("Update Research Collection")



    max_results = st.slider(

        "Maximum papers to request per category",

        min_value=10,

        max_value=200,

        value=50,

        step=10

    )



    st.caption(

        "The update checks five research categories "

        "and automatically removes duplicates."

    )



    if st.button(

        "Fetch Latest Research Papers",

        type="primary"

    ):



        try:



            with st.spinner(

                "Fetching papers and updating indexes..."

            ):



                result = run_update(

                    max_results=max_results

                )



            st.session_state["last_update"] = result



            if result["new_papers"] > 0:



                # Refresh cached data and search engines

                st.cache_data.clear()

                st.cache_resource.clear()



                for key in [

                    "semantic_results",

                    "hybrid_results",

                    "paper_recommendations"

                ]:



                    st.session_state.pop(

                        key,

                        None

                    )



                st.rerun()



        except Exception as error:



            st.error(

                f"Update failed: {error}"

            )



    if "last_update" in st.session_state:



        result = st.session_state["last_update"]



        if result["new_papers"] > 0:



            st.success(

                f"Successfully added "

                f"{result['new_papers']} new papers."

            )



        else:



            st.info(

                "No new papers were found."

            )



    st.divider()



    # Display newly added papers

    new_papers_path = (

        current_dir / "new_papers.csv"

    )



    if new_papers_path.exists():



        st.subheader("Most Recently Added Papers")



        new_papers = pd.read_csv(

            new_papers_path

        )



        st.write(

            f"{len(new_papers)} papers added "

            "during the latest successful update."

        )



        for _, paper in new_papers.head(20).iterrows():



            with st.expander(paper["title"]):



                st.write(

                    f"**Category:** "

                    f"{paper['primary_category']}"

                )



                st.write(

                    f"**Authors:** {paper['authors']}"

                )



                st.caption(

                    f"Published: {paper['published']}"

                )



                st.write(paper["abstract"])



                st.markdown(

                    f"[View on arXiv]"

                    f"({paper['paper_id']})"

                )



    # Display update history

    st.divider()



    st.subheader("Update History")



    history = []



    if LIVE_DIR.exists():



        for path in LIVE_DIR.glob(

            "*/update_info.json"

        ):



            with open(

                path,

                encoding="utf-8"

            ) as file:



                record = json.load(file)



            history.append({

                "Date": record["updated_at"],

                "Previous Papers": record["previous_papers"],

                "New Papers": record["new_papers"],

                "Total Papers": record["total_papers"]

            })



    if history:



        history_df = pd.DataFrame(history)



        history_df = history_df.sort_values(

            "Date",

            ascending=False

        )



        st.dataframe(

            history_df,

            use_container_width=True,

            hide_index=True

        )



        st.subheader("Research Collection Growth")



        chart_df = history_df.sort_values(

            "Date"

        )



        st.line_chart(

            chart_df,

            x="Date",

            y="Total Papers"

        )



    else:



        st.info(

            "No successful collection updates yet."

        )
