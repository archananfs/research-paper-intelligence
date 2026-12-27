def render(categories, df, load_dataset, open_recommendations, st):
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
