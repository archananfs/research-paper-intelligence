def render(categories, category_description, df, pd, st):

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
