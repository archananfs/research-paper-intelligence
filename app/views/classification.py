def render(category_description, df, metadata, model, pd, st):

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
