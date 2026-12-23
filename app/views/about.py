def render(CATEGORY_NAMES, metadata, st):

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
