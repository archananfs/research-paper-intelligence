import streamlit as st

from src.rag.ollama_client import OllamaClient

from src.rag.rag_engine import RAGEngine

from src.rag.prompt_templates import RESEARCH_MODES


def display_answer(result, index):

    st.markdown(result["answer"])

    citation_check = result["citation_check"]

    if citation_check["invalid_citations"]:

        st.warning(
            "Invalid citation numbers detected: "
            f"{citation_check['invalid_citations']}"
        )

    elif not citation_check["has_citations"]:

        st.warning(
            "No supporting citations were generated."
        )

    else:

        st.caption(
            "All detected citation numbers "
            "match retrieved papers."
        )

    # Performance metrics
    with st.expander("Performance Metrics"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Papers Used",
            len(result["references"])
        )

        col2.metric(
            "Retrieval Time",
            f"{result['retrieval_time']:.2f}s"
        )

        col3.metric(
            "Generation Time",
            f"{result['generation_time']:.2f}s"
        )

        st.caption(
            f"Model: {result['model']}"
        )

    # Research references
    with st.expander("Research Sources"):

        for paper in result["references"]:

            st.markdown(
                f"**[{paper['reference_id']}] "
                f"{paper['title']}**"
            )

            st.caption(
                f"{paper['category']} | "
                f"{paper['published']}"
            )

            st.write(
                f"**Authors:** {paper['authors']}"
            )

            st.write(paper["abstract"])

            paper_id = (
                paper["paper_id"]
                .split("/abs/")[-1]
            )

            paper_url = (
                f"https://arxiv.org/abs/{paper_id}"
            )

            st.markdown(
                f"[Open Research Paper]({paper_url})"
            )

            st.divider()

    # Export answer
    references_text = "\n".join(
        f"[{p['reference_id']}] "
        f"{p['title']} - {p['paper_id']}"
        for p in result["references"]
    )

    download_text = (
        f"Question:\n{result['question']}\n\n"
        f"Answer:\n{result['answer']}\n\n"
        f"References:\n{references_text}"
    )

    st.download_button(
        label="Download Answer",
        data=download_text,
        file_name=f"research_answer_{index}.txt",
        mime="text/plain",
        key=f"download_rag_{index}"
    )


def render(load_hybrid_engine):

    st.title("AI Research Assistant")

    st.caption(
        "Explore scientific research with "
        "a local AI-powered assistant."
    )

    # Initialize chat history
    if "research_history" not in st.session_state:

        st.session_state.research_history = []

    # Connect to Ollama
    client = OllamaClient()

    if not client.check_connection():

        st.error(
            "Ollama is not running. "
            "Please start Ollama."
        )

        st.stop()

    models = client.list_models()

    if not models:

        st.warning(
            "No Ollama models installed."
        )

        st.stop()

    # Research settings
    with st.expander(
        "Research Settings",
        expanded=True
    ):

        col1, col2 = st.columns(2)

        default_model_index = (
            models.index("llama3.2:3b")
            if "llama3.2:3b" in models
            else 0
        )

        with col1:

            selected_model = st.selectbox(
                "Local LLM",
                models,
                index=default_model_index
            )

        with col2:

            mode = st.selectbox(
                "Research Mode",
                list(RESEARCH_MODES.keys())
            )

        col3, col4 = st.columns(2)

        with col3:

            top_k = st.slider(
                "Number of Papers",
                min_value=3,
                max_value=10,
                value=5
            )

        with col4:

            alpha = st.slider(
                "Semantic Search Weight",
                min_value=0.0,
                max_value=1.0,
                value=0.8,
                step=0.05
            )

        category = st.selectbox(
            "Research Category",
            [
                "All Categories",
                "cs.AI",
                "cs.LG",
                "cs.CV",
                "cs.CL",
                "cs.RO"
            ],
            key="research_assistant_category"
        )

        use_history = st.checkbox(
            "Use previous questions for context",
            value=True
        )

    if st.button("Clear Conversation"):

        st.session_state.research_history = []
        st.rerun()

    st.divider()

    # Display previous messages
    for index, result in enumerate(
        st.session_state.research_history
    ):

        with st.chat_message("user"):

            st.write(result["question"])

        with st.chat_message("assistant"):

            display_answer(result, index)

    # Chat input
    question = st.chat_input(
        "Ask a scientific research question..."
    )

    if question:

        with st.chat_message("user"):

            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Retrieving research papers "
                    "and generating an answer..."
                ):

                    search_engine = load_hybrid_engine()

                    engine = RAGEngine(
                        search_engine=search_engine,
                        model=selected_model
                    )

                    result = engine.ask(
                        question=question,
                        mode=mode,
                        top_k=top_k,
                        alpha=alpha,
                        category=category,
                        history=(
                            st.session_state.research_history
                            if use_history
                            else None
                        )
                    )

                index = len(
                    st.session_state.research_history
                )

                st.session_state.research_history.append(
                    result
                )

                display_answer(result, index)

            except Exception as error:

                st.error(
                    "Unable to generate research answer."
                )

                st.exception(error)

    st.caption(
        "Generated answers use research abstracts. "
        "Verify important claims against the "
        "original publications."
    )