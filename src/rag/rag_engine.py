import time

from src.search.hybrid_search import HybridSearchEngine

from src.rag.ollama_client import OllamaClient

from src.rag.context_builder import build_context

from src.rag.citation_validator import validate_citations

from src.rag.prompt_templates import (
    SYSTEM_PROMPT,
    build_prompt
)


class RAGEngine:

    def __init__(
        self,
        search_engine=None,
        model="llama3.2:3b"
    ):

        self.search_engine = (
            search_engine
            if search_engine is not None
            else HybridSearchEngine()
        )

        self.llm = OllamaClient(model=model)

    def ask(
        self,
        question,
        mode="Research Q&A",
        top_k=5,
        alpha=0.8,
        category=None,
        history=None
    ):

        question = question.strip()

        if not question:

            raise ValueError(
                "Research question cannot be empty."
            )

        start_time = time.perf_counter()

        # Include previous question for follow-up queries
        retrieval_query = question

        if history:

            previous_question = (
                history[-1]["question"][:500]
            )

            retrieval_query = (
                question + " " + previous_question
            )

        # Retrieve relevant papers
        papers = self.search_engine.search(
            query=retrieval_query,
            top_k=top_k,
            alpha=alpha,
            category=category,
            method="hybrid"
        )

        retrieval_time = (
            time.perf_counter() - start_time
        )

        if papers.empty:

            raise ValueError(
                "No research papers found."
            )

        # Build research context
        context, references = build_context(
            papers
        )

        if not references:

            raise ValueError(
                "No abstracts fit the context budget."
            )

        # Prepare prompt
        prompt = build_prompt(
            question=question,
            context=context,
            mode=mode,
            history=history
        )

        # Generate answer
        generation_start = time.perf_counter()

        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.1
        )

        generation_time = (
            time.perf_counter() - generation_start
        )

        # Validate citations
        citation_check = validate_citations(
            answer,
            references
        )

        return {
            "question": question,
            "answer": answer,
            "mode": mode,
            "model": self.llm.model,
            "references": references,
            "citation_check": citation_check,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": (
                time.perf_counter() - start_time
            )
        }


def main():

    engine = RAGEngine()

    history = []

    while True:

        question = input(
            "\nAsk a research question or type exit: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        result = engine.ask(
            question=question,
            history=history
        )

        history.append(result)

        print("\nRESEARCH ANSWER")
        print("=" * 60)

        print(result["answer"])

        print("\nREFERENCES")

        for paper in result["references"]:

            print(
                f"[{paper['reference_id']}] "
                f"{paper['title']}"
            )

        print(
            f"\nTotal time: "
            f"{result['total_time']:.2f} seconds"
        )


if __name__ == "__main__":
    main()