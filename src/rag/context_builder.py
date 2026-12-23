def build_context(
    papers,
    max_characters=14000
):

    context_parts = []

    references = []

    total_characters = 0

    for _, paper in papers.iterrows():

        reference_id = len(references) + 1

        title = str(paper["title"])

        abstract = str(paper["abstract"])

        context = (
            f"[{reference_id}]\n"
            f"Title: {title}\n"
            f"Category: {paper['primary_category']}\n"
            f"Published: {paper['published']}\n"
            f"Abstract: {abstract}\n\n"
        )

        if total_characters + len(context) > max_characters:

            continue

        context_parts.append(context)

        references.append({
            "reference_id": reference_id,
            "paper_id": str(paper["paper_id"]),
            "title": title,
            "abstract": abstract,
            "authors": str(paper["authors"]),
            "published": str(paper["published"]),
            "category": str(
                paper["primary_category"]
            ),
            "score": float(
                paper["hybrid_score"]
            )
        })

        total_characters += len(context)

    return "\n".join(context_parts), references