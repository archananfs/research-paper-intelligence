import re


def validate_citations(answer, references):

    citations = {
        int(number)
        for number in re.findall(
            r"\[(\d+)\]",
            answer
        )
    }

    available_ids = {
        reference["reference_id"]
        for reference in references
    }

    valid_citations = citations & available_ids

    invalid_citations = citations - available_ids

    unused_references = available_ids - citations

    return {
        "citations": sorted(citations),

        "valid_citations": sorted(
            valid_citations
        ),

        "invalid_citations": sorted(
            invalid_citations
        ),

        "unused_references": sorted(
            unused_references
        ),

        "has_citations": bool(citations),

        "valid": (
            bool(citations)
            and not invalid_citations
        )
    }