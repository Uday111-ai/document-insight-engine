import spacy
import re
from typing import List, Set

nlp = spacy.load("en_core_web_sm")


def extract_keywords(
    text: str,
    min_words: int = 2,
    max_keywords: int = 15
) -> List[str]:
    """
    Extract clean, meaningful keywords from text.
    """

    if not text:
        return []

    doc = nlp(text)
    keywords: Set[str] = set()

    for chunk in doc.noun_chunks:
        phrase = chunk.text.lower().strip()

        # Remove numbers / very short phrases
        if (
            len(phrase.split()) >= min_words
            and not re.search(r"\d", phrase)
        ):
            keywords.add(phrase)

    return sorted(list(keywords))[:max_keywords]
