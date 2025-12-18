from typing import Dict

from src.document_loader import extract_text
from src.text_preprocessor import preprocess_text
from src.sentence_ranker import rank_sentences
from src.summarizer import summarize_text
from src.keyword_extractor import extract_keywords


def run_pipeline(file_path: str, top_k: int = 5) -> Dict:
    """
    Run the complete AI document insight extraction pipeline.
    """

    # 1. Extract raw text
    raw_text = extract_text(file_path)
    if not raw_text or raw_text.startswith("[ERROR]"):
        raise ValueError("Failed to extract text from document")

    # 2. Preprocess
    preprocessed = preprocess_text(raw_text)
    sentences = preprocessed["sentences"]
    raw_entities = preprocessed["entities"]

    if not sentences:
        return {
            "summary": "",
            "insight_sentences": [],
            "keywords": [],
            "entities": [],
        }

    # 3. Clean entities (company-use friendly)
    allowed_labels = {"ORG", "PERSON", "DATE", "GPE"}
    seen = set()
    clean_entities = []

    for text, label in raw_entities:
        key = (text.lower(), label)
        if label in allowed_labels and key not in seen:
            clean_entities.append((text, label))
            seen.add(key)

        if len(clean_entities) >= 20:
            break

    # 4. Rank sentences
    insight_sentences = rank_sentences(sentences, top_k=top_k)

    # 5. Summarize
    summary = summarize_text(insight_sentences)

    # 6. Extract clean keywords
    insight_text = " ".join(insight_sentences)
    keywords = extract_keywords(insight_text)

    # 7. Return structured output
    return {
        "summary": summary,
        "insight_sentences": insight_sentences,
        "keywords": keywords,
        "entities": clean_entities,
    }
