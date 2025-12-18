import re
import spacy
from typing import List, Tuple, Dict

# Load spaCy model ONCE (important for performance)
nlp = spacy.load("en_core_web_sm")


# ----------- TEXT CLEANING -----------
def clean_text(text: str) -> str:
    """
    Normalize and clean raw text extracted from documents.
    """
    if not text:
        return ""

    text = text.replace("\xa0", " ")            # non-breaking space
    text = re.sub(r"[\t\r\f\v]", " ", text)     # remove odd whitespaces
    text = re.sub(r"\s+", " ", text)            # collapse multiple spaces
    text = re.sub(r"[“”]", '"', text)            # normalize quotes
    text = re.sub(r"[’‘]", "'", text)
    return text.strip()


# ----------- SENTENCE SPLITTING -----------
def split_sentences(text: str, min_length: int = 30) -> List[str]:
    """
    Split cleaned text into meaningful sentences using spaCy.
    """
    doc = nlp(text)
    sentences = [
        sent.text.strip()
        for sent in doc.sents
        if len(sent.text.strip()) >= min_length
    ]
    return sentences


# ----------- NAMED ENTITY EXTRACTION -----------
def extract_entities(text: str) -> List[Tuple[str, str]]:
    """
    Extract named entities from text.
    Returns (entity_text, entity_label).
    """
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]


# ----------- FULL PREPROCESSING PIPELINE -----------
def preprocess_text(raw_text: str) -> Dict:
    """
    Complete preprocessing pipeline:
    - Clean text
    - Split into sentences
    - Extract named entities
    """
    cleaned_text = clean_text(raw_text)
    sentences = split_sentences(cleaned_text)
    entities = extract_entities(cleaned_text)

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "sentences": sentences,
        "entities": entities,
    }
