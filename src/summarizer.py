from transformers import T5ForConditionalGeneration, T5Tokenizer
from typing import List

# Load model ONCE (heavy operation)
MODEL_NAME = "t5-small"  # use t5-base later for better quality
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)


def summarize_text(
    sentences: List[str],
    max_input_length: int = 512,
    max_output_length: int = 120
) -> str:
    """
    Generate an abstractive summary from important sentences.

    Args:
        sentences: list of important sentences
        max_input_length: max tokens fed to model
        max_output_length: max tokens generated

    Returns:
        Abstractive summary as string
    """

    if not sentences:
        return ""

    # Combine sentences into a single text
    combined_text = " ".join(sentences)

    # T5 expects task prefix
    input_text = "summarize: " + combined_text

    input_ids = tokenizer.encode(
        input_text,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True
    )

    summary_ids = model.generate(
        input_ids,
        max_length=max_output_length,
        min_length=40,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary
