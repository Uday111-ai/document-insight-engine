import json
import os
from src.pipeline import run_pipeline

INPUT_FILE = "data/raw/sample3.pdf"
OUTPUT_DIR = "data/output"


def save_json(data: dict, filename: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"✅ Saved {filename}")


def save_text(text: str, filename: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text.strip())

    print(f"✅ Saved {filename}")


if __name__ == "__main__":
    print("🚀 Running DocInsight AI pipeline...\n")

    result = run_pipeline(INPUT_FILE)

    # Save outputs
    save_json(result, "insights.json")
    save_text(result["summary"], "summary.txt")

    # Minimal console preview
    print("\n📌 Summary Preview:\n")
    print(result["summary"])
