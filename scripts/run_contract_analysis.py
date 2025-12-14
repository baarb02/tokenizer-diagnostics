"""
Contrastive Tokenizer Analysis
==============================

Applies the tokenizer benchmark pipeline to models with
different architectures and tokenization strategies.

Purpose:
- Validate that the benchmark detects meaningful differences
- Illustrate interaction between tokenizer design and model objective

IMPORTANT:
Results from this script are NOT benchmark scores and should
not be interpreted as model performance comparisons.
"""

import os
from tokenizer_benchmark.models import ModelWrapper
from tokenizer_benchmark.datasets import load_datasets
from tokenizer_benchmark.benchmark import run_benchmark
from tokenizer_benchmark.metrics import summarize_results

# -------------------------------------------------
# Configuration
# -------------------------------------------------
MODEL_A = "gpt2"                 # BPE, causal LM
MODEL_B = "xlm-roberta-base"     # SentencePiece (Unicode), masked LM
PROMPT = "Yesterday I"
DATA_DIR = "../data"
OUT_DIR = "../results"

# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading models (contrastive setup)...")
    model_a = ModelWrapper(MODEL_A)
    model_b = ModelWrapper(MODEL_B)

    print(f"Model A: {model_a}")
    print(f"Model B: {model_b}")

    print("Loading datasets...")
    datasets = load_datasets(DATA_DIR)

    print("Running contrastive analysis...")
    results = run_benchmark(
        model_a=model_a,
        model_b=model_b,
        datasets=datasets,
        prompt=PROMPT
    )

    print("Summarizing results...")
    summary = summarize_results(results)

    # Save outputs
    results_path = os.path.join(OUT_DIR, "contrast_results.csv")
    summary_path = os.path.join(OUT_DIR, "contrast_summary.csv")

    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path)

    print("\nContrastive analysis complete.")
    print("Summary:")
    print(summary)

    print("\nSaved:")
    print(f"- {results_path}")
    print(f"- {summary_path}")
    print("\nNOTE: These results reflect architecture + tokenizer differences.")

if __name__ == "__main__":
    main()
