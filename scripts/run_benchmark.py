"""
Tokenizer Benchmark Runner
==========================

Runs the core tokenizer benchmark under controlled conditions:
- same architecture
- same objective
- different tokenizers

Outputs a CSV summary suitable for analysis and reporting.
"""
import os
from tokenizer_benchmark.models import load_causal_model
from tokenizer_benchmark.datasets import load_datasets
from tokenizer_benchmark.benchmark import run_benchmark
from tokenizer_benchmark.metrics import summarize_results
from pathlib import Path

# ----------------------------
# Configuration
# ----------------------------
MODEL_A = "gpt2"
MODEL_B = "EleutherAI/gpt-neo-125M"
PROMPT = "Yesterday I"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ANALYSIS_TYPE = "benchmark"
OUT_DIR = os.path.join("../results", ANALYSIS_TYPE)

# ----------------------------
# Main
# ----------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading models...")
    model_a = load_causal_model(MODEL_A)
    model_b = load_causal_model(MODEL_B)

    print("Loading datasets...")
    datasets = load_datasets(DATA_DIR)

    print("Running benchmark...")
    results = run_benchmark(
        model_a=model_a,
        model_b=model_b,
        datasets = load_datasets(DATA_DIR),
        prompt=PROMPT
    )

    print("Summarizing results...")
    summary = summarize_results(results)

    # Save outputs
    results_path = os.path.join(OUT_DIR, "benchmark_results.csv")
    summary_path = os.path.join(OUT_DIR, "benchmark_summary.csv")

    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path)

    print("\nBenchmark complete.")
    print("Summary:")
    print(summary)
    print(f"\nSaved:\n- {results_path}\n- {summary_path}")

if __name__ == "__main__":
    main()
