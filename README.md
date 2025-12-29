# Tokenizer Benchmark Toolkit

This repository implements a **tokenizer benchmarking pipeline** designed to
measure tokenizer-induced effects under controlled modeling conditions.

The benchmark isolates tokenizer behavior by comparing models with:
- identical architecture
- identical training objective
- identical evaluation procedure

while varying only tokenizer design.

---

<img width="773" height="311" alt="NLP (1)" src="https://github.com/user-attachments/assets/eec5f438-995c-4b9b-9e7d-4dcd2b6ca719" />

## Motivation

Tokenization is a critical but often under-analyzed component of NLP systems.
Differences in tokenization can affect:
- segmentation length
- probability allocation
- robustness to noise
- handling of morphology and rare words

However, tokenizer effects are frequently confounded with architectural and
training differences. This toolkit provides a controlled benchmark to separate
these effects.

---

## Core Benchmark

The **core benchmark** compares two **causal language models** with the same
architecture (e.g., GPT-2 and GPT-Neo) on standardized lexical probes.

### Metrics
- **Segmentation Ratio**  
  Ratio of token counts between models.

- **Morphological Sensitivity Index (MSI)**  
  Absolute difference in log-probability per token.

All probabilities are computed using the same left-to-right likelihood function.

---

## Datasets

Three probe datasets are included:
- **Morphological forms** (regular inflection)
- **Nonce words** (productivity)
- **Rare words** (lexical sparsity)

Each dataset is normalized to a common schema before evaluation.

---

## Usage

Run the benchmark from the `scripts/` directory:

```bash
python run_benchmark.py
