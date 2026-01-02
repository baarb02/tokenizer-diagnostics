# Tokenizer Diagnostics

This repository implements a **tokenizer diagnostics toolkit** for analyzing
tokenizer-induced effects in language models under **controlled and contrastive
conditions**.

Rather than evaluating downstream task performance, the toolkit treats
tokenization as a **representational mechanism** and provides diagnostics that
make tokenizer-induced differences in segmentation and probability assignment
explicit.

---

![Tokenizer diagnostics pipeline](https://github.com/user-attachments/assets/eec5f438-995c-4b9b-9e7d-4dcd2b6ca719)

---

## Motivation

Tokenization is a foundational component of language modeling, yet it is often
treated as a neutral preprocessing step. In practice, tokenizers define the
discrete units over which statistical patterns are learned, shaping how models
represent morphology, lexical identity, and rare or novel forms.

Empirical comparisons of tokenizers are frequently confounded with differences
in model architecture, training data, or learning objective. As a result, it is
often unclear whether observed behavioral differences stem from tokenization or
from broader modeling choices.

This toolkit provides **probability-based diagnostics** that isolate and
characterize tokenizer-induced effects under controlled conditions, while also
supporting contrastive analyses across architectures and objectives.

---

## What this toolkit does (and does not)

**This toolkit enables:**
- tokenizer-centric analysis under matched modeling objectives
- comparison of segmentation behavior and probability allocation
- diagnostics sensitive to morphology, lexical rarity, and novelty
- controlled and contrastive model comparisons

**This toolkit does not:**
- claim downstream performance improvements
- provide leaderboard-style evaluation
- rank tokenizers by “quality”

---

## Analysis Modes

### 1. Controlled benchmark
Compares **closely matched causal language models** (e.g., GPT-2 and GPT-Neo)
that share:
- modeling objective (autoregressive LM)
- language and scale
- evaluation procedure

while differing in tokenizer design and vocabulary statistics.

This setup isolates tokenizer-induced effects that persist even when token
counts are identical.

### 2. Contrastive analysis
Compares models that differ in:
- architecture (e.g., decoder-only vs encoder-only)
- learning objective (causal vs masked LM)
- tokenizer family (BPE, WordPiece, SentencePiece)

This mode contextualizes controlled results and illustrates how tokenizer
effects interact with broader modeling choices.

---

## Metrics

The toolkit implements two core diagnostics:

- **Segmentation Ratio**  
  Ratio of token counts assigned to the same input by two tokenizer–model pairs.

- **Morphological Sensitivity Index (MSI)**  
  Absolute difference in normalized log-probability per token for the same input,
  capturing divergence in probability allocation independent of segmentation
  length.

All probabilities are computed using model-appropriate likelihood functions.

---

## Probe Datasets

Script to create three probe datasets is included:

- **Morphological forms**  
  Regularly inflected English verb forms.

- **Nonce words**  
  Morphologically plausible but artificial forms probing productivity.

- **Rare words**  
  Low-frequency English words sampling lexical sparsity.

Datasets are intentionally simplified to improve interpretability and isolate
tokenizer behavior from syntactic or discourse effects.

---

### Setup

```text
bash setup.sh
```
---

## Usage
Run analyses from the scripts/ directory.

```text
python generate_probe_datasets.py
```

```text
python run_benchmark.py
```

```text
python run_contrastive.py
```
Generated figures and aggregated results are saved automatically.

---

## Scope and limitations

The toolkit is designed as an exploratory diagnostic instrument, not a
comprehensive evaluation framework. Current analyses are restricted to English
and a limited set of pretrained models. Results should be interpreted as
characterizing representational differences rather than model quality or task
performance.

---

If you use this toolkit in academic work, please cite the accompanying paper:

Beyond Preprocessing: Diagnosing Tokenizer-Induced Bias in Language Models
Barbora Ferusová, 2025
