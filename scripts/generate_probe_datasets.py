"""
generate_probe_datasets.py

Programmatically generates probe datasets for tokenizer analysis:
1. Morphological inflection probes (parameterized suffixes)
2. Nonce verb generalization probes
3. Rare word probes sampled from wordfreq
4. Optional surface-level noise perturbations

Designed for reproducibility and easy adaptation.
"""

import csv
import random
from pathlib import Path
from typing import List, Dict

from wordfreq import zipf_frequency, top_n_list

# -----------------------------
# Global configuration
# -----------------------------
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

LANGUAGE = "en"

# -----------------------------
# Morphology parameters
# -----------------------------
MORPH_STEMS = [
    "walk", "jump", "play", "talk", "pick", "help", "look", "push",
    "kick", "smile", "blink", "press", "call", "hug", "wash", "drop"
]

NONCE_ROOTS = [
    "blick", "frandle", "glorp", "snarp", "plim",
    "trank", "slorp", "mindle", "grint", "florp"
]

SUFFIXES = {
    "past": "ed",
    "gerund": "ing",
    "plural": "s",
}

# -----------------------------
# Rare word parameters
# -----------------------------
RARE_SAMPLE_SIZE = 15
ZIPF_MAX_THRESHOLD = 3.0  # lower = rarer (≈ very low-frequency words)
VOCAB_POOL_SIZE = 50000   # candidate pool from wordfreq

# -----------------------------
# Noise parameters
# -----------------------------
APPLY_NOISE = True
NOISE_PROBABILITY = 0.3

# -----------------------------
# Morphology utilities
# -----------------------------
def apply_suffix(stem: str, suffix: str) -> str:
    """
    Simple heuristic for regular English morphology.
    """
    if suffix == "ed":
        if stem.endswith("e"):
            return stem + "d"
        if (
            len(stem) >= 3
            and stem[-1] not in "aeiou"
            and stem[-2] in "aeiou"
            and stem[-3] not in "aeiou"
        ):
            return stem + stem[-1] + "ed"
        return stem + "ed"

    if suffix == "ing":
        if stem.endswith("e"):
            return stem[:-1] + "ing"
        return stem + "ing"

    return stem + suffix


# -----------------------------
# Noise perturbations
# -----------------------------
def perturb_word(word: str) -> str:
    """
    Apply a single random surface-level perturbation.
    """
    if len(word) < 4 or random.random() > NOISE_PROBABILITY:
        return word

    operations = ["delete", "swap", "substitute"]
    op = random.choice(operations)
    idx = random.randint(1, len(word) - 2)

    if op == "delete":
        return word[:idx] + word[idx + 1 :]
    if op == "swap":
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    if op == "substitute":
        return word[:idx] + random.choice("abcdefghijklmnopqrstuvwxyz") + word[idx + 1 :]

    return word


# -----------------------------
# Dataset generators
# -----------------------------
def generate_morphology_probe(stems: List[str]) -> List[Dict]:
    rows = []
    for stem in stems:
        for morph_type, suffix in SUFFIXES.items():
            gold = apply_suffix(stem, suffix)
            surface = perturb_word(gold) if APPLY_NOISE else gold
            rows.append({
                "stem": stem,
                "morph_type": morph_type,
                "gold_form": gold,
                "surface_form": surface
            })
    return rows


def generate_nonce_probe(roots: List[str]) -> List[Dict]:
    rows = []
    for root in roots:
        gold = apply_suffix(root, "ed")
        surface = perturb_word(gold) if APPLY_NOISE else gold
        rows.append({
            "nonce_root": root,
            "gold_past": gold,
            "surface_form": surface
        })
    return rows


def generate_rare_word_probe() -> List[Dict]:
    """
    Sample rare English words using wordfreq Zipf frequencies.
    """
    vocab = top_n_list(LANGUAGE, VOCAB_POOL_SIZE)

    rare_candidates = [
        word for word in vocab
        if zipf_frequency(word, LANGUAGE) <= ZIPF_MAX_THRESHOLD
        and word.isalpha()
        and len(word) > 4
    ]

    sampled = random.sample(
        rare_candidates,
        min(RARE_SAMPLE_SIZE, len(rare_candidates))
    )

    rows = []
    for word in sampled:
        freq = zipf_frequency(word, LANGUAGE)
        surface = perturb_word(word) if APPLY_NOISE else word
        rows.append({
            "word": word,
            "zipf_frequency": freq,
            "surface_form": surface
        })
    return rows


# -----------------------------
# CSV writer
# -----------------------------
def write_csv(filename: str, rows: List[Dict]):
    if not rows:
        return
    path = OUTPUT_DIR / filename
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


# -----------------------------
# Main
# -----------------------------
def main():
    write_csv(
        "morphology_probe.csv",
        generate_morphology_probe(MORPH_STEMS)
    )

    write_csv(
        "nonce_probe.csv",
        generate_nonce_probe(NONCE_ROOTS)
    )

    write_csv(
        "rare_word_probe.csv",
        generate_rare_word_probe()
    )


if __name__ == "__main__":
    main()
