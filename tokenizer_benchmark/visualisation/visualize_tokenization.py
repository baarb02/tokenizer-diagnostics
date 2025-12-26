import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from collections import defaultdict
import os
import re
from typing import List, Tuple
OUT_DIR = "../../results"

# -----------------------------
# 1. Input sentence
# -----------------------------
TEXT = (
    "The inexorable march of globalization, "
    "while facilitating economic growth, "
    "has simultaneously fomented socioeconomic disparities."
)
# -----------------------------
# 2. Reference morphology 
# character-level spans
# -----------------------------
def extract_word_spans(text: str) -> List[Tuple[str, int, int]]:
    """
    Extract word- and punctuation-level spans from raw text.

    Returns:
        List of (unit, start_char, end_char)
    """
    spans = []
    for match in re.finditer(r"\w+|[^\w\s]", text):
        spans.append((match.group(), match.start(), match.end()))
    return spans

UNITS = extract_word_spans(TEXT)
# -----------------------------
# 3. Tokenizers to compare
# -----------------------------
TOKENIZERS = {
    "GPT-2 (BPE)": "gpt2",
    "BERT (WordPiece)": "bert-base-uncased",
    "XLM-R (SentencePiece)": "xlm-roberta-base",
}

# -----------------------------
# 4. Helper: get token spans
# -----------------------------
def tokenize_with_spans(tokenizer, text):
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    spans = encoding["offset_mapping"]
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])
    return tokens, spans

# -----------------------------
# 5. Build fragmentation matrix
# -----------------------------
char_len = len(TEXT)
results = {}

def fragmentation_scores(units, token_spans):
    scores = []
    for _, u_start, u_end in units:
        count = 0
        for t_start, t_end in token_spans:
            if t_start < u_end and t_end > u_start:
                count += 1
        scores.append(count)
    return scores


fragmentation = {}

for name, model in TOKENIZERS.items():
    tokenizer = AutoTokenizer.from_pretrained(model)
    _, spans = tokenize_with_spans(tokenizer, TEXT)
    fragmentation[name] = morpheme_fragmentation(MORPHEMES, spans)

# -----------------------------
# 6. Visualization
# -----------------------------
fig, ax = plt.subplots(figsize=(12, 4))

data = np.vstack(list(fragmentation.values()))

im = ax.imshow(
    data,
    aspect="auto",
    cmap="magma",
    interpolation="nearest"
)


unit_labels = [u[0] for u in UNITS]
ax.set_xticks(range(len(unit_labels)))
ax.set_xticklabels(unit_labels, rotation=45, ha="right")
ax.set_xlabel("Reference unit (word / punctuation)")
ax.set_title("Morphological Fragmentation Across Tokenizers")
ax.set_ylabel("Tokenizer")

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Number of tokens per morpheme")

plt.tight_layout()
savepath = os.path.join(OUT_DIR, "tokenization_instability.png")

plt.savefig(savepath, dpi=200)

plt.show()
