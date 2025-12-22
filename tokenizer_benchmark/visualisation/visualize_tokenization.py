import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from collections import defaultdict
import os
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
# 2. Reference morphology (manual, conceptual)
# character-level spans
# -----------------------------
MORPHEMES = [
    ("The", 0, 3),
    ("in-", 4, 6),
    ("exorable", 6, 15),
    ("march", 16, 21),
    ("of", 22, 24),
    ("global", 25, 31),
    ("-ization", 31, 39),
    (",", 39, 40),
    ("while", 41, 46),
    ("facilitate", 47, 57),
    ("-ing", 57, 60),
    ("economic", 61, 69),
    ("growth", 70, 76),
    (",", 76, 77),
    ("has", 78, 81),
    ("simul-", 82, 88),
    ("taneous", 88, 96),
    ("-ly", 96, 98),
    ("foment", 99, 105),
    ("-ed", 105, 107),
    ("socio-", 108, 114),
    ("economic", 114, 122),
    ("disparit-", 123, 132),
    ("-ies", 132, 136),
    (".", 136, 137),
]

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

def morpheme_fragmentation(morphemes, spans):
    scores = []
    for _, m_start, m_end in morphemes:
        count = 0
        for t_start, t_end in spans:
            if t_start < m_end and t_end > m_start:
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

ax.set_yticks(range(len(fragmentation)))
ax.set_yticklabels(list(fragmentation.keys()))
ax.set_xticks(range(len(MORPHEMES)))
ax.set_xticklabels([m[0] for m in MORPHEMES], rotation=45, ha="right")

ax.set_title("Morphological Fragmentation Across Tokenizers")
ax.set_xlabel("Morpheme")
ax.set_ylabel("Tokenizer")

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Number of tokens per morpheme")

plt.tight_layout()
savepath = os.path.join(OUT_DIR, "tokenization_instability.png")

plt.savefig(savepath, dpi=200)

plt.show()
