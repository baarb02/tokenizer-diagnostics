from tokenizer_benchmark.analysis.utils import levenshtein

def noise_variants(word):
    return [
        word,
        word + "!",
        "x" + word,
        word.replace(word[0], "x"),
    ]

def robustness_score(model, word):
    base = model.tokenize(word)
    out = []

    for w in noise_variants(word):
        toks = model.tokenize(w)
        out.append((w, levenshtein(base, toks)))

    return out
