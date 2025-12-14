from tokenizer_benchmark.analysis.utils import levenshtein

def perturbations(word):
    return {
        "capitalized": word.capitalize(),
        "upper": word.upper(),
        "repeat": word + word[-1],
        "typo": word[:-1] + "e",
    }

def tokenization_stability(model, word):
    base = model.tokenize(word)
    results = {}

    for k, v in perturbations(word).items():
        toks = model.tokenize(v)
        results[k] = {
            "tokens": toks,
            "edit_distance": levenshtein(base, toks)
        }

    return results
