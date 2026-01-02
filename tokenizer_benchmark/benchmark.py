import pandas as pd
from tokenizer_benchmark.scoring import score_word
from tokenizer_benchmark.metrics import segmentation_ratio, MSI

def run_benchmark(model_a, model_b, datasets, prompt):
    rows = []

    for name, df in datasets.items():
        for word in df["target"]:
            res_a = score_word(model_a, prompt, word)
            res_b = score_word(model_b, prompt, word)

            rows.append({
                "dataset": name,
                "word": word,
                "n_tokens_a": res_a["n_tokens"],
                "n_tokens_b": res_b["n_tokens"],
                "lp_per_token_a": res_a["lp_per_token"],
                "lp_per_token_b": res_b["lp_per_token"],
            })

    out = pd.DataFrame(rows)
    out["seg_ratio"] = segmentation_ratio(out)
    out["MSI"] = MSI(out)

    return out
