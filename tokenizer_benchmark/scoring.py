import torch
import torch.nn.functional as F

def causal_logprob(model, prompt, word):
    text = prompt + " " + word
    enc = model.tok(text, return_tensors="pt")

    with torch.no_grad():
        logits = model.model(**enc).logits[:, :-1]
        logprobs = F.log_softmax(logits, dim=-1)

    labels = enc.input_ids[:, 1:]
    token_lps = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)[0]

    return token_lps.sum().item(), token_lps.tolist()


def score_word(model, prompt, word):
    assert isinstance(word, str) and len(word) > 0, "Invalid target string"

    total_lp, token_lps = causal_logprob(model, prompt, word)
    tokens = model.tokenize(word)

    return {
        "tokens": tokens,
        "n_tokens": len(tokens),
        "n_chars": len(word),
        "total_lp": total_lp,
        "lp_per_token": total_lp / len(tokens),
        "lp_per_char": total_lp / len(word),
    }

