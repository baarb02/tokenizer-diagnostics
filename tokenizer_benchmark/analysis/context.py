def tokenization_in_context(model, word, templates):
    base = model.tokenize(word)
    contexts = []

    for t in templates:
        sent = t.format(word)
        contexts.append({
            "sentence": sent,
            "tokens": model.tokenize(sent)
        })

    return {"base_tokens": base, "contexts": contexts}
