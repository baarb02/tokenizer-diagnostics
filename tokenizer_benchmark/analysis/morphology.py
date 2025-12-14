def paradigm(stem):
    return {
        "base": stem,
        "past": stem + "ed",
        "prog": stem + "ing",
        "third": stem + "s",
    }

def paradigm_analysis(model, stem):
    forms = paradigm(stem)
    return {k: model.tokenize(v) for k, v in forms.items()}
