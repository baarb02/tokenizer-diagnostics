from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForMaskedLM
)

class ModelWrapper:
    def __init__(self, model_name):
        self.model_name = model_name

        # Try causal LM first (GPT-style, OPT, Neo, LLaMA, etc.)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            self.model_type = "causal"
        except Exception:
            # Fall back to masked LM (BERT, XLM-R, etc.)
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
            self.model_type = "masked"

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()

    def tokenize(self, text):
        return self.tok.tokenize(text)

    def __repr__(self):
        return f"ModelWrapper({self.model_name}, type={self.model_type})"


def load_causal_model(name):
    model = ModelWrapper(name)
    if model.model_type != "causal":
        raise ValueError(
            f"{name} is not a causal LM (detected type: {model.model_type})"
        )
    return model
