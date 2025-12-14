from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoConfig,
)

class ModelWrapper:
    def __init__(self, model_name):
        self.model_name = model_name
        self.config = AutoConfig.from_pretrained(model_name)

        arch = self.config.architectures[0]

        if "CausalLM" in arch:
            self.model_type = "causal"
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
        elif "MaskedLM" in arch:
            self.model_type = "masked"
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        else:
            raise ValueError(f"Unsupported model architecture: {arch}")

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
