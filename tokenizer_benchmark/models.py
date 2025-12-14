from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForMaskedLM, AutoConfig
import torch

class ModelWrapper:
    def __init__(self, model_name):
        self.model_name = model_name
        self.config = AutoConfig.from_pretrained(model_name)

        if self.config.is_decoder:
            self.model_type = "causal"
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
        else:
            self.model_type = "masked"
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()

    def tokenize(self, text):
        return self.tok.tokenize(text)

    def token_ids(self, text):
        return self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    def __repr__(self):
        return f"ModelWrapper({self.model_name}, type={self.model_type})"


def load_causal_model(name):
    model = ModelWrapper(name)
    assert model.model_type == "causal", "Benchmark requires causal LMs"
    return model
