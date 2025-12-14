from core.model_loader import ModelWrapper
from core.segmentation import get_tokens
from core.scoring import causal_logprobs, pseudo_logprob_masked

from modules.stability import tokenization_stability
from modules.token_overlap import token_overlap
from modules.context_sensitivity import tokenization_in_context
from modules.morphology_productivity import paradigm_analysis
from modules.robustness import robustness_score

gpt2 = ModelWrapper("gpt2")
xlmr = ModelWrapper("xlm-roberta-base")

word = "pressed"

stability = tokenization_stability(gpt2, word)
overlap = token_overlap(get_tokens(gpt2, word), get_tokens(xlmr, word))
context = tokenization_in_context(gpt2, word, templates)
paradigm = paradigm_analysis(gpt2, "press")
robust = robustness_score(xlmr, word)
