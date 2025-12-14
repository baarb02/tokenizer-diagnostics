import pandas as pd
import os

def load_datasets(data_dir):
    datasets = {}

    nonce = pd.read_csv(os.path.join(data_dir, "nonce_probe.csv"))
    datasets["nonce"] = nonce.rename(columns={"gold_past": "word"})[["word"]]

    rare = pd.read_csv(os.path.join(data_dir, "rare_words.csv"))
    datasets["rare"] = rare[["word"]]

    morph = pd.read_csv(os.path.join(data_dir, "morphology_probe.csv"))
    datasets["morph"] = morph.rename(columns={"gold_past": "word"})[["word"]]

    return datasets
