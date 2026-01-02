import pandas as pd
import os
from pathlib import Path

def load_datasets(data_dir, target_column="surface_form"):
    """
    Load probe datasets and expose a unified target column for scoring.

    Parameters
    ----------
    data_dir : str
        Directory containing probe CSV files.
    target_column : str
        Preferred column to use as model input (default: 'surface_form').

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping from dataset name to dataframe.
    """
    data_dir = Path(data_dir)
    datasets = {}

    def prepare(df, fallback_cols):
        """
        Create a 'target' column using preferred column with fallbacks.
        """
        for col in [target_column] + fallback_cols:
            if col in df.columns:
                df["target"] = df[col]
                return df
        raise ValueError("No valid target column found.")

    # -----------------------------
    # Nonce probe
    # -----------------------------
    nonce = pd.read_csv(os.path.join(data_dir, "nonce_probe.csv"))
    nonce = prepare(nonce, fallback_cols=["gold_past", "word"])
    datasets["nonce"] = nonce

    # -----------------------------
    # Rare word probe
    # -----------------------------
    rare = pd.read_csv(os.path.join(data_dir, "rare_word_probe.csv"))
    rare = prepare(rare, fallback_cols=["word"])
    datasets["rare"] = rare

    # -----------------------------
    # Morphology probe
    # -----------------------------
    morph = pd.read_csv(os.path.join(data_dir, "morphology_probe.csv"))
    morph = prepare(morph, fallback_cols=["gold_form", "word"])
    datasets["morph"] = morph

    return datasets
