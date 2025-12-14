def segmentation_ratio(df):
    return df["n_tokens_a"] / df["n_tokens_b"]

def MSI(df):
    return (df["lp_per_token_a"] - df["lp_per_token_b"]).abs()

def summarize_results(df):
    return df.groupby("dataset")[["seg_ratio", "MSI"]].agg(["mean", "std"])
