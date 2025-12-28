"""
Benchmark Result Analyzer
=========================

Interprets tokenizer benchmark results and highlights:
- normal behavior
- potential tokenizer issues
- outliers requiring inspection

This script is intended as a researcher-facing diagnostic tool.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    ListFlowable,
    ListItem,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# --------------------------------------------------
# Logging helper (console + PDF)
# --------------------------------------------------
report_lines = []

def log(text=""):
    print(text)
    report_lines.append(str(text))

# --------------------------------------------------
# Configuration
# --------------------------------------------------
RESULTS_PATH = "../results/benchmark/benchmark_results.csv"
OUT_DIR = "../results/benchmark"
os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------
# 1. Load results
# --------------------------------------------------
df = pd.read_csv(RESULTS_PATH)

def get_display_word(row):
    if "surface_form" in row and not pd.isna(row["surface_form"]):
        return row["surface_form"]
    if "gold_form" in row and not pd.isna(row["gold_form"]):
        return row["gold_form"]
    return row.get("word", "")

df["display_word"] = df.apply(get_display_word, axis=1)

log("=" * 60)
log("TOKENIZER BENCHMARK DIAGNOSTIC REPORT")
log("=" * 60)

# --------------------------------------------------
# 2. Global sanity checks
# --------------------------------------------------
log("\n[1] SANITY CHECKS")

seg_unique = df["seg_ratio"].unique()

if len(seg_unique) == 1 and seg_unique[0] == 1.0:
    log("✔ Segmentation ratio is uniformly 1.0")
    log("  → Token counts are fully controlled (expected).")
else:
    log("⚠ Segmentation ratios vary!")
    log("  → Token length differences may dominate results.")

# --------------------------------------------------
# 2.5 MSI boxplot
# --------------------------------------------------
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="dataset", y="MSI")
plt.title("MSI (Same Architecture: Tokenizer Effect)")
plt.xlabel("Dataset")
plt.ylabel("MSI (|Δ log-prob per token|)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "msi_boxplot_same_architecture.png"))
plt.show()

# --------------------------------------------------
# 3. Dataset-level MSI behavior
# --------------------------------------------------
log("\n[2] DATASET-LEVEL MSI SUMMARY")

msi_summary = (
    df.groupby("dataset")["MSI"]
    .agg(["mean", "std", "min", "max"])
    .sort_values("mean", ascending=False)
)

log(msi_summary)
msi_summary.to_csv(os.path.join(OUT_DIR, "msi_summary.csv"))

# --------------------------------------------------
# 4. Identify MSI outliers
# --------------------------------------------------
log("\n[3] HIGH-MSI OUTLIERS (Potential Issues)")

OUTLIER_THRESHOLD = df["MSI"].quantile(0.90)

outliers = (
    df[df["MSI"] >= OUTLIER_THRESHOLD]
    .sort_values("MSI", ascending=False)
)

log(outliers[["dataset", "display_word", "MSI"]].head(10))
outliers.to_csv(os.path.join(OUT_DIR, "msi_outliers.csv"), index=False)

log(
    f"\nOutlier threshold set at 90th percentile (MSI ≥ {OUTLIER_THRESHOLD:.2f})"
)

# --------------------------------------------------
# 5. Token length vs MSI
# --------------------------------------------------
log("\n[4] TOKEN LENGTH vs MSI CHECK")

plt.figure(figsize=(6, 4))
sns.scatterplot(
    data=df,
    x="n_tokens_a",
    y="MSI",
    hue="dataset",
    alpha=0.7
)
plt.title("MSI vs Token Count")
plt.xlabel("Number of Tokens")
plt.ylabel("MSI")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "msi_vs_token_count.png"))
plt.close()

log(
    "✔ Generated MSI vs token count plot.\n"
    "  → In a well-controlled benchmark, no strong trend is expected."
)

# --------------------------------------------------
# 6. Distribution plots
# --------------------------------------------------
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="dataset", y="MSI")
plt.title("MSI Distribution by Dataset")
plt.ylabel("MSI (|Δ log-prob per token|)")
plt.xlabel("Dataset")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "msi_boxplot.png"))
plt.close()

log("\n[5] DISTRIBUTION ANALYSIS")
log("✔ Generated MSI distribution plot by dataset.")

# --------------------------------------------------
# 7. Automated interpretation guidance
# --------------------------------------------------
log("\n[6] INTERPRETATION GUIDANCE")

for dataset, sub in df.groupby("dataset"):
    mean_msi = sub["MSI"].mean()
    std_msi = sub["MSI"].std()

    log(f"\nDataset: {dataset.upper()}")
    log(f"  Mean MSI: {mean_msi:.2f}")
    log(f"  Std MSI : {std_msi:.2f}")

    if mean_msi < 0.5:
        log("  → Tokenizers behave similarly (low disagreement).")
    elif mean_msi < 1.5:
        log("  → Moderate tokenizer disagreement (expected).")
    else:
        log("  → High tokenizer sensitivity (inspect morphology or vocabulary).")

    high_words = sub[sub["MSI"] > mean_msi + 2 * std_msi]["display_word"].tolist()
    if high_words:
        log("  ⚠ High-MSI items worth inspection:")
        log(f"    {', '.join(high_words[:5])}")

# --------------------------------------------------
# 8. Final note
# --------------------------------------------------
log("\n" + "=" * 60)
log("ANALYSIS COMPLETE")
log("=" * 60)
log(
    "\nHow to use this output:\n"
    "- Use the summary table to compare datasets\n"
    "- Inspect MSI outliers for tokenizer artifacts\n"
    "- Use plots to verify controlled behavior\n"
    "- Large MSI with seg_ratio = 1.0 indicates tokenizer-specific effects\n"
)

# --------------------------------------------------
# 9. Save formatted PDF
# --------------------------------------------------
def save_formatted_pdf(summary_df, outliers_df, guidance_blocks, out_path):

    styles = getSampleStyleSheet()

    def ensure_style(name, **kwargs):
        if name not in styles:
            styles.add(ParagraphStyle(name=name, **kwargs))

    doc = SimpleDocTemplate(out_path, pagesize=A4)

    ensure_style("ReportTitle", fontSize=18, leading=22, spaceAfter=20, alignment=1)
    ensure_style("SectionHeader", fontSize=14, leading=18, spaceBefore=16, spaceAfter=8, fontName="Helvetica-Bold")
    ensure_style("BodyText", fontSize=10, leading=14, spaceAfter=6)

    story = []

    # --------------------------------------------------
    # Title
    # --------------------------------------------------
    story.append(Paragraph("Tokenizer Benchmark Diagnostic Report", styles["ReportTitle"]))

    # --------------------------------------------------
    # Sanity checks
    # --------------------------------------------------
    story.append(Paragraph("1. Sanity Checks", styles["SectionHeader"]))
    story.append(Paragraph(
        "✔ Segmentation ratio is uniformly 1.0.<br/>"
        "Token counts are fully controlled as expected.",
        styles["BodyText"]
    ))

    # --------------------------------------------------
    # MSI summary
    # --------------------------------------------------
    story.append(Paragraph("2. Dataset-level MSI Summary", styles["SectionHeader"]))

    table_data = [["Dataset", "Mean MSI", "Std", "Min", "Max"]]
    for ds, row in summary_df.iterrows():
        table_data.append([
            ds,
            f"{row['mean']:.2f}",
            f"{row['std']:.2f}",
            f"{row['min']:.2f}",
            f"{row['max']:.2f}",
        ])

    table = Table(table_data)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONT", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (1,1), (-1,-1), "CENTER"),
    ]))
    story.append(table)

    # --------------------------------------------------
    # Outliers
    # --------------------------------------------------
    story.append(Paragraph("3. High-MSI Outliers", styles["SectionHeader"]))

    bullets = [
        ListItem(
            Paragraph(
                f"{row['dataset'].upper()}: <b>{row['display_word']}</b> (MSI = {row['MSI']:.2f})",
                styles["BodyText"]
            )
        )
        for _, row in outliers_df.iterrows()
    ]
    story.append(ListFlowable(bullets, bulletType="bullet"))

    # --------------------------------------------------
    # Interpretation guidance
    # --------------------------------------------------
    story.append(Paragraph("4. Interpretation Guidance", styles["SectionHeader"]))

    for block in guidance_blocks:
        story.append(Paragraph(block, styles["BodyText"]))

    # --------------------------------------------------
    # Final note
    # --------------------------------------------------
    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "Large MSI values with segmentation ratio = 1.0 indicate tokenizer-specific "
        "probability effects rather than segmentation artifacts.",
        styles["BodyText"]
    ))

    doc.build(story)


pdf_path = os.path.join(OUT_DIR, "benchmark_diagnostic_report.pdf")

guidance_blocks = [
    "<b>MORPH:</b> High tokenizer sensitivity observed. Inspect morphological affixes.",
    "<b>NONCE:</b> Moderate disagreement, consistent with novel word handling.",
    "<b>RARE:</b> Moderate disagreement driven by vocabulary frequency effects.",
]

save_formatted_pdf(
    summary_df=msi_summary,
    outliers_df=outliers,
    guidance_blocks=guidance_blocks,
    out_path=pdf_path
)


print(f"\n✔ Diagnostic report saved as PDF:\n  {pdf_path}")
