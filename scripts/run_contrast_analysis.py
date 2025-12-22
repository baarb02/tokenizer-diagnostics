"""
Contrastive Tokenizer Analysis
==============================

Applies the tokenizer benchmark pipeline to models with
different architectures and tokenization strategies.

Purpose:
- Validate that the benchmark detects meaningful differences
- Illustrate interaction between tokenizer design and model objective

IMPORTANT:
Results from this script are NOT benchmark scores and should
not be interpreted as model performance comparisons.
"""
# --------------------------------------------------
# Analysis metadata
# --------------------------------------------------
analysis_type = "contrast"

import os
from tokenizer_benchmark.models import ModelWrapper
from tokenizer_benchmark.datasets import load_datasets
from tokenizer_benchmark.benchmark import run_benchmark
from tokenizer_benchmark.metrics import summarize_results
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# -------------------------------------------------
# Configuration
# -------------------------------------------------
MODEL_A = "gpt2"                 # BPE, causal LM
MODEL_B = "xlm-roberta-base"     # SentencePiece (Unicode), masked LM
PROMPT = "Yesterday I"
DATA_DIR = "../data"
OUT_DIR = os.path.join("../results", analysis_type)

def save_contrast_pdf(summary_df, results_df, analysis_type, out_path):
    styles = getSampleStyleSheet()

    def ensure_style(name, **kwargs):
        if name not in styles:
            styles.add(ParagraphStyle(name=name, **kwargs))

    ensure_style(
        "ReportTitle",
        fontSize=18,
        leading=22,
        spaceAfter=20,
        alignment=1
    )

    ensure_style(
        "SectionHeader",
        fontSize=14,
        leading=18,
        spaceBefore=16,
        spaceAfter=8,
        fontName="Helvetica-Bold"
    )

    ensure_style(
        "BodyText",
        fontSize=10,
        leading=14,
        spaceAfter=6
    )

    doc = SimpleDocTemplate(out_path, pagesize=A4)
    story = []

    # --------------------------------------------------
    # Title
    # --------------------------------------------------
    story.append(Paragraph(
        "Tokenizer Contrast Analysis Report<br/>"
        f"<i>{analysis_type}</i>",
        styles["ReportTitle"]
    ))

    # --------------------------------------------------
    # Overview
    # --------------------------------------------------
    story.append(Paragraph("1. Analysis Setup", styles["SectionHeader"]))
    story.append(Paragraph(
        "This report summarizes results from a contrastive analysis "
        "comparing models with different architectures and tokenizer designs.",
        styles["BodyText"]
    ))

    # --------------------------------------------------
    # Summary table
    # --------------------------------------------------
    story.append(Paragraph("2. Dataset-level Summary", styles["SectionHeader"]))

    table_data = [["Dataset", "Seg. Ratio (Mean)", "Seg. Ratio (Std)", "MSI (Mean)", "MSI (Std)"]]

    for ds, row in summary_df.iterrows():
        table_data.append([
            ds,
            f"{row[('seg_ratio','mean')]:.2f}",
            f"{row[('seg_ratio','std')]:.2f}",
            f"{row[('MSI','mean')]:.2f}",
            f"{row[('MSI','std')]:.2f}",
        ])

    table = Table(table_data, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONT", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (1,1), (-1,-1), "CENTER"),
        ("BOTTOMPADDING", (0,0), (-1,0), 8),
    ]))

    story.append(table)

    # --------------------------------------------------
    # High-MSI outliers
    # --------------------------------------------------
    story.append(Paragraph("3. High-MSI Outliers", styles["SectionHeader"]))

    threshold = results_df["MSI"].quantile(0.90)
    outliers = results_df[results_df["MSI"] >= threshold]

    bullets = []
    for _, r in outliers.iterrows():
        bullets.append(ListItem(
            Paragraph(
                f"{r['dataset'].upper()}: <b>{r['word']}</b> "
                f"(MSI = {r['MSI']:.2f}, seg_ratio = {r['seg_ratio']:.2f})",
                styles["BodyText"]
            )
        ))

    story.append(ListFlowable(bullets, bulletType="bullet"))

    # --------------------------------------------------
    # Footer note
    # --------------------------------------------------
    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "Note: These results reflect combined effects of architecture, "
        "training objective, and tokenizer design, and should not be "
        "interpreted as controlled benchmark scores.",
        styles["BodyText"]
    ))

    doc.build(story)

# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading models (contrastive setup)...")
    model_a = ModelWrapper(MODEL_A)
    model_b = ModelWrapper(MODEL_B)

    print(f"Model A: {model_a}")
    print(f"Model B: {model_b}")

    print("Loading datasets...")
    datasets = load_datasets(DATA_DIR)

    print("Running contrastive analysis...")
    results = run_benchmark(
        model_a=model_a,
        model_b=model_b,
        datasets=datasets,
        prompt=PROMPT
    )

    print("Summarizing results...")
    summary = summarize_results(results)

    # Save outputs
    results_path = os.path.join(OUT_DIR, "contrast_results.csv")
    summary_path = os.path.join(OUT_DIR, "contrast_summary.csv")

    results.to_csv(results_path, index=False)
    results["analysis_type"] = analysis_type

    summary.to_csv(summary_path)

    # -------------------------------------------------
    # Save formatted PDF report
    # -------------------------------------------------
    pdf_path = os.path.join(OUT_DIR, "contrast_analysis_report.pdf")

    save_contrast_pdf(
        summary_df=summary,
        results_df=results,
        analysis_type=analysis_type,
        out_path=pdf_path
    )

    print(f"- {pdf_path}")

    print("\nContrastive analysis complete.")
    print("Summary:")
    print(summary)

    print("\nSaved:")
    print(f"- {results_path}")
    print(f"- {summary_path}")
    print("\nNOTE: These results reflect architecture + tokenizer differences.")

if __name__ == "__main__":
    main()


