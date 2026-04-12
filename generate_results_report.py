"""Generate a PDF report summarizing results artifacts in results/."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages


RESULTS_DIR = Path("results")
PDF_PATH = RESULTS_DIR / "results_report.pdf"


def add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.axis("off")
    y = 0.9
    ax.text(0.05, y, title, fontsize=20, fontweight="bold", ha="left", va="top")
    y -= 0.08
    for line in lines:
        ax.text(0.07, y, line, fontsize=12, ha="left", va="top")
        y -= 0.045
    pdf.savefig(fig)
    plt.close(fig)


def add_bar_plot(pdf: PdfPages, series: pd.Series, title: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=series.values, y=series.index, orient="h", palette="Blues_r", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def add_image_page(pdf: PdfPages, image_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    if image_path.exists():
        img = plt.imread(image_path)
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, f"Missing: {image_path.name}", ha="center", va="center", fontsize=14)
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    meta_path = RESULTS_DIR / "meta_dataset.csv"
    meta_df = pd.read_csv(meta_path)

    best_counts = meta_df["best_model"].value_counts()
    feature_stats = meta_df[
        [
            "num_samples",
            "num_features",
            "class_imbalance_ratio",
            "label_entropy",
            "mean_feature_variance",
            "sparsity",
        ]
    ].describe().round(3)

    with PdfPages(PDF_PATH) as pdf:
        add_text_page(
            pdf,
            "Algorithm Recommendation Results",
            [
                "Meta-learning pipeline trained to predict the best classifier for a dataset.",
                "Inputs: meta-features derived from dataset size, dimensionality, imbalance, entropy, variance, sparsity.",
                "Outputs: predicted best algorithm plus supporting plots and artifacts saved in results/.",
            ],
        )

        add_bar_plot(pdf, best_counts, "Recommended algorithms across training datasets", "Count")

        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        ax.axis("off")
        table = ax.table(
            cellText=feature_stats.values,
            rowLabels=feature_stats.index,
            colLabels=feature_stats.columns,
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.4)
        ax.set_title("Meta-feature summary (describe)")
        pdf.savefig(fig)
        plt.close(fig)

        image_pages = [
            (RESULTS_DIR / "algorithm_accuracy_heatmap.png", "Base model accuracy heatmap"),
            (RESULTS_DIR / "algorithm_accuracy_boxplot.png", "Base model accuracy boxplot"),
            (RESULTS_DIR / "dataset_similarity.png", "Dataset similarity map"),
            (RESULTS_DIR / "feature_importance.png", "Meta-model feature importance"),
        ]

        for path, title in image_pages:
            add_image_page(pdf, path, title)

        add_text_page(
            pdf,
            "Key takeaways",
            [
                f"Most frequent recommendation: {best_counts.idxmax()} ({best_counts.max()} datasets).",
                "Meta-features show wide spread in samples and imbalance; feature importance plot highlights drivers.",
                "Consider adding more diverse datasets to strengthen generalization and reduce bias toward common winners.",
                "Re-train after updating results/ artifacts to refresh this report.",
            ],
        )

    print(f"Report written to {PDF_PATH}")


if __name__ == "__main__":
    main()
