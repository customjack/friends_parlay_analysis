from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # offscreen backend for headless PDF generation
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src import (
    BettingAnalyzer,
    DataCatalog,
    DataLoader,
    ParlayDataProcessor,
    PlotFactory,
)


def build_report(output_dir: Path | str = "output", bins: int = 20, freq: str = "W") -> Path:
    """
    Generate a PDF report with the key figures.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "parlay_report.pdf"

    catalog = DataCatalog()
    loader = DataLoader(catalog)
    processor = ParlayDataProcessor()
    df = processor.process(loader.load())

    analyzer = BettingAnalyzer(df)
    plots = PlotFactory(analyzer)

    figures = []

    # Summary page
    summary_text = [
        f"Rows: {len(df)}",
        f"Bettors: {df['bettor_name'].nunique()}",
        "All plots use cumulative metrics where applicable.",
    ]
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.axis("off")
    ax.text(0.05, 0.95, "Group Parlay Report", fontsize=16, weight="bold", va="top")
    ax.text(0.05, 0.85, "\n".join(summary_text), fontsize=12, va="top")
    figures.append(fig)

    figures.append(plots.win_rate(freq))
    figures.append(plots.win_vs_expected(freq))
    figures.append(plots.cumulative_profit())
    figures.append(plots.bet_type_frequency(normalize=True))
    figures.append(plots.sport_frequency(normalize=True))
    figures.append(plots.odds_distribution(bins=bins))
    figures.append(plots.odds_distribution_stacked(bins=bins))
    figures.append(plots.significance())
    figures.append(plots.risk_profile_median())
    figures.append(plots.risk_profile_mean())

    with PdfPages(pdf_path) as pdf:
        for fig in figures:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    return pdf_path


if __name__ == "__main__":
    path = build_report()
    print(f"Report written to {path}")
