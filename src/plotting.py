from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from .analysis import BettingAnalyzer


class PlotFactory:
    """
    Generates matplotlib figures for the common analysis views.
    """

    def __init__(self, analyzer: BettingAnalyzer) -> None:
        self.analyzer = analyzer

    def win_rate(self, freq: str = "W") -> plt.Figure:
        df = self.analyzer.win_loss_rate_over_time(freq)
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, group in df.groupby("bettor_name"):
            ordered = group.sort_values("bet_placed_date")
            ax.plot(
                ordered["bet_placed_date"],
                ordered["cumulative_win_rate"],
                marker="o",
                label=name,
            )
        ax.set_ylabel("Cumulative Win Rate")
        ax.set_xlabel("Date")
        ax.set_title("Win Rate Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return fig

    def expected_value_delta(self, freq: str = "W") -> plt.Figure:
        df = self.analyzer.expected_value_deviation(freq)
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, group in df.groupby("bettor_name"):
            ordered = group.sort_values("bet_placed_date")
            ax.plot(
                ordered["bet_placed_date"],
                ordered["cumulative_value_delta"],
                marker="o",
                label=name,
            )
        ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.7)
        ax.set_ylabel("Cumulative Actual - Expected Profit ($)")
        ax.set_xlabel("Date")
        ax.set_title("Cumulative Expected Value Deviation Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return fig

    def bet_type_frequency(self, normalize: bool = False) -> plt.Figure:
        df = self.analyzer.bet_type_frequency(normalize=normalize)
        fig, ax = plt.subplots(figsize=(10, 6))
        value_col = "share" if normalize else "count"
        pivot = df.pivot(index="bet_type_components", columns="bettor_name", values=value_col).fillna(0)
        pivot.plot(kind="bar", ax=ax)
        ylabel = "Share of Bets" if normalize else "Count of Bets"
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Bet Type Component")
        ax.set_title("Bet Type Frequency (SGP components exploded)")
        ax.legend(title="Bettor")
        plt.xticks(rotation=45, ha="right")
        return fig

    def sport_frequency(self, normalize: bool = False) -> plt.Figure:
        df = self.analyzer.sport_frequency(normalize=normalize)
        fig, ax = plt.subplots(figsize=(10, 6))
        value_col = "share" if normalize else "count"
        pivot = df.pivot(index="sport", columns="bettor_name", values=value_col).fillna(0)
        pivot.plot(kind="bar", ax=ax)
        ylabel = "Share of Bets" if normalize else "Count of Bets"
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Sport")
        ax.set_title("Sport Frequency")
        ax.legend(title="Bettor")
        plt.xticks(rotation=45, ha="right")
        return fig

    def odds_distribution(self, bins: int = 10) -> plt.Figure:
        df = self.analyzer.df
        bettors = df["bettor_name"].dropna().unique()
        bin_edges = np.linspace(0, 1, bins + 1)
        fig, axes = plt.subplots(
            nrows=len(bettors),
            ncols=1,
            figsize=(10, 3 * len(bettors)),
            sharex=True,
        )
        if len(bettors) == 1:
            axes = [axes]
        for ax, name in zip(axes, bettors):
            subset = df.loc[df["bettor_name"] == name, "implied_prob"].dropna()
            ax.hist(subset, bins=bin_edges, alpha=0.8, color="steelblue", edgecolor="white")
            ax.set_ylabel("Count")
            ax.set_title(f"Odds Preference (Implied Prob): {name}")
            ax.grid(True, axis="y", alpha=0.3)
        axes[-1].set_xlabel("Implied Win Probability")
        return fig

    def odds_distribution_stacked(self, bins: int = 20) -> plt.Figure:
        """
        Combined histogram with overlap for all bettors and global.
        """
        df = self.analyzer.df
        fig, ax = plt.subplots(figsize=(10, 5))
        bettors = df["bettor_name"].dropna().unique()
        bin_edges = np.linspace(0, 1, bins + 1)
        for name in bettors:
            subset = df.loc[df["bettor_name"] == name, "implied_prob"].dropna()
            ax.hist(subset, bins=bin_edges, alpha=0.3, label=name, density=True)
        ax.hist(
            df["implied_prob"].dropna(),
            bins=bin_edges,
            histtype="step",
            linewidth=2,
            color="black",
            label="GLOBAL",
            density=True,
        )
        ax.set_xlabel("Implied Win Probability")
        ax.set_ylabel("Density")
        ax.set_title("Odds Preference Overlap")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return fig

    def cumulative_profit(self) -> plt.Figure:
        df = self.analyzer.cumulative_profit()
        fig, ax = plt.subplots(figsize=(10, 5))
        ordered = df.sort_values("period")
        ax.plot(ordered["period"], ordered["cumulative_profit"], marker="o", label="GLOBAL")
        ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.7)
        ax.set_ylabel("Cumulative Profit ($)")
        ax.set_xlabel("Date")
        ax.set_title("Global Cumulative Profit Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return fig

    def significance(self) -> plt.Figure:
        """
        Bar chart of z-scores with p-value annotations.
        """
        df = self.analyzer.significance_test().sort_values("z_score")
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(df["bettor_name"], df["z_score"], color="steelblue")
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylabel("Z-score (wins vs expected)")
        ax.set_title("Significance of Win Deviation")
        ax.grid(True, axis="y", alpha=0.3)
        for bar, p in zip(bars, df["p_value"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"p={p:.3f}", ha="center", va="bottom")
        return fig

    def risk_profile_median(self) -> plt.Figure:
        """
        Scatter of aggressiveness: median implied prob vs std dev.
        """
        df = self.analyzer.risk_profile()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df["median_implied_prob"], df["std_implied_prob"])
        for _, row in df.iterrows():
            ax.annotate(
                row["bettor_name"],
                (row["median_implied_prob"], row["std_implied_prob"]),
                textcoords="offset points",
                xytext=(5, 5),
            )
        ax.set_xlabel("Median Implied Probability (lower = riskier)")
        ax.set_ylabel("Std Dev of Implied Probability")
        ax.set_title("Risk Appetite by Bettor (median vs spread)")
        ax.grid(True, alpha=0.3)
        return fig

    def risk_profile_mean(self) -> plt.Figure:
        """
        Scatter of aggressiveness: average implied prob vs std dev.
        """
        df = self.analyzer.risk_profile()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df["avg_implied_prob"], df["std_implied_prob"])
        for _, row in df.iterrows():
            ax.annotate(
                row["bettor_name"],
                (row["avg_implied_prob"], row["std_implied_prob"]),
                textcoords="offset points",
                xytext=(5, 5),
            )
        ax.set_xlabel("Average Implied Probability (lower = riskier)")
        ax.set_ylabel("Std Dev of Implied Probability")
        ax.set_title("Risk Appetite by Bettor (mean vs spread)")
        ax.grid(True, alpha=0.3)
        return fig

    def win_vs_expected(self, freq: str = "W") -> plt.Figure:
        """
        One chart showing all bettors' cumulative actual vs expected win-rate delta.
        """
        df = self.analyzer.win_vs_expected_rate(freq)
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, group in df.groupby("bettor_name"):
            ordered = group.sort_values("bet_placed_date")
            ax.plot(
                ordered["bet_placed_date"],
                ordered["win_rate_delta"],
                marker="o",
                label=name,
            )
        ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.7)
        ax.set_ylabel("Actual - Expected Win Rate")
        ax.set_xlabel("Date")
        ax.set_title("Deviation from Expected Win Rate Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return fig

    def win_vs_expected_per_bettor(self, freq: str = "W") -> list[plt.Figure]:
        """
        Individual charts of actual vs expected win rate per bettor.
        """
        df = self.analyzer.win_vs_expected_rate(freq)
        figs: list[plt.Figure] = []
        for name, group in df.groupby("bettor_name"):
            ordered = group.sort_values("bet_placed_date")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(ordered["bet_placed_date"], ordered["actual_win_rate"], marker="o", label="Actual")
            ax.plot(ordered["bet_placed_date"], ordered["expected_win_rate"], marker="o", label="Expected")
            ax.set_ylim(0, 1)
            ax.set_ylabel("Win Rate")
            ax.set_xlabel("Date")
            ax.set_title(f"Actual vs Expected Win Rate: {name}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            figs.append(fig)
        return figs
