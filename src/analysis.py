from __future__ import annotations

from typing import Optional

import pandas as pd


class BettingAnalyzer:
    """
    Aggregates betting performance metrics on the processed DataFrame.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()

    def win_loss_rate_over_time(self, freq: str = "W") -> pd.DataFrame:
        """
        Cumulative win rate and counts per bettor and globally over time.
        """
        df = self.df.sort_values("bet_placed_date")
        per_bettor = (
            df.groupby(["bettor_name", pd.Grouper(key="bet_placed_date", freq=freq)])["win_flag"]
            .agg(total_bets="size", wins="sum")
            .reset_index()
        )
        per_bettor["cumulative_bets"] = per_bettor.groupby("bettor_name")["total_bets"].cumsum()
        per_bettor["cumulative_wins"] = per_bettor.groupby("bettor_name")["wins"].cumsum()
        per_bettor["cumulative_win_rate"] = per_bettor["cumulative_wins"] / per_bettor["cumulative_bets"]

        global_rates = (
            df.groupby(pd.Grouper(key="bet_placed_date", freq=freq))["win_flag"]
            .agg(total_bets="size", wins="sum")
            .reset_index()
        )
        global_rates["bettor_name"] = "GLOBAL"
        global_rates["cumulative_bets"] = global_rates["total_bets"].cumsum()
        global_rates["cumulative_wins"] = global_rates["wins"].cumsum()
        global_rates["cumulative_win_rate"] = (
            global_rates["cumulative_wins"] / global_rates["cumulative_bets"]
        )

        return pd.concat([per_bettor, global_rates], ignore_index=True)

    def expected_value_deviation(self, freq: str = "W") -> pd.DataFrame:
        """
        Compare cumulative actual profit vs expected profit over time.
        """
        df = self.df.sort_values("bet_placed_date")

        per_bettor = (
            df.groupby(["bettor_name", pd.Grouper(key="bet_placed_date", freq=freq)])
            .agg(actual_profit=("actual_profit", "sum"), expected_profit=("expected_profit", "sum"))
            .reset_index()
        )
        per_bettor["cumulative_actual_profit"] = per_bettor.groupby("bettor_name")[
            "actual_profit"
        ].cumsum()
        per_bettor["cumulative_expected_profit"] = per_bettor.groupby("bettor_name")[
            "expected_profit"
        ].cumsum()
        per_bettor["cumulative_value_delta"] = (
            per_bettor["cumulative_actual_profit"] - per_bettor["cumulative_expected_profit"]
        )

        global_delta = (
            df.groupby(pd.Grouper(key="bet_placed_date", freq=freq))
            .agg(actual_profit=("actual_profit", "sum"), expected_profit=("expected_profit", "sum"))
            .reset_index()
        )
        global_delta["bettor_name"] = "GLOBAL"
        global_delta["cumulative_actual_profit"] = global_delta["actual_profit"].cumsum()
        global_delta["cumulative_expected_profit"] = global_delta["expected_profit"].cumsum()
        global_delta["cumulative_value_delta"] = (
            global_delta["cumulative_actual_profit"] - global_delta["cumulative_expected_profit"]
        )

        return pd.concat([per_bettor, global_delta], ignore_index=True)

    def bet_type_frequency(self, normalize: bool = False) -> pd.DataFrame:
        """
        Frequency of bet types per bettor and in aggregate.
        """
        exploded = self.df.explode("bet_type_components")
        per_bettor = (
            exploded.groupby(["bettor_name", "bet_type_components"], observed=True)
            .size()
            .reset_index(name="count")
        )
        if normalize:
            per_bettor["share"] = per_bettor.groupby("bettor_name")["count"].transform(
                lambda x: x / x.sum()
            )

        global_counts = (
            exploded.groupby("bet_type_components", observed=True)
            .size()
            .reset_index(name="count")
        )
        if normalize:
            global_counts["share"] = global_counts["count"] / global_counts["count"].sum()
        global_counts["bettor_name"] = "GLOBAL"
        value_columns = ["share"] if normalize else ["count"]
        return pd.concat([per_bettor, global_counts], ignore_index=True)[
            ["bettor_name", "bet_type_components", *value_columns]
        ]

    def odds_distribution(self, bins: int = 10) -> pd.DataFrame:
        """
        Bucket implied win probabilities to see risk appetite per bettor and globally.
        """
        df = self.df.copy()
        df["odds_bucket"] = pd.cut(df["implied_prob"], bins=bins, include_lowest=True)

        per_bettor = (
            df.groupby(["bettor_name", "odds_bucket"], observed=True)
            .size()
            .reset_index(name="count")
        )

        global_dist = (
            df.groupby("odds_bucket", observed=True)
            .size()
            .reset_index(name="count")
        )
        global_dist["bettor_name"] = "GLOBAL"
        return pd.concat([per_bettor, global_dist], ignore_index=True)

    def cumulative_profit(self, freq: str = "W") -> pd.DataFrame:
        """
        Cumulative profit globally (one point per period).
        """
        df = self.df.sort_values("bet_placed_date")
        grouped = (
            df.groupby(pd.Grouper(key="bet_placed_date", freq=freq))["actual_profit"]
            .sum()
            .reset_index()
        )
        grouped["cumulative_profit"] = grouped["actual_profit"].cumsum()
        global_profit = grouped.rename(columns={"bet_placed_date": "period"})
        global_profit["bettor_name"] = "GLOBAL"
        return global_profit

    def stake_by_sport(self) -> pd.DataFrame:
        """
        How each bettor allocates stake by sport.
        """
        df = self.df.copy()
        grouped = (
            df.groupby(["bettor_name", "sport"])
            .agg(total_staked=("individual_stake", "sum"), bets=("sport", "size"))
            .reset_index()
        )
        totals = (
            df.groupby("bettor_name")["individual_stake"]
            .sum()
            .rename("bettor_total_stake")
            .reset_index()
        )
        merged = grouped.merge(totals, on="bettor_name", how="left")
        merged["stake_share"] = merged["total_staked"] / merged["bettor_total_stake"]
        return merged

    def significance_test(self) -> pd.DataFrame:
        """
        Approximate z-score and p-value for deviation from expected wins (normal approx).
        """
        grouped = (
            self.df.groupby("bettor_name")
            .agg(
                wins=("win_flag", "sum"),
                total_bets=("win_flag", "size"),
                expected_wins=("implied_prob", "sum"),
            )
            .reset_index()
        )
        variance = (
            self.df.assign(var_component=lambda d: d["implied_prob"] * (1 - d["implied_prob"]))
            .groupby("bettor_name")["var_component"]
            .sum()
            .reset_index(name="variance")
        )
        grouped = grouped.merge(variance, on="bettor_name", how="left")
        grouped["std_dev"] = grouped["variance"].pow(0.5)
        grouped["z_score"] = (grouped["wins"] - grouped["expected_wins"]) / grouped["std_dev"].replace(0, pd.NA)
        grouped["p_value"] = grouped["z_score"].abs().apply(self._two_sided_normal_p)
        return grouped

    def risk_profile(self) -> pd.DataFrame:
        """
        Continuous risk profile using implied probability distribution.
        """
        df = self.df.copy()
        profile = (
            df.groupby("bettor_name")
            .agg(
                avg_implied_prob=("implied_prob", "mean"),
                median_implied_prob=("implied_prob", "median"),
                std_implied_prob=("implied_prob", "std"),
                avg_odds_numeric=("individual_odds_numeric", "mean"),
            )
            .reset_index()
        )
        return profile

    @staticmethod
    def _two_sided_normal_p(z: float) -> float:
        """
        Two-sided p-value from a z-score using the normal approximation.
        """
        if pd.isna(z):
            return pd.NA
        from math import erf, sqrt

        def phi(x: float) -> float:
            return 0.5 * (1 + erf(x / sqrt(2)))

        return 2 * (1 - phi(abs(z)))

    def win_vs_expected_rate(self, freq: str = "W") -> pd.DataFrame:
        """
        Cumulative actual vs expected win rate per bettor over time.
        """
        df = self.df.sort_values("bet_placed_date")
        grouped = (
            df.groupby(["bettor_name", pd.Grouper(key="bet_placed_date", freq=freq)])
            .agg(
                wins=("win_flag", "sum"),
                expected_wins=("implied_prob", "sum"),
                total_bets=("win_flag", "size"),
            )
            .reset_index()
        )
        grouped["cumulative_wins"] = grouped.groupby("bettor_name")["wins"].cumsum()
        grouped["cumulative_expected_wins"] = grouped.groupby("bettor_name")[
            "expected_wins"
        ].cumsum()
        grouped["cumulative_bets"] = grouped.groupby("bettor_name")["total_bets"].cumsum()

        grouped["actual_win_rate"] = grouped["cumulative_wins"] / grouped["cumulative_bets"]
        grouped["expected_win_rate"] = grouped["cumulative_expected_wins"] / grouped["cumulative_bets"]
        grouped["win_rate_delta"] = grouped["actual_win_rate"] - grouped["expected_win_rate"]
        return grouped

    def sport_frequency(self, normalize: bool = False) -> pd.DataFrame:
        """
        Frequency of sports per bettor and in aggregate.
        """
        per_bettor = (
            self.df.groupby(["bettor_name", "sport"], observed=True)
            .size()
            .reset_index(name="count")
        )
        if normalize:
            per_bettor["share"] = per_bettor.groupby("bettor_name")["count"].transform(
                lambda x: x / x.sum()
            )

        global_counts = self.df.groupby("sport", observed=True).size().reset_index(name="count")
        if normalize:
            global_counts["share"] = global_counts["count"] / global_counts["count"].sum()
        global_counts["bettor_name"] = "GLOBAL"
        value_columns = ["share"] if normalize else ["count"]
        return pd.concat([per_bettor, global_counts], ignore_index=True)[
            ["bettor_name", "sport", *value_columns]
        ]
