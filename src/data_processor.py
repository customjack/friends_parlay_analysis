from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


class ParlayDataProcessor:
    """
    Cleans and enriches the parlay CSV for downstream analysis.
    """

    COLUMN_MAPPING: Dict[str, str] = {
        "Parlay ID": "parlay_id",
        "Year": "year",
        "Week": "week",
        "Bet Placed Date": "bet_placed_date",
        "Parlay Stake ($)": "parlay_stake",
        "Parlay Result": "parlay_result",
        "Parlay Link": "parlay_link",
        "Parlay Odds (Numeric)": "parlay_odds_numeric",
        "Parlay Odds (Display)": "parlay_odds_display",
        "Parlay Odds (Factor)": "parlay_odds_factor",
        "Parlay Payout ($)": "parlay_payout",
        "Number of Legs": "number_of_legs",
        "Bettor Name": "bettor_name",
        "Sport": "sport",
        "Bet Type": "bet_type",
        "Bet Description": "bet_description",
        "Individual Odds (Numeric)": "individual_odds_numeric",
        "Individual Odds (Display)": "individual_odds_display",
        "Individual Odds (Factor)": "individual_odds_factor",
        "Individual Stake ($)": "individual_stake",
        "Individual Payout ($)": "individual_payout",
        "Individual Result": "individual_result",
        "Individual Odds Product (Factor)": "individual_odds_product_factor",
        "Individual Odds Product (Display)": "individual_odds_product_display",
        "Correlation Factor": "correlation_factor",
        "NOTES": "notes",
    }

    def process(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Full processing pipeline.
        """
        df = raw_df.dropna(subset=["Parlay ID"]).copy()
        df = self._clean_columns(df)
        df = self._coerce_types(df)
        df = self._add_computed_columns(df)
        return df

    def _clean_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename messy headers to snake_case and drop empty columns.
        """
        df = df.rename(columns=self.COLUMN_MAPPING)
        empty_like = [col for col in df.columns if col.startswith("Unnamed")]
        df = df.drop(columns=empty_like, errors="ignore")
        return df

    def _coerce_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enforce sensible types ahead of calculations.
        """
        numeric_columns: Iterable[str] = [
            "year",
            "week",
            "parlay_stake",
            "parlay_odds_numeric",
            "parlay_odds_factor",
            "parlay_payout",
            "number_of_legs",
            "individual_odds_numeric",
            "individual_odds_factor",
            "individual_stake",
            "individual_payout",
            "individual_odds_product_factor",
            "correlation_factor",
        ]
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if "bet_placed_date" in df.columns:
            df["bet_placed_date"] = pd.to_datetime(df["bet_placed_date"], errors="coerce")
        for col in ("parlay_result", "individual_result", "bettor_name", "bet_type", "sport"):
            if col in df.columns:
                df[col] = df[col].astype(str).str.upper().str.strip()
        return df

    def _add_computed_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add implied probabilities, expected value, realized profit, and time helpers.
        """
        df["implied_prob"] = df["individual_odds_numeric"].apply(self._american_to_implied_prob)
        df["win_flag"] = (df["individual_result"] == "WIN").astype(int)

        df["theoretical_profit"] = df["individual_payout"] - df["individual_stake"]

        df["actual_profit"] = np.where(
            df["parlay_result"] == "WIN",
            df["theoretical_profit"],
            -df["individual_stake"],
        )

        df["expected_profit"] = df["implied_prob"] * df["individual_payout"] - df["individual_stake"]
        df["value_delta"] = df["actual_profit"] - df["expected_profit"]

        df["bet_week"] = df["bet_placed_date"].dt.to_period("W").dt.start_time
        df["bet_month"] = df["bet_placed_date"].dt.to_period("M").dt.start_time
        df["odds_decimal"] = df["individual_odds_factor"]

        df["bet_type_components"] = df["bet_type"].apply(self._expand_bet_type)

        return df

    @staticmethod
    def _american_to_implied_prob(odds: float | int | str | None) -> float:
        """
        Convert American odds to implied win probability.
        """
        if odds is None or pd.isna(odds):
            return np.nan
        try:
            odds_value = float(odds)
        except (TypeError, ValueError):
            try:
                odds_value = float(str(odds).replace("+", ""))
            except (TypeError, ValueError):
                return np.nan

        if odds_value == 0:
            return np.nan
        if odds_value > 0:
            return 100.0 / (odds_value + 100.0)
        return -odds_value / (-odds_value + 100.0)

    @staticmethod
    def _expand_bet_type(bet_type: str | None) -> list[str]:
        """
        Break out SGP categories into multiple bet-type components.
        """
        if bet_type is None or pd.isna(bet_type):
            return []
        text = str(bet_type).strip().upper()
        if text.startswith("SGP"):
            parts = text.split(":", 1)
            if len(parts) == 2:
                payload = parts[1]
            else:
                payload = text
            return [p.strip() for p in payload.split(",") if p.strip()]
        return [text]
