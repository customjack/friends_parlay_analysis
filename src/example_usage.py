from __future__ import annotations

from pathlib import Path

from . import BettingAnalyzer, DataCatalog, DataLoader, ParlayDataProcessor, PlotFactory


def main() -> None:
    catalog = DataCatalog()
    loader = DataLoader(catalog)
    processor = ParlayDataProcessor()

    raw = loader.load()
    df = processor.process(raw)

    analyzer = BettingAnalyzer(df)
    plots = PlotFactory(analyzer)

    print("Loaded rows:", len(df))
    print("\nCumulative win rates (weekly):")
    print(analyzer.win_loss_rate_over_time().tail())

    print("\nCumulative expected vs actual (weekly):")
    print(analyzer.expected_value_deviation().tail())

    print("\nBet type frequency (global counts):")
    print(analyzer.bet_type_frequency().query("bettor_name == 'GLOBAL'"))

    print("\nSignificance test (z, p):")
    print(analyzer.significance_test())

    print("\nRisk profile:")
    print(analyzer.risk_profile())

    print("\nWin vs expected rate deltas (weekly):")
    print(analyzer.win_vs_expected_rate().tail())

    # Uncomment below to render plots interactively in a notebook or script.
    # plots.win_rate()
    # plots.expected_value_delta()
    # plots.bet_type_frequency(normalize=True)
    # plots.odds_distribution()
    # plots.cumulative_profit()
    # import matplotlib.pyplot as plt
    # plt.show()


if __name__ == "__main__":
    main()
