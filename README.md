# Gambling Scorecard Backend

Object-oriented helpers that keep the analysis out of the notebook:
- `src/data_catalog.py` – locate datasets in `data/`
- `src/data_loader.py` – read the newest CSV (skips the decorative header row)
- `src/data_processor.py` – clean columns, cast types, compute implied probability, EV, and profits
- `src/analysis.py` – win/loss, EV deltas, bet type frequency, odds buckets, cumulative profit, stake allocation
- `src/plotting.py` – matplotlib figures for the above
- `src/example_usage.py` – quick console demo

## Setup
1) `python3 -m venv .venv && source .venv/bin/activate` (optional)
2) `pip install -r requirements.txt`

## Quick run
```bash
python3 -m src.example_usage
```

## Notebook
Open `notebooks/analysis.ipynb` in Jupyter/VS Code and run all cells to visualize cumulative win rate, actual vs expected win rate, bet-type mix (SGP exploded), sport mix, odds histograms, global cumulative profit, significance (z/p), and risk appetite.

## Notebook hints
```python
from src import DataCatalog, DataLoader, ParlayDataProcessor, BettingAnalyzer, PlotFactory

loader = DataLoader(DataCatalog())
df = ParlayDataProcessor().process(loader.load())
analyzer = BettingAnalyzer(df)
plots = PlotFactory(analyzer)

win_rates = analyzer.win_loss_rate_over_time("W")
value_gaps = analyzer.expected_value_deviation("W")
freqs = analyzer.bet_type_frequency(normalize=True)
odds_pref = analyzer.odds_distribution()
cumulative = analyzer.cumulative_profit()

fig = plots.win_rate()
```

## PDF report
```bash
python3 scripts/report.py
```
This writes `output/parlay_report.pdf` with the main plots.
