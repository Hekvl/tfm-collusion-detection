# Bid Rigging Detection Toolkit (stdlib edition)

A pragmatic toolkit for detecting potential bid rigging in procurement data using a combination of rule-based screens and lightweight scoring. Pure Python standard library; no external dependencies required.

## Quickstart

- Generate synthetic data:

```bash
python -m biddetect generate-data --output sample_data/bids.csv --num_tenders 300 --num_bidders 60 --rigging_rate 0.12 --labeled
```

- Run detection:

```bash
python -m biddetect detect --input sample_data/bids.csv --output reports/report.csv --html
```

Notes:
- Supervised train/evaluate are disabled in stdlib mode. The `logreg` option will use a simple scorer trained on labels in-memory for the current run only, if labels exist.

## Data schema

Input CSV must contain at least these columns:

- `tender_id`: identifier for the tender/auction
- `bidder_id`: identifier for the bidder
- `bid_amount`: numeric bid price
- `bid_time`: bid timestamp (ISO-8601)

Optional columns:
- `winner`: 1 if this bid won, else 0
- `label`: 1 if collusion suspected/confirmed for the tender (used only for on-the-fly supervised scoring)

## Disclaimer

This software provides indicators to assist analysis. It does not constitute a definitive determination of collusion.
