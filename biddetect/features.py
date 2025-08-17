from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List

from .utils import get_logger


LOGGER = get_logger(__name__)


def _safe_div(n: float, d: float) -> float:
	return float(n) / float(d) if d not in (0.0, 0) else 0.0


def _last_digit_entropy(values: List[float]) -> float:
	if not values:
		return 0.0
	digits = [int(abs(int(round(v)))) % 10 for v in values]
	counts = Counter(digits)
	total = sum(counts.values())
	probs = [c / total for c in counts.values()]
	entropy = -sum(p * math.log(p, 2) for p in probs if p > 0)
	return entropy / math.log(10, 2)


def compute_tender_features_from_csv(csv_path: str) -> List[Dict]:
	with open(csv_path, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		by_tender: Dict[str, List[Dict]] = defaultdict(list)
		for row in reader:
			row_amount = float(row["bid_amount"]) if row.get("bid_amount") not in (None, "") else None
			tid = str(row["tender_id"]) if row.get("tender_id") is not None else None
			bidder = str(row["bidder_id"]) if row.get("bidder_id") is not None else None
			if row_amount is None or tid is None or bidder is None:
				continue
			time_str = row.get("bid_time")
			try:
				sec = int(datetime.fromisoformat(time_str).timestamp()) if time_str else 0
			except Exception:
				sec = 0
			win = int(row.get("winner", 0)) if row.get("winner") not in (None, "") else 0
			by_tender[tid].append({
				"bidder_id": bidder,
				"bid_amount": row_amount,
				"bid_seconds": sec,
				"winner": win,
			})
	features: List[Dict] = []
	for tid, rows in by_tender.items():
		amounts = [r["bid_amount"] for r in rows]
		amounts_sorted = sorted(amounts)
		num_bidders = len(set(r["bidder_id"] for r in rows))
		min_bid = min(amounts)
		max_bid = max(amounts)
		mean_bid = sum(amounts) / len(amounts)
		median_bid = amounts_sorted[len(amounts_sorted)//2] if len(amounts_sorted) % 2 == 1 else (
			amounts_sorted[len(amounts_sorted)//2 - 1] + amounts_sorted[len(amounts_sorted)//2]
		) / 2.0
		std_bid = math.sqrt(sum((a - mean_bid) ** 2 for a in amounts) / max(1, len(amounts) - 1)) if len(amounts) >= 2 else 0.0
		identical_ratio = 1.0 - float(len(set(amounts))) / float(len(amounts)) if len(amounts) > 0 else 0.0
		top2_gap = 0.0
		if len(amounts_sorted) >= 2:
			top2_gap = _safe_div(amounts_sorted[1] - amounts_sorted[0], amounts_sorted[0])
		winner_amount = None
		if any(r["winner"] == 1 for r in rows) and len(amounts_sorted) >= 2:
			winner_amount = min(r["bid_amount"] for r in rows if r["winner"] == 1)
			second = amounts_sorted[1]
			winner_margin = _safe_div(second - winner_amount, winner_amount)
		else:
			winner_margin = float("nan")
		time_spread_seconds = (max(r["bid_seconds"] for r in rows) - min(r["bid_seconds"] for r in rows)) if rows else 0.0
		entropy = _last_digit_entropy(amounts)
		features.append({
			"tender_id": tid,
			"num_bidders": num_bidders,
			"min_bid": min_bid,
			"max_bid": max_bid,
			"mean_bid": mean_bid,
			"median_bid": median_bid,
			"std_bid": std_bid,
			"coefvar": _safe_div(std_bid, mean_bid),
			"bid_spread": _safe_div(max_bid - min_bid, min_bid),
			"top2_gap": top2_gap,
			"identical_bid_ratio": identical_ratio,
			"winner_margin": winner_margin,
			"price_mean_to_median": _safe_div(mean_bid, median_bid),
			"time_spread_seconds": time_spread_seconds,
			"last_digit_entropy": entropy,
		})
	return features