from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from .utils import get_logger


LOGGER = get_logger(__name__)


@dataclass
class SyntheticConfig:
	min_bidders_per_tender: int = 4
	max_bidders_per_tender: int = 10
	base_price_mean: float = 1000.0
	base_price_std: float = 150.0
	bid_noise_sigma: float = 0.03
	colluding_group_min: int = 3
	colluding_group_max: int = 5


def _gauss(mu: float, sigma: float) -> float:
	return random.gauss(mu, sigma)


def _generate_tender_rows(
		idx: int,
		all_bidders: List[str],
		collude: bool,
		config: SyntheticConfig,
		include_labels: bool,
) -> List[dict]:
	num_participants = random.randint(config.min_bidders_per_tender, config.max_bidders_per_tender)
	participants = random.sample(all_bidders, k=min(num_participants, len(all_bidders)))

	base_price = max(100.0, _gauss(config.base_price_mean, config.base_price_std))
	bidder_skill = {b: max(0.85, _gauss(1.0, 0.05)) for b in participants}

	start_time = datetime(2024, 1, 1) + timedelta(days=idx)

	colluding_group: List[str] = []
	winner: Optional[str] = None
	if collude and len(participants) >= config.colluding_group_min:
		group_size = min(random.randint(config.colluding_group_min, config.colluding_group_max), len(participants))
		colluding_group = random.sample(participants, k=group_size)
		winner = random.choice(colluding_group)

	bids: List[Tuple[str, float]] = []
	for b in participants:
		if collude and b in colluding_group:
			win_price = base_price * 0.98 * bidder_skill[winner or b]
			amount = win_price if b == winner else win_price * (1.00 + abs(_gauss(0.02, 0.01)))
		else:
			amount = base_price * bidder_skill[b] * (1.0 + abs(_gauss(0.03, 0.03)))
		bids.append((b, float(max(1.0, amount))))

	if collude and len(colluding_group) >= 2 and random.random() < 0.25:
		ident_amt = bids[0][1]
		bids[0] = (bids[0][0], round(ident_amt, 2))
		bids[1] = (bids[1][0], round(ident_amt, 2))

	sorted_bids = sorted(bids, key=lambda x: x[1])
	actual_winner = sorted_bids[0][0]

	rows: List[dict] = []
	for rank, (b, amount) in enumerate(sorted_bids):
		seconds = int(abs(_gauss(2 * rank + 30, 10))) if collude else int(abs(_gauss(10 * rank + 60, 30)))
		bid_time = (start_time + timedelta(seconds=seconds)).isoformat()
		rows.append({
			"tender_id": f"T{idx:05d}",
			"bidder_id": b,
			"bid_amount": round(amount, 2),
			"bid_time": bid_time,
			"winner": 1 if b == actual_winner else 0,
			**({"label": 1 if collude else 0} if include_labels else {}),
		})
	return rows


def generate_synthetic_bids(
		output_csv_path: str,
		num_tenders: int = 200,
		num_bidders: int = 40,
		rigging_rate: float = 0.1,
		include_labels: bool = False,
) -> None:
	bidder_ids = [f"B{i:04d}" for i in range(num_bidders)]
	fieldnames = ["tender_id", "bidder_id", "bid_amount", "bid_time", "winner"] + (["label"] if include_labels else [])
	count_rows = 0
	with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		config = SyntheticConfig()
		for t in range(num_tenders):
			collude = random.random() < rigging_rate
			for row in _generate_tender_rows(t, bidder_ids, collude, config, include_labels):
				writer.writerow(row)
				count_rows += 1
	LOGGER.info("Generated %d bids across %d tenders (collusion rate=%.2f)", count_rows, num_tenders, rigging_rate)