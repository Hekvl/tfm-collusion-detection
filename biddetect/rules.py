from __future__ import annotations

from typing import Dict, List

from .utils import get_logger


LOGGER = get_logger(__name__)


def apply_rules(features: List[Dict]) -> List[Dict]:
	f_rows: List[Dict] = []
	for row in features:
		low_variance = 1 if float(row.get("coefvar", 0.0) or 0.0) < 0.02 else 0
		small_gap = 1 if float(row.get("top2_gap", 1.0) or 1.0) < 0.01 else 0
		many_identicals = 1 if float(row.get("identical_bid_ratio", 0.0) or 0.0) > 0.2 else 0
		digit_bias = 1 if float(row.get("last_digit_entropy", 1.0) or 1.0) < 0.6 else 0
		few_bidders = 1 if int(row.get("num_bidders", 99) or 99) <= 3 else 0
		wm = row.get("winner_margin")
		low_winner_margin = 1 if (isinstance(wm, float) and wm == wm and wm < 0.01) else 0

		weights = {
			"rule_low_variance": 1.0,
			"rule_small_gap": 1.0,
			"rule_many_identicals": 1.0,
			"rule_digit_bias": 0.5,
			"rule_few_bidders": 0.5,
			"rule_low_winner_margin": 0.5,
		}
		rule_values = {
			"rule_low_variance": low_variance,
			"rule_small_gap": small_gap,
			"rule_many_identicals": many_identicals,
			"rule_digit_bias": digit_bias,
			"rule_few_bidders": few_bidders,
			"rule_low_winner_margin": low_winner_margin,
		}
		weight_sum = sum(weights.values())
		rule_score = sum(rule_values[k] * weights[k] for k in weights) / weight_sum
		rules_triggered = ",".join([k for k, v in rule_values.items() if v == 1]) if sum(rule_values.values()) > 0 else ""
		f_rows.append({
			"tender_id": row["tender_id"],
			**rule_values,
			"rule_score": rule_score,
			"rules_triggered": rules_triggered,
		})
	return f_rows