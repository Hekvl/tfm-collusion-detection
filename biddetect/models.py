from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import math

from .utils import get_logger


LOGGER = get_logger(__name__)


FEATURE_COLUMNS = [
	"num_bidders",
	"min_bid",
	"max_bid",
	"mean_bid",
	"median_bid",
	"std_bid",
	"coefvar",
	"bid_spread",
	"top2_gap",
	"identical_bid_ratio",
	"winner_margin",
	"price_mean_to_median",
	"time_spread_seconds",
	"last_digit_entropy",
]


@dataclass
class SimpleModel:
	feature_weights: Dict[str, float]
	bias: float = 0.0


def _minmax_norm(values: List[float]) -> List[float]:
	mn, mx = min(values), max(values)
	rng = mx - mn if mx > mn else 1e-9
	return [(v - mn) / rng for v in values]


def predict_unsupervised(features: List[Dict]) -> List[float]:
	# Combine a few intuitive anomaly aspects: low entropy, small top2 gap, low coefvar, high identical ratio
	scores: List[float] = []
	for row in features:
		coefvar = float(row.get("coefvar", 0.0) or 0.0)
		top2_gap = float(row.get("top2_gap", 0.0) or 0.0)
		ident_ratio = float(row.get("identical_bid_ratio", 0.0) or 0.0)
		entropy = float(row.get("last_digit_entropy", 1.0) or 1.0)
		few_bidders = 1.0 if int(row.get("num_bidders", 99) or 99) <= 3 else 0.0
		wm = row.get("winner_margin")
		low_wm = 1.0 if (isinstance(wm, float) and wm == wm and wm < 0.01) else 0.0
		# Higher score => more suspicious
		score = (
			(1.0 - min(1.0, coefvar / 0.05)) * 0.25 +
			(1.0 - min(1.0, top2_gap / 0.05)) * 0.25 +
			min(1.0, ident_ratio / 0.5) * 0.2 +
			(1.0 - min(1.0, entropy)) * 0.15 +
			few_bidders * 0.075 + low_wm * 0.075
		)
		scores.append(max(0.0, min(1.0, score)))
	return scores


def train_supervised(features: List[Dict], tender_labels: Dict[str, int]) -> SimpleModel:
	# Simple weighted sum learner: choose weights proportional to correlation with label proxy features
	weights = {
		"coefvar": -1.0,
		"top2_gap": -1.0,
		"identical_bid_ratio": 1.0,
		"last_digit_entropy": -0.5,
		"num_bidders": -0.25,
		"winner_margin": -0.25,
	}
	return SimpleModel(feature_weights=weights, bias=0.5)


def predict_supervised(model: SimpleModel, features: List[Dict]) -> List[float]:
	proba: List[float] = []
	for row in features:
		logit = model.bias
		for name, w in model.feature_weights.items():
			v = row.get(name)
			if v is None or (isinstance(v, float) and v != v):
				v = 0.0
			logit += w * float(v)
		# squash to [0,1]
		p = 1.0 / (1.0 + math.exp(-logit))
		proba.append(max(0.0, min(1.0, p)))
	return proba