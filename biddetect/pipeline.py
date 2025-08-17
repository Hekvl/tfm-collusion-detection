from __future__ import annotations

import csv
from typing import Dict, List, Optional, Tuple

from .features import compute_tender_features_from_csv
from .models import predict_supervised, predict_unsupervised, train_supervised, SimpleModel
from .reporting import write_reports
from .rules import apply_rules
from .utils import get_logger


LOGGER = get_logger(__name__)


def _read_labels_by_tender(path: str) -> Optional[Dict[str, int]]:
	# If label column exists, aggregate max per tender
	try:
		with open(path, newline="", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			labels: Dict[str, int] = {}
			has_label = False
			for row in reader:
				if "label" in row and row["label"] not in (None, ""):
					has_label = True
					try:
						val = 1 if int(row["label"]) == 1 else 0
					except Exception:
						val = 0
					tid = str(row["tender_id"]) if row.get("tender_id") is not None else None
					if tid is None:
						continue
					labels[tid] = max(labels.get(tid, 0), val)
			if not has_label:
				return None
			return labels
	except FileNotFoundError:
		return None


def _minmax_norm(values: List[float]) -> List[float]:
	mn, mx = min(values), max(values)
	rng = mx - mn if mx > mn else 1e-9
	return [(v - mn) / rng for v in values]


def run_detection(
		input_csv_path: str,
		output_csv_path: str,
		model_name: str = "isolation_forest",
		write_html: bool = False,
) -> Tuple[str, Optional[str]]:
	features = compute_tender_features_from_csv(input_csv_path)
	# Rules
	rules = {r["tender_id"]: r for r in apply_rules(features)}
	# Model scores
	if model_name == "isolation_forest":
		raw_scores = predict_unsupervised(features)
	elif model_name == "logreg":
		labels = _read_labels_by_tender(input_csv_path)
		if labels is None:
			LOGGER.warning("No labels found; falling back to unsupervised detection")
			raw_scores = predict_unsupervised(features)
		else:
			model = train_supervised(features, labels)
			raw_scores = predict_supervised(model, features)
	else:
		raise ValueError(f"Unknown model: {model_name}")
	model_scores = _minmax_norm([float(s) for s in raw_scores])

	report_rows: List[Dict] = []
	for row, model_score in zip(features, model_scores):
		r = rules.get(row["tender_id"], {})
		report_rows.append({
			"tender_id": row["tender_id"],
			"num_bidders": row["num_bidders"],
			"rule_score": float(r.get("rule_score", 0.0)),
			"model_score": float(model_score),
			"suspicion_score": 0.5 * float(r.get("rule_score", 0.0)) + 0.5 * float(model_score),
			"rules_triggered": r.get("rules_triggered", ""),
		})

	return write_reports(report_rows, output_csv_path, write_html=write_html)


def train_model(
		input_csv_path: str,
		model_name: str,
		model_output_path: str,
) -> None:
	raise NotImplementedError("Model persistence not supported in stdlib mode")


def evaluate_model(
		input_csv_path: str,
		model_name: str,
		load_model_path: Optional[str] = None,
) -> Dict[str, float]:
	raise NotImplementedError("Evaluation not supported in stdlib mode")