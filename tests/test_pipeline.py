import os
from pathlib import Path
import csv

import pandas as pd

from biddetect.data_gen import generate_synthetic_bids
from biddetect.pipeline import run_detection


def test_generate_and_detect(tmp_path: Path):
	data = tmp_path / "bids.csv"
	report = tmp_path / "report.csv"
	generate_synthetic_bids(str(data), num_tenders=20, num_bidders=10, rigging_rate=0.2, include_labels=True)
	assert data.exists()

	csv_path, html_path = run_detection(str(data), str(report), model_name="isolation_forest", write_html=True)
	assert Path(csv_path).exists()
	assert Path(html_path).exists()

	with open(csv_path, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		rows = list(reader)
		assert len(rows) > 0
		assert "tender_id" in rows[0]
		assert "suspicion_score" in rows[0]
		for r in rows:
			ss = float(r["suspicion_score"]) if r["suspicion_score"] != "" else 0.0
			assert 0.0 <= ss <= 1.0