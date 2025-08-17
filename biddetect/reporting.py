from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional, Tuple, List, Dict

from .utils import get_logger


LOGGER = get_logger(__name__)


def _build_html(rows: List[Dict]) -> str:
	def esc(s: str) -> str:
		return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") if isinstance(s, str) else str(s))
	html = [
		"<!DOCTYPE html>",
		"<html lang=\"en\">",
		"<head>",
		"<meta charset=\"utf-8\" />",
		"<title>Bid Rigging Detection Report</title>",
		"<style>body{font-family:system-ui,Segoe UI,Roboto,Arial,sans-serif;padding:16px;}table{border-collapse:collapse;width:100%;}th,td{border:1px solid #ddd;padding:8px;}th{background:#f5f5f5;}tr:nth-child(even){background:#fafafa;}</style>",
		"</head>",
		"<body>",
		f"<h2>Bid Rigging Detection Report</h2>",
		f"<p>Total tenders: {len(rows)}</p>",
		"<table>",
		"<thead><tr><th>tender_id</th><th>num_bidders</th><th>rule_score</th><th>model_score</th><th>suspicion_score</th><th>rules_triggered</th></tr></thead>",
		"<tbody>",
	]
	for r in rows:
		html.append(
			"<tr>" +
			f"<td>{esc(r['tender_id'])}</td>" +
			f"<td style=\"text-align:right\">{int(r['num_bidders'])}</td>" +
			f"<td style=\"text-align:right\">{r['rule_score']:.3f}</td>" +
			f"<td style=\"text-align:right\">{r['model_score']:.3f}</td>" +
			f"<td style=\"text-align:right\"><strong>{r['suspicion_score']:.3f}</strong></td>" +
			f"<td>{esc(r.get('rules_triggered',''))}</td>" +
			"</tr>"
		)
	html += ["</tbody>", "</table>", "</body>", "</html>"]
	return "".join(html)


def write_reports(
		report_rows: List[Dict],
		output_csv_path: str,
		write_html: bool = False,
) -> Tuple[str, Optional[str]]:
	csv_path = Path(output_csv_path)
	csv_path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = ["tender_id", "num_bidders", "rule_score", "model_score", "suspicion_score", "rules_triggered"]
	with open(csv_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for r in report_rows:
			writer.writerow({k: r.get(k) for k in fieldnames})

	html_path: Optional[Path] = None
	if write_html:
		sorted_rows = sorted(report_rows, key=lambda r: r["suspicion_score"], reverse=True)
		html = _build_html(sorted_rows)
		html_path = csv_path.with_suffix(".html")
		html_path.write_text(html, encoding="utf-8")
	return str(csv_path), (str(html_path) if html_path else None)