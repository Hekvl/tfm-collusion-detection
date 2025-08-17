import argparse
import sys
from pathlib import Path

from .utils import configure_logging, set_seed, get_logger


LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		prog="biddetect",
		description="Bid rigging detection toolkit",
	)
	parser.add_argument("--verbose", "-v", action="count", default=1, help="Increase verbosity (-v, -vv)")
	parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")

	sub = parser.add_subparsers(dest="command", required=True)

	# detect
	detect_p = sub.add_parser("detect", help="Run detection on input bids CSV to produce a report")
	detect_p.add_argument("--input", required=True, help="Path to bids CSV")
	detect_p.add_argument("--output", required=True, help="Path to write report CSV (and HTML)")
	detect_p.add_argument("--model", choices=["isolation_forest", "logreg"], default="isolation_forest")
	detect_p.add_argument("--html", action="store_true", help="Also write an HTML report next to the CSV")

	# train
	train_p = sub.add_parser("train", help="Train a supervised model from labeled data")
	train_p.add_argument("--input", required=True, help="Path to labeled bids CSV (with column 'label')")
	train_p.add_argument("--model", choices=["logreg"], default="logreg")
	train_p.add_argument("--save", required=True, help="Path to save model")

	# evaluate
	eval_p = sub.add_parser("evaluate", help="Evaluate a model on labeled data")
	eval_p.add_argument("--input", required=True, help="Path to labeled bids CSV (with column 'label')")
	eval_p.add_argument("--model", choices=["logreg"], default="logreg")
	eval_p.add_argument("--load", required=False, help="Path to load a pre-trained model (optional)")

	# generate synthetic data
	gen_p = sub.add_parser("generate-data", help="Generate synthetic bids CSV with optional labels")
	gen_p.add_argument("--output", required=True, help="Path to write synthetic data CSV")
	gen_p.add_argument("--num_tenders", type=int, default=200, help="Number of tenders")
	gen_p.add_argument("--num_bidders", type=int, default=40, help="Number of unique bidders")
	gen_p.add_argument("--rigging_rate", type=float, default=0.1, help="Fraction of tenders with collusion")
	gen_p.add_argument("--labeled", action="store_true", help="Include labels for supervised learning")

	return parser


def main(argv=None) -> int:
	parser = build_parser()
	args = parser.parse_args(argv)

	configure_logging(args.verbose)
	seed = set_seed(args.seed)
	LOGGER.info("Using seed=%s", seed)

	if args.command == "generate-data":
		from .data_gen import generate_synthetic_bids
		output_path = Path(args.output)
		output_path.parent.mkdir(parents=True, exist_ok=True)
		generate_synthetic_bids(
			output_csv_path=str(output_path),
			num_tenders=args.num_tenders,
			num_bidders=args.num_bidders,
			rigging_rate=args.rigging_rate,
			include_labels=args.labeled,
		)
		LOGGER.info("Wrote synthetic data to %s", output_path)
		return 0

	if args.command == "detect":
		from .pipeline import run_detection
		csv_report, html_report = run_detection(
			input_csv_path=args.input,
			output_csv_path=args.output,
			model_name=args.model,
			write_html=args.html,
		)
		LOGGER.info("Wrote report to %s%s", csv_report, f" and {html_report}" if html_report else "")
		return 0

	if args.command == "train":
		from .pipeline import train_model
		train_model(
			input_csv_path=args.input,
			model_name=args.model,
			model_output_path=args.save,
		)
		LOGGER.info("Saved model to %s", args.save)
		return 0

	if args.command == "evaluate":
		from .pipeline import evaluate_model
		metrics = evaluate_model(
			input_csv_path=args.input,
			model_name=args.model,
			load_model_path=args.load,
		)
		LOGGER.info("Evaluation: %s", metrics)
		return 0

	parser.print_help()
	return 1


if __name__ == "__main__":
	sys.exit(main())