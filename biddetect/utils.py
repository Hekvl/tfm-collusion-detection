import logging
import os
import random
from typing import Optional


def configure_logging(verbosity: int = 1) -> None:
	"""Configure root logger with a simple format.

	verbosity: 0=WARNING, 1=INFO, 2=DEBUG
	"""
	level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
	logging.basicConfig(
		level=level,
		format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
	)


def get_logger(name: str) -> logging.Logger:
	return logging.getLogger(name)


def set_seed(seed: Optional[int]) -> int:
	"""Set random seeds for reproducibility. Returns the used seed."""
	if seed is None:
		seed = int(os.environ.get("PY_SEED", "0") or 0)
	random.seed(seed)
	return seed