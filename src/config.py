"""Shared path configuration for the public code release."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _path(env_name: str, default: Path) -> Path:
    return Path(os.environ.get(env_name, default)).expanduser().resolve()


DATA_ROOT = _path("CHRYS_DATA_ROOT", PROJECT_ROOT / "data")
CLEAN_ROOT = _path("CHRYS_CLEAN_ROOT", DATA_ROOT / "clean")
DISTORTED_ROOT = _path("CHRYS_DISTORTED_ROOT", DATA_ROOT / "distorted")

OUTPUT_ROOT = _path("CHRYS_OUTPUT_ROOT", PROJECT_ROOT / "outputs")
LABEL_ROOT = _path("CHRYS_LABEL_ROOT", OUTPUT_ROOT / "labels_8x8")
CHECKPOINT_ROOT = _path("CHRYS_CHECKPOINT_ROOT", OUTPUT_ROOT / "checkpoints")
RESTORED_ROOT = _path("CHRYS_RESTORED_ROOT", OUTPUT_ROOT / "restored")
RESULT_ROOT = _path("CHRYS_RESULT_ROOT", OUTPUT_ROOT / "results")
CSV_ROOT = _path("CHRYS_CSV_ROOT", OUTPUT_ROOT / "csv_splits")

WEIGHTS_ROOT = _path("CHRYS_WEIGHTS_ROOT", PROJECT_ROOT / "weights")


def ensure_output_dirs() -> None:
    for path in (LABEL_ROOT, CHECKPOINT_ROOT, RESTORED_ROOT, RESULT_ROOT, CSV_ROOT):
        path.mkdir(parents=True, exist_ok=True)
