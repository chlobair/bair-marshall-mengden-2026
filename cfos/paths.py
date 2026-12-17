"""Data layout. Every script finds its inputs and outputs through this module.

IDISCO_ROOT is the data folder (default: this folder). Inside it:
    processed/<brain>/   per-brain outputs of stages 1-4
    qc/                  quality-control images and run records
    analysis/            outputs of stages 5-6
The brains are listed in data/brains.csv and the study design in data/study.json.

Each brain has two channels: "reference" (autofluorescence, used for registration)
and "signal" (the labelled nuclei, used for detection).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("IDISCO_ROOT", CODE))
BRAINS = Path(os.environ.get("IDISCO_BRAINS", CODE / "data" / "brains.csv"))
STUDY = Path(os.environ.get("IDISCO_STUDY", CODE / "data" / "study.json"))
REGION_TABLES = CODE / "data" / "region_tables"

PROCESSED = ROOT / "processed"
QC = ROOT / "qc"
ANALYSIS = ROOT / "analysis"
ROLES = ("reference", "signal")


def study() -> dict:
    return json.loads(STUDY.read_text(encoding="utf-8"))


def brains(included_only: bool = False) -> list[dict]:
    with open(BRAINS, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if r["included"] == "yes"] if included_only else rows


def included_brains() -> list[str]:
    return [r["brain"] for r in brains(included_only=True)]


def brain_row(brain: str) -> dict:
    for r in brains():
        if r["brain"] == brain:
            return r
    raise KeyError(f"{brain} not in {BRAINS}")


def brain_dir(brain: str) -> Path:
    return PROCESSED / brain


def volume(brain: str, role: str = "signal") -> Path:
    """The whole-brain volume of one channel: the <role>_file column of brains.csv
    (absolute, or relative to IDISCO_ROOT), else the stitched output of stage 1."""
    f = (brain_row(brain).get(f"{role}_file") or "").strip()
    if f:
        p = Path(f)
        return p if p.is_absolute() else ROOT / p
    return brain_dir(brain) / "fused" / f"{brain}_{role}.tif"


def channel_index(brain: str, role: str = "signal") -> int | None:
    """Channel of <role> inside a multi-channel file (<role>_channel column), or None."""
    v = (brain_row(brain).get(f"{role}_channel") or "").strip()
    return int(float(v)) if v else None


def downsampled(brain: str, role: str = "reference", um: float = 25.0) -> Path:
    return brain_dir(brain) / "downsampled" / f"{brain}_{role}_{um:g}um.tif"


def register_dir(brain: str) -> Path:
    return brain_dir(brain) / "registration"


def brain_mask(brain: str) -> Path:
    return register_dir(brain) / f"{brain}_brain_mask.tif"


def landmarks(brain: str) -> Path:
    return register_dir(brain) / f"{brain}_manual_landmarks.json"


def detect_dir(brain: str) -> Path:
    return brain_dir(brain) / "cells"


def region_table(brain: str, k) -> Path:
    """Per-region counts from cells_to_atlas.py; falls back to the copy in data/region_tables."""
    name = f"{brain}_regions_k{k:g}.csv"
    p = detect_dir(brain) / name
    return p if p.exists() else REGION_TABLES / name


def qc_dir(stage: str) -> Path:
    d = QC / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def ground_truth_dir(brain: str) -> Path:
    return QC / "detect" / "ground_truth" / brain


def ensure(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
