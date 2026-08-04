"""Data loading and manifest utilities."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path


def load_manifest(path: str | Path) -> list[dict]:
    """Load a JSONL manifest file."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_manifest(records: list[dict], path: str | Path) -> None:
    """Save records as JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_by_strata(records: list[dict], strata_key: str = "date") -> dict[str, list[dict]]:
    """Split records into train/validation by a strata key to prevent leakage.

    Records sharing the same strata value go into the same split.
    Strata values are assigned to train or validation round-robin after shuffling.
    Roughly 60% train, 40% validation.
    """
    by_strata: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        key = r.get(strata_key, r.get("captured_at", "")[:8] if strata_key == "date" else "unknown")
        by_strata[key].append(r)

    strata_keys = sorted(by_strata.keys())
    rng = random.Random(42)
    rng.shuffle(strata_keys)

    splits = {"train": [], "validation": []}
    for i, key in enumerate(strata_keys):
        split = "train" if i % 5 < 3 else "validation"
        for record in by_strata[key]:
            record["split"] = split
            splits[split].append(record)

    return splits


def label_to_binary(label: str, positive_label: str = "yes") -> int:
    """Convert a string label to binary (1 = positive, 0 = negative)."""
    return 1 if label == positive_label else 0


def get_binary_labels(records: list[dict], positive_label: str = "yes") -> np.ndarray:
    """Extract binary labels from records. Requires numpy."""
    import numpy as np
    return np.array([label_to_binary(r.get("label", "no"), positive_label) for r in records])