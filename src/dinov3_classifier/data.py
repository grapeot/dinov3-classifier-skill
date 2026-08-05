"""Data loading and manifest utilities."""

from __future__ import annotations

import hashlib
import json
import random
import re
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


def infer_strata_value(record: dict, strata_key: str) -> str:
    """Resolve a leakage-prevention stratum, including dates embedded in paths."""
    if record.get(strata_key):
        value = str(record[strata_key])
        if strata_key != "date":
            return value
        match = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", value)
        return "".join(match.groups()) if match else value
    if strata_key != "date":
        return "unknown"
    if record.get("captured_at"):
        match = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", str(record["captured_at"]))
        if match:
            return "".join(match.groups())
    match = re.search(r"(?:^|[/_])(\d{4})-?(\d{2})-?(\d{2})(?:[/_]|$)", str(record.get("image", "")))
    return "".join(match.groups()) if match else "unknown"


def merge_audit_manifests(
    paths: list[str | Path],
    allow_uncertain: bool = False,
    metadata_by_image: dict[str, dict] | None = None,
) -> list[dict]:
    """Merge audited JSONL files by image, with later audits overriding earlier labels."""
    merged: dict[str, dict] = {}
    for path in paths:
        for record in load_manifest(path):
            image = record.get("image")
            label = record.get("label")
            if not image or label not in {"yes", "no", "uncertain"}:
                raise ValueError(f"invalid audit record in {path}: image and yes/no/uncertain label are required")
            if label == "uncertain" and not allow_uncertain:
                raise ValueError(f"unresolved uncertain audit: {record.get('audit_id', image)}")
            normalized = dict((metadata_by_image or {}).get(image, {}))
            normalized.update(record)
            normalized.setdefault("date", infer_strata_value(normalized, "date"))
            merged[image] = normalized
    return list(merged.values())


def validate_image_coverage(actual_records: list[dict], expected_records: list[dict]) -> None:
    """Require two manifests to contain exactly the same unique image paths."""
    actual = [record.get("image") for record in actual_records]
    expected = [record.get("image") for record in expected_records]
    if None in actual or None in expected:
        raise ValueError("coverage records require image paths")
    if len(actual) != len(set(actual)) or len(expected) != len(set(expected)):
        raise ValueError("coverage manifests contain duplicate image paths")
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    if missing or unexpected:
        raise ValueError(f"image coverage mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")


def apply_label_overrides(
    records: list[dict],
    overrides: list[dict],
    source: str = "owner_review",
    signoff_id: str | None = None,
) -> tuple[list[dict], int]:
    """Apply explicit label overrides while preserving prior-label provenance."""
    by_image = {}
    for record in records:
        image = record.get("image")
        if not isinstance(image, str) or not image.strip() or image in by_image:
            raise ValueError("manifest records require unique non-empty image paths")
        by_image[image] = dict(record)
    if not signoff_id:
        raise ValueError("owner overrides require a signoff ID")
    if not source.strip():
        raise ValueError("override source cannot be empty")
    seen = set()
    changed = 0
    for override in overrides:
        image = override.get("image")
        label = override.get("label")
        if not isinstance(image, str) or not image.strip() or label not in {"yes", "no"}:
            raise ValueError("overrides require image and yes/no label")
        if image in seen:
            raise ValueError(f"duplicate override image: {image}")
        if image not in by_image:
            raise ValueError(f"override image not found in manifest: {image}")
        seen.add(image)
        record = by_image[image]
        previous = record.get("label")
        reason = override.get("reason")
        if (
            previous == label
            and record.get("label_source") == source
            and record.get("owner_signoff_id") == signoff_id
            and record.get("override_reason") == reason
        ):
            continue
        if previous != label:
            changed += 1
        history = list(record.get("label_history", []))
        history.append({
            "label": previous,
            "label_source": record.get("label_source"),
            "override_reason": record.get("override_reason"),
            "owner_signoff_id": record.get("owner_signoff_id"),
        })
        record.update({
            "label": label,
            "previous_label": previous,
            "previous_label_source": record.get("label_source"),
            "label_history": history,
            "label_source": source,
            "override_reason": reason,
            "owner_signoff_id": signoff_id,
        })
    for record in by_image.values():
        previous_signoff = record.get("owner_signoff_id")
        record.setdefault("owner_signoff_history", [])
        if previous_signoff != signoff_id:
            signoff_history = list(record.get("owner_signoff_history", []))
            if previous_signoff:
                signoff_history.append(previous_signoff)
            record["owner_signoff_history"] = signoff_history
        record["owner_signoff_id"] = signoff_id
    return list(by_image.values()), changed


def load_owner_signoff(path: str | Path) -> dict:
    """Validate an explicit owner sign-off and return it with a stable content ID."""
    with open(path, encoding="utf-8") as f:
        signoff = json.load(f)
    if signoff.get("approved") is not True:
        raise ValueError("owner sign-off must set approved=true")
    for field in ("reviewer", "business_rule", "reviewed_at"):
        if not isinstance(signoff.get(field), str) or not signoff[field].strip():
            raise ValueError(f"owner sign-off requires non-empty {field}")
    canonical = json.dumps(signoff, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    signoff["signoff_id"] = hashlib.sha256(canonical.encode()).hexdigest()
    return signoff


def file_sha256(path: str | Path) -> str:
    """Hash a file without loading large artifacts into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_semantic_sha256(records: list[dict]) -> str:
    """Hash the path/label dataset semantics independently of JSONL formatting."""
    pairs = []
    for record in records:
        image = record.get("image")
        label = record.get("label")
        if not isinstance(image, str) or not image.strip() or label not in {"yes", "no"}:
            raise ValueError("semantic manifest digest requires image and yes/no label")
        pairs.append((image, label))
    if len(pairs) != len({image for image, _ in pairs}):
        raise ValueError("semantic manifest digest requires unique image paths")
    canonical = json.dumps(sorted(pairs), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def validate_audit_coverage(audit_paths: list[str | Path], expected_paths: list[str | Path]) -> None:
    """Require audited IDs and image paths to exactly match contact-sheet sidecars."""
    def keyed_records(paths: list[str | Path], kind: str) -> dict[str, str]:
        keyed = {}
        for path in paths:
            for record in load_manifest(path):
                audit_id = str(record.get("audit_id", ""))
                image = record.get("image")
                if not audit_id or not image:
                    raise ValueError(f"{kind} record missing audit_id or image in {path}")
                if audit_id in keyed:
                    raise ValueError(f"duplicate {kind} audit_id: {audit_id}")
                keyed[audit_id] = image
        return keyed

    audited = keyed_records(audit_paths, "audit")
    expected = keyed_records(expected_paths, "expected")
    missing = sorted(set(expected) - set(audited))
    unexpected = sorted(set(audited) - set(expected))
    mismatched = sorted(audit_id for audit_id in set(audited) & set(expected) if audited[audit_id] != expected[audit_id])
    if missing or unexpected or mismatched:
        raise ValueError(
            f"audit coverage mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}, "
            f"path_mismatch={mismatched[:5]}"
        )


def split_by_strata(records: list[dict], strata_key: str = "date") -> dict[str, list[dict]]:
    """Split records into train/validation by a strata key to prevent leakage.

    Records sharing the same strata value go into the same split.
    Strata values are assigned to train or validation round-robin after shuffling.
    Roughly 60% train, 40% validation.
    """
    by_strata: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        key = infer_strata_value(r, strata_key)
        by_strata[key].append(r)

    strata_keys = sorted(by_strata.keys())
    if len(strata_keys) < 2:
        raise ValueError(f"at least two {strata_key} strata are required for a leakage-safe split")
    rng = random.Random(42)
    n_validation = max(1, round(len(strata_keys) * 0.4))
    present_labels = {r.get("label") for r in records if r.get("label") is not None}
    if present_labels and present_labels != {"yes", "no"}:
        raise ValueError("leakage-safe labeled splits require both yes and no labels")
    require_both_classes = present_labels == {"yes", "no"}

    for _ in range(1000):
        rng.shuffle(strata_keys)
        validation_keys = set(strata_keys[:n_validation])
        splits = {"train": [], "validation": []}
        for key, grouped_records in by_strata.items():
            split = "validation" if key in validation_keys else "train"
            splits[split].extend(grouped_records)
        if require_both_classes and any(
            {r.get("label") for r in split_records} < {"yes", "no"} for split_records in splits.values()
        ):
            continue
        for split, split_records in splits.items():
            for record in split_records:
                record["split"] = split
        return splits
    raise ValueError(f"could not create train/validation {strata_key} split with both labels in each split")


def label_to_binary(label: str, positive_label: str = "yes") -> int:
    """Convert a string label to binary (1 = positive, 0 = negative)."""
    return 1 if label == positive_label else 0


def get_binary_labels(records: list[dict], positive_label: str = "yes") -> np.ndarray:
    """Extract binary labels from records. Requires numpy."""
    import numpy as np
    return np.array([label_to_binary(r.get("label", "no"), positive_label) for r in records])
