"""General DINO-feature distillation into provenance-bound CNN candidates."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler
from torchvision import transforms

from .data import infer_strata_value, load_manifest
from .training import LinearProbe, select_f1_threshold


TEACHER_ARTIFACT_SCHEMA = 2
STUDENT_CHECKPOINT_SCHEMA = 1
STUDENT_SCORE_SCHEMA = 1
STUDENT_ARTIFACT_ROLE = "candidate"
STUDENT_PREPROCESSING = {
    "resize": "letterbox",
    "letterbox_fill_rgb": [114, 114, 114],
    "interpolation": "bilinear",
    "input_range": [0.0, 1.0],
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "channel_order": "RGB",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_paths(paths) -> str:
    normalized = sorted(str(path) for path in paths)
    return hashlib.sha256(json.dumps(normalized, separators=(",", ":")).encode()).hexdigest()


def sha256_ordered_paths(paths) -> str:
    normalized = [str(path) for path in paths]
    return hashlib.sha256(json.dumps(normalized, separators=(",", ":")).encode()).hexdigest()


def sha256_labeled_records(records, split: str) -> str:
    payload = sorted(
        (
            {"image": str(record["image"]), "label": record["label"], "split": split}
            for record in records
            if record.get("split") == split and record.get("label") in {"yes", "no"}
        ),
        key=lambda record: record["image"],
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def validate_student_candidate_metadata(
    metadata: dict,
    *,
    state_dict: dict[str, torch.Tensor] | None = None,
    require_runtime_timm: bool = True,
) -> None:
    """Validate the fail-closed metadata contract shared by candidate artifacts."""
    if metadata.get("schema_version") != STUDENT_CHECKPOINT_SCHEMA:
        raise ValueError("unsupported student checkpoint schema")
    if metadata.get("artifact_role") != STUDENT_ARTIFACT_ROLE:
        raise ValueError("student artifact_role must be candidate")
    if metadata.get("deployment_approved") is not False:
        raise ValueError("student candidate must set deployment_approved=false")
    if not isinstance(metadata.get("architecture"), str) or not metadata["architecture"].strip():
        raise ValueError("student candidate requires a non-empty architecture")
    for field in ("teacher_dim", "student_feature_dim"):
        if type(metadata.get(field)) is not int or metadata[field] < 1:
            raise ValueError(f"student candidate requires a positive {field}")
    image_size = metadata.get("image_size_hw")
    if (
        not isinstance(image_size, (list, tuple))
        or len(image_size) != 2
        or any(type(value) is not int or value < 1 for value in image_size)
    ):
        raise ValueError("student candidate requires positive image_size_hw values")
    for field in ("teacher_artifact_sha256", "manifest_sha256"):
        if not _is_sha256(metadata.get(field)):
            raise ValueError(f"student candidate requires a valid {field}")
    if type(metadata.get("seed")) is not int:
        raise ValueError("student candidate requires an integer seed")
    if not isinstance(metadata.get("teacher_selection"), dict) or not metadata["teacher_selection"]:
        raise ValueError("student candidate requires teacher_selection metadata")
    if not isinstance(metadata.get("training_config"), dict) or not metadata["training_config"]:
        raise ValueError("student candidate requires training_config metadata")
    if type(metadata.get("pretrained")) is not bool:
        raise ValueError("student candidate requires pretrained metadata")
    if metadata.get("labels") != {"negative": "no", "positive": "yes"}:
        raise ValueError("student candidate requires explicit no/yes label semantics")
    if metadata.get("preprocessing") != STUDENT_PREPROCESSING:
        raise ValueError("student candidate preprocessing contract is unsupported")
    operating_point = metadata.get("validation_operating_point")
    threshold = operating_point.get("threshold") if isinstance(operating_point, dict) else None
    if (
        type(threshold) not in {int, float}
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("student candidate requires a finite validation threshold in [0, 1]")
    required_timm = metadata.get("timm_version")
    if not isinstance(required_timm, str) or not required_timm:
        raise ValueError("student candidate requires an exact timm version")
    if require_runtime_timm:
        runtime_timm = _package_version("timm")
        if required_timm != runtime_timm:
            raise ValueError(
                f"student checkpoint requires timm={required_timm}, runtime has {runtime_timm}"
            )
    if state_dict is not None:
        if not state_dict or any(not isinstance(value, torch.Tensor) for value in state_dict.values()):
            raise ValueError("student candidate requires a non-empty tensor state_dict")
        if any(key.startswith("projector.") for key in state_dict):
            raise ValueError("student candidate state_dict must exclude the training projector")


def load_student_candidate_checkpoint(
    checkpoint_path: str | Path, *, require_runtime_timm: bool = True
) -> dict:
    """Load and validate a candidate checkpoint without constructing or running its model."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("student checkpoint must contain a metadata dictionary")
    if not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError("student candidate requires a state_dict")
    validate_student_candidate_metadata(
        checkpoint,
        state_dict=checkpoint.get("state_dict"),
        require_runtime_timm=require_runtime_timm,
    )
    return checkpoint


def inspect_student_candidate(checkpoint_path: str | Path) -> dict:
    """Return machine-readable candidate metadata without loading source images."""
    checkpoint = load_student_candidate_checkpoint(checkpoint_path)
    state_dict = checkpoint["state_dict"]
    report = {
        key: value
        for key, value in checkpoint.items()
        if key not in {"state_dict", "teacher_center"}
    }
    report.update(
        {
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "state_dict": {
                "tensor_count": len(state_dict),
                "parameter_count": sum(value.numel() for value in state_dict.values()),
                "contains_projector": any(key.startswith("projector.") for key in state_dict),
            },
            "validation": {
                "schema": "valid",
                "metadata": "valid",
                "timm_runtime": "exact_match",
            },
        }
    )
    return report


def _read_embedding_image_size(cache: np.lib.npyio.NpzFile, declared_size: str | None) -> str:
    cached_size = str(cache["image_size"].item()) if "image_size" in cache.files else None
    if cached_size and declared_size and cached_size != declared_size:
        raise ValueError(
            f"declared image size {declared_size} does not match embedding cache {cached_size}"
        )
    if not cached_size and not declared_size:
        raise ValueError("legacy embedding caches require --image-size provenance")
    return cached_size or str(declared_size)


def _probe_logits(features: np.ndarray, probe: LinearProbe, batch_size: int) -> np.ndarray:
    if len(probe.heads) != 1:
        raise ValueError("distillation currently requires a single-head teacher classifier")
    logits = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).float()
            logits.append(probe(batch)[0].numpy())
    return np.concatenate(logits).astype(np.float32, copy=False)


def export_teacher_artifact(
    embeddings_path: str | Path,
    classifier_path: str | Path,
    split_manifest_path: str | Path,
    output_path: str | Path,
    *,
    split: str = "train",
    strata_key: str = "date",
    labeled_only: bool = False,
    batch_size: int = 1024,
    image_size: str | None = None,
) -> dict:
    """Export aligned teacher embeddings and logits for one leakage-safe split."""
    embeddings_path = Path(embeddings_path)
    classifier_path = Path(classifier_path)
    split_manifest_path = Path(split_manifest_path)
    output_path = Path(output_path)

    cache = np.load(embeddings_path, allow_pickle=True)
    required = {"features", "paths"}
    if not required.issubset(cache.files):
        raise ValueError(f"embedding cache requires fields: {sorted(required)}")
    features = np.asarray(cache["features"], dtype=np.float32)
    paths = [str(value) for value in cache["paths"]]
    if len(features) != len(paths):
        raise ValueError("embedding feature and path counts do not match")
    if len(paths) != len(set(paths)):
        raise ValueError("embedding cache contains duplicate image paths")
    if not np.isfinite(features).all():
        raise ValueError("embedding cache contains non-finite features")
    cached_image_hashes = None
    if "image_sha256" in cache.files:
        cached_image_hashes = np.asarray(cache["image_sha256"]).astype(str)
        if len(cached_image_hashes) != len(paths):
            raise ValueError("embedding image hashes do not match path count")

    probe = LinearProbe.load(str(classifier_path))
    if features.ndim != 2 or features.shape[1] != probe.heads[0].in_features:
        raise ValueError("embedding dimension does not match teacher classifier")
    resolved_image_size = _read_embedding_image_size(cache, image_size)
    probe_size = probe.metadata.get("image_size")
    if probe_size and probe_size != resolved_image_size:
        raise ValueError(
            f"teacher image-size provenance mismatch: embeddings={resolved_image_size}, probe={probe_size}"
        )

    records = load_manifest(split_manifest_path)
    record_paths = [record.get("image") for record in records]
    if None in record_paths or len(record_paths) != len(set(record_paths)):
        raise ValueError("split manifest requires unique image paths")

    strata_splits: dict[str, set[str]] = {}
    for record in records:
        record_split = record.get("split")
        if not record_split:
            raise ValueError("every split-manifest row requires an explicit split")
        stratum = infer_strata_value(record, strata_key)
        if stratum == "unknown":
            raise ValueError(f"cannot infer {strata_key} for split-manifest row {record['image']}")
        strata_splits.setdefault(stratum, set()).add(str(record_split))
    overlaps = {key: values for key, values in strata_splits.items() if len(values) > 1}
    if overlaps:
        raise ValueError(f"strata cross split boundaries: {overlaps}")
    target_strata = {key for key, values in strata_splits.items() if split in values}
    if not target_strata:
        raise ValueError(f"split manifest has no strata assigned to {split}")

    labeled_paths = {
        str(record["image"])
        for record in records
        if record.get("split") == split and record.get("label") in {"yes", "no"}
    }
    if probe.metadata.get("training_split") != split:
        raise ValueError("teacher probe was not trained on the requested split")
    if probe.metadata.get("training_paths_sha256") != sha256_paths(labeled_paths):
        raise ValueError("teacher probe training paths do not match labeled split rows")
    if probe.metadata.get("training_rows_sha256") != sha256_labeled_records(records, split):
        raise ValueError("teacher probe labels do not match labeled split rows")
    embedding_path_set = set(paths)
    missing_labeled_paths = sorted(labeled_paths - embedding_path_set)
    if missing_labeled_paths:
        raise ValueError(
            f"{len(missing_labeled_paths)} labeled {split} images are missing from the embedding cache: "
            f"{missing_labeled_paths[:3]}"
        )
    manifest_strata = {
        str(record["image"]): infer_strata_value(record, strata_key) for record in records
    }
    selected_indices = []
    selected_strata = []
    unmapped_strata: set[str] = set()
    for index, path in enumerate(paths):
        stratum = manifest_strata.get(path, infer_strata_value({"image": path}, strata_key))
        if stratum == "unknown":
            raise ValueError(f"cannot infer {strata_key} for embedding path {path}")
        if stratum not in strata_splits:
            unmapped_strata.add(stratum)
            continue
        if stratum in target_strata and (not labeled_only or path in labeled_paths):
            selected_indices.append(index)
            selected_strata.append(stratum)
    if not selected_indices:
        raise ValueError("teacher export selected zero embedding rows")
    if unmapped_strata:
        raise ValueError(f"embedding cache contains strata absent from the split manifest: {sorted(unmapped_strata)}")

    selected_features = features[np.asarray(selected_indices)]
    selected_paths = np.asarray([paths[index] for index in selected_indices])
    if cached_image_hashes is None:
        selected_image_hashes = np.asarray([sha256_file(path) for path in selected_paths])
        image_hash_provenance = "teacher_export_legacy_cache"
    else:
        selected_image_hashes = cached_image_hashes[np.asarray(selected_indices)]
        image_hash_provenance = "embedding_cache"
    teacher_logits = _probe_logits(selected_features, probe, batch_size)
    metadata = {
        "schema_version": TEACHER_ARTIFACT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "strata_key": strata_key,
        "rows": len(selected_indices),
        "teacher_dim": int(selected_features.shape[1]),
        "image_size": resolved_image_size,
        "labeled_only": labeled_only,
        "classifier_sha256": sha256_file(classifier_path),
        "embeddings_sha256": sha256_file(embeddings_path),
        "split_manifest_sha256": sha256_file(split_manifest_path),
        "unmapped_strata": sorted(unmapped_strata),
        "image_hash_provenance": image_hash_provenance,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        features=selected_features,
        logits=teacher_logits,
        paths=selected_paths,
        image_sha256=selected_image_hashes,
        strata=np.asarray(selected_strata),
        splits=np.asarray([split] * len(selected_indices)),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return metadata


def load_teacher_artifact(path: str | Path, required_split: str | None = "train") -> dict:
    source = np.load(path, allow_pickle=False)
    required = {
        "features",
        "logits",
        "paths",
        "image_sha256",
        "strata",
        "splits",
        "metadata",
    }
    if not required.issubset(source.files):
        raise ValueError(f"teacher artifact requires fields: {sorted(required)}")
    metadata = json.loads(str(source["metadata"].item()))
    if metadata.get("schema_version") != TEACHER_ARTIFACT_SCHEMA:
        raise ValueError("unsupported teacher artifact schema")
    required_metadata = {
        "rows",
        "teacher_dim",
        "split",
        "strata_key",
        "image_size",
        "classifier_sha256",
        "embeddings_sha256",
        "split_manifest_sha256",
    }
    if not required_metadata.issubset(metadata):
        raise ValueError(f"teacher artifact metadata requires fields: {sorted(required_metadata)}")
    result = {
        "features": np.asarray(source["features"], dtype=np.float32),
        "logits": np.asarray(source["logits"], dtype=np.float32),
        "paths": np.asarray(source["paths"]).astype(str),
        "image_sha256": np.asarray(source["image_sha256"]).astype(str),
        "strata": np.asarray(source["strata"]).astype(str),
        "splits": np.asarray(source["splits"]).astype(str),
        "metadata": metadata,
    }
    row_counts = {
        len(result[name])
        for name in ("features", "logits", "paths", "image_sha256", "strata", "splits")
    }
    if len(row_counts) != 1 or row_counts.pop() != metadata.get("rows"):
        raise ValueError("teacher artifact row counts do not match metadata")
    if len(result["paths"]) != len(set(result["paths"].tolist())):
        raise ValueError("teacher artifact contains duplicate image paths")
    if result["features"].ndim != 2 or result["features"].shape[1] != metadata.get("teacher_dim"):
        raise ValueError("teacher artifact feature dimension does not match metadata")
    if result["logits"].ndim != 1:
        raise ValueError("teacher artifact logits must be a one-dimensional raw-logit vector")
    if not np.isfinite(result["features"]).all() or not np.isfinite(result["logits"]).all():
        raise ValueError("teacher artifact contains non-finite values")
    if required_split is not None and set(result["splits"].tolist()) != {required_split}:
        raise ValueError(f"teacher artifact must contain only split={required_split}")
    if set(result["splits"].tolist()) != {metadata["split"]}:
        raise ValueError("teacher artifact split rows do not match metadata")
    return result


def subsample_teacher_artifact(
    artifact: dict,
    hard_labels: dict[str, float],
    max_rows: int,
    *,
    seed: int,
    logit_bins: int = 10,
) -> tuple[dict, dict]:
    """Keep every labeled row and proportionally sample unlabeled stratum/logit cells."""
    if max_rows < 1 or logit_bins < 1:
        raise ValueError("teacher row limit and logit-bin count must be positive")
    row_count = len(artifact["paths"])
    if row_count <= max_rows:
        return artifact, {
            "mode": "all",
            "source_rows": row_count,
            "selected_rows": row_count,
            "selected_paths_sha256": sha256_ordered_paths(artifact["paths"]),
        }

    hard_indices = [
        index for index, path in enumerate(artifact["paths"]) if str(path) in hard_labels
    ]
    if len(hard_indices) > max_rows:
        raise ValueError(
            f"max teacher rows {max_rows} cannot retain all {len(hard_indices)} hard labels"
        )
    hard_index_set = set(hard_indices)
    unlabeled_indices = [index for index in range(row_count) if index not in hard_index_set]
    unlabeled_target = max_rows - len(hard_indices)
    logits = artifact["logits"][unlabeled_indices]
    edges = np.quantile(logits, np.linspace(0, 1, logit_bins + 1))
    bin_ids = np.searchsorted(edges[1:-1], logits, side="right")

    groups: dict[tuple[str, int], list[int]] = {}
    for index, bin_id in zip(unlabeled_indices, bin_ids):
        key = (str(artifact["strata"][index]), int(bin_id))
        groups.setdefault(key, []).append(index)

    if 0 < unlabeled_target < len(groups):
        raise ValueError(
            f"teacher row limit must allow zero or at least one row from each of "
            f"the {len(groups)} unlabeled stratum/logit cells"
        )
    allocations = {key: int(unlabeled_target > 0) for key in groups}
    remaining = unlabeled_target - sum(allocations.values())
    remaining_capacity = sum(len(indices) - allocations[key] for key, indices in groups.items())
    exact_allocations = {
        key: (
            remaining * (len(indices) - allocations[key]) / remaining_capacity
            if remaining_capacity
            else 0.0
        )
        for key, indices in groups.items()
    }
    for key, exact in exact_allocations.items():
        allocations[key] += min(len(groups[key]) - allocations[key], int(math.floor(exact)))
    remaining = unlabeled_target - sum(allocations.values())
    allocation_order = sorted(
        groups,
        key=lambda key: (
            -(exact_allocations[key] - math.floor(exact_allocations[key])),
            key,
        ),
    )
    while remaining:
        progressed = False
        for key in allocation_order:
            if allocations[key] < len(groups[key]):
                allocations[key] += 1
                remaining -= 1
                progressed = True
                if not remaining:
                    break
        if not progressed:
            raise ValueError("unable to allocate requested teacher subsample")

    rng = np.random.default_rng(seed)
    selected_indices = list(hard_indices)
    for key in sorted(groups):
        count = allocations[key]
        if count:
            selected_indices.extend(rng.choice(groups[key], size=count, replace=False).tolist())
    selected_indices = sorted(selected_indices)
    selected = {
        name: artifact[name][selected_indices]
        for name in ("features", "logits", "paths", "image_sha256", "strata", "splits")
    }
    selected["metadata"] = {**artifact["metadata"], "rows": len(selected_indices)}
    selection = {
        "mode": "stratum_logit",
        "source_rows": row_count,
        "selected_rows": len(selected_indices),
        "hard_rows": len(hard_indices),
        "logit_bins": logit_bins,
        "seed": seed,
        "selected_paths_sha256": sha256_ordered_paths(selected["paths"]),
        "selected_cell_counts": {
            f"{key[0]}::logit_bin_{key[1]}": allocations[key] for key in sorted(groups)
        },
    }
    return selected, selection


class Letterbox:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def __call__(self, image: Image.Image) -> Image.Image:
        image = image.copy()
        image.thumbnail((self.width, self.height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.width, self.height), (114, 114, 114))
        canvas.paste(image, ((self.width - image.width) // 2, (self.height - image.height) // 2))
        return canvas


def build_student_transform(image_size: tuple[int, int], augment: bool):
    height, width = image_size
    operations: list = [Letterbox(width, height)]
    if augment:
        operations.extend(
            [
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
                transforms.RandomAffine(degrees=2, translate=(0.015, 0.015)),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return transforms.Compose(operations)


class DistillationDataset(Dataset):
    def __init__(
        self,
        artifact: dict,
        hard_labels: dict[str, float],
        image_size: tuple[int, int],
        augment: bool,
    ) -> None:
        self.paths = artifact["paths"]
        self.teacher_features = artifact["features"]
        self.teacher_logits = artifact["logits"]
        self.hard_labels = hard_labels
        self.transform = build_student_transform(image_size, augment)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = str(self.paths[index])
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        hard_label = self.hard_labels.get(path, math.nan)
        return (
            tensor,
            torch.tensor(self.teacher_features[index], dtype=torch.float32),
            torch.tensor(self.teacher_logits[index], dtype=torch.float32),
            torch.tensor(hard_label, dtype=torch.float32),
        )


class ValidationDataset(Dataset):
    def __init__(self, records: list[dict], image_size: tuple[int, int]) -> None:
        self.records = records
        self.transform = build_student_transform(image_size, augment=False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["image"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(1.0 if record["label"] == "yes" else 0.0)


class NoSingletonBatchSampler(Sampler[list[int]]):
    """Shuffle all rows while merging a final singleton into the prior batch."""

    def __init__(self, dataset: Dataset, batch_size: int, seed: int) -> None:
        self.sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
        self.batch_size = batch_size

    def __iter__(self):
        indices = list(self.sampler)
        batches = [
            indices[start : start + self.batch_size]
            for start in range(0, len(indices), self.batch_size)
        ]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        yield from batches

    def __len__(self) -> int:
        batches = math.ceil(len(self.sampler) / self.batch_size)
        if batches > 1 and len(self.sampler) % self.batch_size == 1:
            batches -= 1
        return batches


def validate_teacher_images(artifact: dict) -> None:
    mismatches = [
        str(path)
        for path, expected_hash in zip(artifact["paths"], artifact["image_sha256"])
        if not Path(path).is_file() or sha256_file(path) != str(expected_hash)
    ]
    if mismatches:
        raise ValueError(
            f"teacher artifact has {len(mismatches)} missing or modified images: {mismatches[:3]}"
        )


def _create_backbone(architecture: str, pretrained: bool) -> nn.Module:
    try:
        import timm
    except ImportError as error:
        raise RuntimeError("distillation requires: uv pip install -e '.[distillation]'") from error
    return timm.create_model(architecture, pretrained=pretrained, num_classes=0)


class DistillationStudent(nn.Module):
    def __init__(
        self,
        architecture: str,
        teacher_dim: int,
        image_size: tuple[int, int],
        *,
        pretrained: bool,
        include_projector: bool,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.backbone = _create_backbone(architecture, pretrained)
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            sample_features = self.backbone(torch.zeros(2, 3, *image_size))
        self.backbone.train(was_training)
        if sample_features.ndim != 2 or sample_features.shape[0] != 2:
            raise ValueError(
                f"student backbone must return a [batch, features] tensor, got {tuple(sample_features.shape)}"
            )
        feature_dim = int(sample_features.shape[1])
        self.feature_dim = feature_dim
        self.classifier = nn.Linear(feature_dim, 1)
        self.projector = nn.Linear(feature_dim, teacher_dim) if include_projector else None

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.backbone(images)
        logits = self.classifier(features).squeeze(-1)
        projected = self.projector(features) if self.projector is not None else None
        return logits, projected


def compute_distillation_loss(
    student_logits: torch.Tensor,
    projected_features: torch.Tensor | None,
    teacher_logits: torch.Tensor,
    teacher_features: torch.Tensor,
    hard_labels: torch.Tensor,
    teacher_center: torch.Tensor,
    *,
    hard_weight: float,
    logit_weight: float,
    embedding_weight: float,
    temperature: float,
    hard_pos_weight: torch.Tensor | None = None,
    hard_label_fraction: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and greater than zero")
    if not all(math.isfinite(weight) for weight in (hard_weight, logit_weight, embedding_weight)):
        raise ValueError("loss weights must be finite")
    if min(hard_weight, logit_weight, embedding_weight) < 0:
        raise ValueError("loss weights cannot be negative")
    if hard_weight + logit_weight + embedding_weight == 0:
        raise ValueError("at least one distillation loss weight must be positive")

    total = student_logits.sum() * 0
    components: dict[str, float] = {}
    hard_mask = torch.isfinite(hard_labels)
    if hard_weight and hard_mask.any():
        hard_losses = F.binary_cross_entropy_with_logits(
            student_logits[hard_mask],
            hard_labels[hard_mask],
            pos_weight=hard_pos_weight,
            reduction="none",
        )
        if hard_label_fraction is None:
            hard_loss = hard_losses.mean()
        else:
            if not math.isfinite(hard_label_fraction) or not 0 < hard_label_fraction <= 1:
                raise ValueError("hard label fraction must be finite and in (0, 1]")
            hard_loss = hard_losses.sum() / (len(hard_labels) * hard_label_fraction)
        total = total + hard_weight * hard_loss
        components["hard"] = float(hard_loss.detach())
    if logit_weight:
        soft_targets = torch.sigmoid(teacher_logits / temperature)
        logit_loss = F.binary_cross_entropy_with_logits(
            student_logits / temperature, soft_targets
        ) * temperature**2
        total = total + logit_weight * logit_loss
        components["logit"] = float(logit_loss.detach())
    if embedding_weight:
        if projected_features is None:
            raise ValueError("embedding loss requires a student projector")
        centered_teacher = teacher_features - teacher_center
        embedding_loss = (1 - F.cosine_similarity(projected_features, centered_teacher, dim=-1)).mean()
        total = total + embedding_weight * embedding_loss
        components["embedding"] = float(embedding_loss.detach())
    return total, components


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _evaluate_student(model: DistillationStudent, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    logits = []
    labels = []
    with torch.no_grad():
        for images, batch_labels in loader:
            batch_logits, _ = model(images.to(device))
            logits.append(batch_logits.cpu())
            labels.append(batch_labels)
    all_logits = torch.cat(logits).numpy()
    all_labels = torch.cat(labels).numpy().astype(int)
    probabilities = 1 / (1 + np.exp(-all_logits))
    result = {
        "ap": float(average_precision_score(all_labels, probabilities)),
        "operating_point": select_f1_threshold(all_labels, probabilities),
    }
    return result


def _candidate_state_dict(model: DistillationStudent) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if not key.startswith("projector.")
    }


def export_student_onnx(checkpoint_path: str | Path, output_path: str | Path) -> Path:
    """Export an explicitly unapproved student candidate to ONNX."""
    checkpoint = load_student_candidate_checkpoint(checkpoint_path)
    model = DistillationStudent(
        checkpoint["architecture"],
        checkpoint["teacher_dim"],
        tuple(checkpoint["image_size_hw"]),
        pretrained=False,
        include_projector=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    class CandidateWrapper(nn.Module):
        def __init__(self, student: DistillationStudent) -> None:
            super().__init__()
            self.student = student

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            logits, _ = self.student(images)
            return logits

    candidate_model = CandidateWrapper(model)
    candidate_model.eval()
    height, width = checkpoint["image_size_hw"]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        candidate_model,
        torch.zeros(1, 3, height, width),
        output_path,
        input_names=["image"],
        output_names=["logit"],
        opset_version=18,
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}},
        dynamo=False,
    )
    import onnx

    onnx.checker.check_model(onnx.load(output_path))
    sidecar = {
        "schema_version": checkpoint["schema_version"],
        "artifact_role": STUDENT_ARTIFACT_ROLE,
        "deployment_approved": False,
        "candidate_sha256": sha256_file(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "onnx_sha256": sha256_file(output_path),
        "architecture": checkpoint["architecture"],
        "teacher_dim": checkpoint["teacher_dim"],
        "student_feature_dim": checkpoint["student_feature_dim"],
        "image_size_hw": checkpoint["image_size_hw"],
        "teacher_artifact_sha256": checkpoint["teacher_artifact_sha256"],
        "manifest_sha256": checkpoint["manifest_sha256"],
        "seed": checkpoint["seed"],
        "teacher_selection": checkpoint["teacher_selection"],
        "timm_version": checkpoint["timm_version"],
        "pretrained": checkpoint["pretrained"],
        "labels": checkpoint["labels"],
        "preprocessing": checkpoint["preprocessing"],
        "operating_point": checkpoint["validation_operating_point"],
        "validation_operating_point": checkpoint["validation_operating_point"],
        "training_config": checkpoint["training_config"],
    }
    output_path.with_suffix(output_path.suffix + ".json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_path


def load_student_candidate_sidecar(onnx_path: str | Path) -> dict:
    """Validate a candidate ONNX sidecar and its exact graph hash."""
    onnx_path = Path(onnx_path)
    sidecar_path = onnx_path.with_suffix(onnx_path.suffix + ".json")
    if not sidecar_path.is_file():
        raise ValueError(f"student candidate ONNX sidecar is missing: {sidecar_path}")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(f"invalid student candidate ONNX sidecar: {sidecar_path}") from error
    validate_student_candidate_metadata(sidecar, require_runtime_timm=False)
    if not _is_sha256(sidecar.get("candidate_sha256")):
        raise ValueError("student candidate ONNX sidecar requires candidate_sha256")
    if sidecar.get("checkpoint_sha256") != sidecar["candidate_sha256"]:
        raise ValueError("student candidate ONNX sidecar checkpoint hash mismatch")
    actual_onnx_hash = sha256_file(onnx_path)
    if sidecar.get("onnx_sha256") != actual_onnx_hash:
        raise ValueError("student candidate ONNX hash mismatch")
    return sidecar


class StudentScoringDataset(Dataset):
    def __init__(self, paths: list[str], image_size: tuple[int, int]) -> None:
        self.paths = paths
        self.transform = build_student_transform(image_size, augment=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def _student_manifest_paths(manifest_path: str | Path, split: str | None) -> list[str]:
    records = load_manifest(manifest_path)
    all_paths = [record.get("image") for record in records]
    if any(not isinstance(path, str) or not path.strip() for path in all_paths):
        raise ValueError("student scoring manifest requires non-empty image paths")
    if len(all_paths) != len(set(all_paths)):
        raise ValueError("student scoring manifest contains duplicate image paths")
    paths = [
        str(record["image"])
        for record in records
        if split is None or record.get("split") == split
    ]
    if not paths:
        raise ValueError("student scoring selected zero manifest rows")
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise ValueError(f"student scoring manifest has {len(missing)} missing images: {missing[:3]}")
    return paths


def _candidate_model(checkpoint: dict, device: torch.device) -> DistillationStudent:
    model = DistillationStudent(
        checkpoint["architecture"],
        checkpoint["teacher_dim"],
        tuple(checkpoint["image_size_hw"]),
        pretrained=False,
        include_projector=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def score_student_candidate(
    candidate_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    candidate_format: str,
    split: str | None = None,
    batch_size: int = 32,
    device_name: str = "auto",
) -> dict:
    """Score manifest images with a checkpoint or hash-bound candidate ONNX graph."""
    if batch_size < 1:
        raise ValueError("student scoring batch size must be positive")
    candidate_path = Path(candidate_path)
    paths = _student_manifest_paths(manifest_path, split)

    if candidate_format == "checkpoint":
        metadata = load_student_candidate_checkpoint(candidate_path)
        device = _resolve_device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is not available")
        model = _candidate_model(metadata, device)
        loader = DataLoader(
            StudentScoringDataset(paths, tuple(metadata["image_size_hw"])),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        batches = []
        with torch.no_grad():
            for images in loader:
                batch_logits, _ = model(images.to(device))
                batches.append(batch_logits.detach().cpu().numpy())
        logits = np.concatenate(batches).astype(np.float32, copy=False)
        candidate_sha256 = sha256_file(candidate_path)
        artifact_sha256 = candidate_sha256
        runtime = {
            "backend": "pytorch",
            "device": str(device),
            "torch_version": torch.__version__,
            "timm_version": _package_version("timm"),
        }
        onnx_sha256 = None
    elif candidate_format == "onnx":
        metadata = load_student_candidate_sidecar(candidate_path)
        if device_name == "mps":
            raise ValueError("ONNX Runtime student scoring does not support the mps device")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("ONNX scoring requires: uv pip install -e '.[inference]'") from error
        available = ort.get_available_providers()
        if device_name == "cuda":
            if "CUDAExecutionProvider" not in available:
                raise ValueError("CUDAExecutionProvider was requested but is not available")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device_name in {"auto", "cpu"}:
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device_name == "auto" and "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
        else:
            raise ValueError(f"unsupported ONNX Runtime device: {device_name}")
        session = ort.InferenceSession(str(candidate_path), providers=providers)
        if [value.name for value in session.get_inputs()] != ["image"]:
            raise ValueError("student candidate ONNX requires one input named image")
        if [value.name for value in session.get_outputs()] != ["logit"]:
            raise ValueError("student candidate ONNX requires one output named logit")
        loader = DataLoader(
            StudentScoringDataset(paths, tuple(metadata["image_size_hw"])),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        batches = [
            np.asarray(session.run(["logit"], {"image": images.numpy()})[0]).reshape(-1)
            for images in loader
        ]
        logits = np.concatenate(batches).astype(np.float32, copy=False)
        candidate_sha256 = metadata["candidate_sha256"]
        artifact_sha256 = sha256_file(candidate_path)
        onnx_sha256 = artifact_sha256
        runtime = {
            "backend": "onnxruntime",
            "device": device_name,
            "providers": session.get_providers(),
            "onnxruntime_version": ort.__version__,
        }
    else:
        raise ValueError(f"unsupported student candidate format: {candidate_format}")

    if logits.ndim != 1 or len(logits) != len(paths) or not np.isfinite(logits).all():
        raise ValueError("student candidate must output one finite raw logit per image")
    probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
    ordered_paths_sha256 = sha256_ordered_paths(paths)
    manifest_sha256 = sha256_file(manifest_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": np.asarray(STUDENT_SCORE_SCHEMA),
        "artifact_role": np.asarray("candidate_score"),
        "deployment_approved": np.asarray(False),
        "paths": np.asarray(paths),
        "image_sha256": np.asarray([sha256_file(path) for path in paths]),
        "ordered_paths_sha256": np.asarray(ordered_paths_sha256),
        "universe_sha256": np.asarray(ordered_paths_sha256),
        "logits": logits,
        "probs": probabilities,
        "candidate_sha256": np.asarray(candidate_sha256),
        "candidate_artifact_sha256": np.asarray(artifact_sha256),
        "classifier_sha256": np.asarray(candidate_sha256),
        "candidate_format": np.asarray(candidate_format),
        "manifest_sha256": np.asarray(manifest_sha256),
        "source_manifest_sha256": np.asarray(metadata["manifest_sha256"]),
        "teacher_artifact_sha256": np.asarray(metadata["teacher_artifact_sha256"]),
        "split": np.asarray(split or ""),
        "image_size_hw": np.asarray(metadata["image_size_hw"], dtype=np.int64),
        "preprocessing": np.asarray(json.dumps(metadata["preprocessing"], sort_keys=True)),
        "runtime": np.asarray(json.dumps(runtime, sort_keys=True)),
    }
    if onnx_sha256 is not None:
        payload["onnx_sha256"] = np.asarray(onnx_sha256)
    np.savez(output_path, **payload)
    return {
        "rows": len(paths),
        "output": str(output_path),
        "candidate_sha256": candidate_sha256,
        "manifest_sha256": manifest_sha256,
        "ordered_paths_sha256": ordered_paths_sha256,
        "runtime": runtime,
    }


def train_distillation_student(
    teacher_artifact_path: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    architecture: str,
    image_size: tuple[int, int],
    train_split: str = "train",
    validation_split: str = "validation",
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    hard_weight: float = 1.0,
    logit_weight: float = 1.0,
    embedding_weight: float = 0.25,
    temperature: float = 2.0,
    balanced_hard: bool = False,
    seed: int = 42,
    patience: int = 5,
    device_name: str = "auto",
    pretrained: bool = True,
    augment: bool = True,
    max_teacher_rows: int | None = None,
    selection_seed: int = 42,
) -> dict:
    numeric_values = (
        learning_rate,
        weight_decay,
        hard_weight,
        logit_weight,
        embedding_weight,
        temperature,
    )
    if not all(math.isfinite(value) for value in numeric_values):
        raise ValueError("training hyperparameters must be finite")
    if epochs < 1 or batch_size < 2 or patience < 1:
        raise ValueError("epochs and patience must be positive and batch size must be at least two")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning rate must be positive and weight decay cannot be negative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    artifact = load_teacher_artifact(teacher_artifact_path, required_split=train_split)
    records = load_manifest(manifest_path)
    manifest_digest = sha256_file(manifest_path)
    if artifact["metadata"].get("split_manifest_sha256") != manifest_digest:
        raise ValueError("teacher artifact and hard-label manifest are not the same split artifact")
    train_records = [record for record in records if record.get("split") == train_split]
    hard_records = [record for record in train_records if record.get("label") in {"yes", "no"}]
    validation_universe_records = [
        record for record in records if record.get("split") == validation_split
    ]
    validation_records = [
        record
        for record in validation_universe_records
        if record.get("label") in {"yes", "no"}
    ]
    if not validation_records:
        raise ValueError(f"manifest has no validation rows for split={validation_split}")
    if any(
        record.get("label") not in {None, "", "yes", "no"} for record in train_records
    ):
        raise ValueError("train rows may be unlabeled or use explicit yes/no labels")
    if any(
        record.get("label") not in {None, "", "yes", "no"}
        for record in validation_universe_records
    ):
        raise ValueError("validation rows may be unlabeled or use explicit yes/no labels")
    for record in hard_records + validation_records:
        if not Path(record["image"]).is_file():
            raise ValueError(f"missing image: {record['image']}")
    hard_labels = {
        str(record["image"]): 1.0 if record["label"] == "yes" else 0.0
        for record in hard_records
    }
    artifact_hard = [hard_labels[path] for path in artifact["paths"] if path in hard_labels]
    missing_hard_paths = sorted(set(hard_labels) - set(artifact["paths"].tolist()))
    if missing_hard_paths:
        raise ValueError(
            f"{len(missing_hard_paths)} labeled train images are missing from the teacher artifact: "
            f"{missing_hard_paths[:3]}"
        )
    if hard_weight and not artifact_hard:
        raise ValueError("hard loss requires labeled rows present in the teacher artifact")
    if set(record["label"] for record in validation_records) != {"yes", "no"}:
        raise ValueError("validation split requires both yes and no labels")
    strata_key = artifact["metadata"]["strata_key"]
    validation_strata = {
        infer_strata_value(record, strata_key) for record in validation_universe_records
    }
    if "unknown" in validation_strata:
        raise ValueError(f"cannot infer {strata_key} for every validation row")
    artifact_strata = set(artifact["strata"].tolist())
    train_strata = {infer_strata_value(record, strata_key) for record in train_records}
    if "unknown" in train_strata or not artifact_strata.issubset(train_strata):
        raise ValueError("teacher artifact strata do not match manifest train strata")
    overlap = sorted(validation_strata & artifact_strata)
    if overlap:
        raise ValueError(f"teacher train artifact overlaps validation strata: {overlap}")
    if len(artifact["paths"]) < 2:
        raise ValueError("student training requires at least two teacher rows")
    if max_teacher_rows is None:
        selection = {
            "mode": "all",
            "source_rows": len(artifact["paths"]),
            "selected_rows": len(artifact["paths"]),
            "selected_paths_sha256": sha256_ordered_paths(artifact["paths"]),
        }
    else:
        artifact, selection = subsample_teacher_artifact(
            artifact, hard_labels, max_teacher_rows, seed=selection_seed
        )
        artifact_hard = [hard_labels[path] for path in artifact["paths"] if path in hard_labels]
    validate_teacher_images(artifact)

    device = _resolve_device(device_name)
    include_projector = embedding_weight > 0
    model = DistillationStudent(
        architecture,
        artifact["metadata"]["teacher_dim"],
        image_size,
        pretrained=pretrained,
        include_projector=include_projector,
    ).to(device)
    train_dataset = DistillationDataset(artifact, hard_labels, image_size, augment)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=NoSingletonBatchSampler(train_dataset, batch_size, seed),
        num_workers=0,
    )
    validation_loader = DataLoader(
        ValidationDataset(validation_records, image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), learning_rate, weight_decay=weight_decay
    )
    teacher_center = torch.from_numpy(artifact["features"].mean(axis=0)).float().to(device)
    hard_pos_weight = None
    hard_label_fraction = len(artifact_hard) / len(artifact["paths"])
    if balanced_hard:
        positives = sum(artifact_hard)
        negatives = len(artifact_hard) - positives
        if positives == 0 or negatives == 0:
            raise ValueError("balanced hard loss requires positive and negative labels")
        hard_pos_weight = torch.tensor(negatives / positives, device=device)

    best_state = copy.deepcopy(model.state_dict())
    best_metrics = None
    best_ap = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        component_sums: dict[str, float] = {}
        component_counts: dict[str, int] = {}
        samples = 0
        for images, teacher_features, teacher_logits, batch_hard_labels in train_loader:
            images = images.to(device)
            teacher_features = teacher_features.to(device)
            teacher_logits = teacher_logits.to(device)
            batch_hard_labels = batch_hard_labels.to(device)
            student_logits, projected_features = model(images)
            loss, components = compute_distillation_loss(
                student_logits,
                projected_features,
                teacher_logits,
                teacher_features,
                batch_hard_labels,
                teacher_center,
                hard_weight=hard_weight,
                logit_weight=logit_weight,
                embedding_weight=embedding_weight,
                temperature=temperature,
                hard_pos_weight=hard_pos_weight,
                hard_label_fraction=hard_label_fraction,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_samples = images.shape[0]
            epoch_loss += float(loss.detach()) * batch_samples
            samples += batch_samples
            for name, value in components.items():
                component_count = batch_samples
                component_sums[name] = component_sums.get(name, 0.0) + value * component_count
                component_counts[name] = component_counts.get(name, 0) + component_count
        metrics = _evaluate_student(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch,
                "loss": epoch_loss / samples,
                "components": {
                    name: value / component_counts[name] for name, value in component_sums.items()
                },
                "validation": metrics,
            }
        )
        if metrics["ap"] > best_ap:
            best_ap = metrics["ap"]
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break
    model.load_state_dict(best_state)
    assert best_metrics is not None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_checkpoint = output_dir / "student_training.pt"
    candidate_checkpoint = output_dir / "student_candidate.pt"
    common = {
        "schema_version": STUDENT_CHECKPOINT_SCHEMA,
        "architecture": architecture,
        "teacher_dim": artifact["metadata"]["teacher_dim"],
        "student_feature_dim": model.feature_dim,
        "image_size_hw": tuple(image_size),
        "teacher_artifact_sha256": sha256_file(teacher_artifact_path),
        "manifest_sha256": manifest_digest,
        "seed": seed,
        "teacher_selection": selection,
        "timm_version": _package_version("timm"),
        "pretrained": pretrained,
        "labels": {"negative": "no", "positive": "yes"},
        "preprocessing": STUDENT_PREPROCESSING,
        "validation_operating_point": best_metrics["operating_point"],
        "training_config": {
            "epochs_requested": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "hard_weight": hard_weight,
            "logit_weight": logit_weight,
            "embedding_weight": embedding_weight,
            "temperature": temperature,
            "balanced_hard": balanced_hard,
            "patience": patience,
            "augment": augment,
            "max_teacher_rows": max_teacher_rows,
            "selection_seed": selection_seed,
        },
    }
    training_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            **common,
            "state_dict": training_state,
            "teacher_center": teacher_center.detach().cpu(),
        },
        training_checkpoint,
    )
    torch.save(
        {
            **common,
            "artifact_role": STUDENT_ARTIFACT_ROLE,
            "deployment_approved": False,
            "state_dict": _candidate_state_dict(model),
        },
        candidate_checkpoint,
    )
    training_checkpoint_sha256 = sha256_file(training_checkpoint)
    candidate_checkpoint_sha256 = sha256_file(candidate_checkpoint)
    summary = {
        **common,
        "device": str(device),
        "train_rows": len(artifact["paths"]),
        "hard_label_rows": len(artifact_hard),
        "validation_rows": len(validation_records),
        "best_epoch": best_epoch,
        "best_validation": best_metrics,
        "loss_weights": {
            "hard": hard_weight,
            "logit": logit_weight,
            "embedding": embedding_weight,
            "temperature": temperature,
        },
        "training_checkpoint": str(training_checkpoint),
        "training_checkpoint_sha256": training_checkpoint_sha256,
        "candidate_checkpoint": str(candidate_checkpoint),
        "candidate_checkpoint_sha256": candidate_checkpoint_sha256,
        "projector_in_candidate": False,
        "history": history,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
