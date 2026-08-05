#!/usr/bin/env python3
"""Prepare a path-free float32 NHWC input pack for the RK3588 RKNN runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

SCHEMA_VERSION = 1
PLAN_ROLE = "hardware_validation_plan"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")

_PLAN_FIELDS = {
    "schema_version",
    "artifact_role",
    "deployment_approved",
    "plan_id",
    "candidate",
    "selection",
    "runtime",
    "source_threshold",
    "acceptance_gates",
    "rows",
}
_CANDIDATE_FIELDS = {
    "candidate_sha256",
    "onnx_sha256",
    "source_manifest_sha256",
    "teacher_artifact_sha256",
}
_SELECTION_FIELDS = {
    "score_artifact_sha256",
    "manifest_sha256",
    "split",
    "ordered_paths_sha256",
    "row_count",
}
_RUNTIME_FIELDS = {"runtime_artifact_sha256", "target", "runtime_name", "runtime_version"}
_GATE_FIELDS = {
    "min_average_precision",
    "max_mean_absolute_probability_error",
    "max_latency_p95_ms",
}
_ROW_FIELDS = {"index", "image_sha256", "label", "reference_logit"}

SUPPORTED_PREPROCESSING = {
    "resize": "letterbox",
    "letterbox_fill_rgb": [114, 114, 114],
    "interpolation": "bilinear",
    "input_range": [0.0, 1.0],
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "channel_order": "RGB",
}

PACK_MAGIC = b"RKNNIN01"


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _strict_json(text: str, description: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid {description}: {error}") from error


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _ordered_paths_sha256(paths: list[str]) -> str:
    return hashlib.sha256(json.dumps(paths, separators=(",", ":")).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_number(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


def _require_number(value: Any, field: str, *, minimum: float, maximum: float | None = None) -> float:
    if not _is_number(value) or value < minimum or (maximum is not None and value > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{field} must be a finite number in {bound}")
    return float(value)


def _require_positive(value: Any, field: str) -> float:
    number = _require_number(value, field, minimum=0.0)
    if number <= 0:
        raise ValueError(f"{field} must be positive and finite")
    return number


def _require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _require_identifier(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or not _IDENTIFIER_RE.fullmatch(value)
        or ".." in value
        or value != value.strip()
    ):
        raise ValueError(
            f"{field} must be a non-path ASCII identifier using letters, numbers, '.', '_', '+', or '-'"
        )
    return value


def _require_exact_fields(value: Any, fields: set[str], description: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        actual = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ValueError(f"{description} fields must be exactly {sorted(fields)}; got {actual}")
    return value


def validate_plan(plan: Any) -> dict:
    plan = _require_exact_fields(plan, _PLAN_FIELDS, "hardware plan")
    if plan["schema_version"] != SCHEMA_VERSION or type(plan["schema_version"]) is not int:
        raise ValueError("unsupported hardware plan schema")
    if plan["artifact_role"] != PLAN_ROLE:
        raise ValueError("hardware plan artifact_role mismatch")
    if plan["deployment_approved"] is not False:
        raise ValueError("hardware plan must set deployment_approved=false")
    _require_sha256(plan["plan_id"], "plan_id")
    candidate = _require_exact_fields(plan["candidate"], _CANDIDATE_FIELDS, "candidate identity")
    for field in _CANDIDATE_FIELDS:
        _require_sha256(candidate[field], f"candidate.{field}")
    selection = _require_exact_fields(plan["selection"], _SELECTION_FIELDS, "selection identity")
    _require_sha256(selection["score_artifact_sha256"], "selection.score_artifact_sha256")
    _require_sha256(selection["manifest_sha256"], "selection.manifest_sha256")
    _require_sha256(selection["ordered_paths_sha256"], "selection.ordered_paths_sha256")
    _require_identifier(selection["split"], "selection.split")
    if type(selection["row_count"]) is not int or selection["row_count"] < 1:
        raise ValueError("selection.row_count must be a positive integer")
    runtime = _require_exact_fields(plan["runtime"], _RUNTIME_FIELDS, "runtime identity")
    _require_sha256(runtime["runtime_artifact_sha256"], "runtime.runtime_artifact_sha256")
    for field in ("target", "runtime_name", "runtime_version"):
        _require_identifier(runtime[field], f"runtime.{field}")
    _require_number(plan["source_threshold"], "source_threshold", minimum=0.0, maximum=1.0)
    gates = _require_exact_fields(plan["acceptance_gates"], _GATE_FIELDS, "acceptance gates")
    minimum_ap = _require_positive(gates["min_average_precision"], "min_average_precision")
    if minimum_ap > 1:
        raise ValueError("min_average_precision must not exceed 1")
    _require_number(
        gates["max_mean_absolute_probability_error"],
        "max_mean_absolute_probability_error",
        minimum=0.0,
        maximum=1.0,
    )
    _require_positive(gates["max_latency_p95_ms"], "max_latency_p95_ms")
    rows = plan["rows"]
    if not isinstance(rows, list) or len(rows) != selection["row_count"]:
        raise ValueError("hardware plan rows must match selection.row_count")
    labels: set[int] = set()
    for expected_index, row in enumerate(rows):
        row = _require_exact_fields(row, _ROW_FIELDS, "hardware plan row")
        if type(row["index"]) is not int or row["index"] != expected_index:
            raise ValueError("hardware plan row indices must be sequential")
        _require_sha256(row["image_sha256"], "row.image_sha256")
        if type(row["label"]) is not int or row["label"] not in {0, 1}:
            raise ValueError("hardware plan labels must be integer 0 or 1")
        labels.add(row["label"])
        if not _is_number(row["reference_logit"]):
            raise ValueError("hardware plan reference logits must be finite numbers")
    if labels != {0, 1}:
        raise ValueError("hardware plan requires both binary labels")
    without_id = {key: value for key, value in plan.items() if key != "plan_id"}
    if plan["plan_id"] != _sha256_json(without_id):
        raise ValueError("hardware plan_id does not match canonical plan contents")
    return plan


def load_plan(path: str | Path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError("hardware plan is not readable") from error
    return validate_plan(_strict_json(text, "hardware plan JSON"))


def load_manifest(path: str | Path) -> list[dict]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError("manifest is not readable") from error
    if not lines:
        raise ValueError("manifest is empty")
    records: list[dict] = []
    for index, line in enumerate(lines):
        if not line.strip():
            raise ValueError(f"manifest line {index + 1} is empty")
        record = _strict_json(line, f"manifest line {index + 1}")
        if not isinstance(record, dict):
            raise ValueError(f"manifest line {index + 1} must be a JSON object")
        records.append(record)
    return records


def load_candidate_sidecar(path: str | Path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError("candidate sidecar is not readable") from error
    sidecar = _strict_json(text, "candidate sidecar JSON")
    if not isinstance(sidecar, dict):
        raise ValueError("candidate sidecar must be a JSON object")
    if sidecar.get("artifact_role") != "candidate":
        raise ValueError("candidate sidecar artifact_role must be candidate")
    if sidecar.get("deployment_approved") is not False:
        raise ValueError("candidate sidecar must set deployment_approved=false")
    image_size = sidecar.get("image_size_hw")
    if (
        not isinstance(image_size, (list, tuple))
        or len(image_size) != 2
        or any(type(value) is not int or value < 1 for value in image_size)
    ):
        raise ValueError("candidate sidecar requires positive image_size_hw values")
    preprocessing = sidecar.get("preprocessing")
    if preprocessing != SUPPORTED_PREPROCESSING:
        raise ValueError(
            "candidate sidecar preprocessing must be static RGB bilinear letterbox "
            f"with ImageNet normalization; got {preprocessing!r}"
        )
    for field in ("candidate_sha256", "onnx_sha256", "manifest_sha256", "teacher_artifact_sha256"):
        _require_sha256(sidecar.get(field), f"sidecar.{field}")
    return sidecar


def letterbox_rgb(image: Image.Image, width: int, height: int) -> Image.Image:
    """Match student Letterbox: bilinear thumbnail + centered paste on RGB(114,114,114)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    canvas_image = image.copy()
    canvas_image.thumbnail((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (114, 114, 114))
    canvas.paste(
        canvas_image,
        ((width - canvas_image.width) // 2, (height - canvas_image.height) // 2),
    )
    return canvas


def preprocess_nhwc(image: Image.Image, height: int, width: int) -> list[float]:
    letterboxed = letterbox_rgb(image, width, height)
    mean = SUPPORTED_PREPROCESSING["normalization_mean"]
    std = SUPPORTED_PREPROCESSING["normalization_std"]
    pixels = letterboxed.load()
    out: list[float] = []
    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y]
            rf = (r / 255.0 - mean[0]) / std[0]
            gf = (g / 255.0 - mean[1]) / std[1]
            bf = (b / 255.0 - mean[2]) / std[2]
            out.extend((rf, gf, bf))
    return out


def _atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_text(path: str | Path, text: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_input_pack(path: str | Path, *, n_rows: int, height: int, width: int, data: list[float]) -> None:
    channels = 3
    expected = n_rows * height * width * channels
    if len(data) != expected:
        raise ValueError("input pack float count does not match NHWC dimensions")
    header = PACK_MAGIC + struct.pack(
        "<QQQQ",
        n_rows,
        height,
        width,
        channels,
    )
    payload = header + struct.pack(f"<{expected}f", *data)
    _atomic_write_bytes(path, payload)


def prepare_inputs(
    *,
    plan_path: str | Path,
    manifest_path: str | Path,
    candidate_sidecar_path: str | Path,
    output_pack: str | Path,
    output_rows: str | Path,
) -> dict:
    plan = load_plan(plan_path)
    sidecar = load_candidate_sidecar(candidate_sidecar_path)
    height, width = int(sidecar["image_size_hw"][0]), int(sidecar["image_size_hw"][1])

    if plan["candidate"]["candidate_sha256"] != sidecar["candidate_sha256"]:
        raise ValueError("plan candidate_sha256 does not match sidecar")
    if plan["candidate"]["onnx_sha256"] != sidecar["onnx_sha256"]:
        raise ValueError("plan onnx_sha256 does not match sidecar")
    if plan["candidate"]["source_manifest_sha256"] != sidecar["manifest_sha256"]:
        raise ValueError("plan source_manifest_sha256 does not match sidecar")
    if plan["candidate"]["teacher_artifact_sha256"] != sidecar["teacher_artifact_sha256"]:
        raise ValueError("plan teacher_artifact_sha256 does not match sidecar")

    manifest_sha = file_sha256(manifest_path)
    if plan["selection"]["manifest_sha256"] != manifest_sha:
        raise ValueError("plan selection.manifest_sha256 does not match current manifest file")

    records = load_manifest(manifest_path)
    split = plan["selection"]["split"]
    selected = [record for record in records if record.get("split") == split]
    if len(selected) != plan["selection"]["row_count"]:
        raise ValueError("selected manifest split row count does not match plan")
    selected_paths = []
    for record in selected:
        image = record.get("image")
        if not isinstance(image, str) or not image.strip():
            raise ValueError("manifest selected rows require non-empty image paths")
        selected_paths.append(image)
    if len(selected_paths) != len(set(selected_paths)):
        raise ValueError("manifest selected image paths must be unique")
    ordered = _ordered_paths_sha256(selected_paths)
    if ordered != plan["selection"]["ordered_paths_sha256"]:
        raise ValueError("selected manifest path order does not match plan ordered_paths_sha256")

    missing = [path for path in selected_paths if not Path(path).is_file()]
    if missing:
        raise ValueError(f"selected manifest has {len(missing)} missing images")

    floats: list[float] = []
    path_free_rows: list[dict[str, Any]] = []
    for index, (path, plan_row) in enumerate(zip(selected_paths, plan["rows"])):
        digest = file_sha256(path)
        if digest != plan_row["image_sha256"]:
            raise ValueError(f"image hash mismatch at index {index}")
        if plan_row["index"] != index:
            raise ValueError("plan row index mismatch")
        with Image.open(path) as image:
            floats.extend(preprocess_nhwc(image, height, width))
        path_free_rows.append({"index": index, "image_sha256": digest})

    write_input_pack(output_pack, n_rows=len(path_free_rows), height=height, width=width, data=floats)
    rows_tsv = "index\timage_sha256\n" + "".join(
        f"{row['index']}\t{row['image_sha256']}\n" for row in path_free_rows
    )
    _atomic_write_text(output_rows, rows_tsv)
    return {
        "n_rows": len(path_free_rows),
        "height": height,
        "width": width,
        "channels": 3,
        "output_pack": str(output_pack),
        "output_rows": str(output_rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a canonical float32 NHWC input pack and path-free rows TSV "
        "from a hardware validation plan, manifest, and candidate sidecar."
    )
    parser.add_argument("--plan", required=True, help="hardware_validation_plan JSON")
    parser.add_argument("--manifest", required=True, help="image manifest JSONL used by the plan")
    parser.add_argument(
        "--candidate-sidecar",
        required=True,
        help="student candidate ONNX sidecar JSON (*.onnx.json)",
    )
    parser.add_argument("--output-pack", required=True, help="output binary float32 NHWC pack path")
    parser.add_argument(
        "--output-rows",
        required=True,
        help="output path-free rows TSV (index + image_sha256 only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = prepare_inputs(
            plan_path=args.plan,
            manifest_path=args.manifest,
            candidate_sidecar_path=args.candidate_sidecar,
            output_pack=args.output_pack,
            output_rows=args.output_rows,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
