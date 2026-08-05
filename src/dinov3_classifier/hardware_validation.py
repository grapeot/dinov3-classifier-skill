"""Target-neutral hardware validation plans and observation evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .data import file_sha256, load_manifest
from .training import evaluate_proba, select_f1_threshold, threshold_metrics


SCHEMA_VERSION = 1
PLAN_ROLE = "hardware_validation_plan"
RESULT_ROLE = "hardware_validation_result"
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
_RUN_FIELDS = {
    "record_type",
    "schema_version",
    "plan_id",
    "runtime_artifact_sha256",
    "target",
    "runtime_name",
    "runtime_version",
}
_OBSERVATION_FIELDS = {"record_type", "index", "image_sha256", "logit", "inference_ms"}
_SCORE_FIELDS = {
    "schema_version",
    "artifact_role",
    "deployment_approved",
    "paths",
    "image_sha256",
    "ordered_paths_sha256",
    "universe_sha256",
    "logits",
    "probs",
    "candidate_sha256",
    "candidate_artifact_sha256",
    "classifier_sha256",
    "candidate_format",
    "manifest_sha256",
    "source_manifest_sha256",
    "teacher_artifact_sha256",
    "split",
    "image_size_hw",
    "preprocessing",
    "runtime",
    "onnx_sha256",
}


def load_student_candidate_sidecar(onnx_path: str | Path) -> dict:
    """Call the existing candidate sidecar loader without adding a runtime dependency."""
    from .distillation import load_student_candidate_sidecar as load_sidecar

    return load_sidecar(onnx_path)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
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


def _np_scalar(artifact: Any, field: str) -> Any:
    value = np.asarray(artifact[field])
    if value.shape != ():
        raise ValueError(f"score artifact {field} must be a scalar")
    return value.item()


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    result = np.empty_like(logits)
    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponential = np.exp(logits[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _atomic_write_json(path: str | Path, payload: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _load_current_onnx_scores(
    scores_path: str | Path,
    *,
    onnx_path: str | Path,
    manifest_path: str | Path,
    split: str,
    selected_paths: list[str],
    sidecar: dict,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    try:
        scores = np.load(scores_path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError("scores must be a readable current score-student NPZ") from error
    with scores:
        if set(scores.files) != _SCORE_FIELDS:
            raise ValueError("scores must use the exact current score-student ONNX schema")
        score_schema = _np_scalar(scores, "schema_version")
        if type(score_schema) is not int or score_schema != 1:
            raise ValueError("unsupported score-student schema")
        if _np_scalar(scores, "artifact_role") != "candidate_score":
            raise ValueError("scores must have artifact_role candidate_score")
        if _np_scalar(scores, "deployment_approved") is not False:
            raise ValueError("scores must set deployment_approved=false")
        if _np_scalar(scores, "candidate_format") != "onnx":
            raise ValueError("scores must come from score-student --onnx")

        paths_array = np.asarray(scores["paths"])
        hashes_array = np.asarray(scores["image_sha256"])
        raw_logits = np.asarray(scores["logits"])
        raw_probabilities = np.asarray(scores["probs"])
        if raw_logits.dtype.kind not in "fiu" or raw_probabilities.dtype.kind not in "fiu":
            raise ValueError("score logits and probabilities must be numeric arrays, not bool")
        logits = raw_logits.astype(np.float64, copy=False)
        probabilities = raw_probabilities.astype(np.float64, copy=False)
        if any(value.ndim != 1 for value in (paths_array, hashes_array, logits, probabilities)):
            raise ValueError("score paths, hashes, logits, and probabilities must be one-dimensional")
        paths = [str(value) for value in paths_array.tolist()]
        image_hashes = [str(value) for value in hashes_array.tolist()]
        count = len(selected_paths)
        if not all(len(value) == count for value in (paths, image_hashes, logits, probabilities)):
            raise ValueError("score paths, hashes, logits, and probabilities must be aligned")
        if paths != selected_paths:
            raise ValueError("score paths do not exactly match selected manifest path order")
        if len(paths) != len(set(paths)):
            raise ValueError("score paths must be unique")
        if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
            raise ValueError("score logits and probabilities must be finite")
        if not np.allclose(probabilities, _sigmoid(logits), rtol=1e-6, atol=1e-7):
            raise ValueError("score probabilities must equal sigmoid(logits)")

        onnx_sha256 = file_sha256(onnx_path)
        manifest_sha256 = file_sha256(manifest_path)
        ordered_sha256 = _ordered_paths_sha256(paths)
        scalar_expectations = {
            "ordered_paths_sha256": ordered_sha256,
            "universe_sha256": ordered_sha256,
            "candidate_sha256": sidecar["candidate_sha256"],
            "candidate_artifact_sha256": onnx_sha256,
            "classifier_sha256": sidecar["candidate_sha256"],
            "onnx_sha256": onnx_sha256,
            "manifest_sha256": manifest_sha256,
            "source_manifest_sha256": sidecar["manifest_sha256"],
            "teacher_artifact_sha256": sidecar["teacher_artifact_sha256"],
            "split": split,
        }
        for field, expected in scalar_expectations.items():
            if _np_scalar(scores, field) != expected:
                raise ValueError(f"score artifact {field} provenance mismatch")
        if np.asarray(scores["image_size_hw"]).tolist() != list(sidecar["image_size_hw"]):
            raise ValueError("score artifact image-size provenance mismatch")
        try:
            preprocessing = _strict_json(_np_scalar(scores, "preprocessing"), "score preprocessing")
            runtime = _strict_json(_np_scalar(scores, "runtime"), "score runtime")
        except TypeError as error:
            raise ValueError("score preprocessing and runtime must be JSON strings") from error
        if preprocessing != sidecar["preprocessing"]:
            raise ValueError("score artifact preprocessing provenance mismatch")
        if not isinstance(runtime, dict) or runtime.get("backend") != "onnxruntime":
            raise ValueError("scores must record the ONNX Runtime backend")
        for field, value in zip(("image_sha256",), (image_hashes,)):
            for digest in value:
                _require_sha256(digest, f"score {field}")
        current_hashes = [file_sha256(path) for path in paths]
        if image_hashes != current_hashes:
            raise ValueError("score image hashes do not match current image contents")
        return logits.copy(), probabilities.copy(), image_hashes


def create_hardware_plan(
    *,
    candidate_onnx: str | Path,
    scores: str | Path,
    manifest: str | Path,
    split: str,
    runtime_artifact: str | Path,
    target: str,
    runtime_name: str,
    runtime_version: str,
    min_average_precision: float,
    max_mean_absolute_probability_error: float,
    max_latency_p95_ms: float,
    output: str | Path,
) -> dict:
    """Validate private inputs and write a deterministic path-free hardware plan."""
    split = _require_identifier(split, "split")
    target = _require_identifier(target, "target")
    runtime_name = _require_identifier(runtime_name, "runtime_name")
    runtime_version = _require_identifier(runtime_version, "runtime_version")
    min_average_precision = _require_positive(min_average_precision, "min_average_precision")
    if min_average_precision > 1:
        raise ValueError("min_average_precision must not exceed 1")
    max_mean_absolute_probability_error = _require_number(
        max_mean_absolute_probability_error,
        "max_mean_absolute_probability_error",
        minimum=0.0,
        maximum=1.0,
    )
    max_latency_p95_ms = _require_positive(max_latency_p95_ms, "max_latency_p95_ms")

    candidate_path = Path(candidate_onnx)
    runtime_path = Path(runtime_artifact)
    if not candidate_path.is_file():
        raise ValueError("candidate ONNX must be an existing file")
    if not runtime_path.is_file():
        raise ValueError("runtime artifact must be an existing file")
    sidecar = load_student_candidate_sidecar(candidate_path)
    source_threshold = _require_number(
        sidecar["validation_operating_point"]["threshold"],
        "candidate source threshold",
        minimum=0.0,
        maximum=1.0,
    )

    records = load_manifest(manifest)
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("manifest rows must be JSON objects")
    all_paths = [record.get("image") for record in records]
    if any(not isinstance(path, str) or not path.strip() for path in all_paths):
        raise ValueError("manifest requires non-empty image paths")
    if len(all_paths) != len(set(all_paths)):
        raise ValueError("manifest image paths must be unique")
    selected = [record for record in records if record.get("split") == split]
    if not selected:
        raise ValueError("selected manifest split contains no rows")
    if any(record.get("label") not in {"yes", "no"} for record in selected):
        raise ValueError("selected manifest rows require explicit yes/no labels")
    labels = np.asarray([1 if record["label"] == "yes" else 0 for record in selected], dtype=np.int64)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("selected manifest split requires both binary labels")
    selected_paths = [str(record["image"]) for record in selected]
    missing = [path for path in selected_paths if not Path(path).is_file()]
    if missing:
        raise ValueError(f"selected manifest has {len(missing)} missing images")

    logits, _, image_hashes = _load_current_onnx_scores(
        scores,
        onnx_path=candidate_path,
        manifest_path=manifest,
        split=split,
        selected_paths=selected_paths,
        sidecar=sidecar,
    )
    plan_without_id = {
        "schema_version": SCHEMA_VERSION,
        "artifact_role": PLAN_ROLE,
        "deployment_approved": False,
        "candidate": {
            "candidate_sha256": sidecar["candidate_sha256"],
            "onnx_sha256": file_sha256(candidate_path),
            "source_manifest_sha256": sidecar["manifest_sha256"],
            "teacher_artifact_sha256": sidecar["teacher_artifact_sha256"],
        },
        "selection": {
            "score_artifact_sha256": file_sha256(scores),
            "manifest_sha256": file_sha256(manifest),
            "split": split,
            "ordered_paths_sha256": _ordered_paths_sha256(selected_paths),
            "row_count": len(selected),
        },
        "runtime": {
            "runtime_artifact_sha256": file_sha256(runtime_path),
            "target": target,
            "runtime_name": runtime_name,
            "runtime_version": runtime_version,
        },
        "source_threshold": source_threshold,
        "acceptance_gates": {
            "min_average_precision": min_average_precision,
            "max_mean_absolute_probability_error": max_mean_absolute_probability_error,
            "max_latency_p95_ms": max_latency_p95_ms,
        },
        "rows": [
            {
                "index": index,
                "image_sha256": image_hashes[index],
                "label": int(labels[index]),
                "reference_logit": float(logits[index]),
            }
            for index in range(len(selected))
        ],
    }
    plan = {**plan_without_id, "plan_id": _sha256_json(plan_without_id)}
    _atomic_write_json(output, plan)
    return plan


def _validate_plan(plan: Any) -> dict:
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
    labels = set()
    for expected_index, row in enumerate(rows):
        row = _require_exact_fields(row, _ROW_FIELDS, "hardware plan row")
        if type(row["index"]) is not int or row["index"] != expected_index:
            raise ValueError("hardware plan row indices must be sequential")
        digest = _require_sha256(row["image_sha256"], "row.image_sha256")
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


def load_hardware_plan(path: str | Path) -> dict:
    """Load and strictly validate a schema-v1 hardware plan."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError("hardware plan is not readable") from error
    return _validate_plan(_strict_json(text, "hardware plan JSON"))


def _load_observations(path: str | Path, plan: dict) -> tuple[np.ndarray, np.ndarray]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError("observation JSONL is not readable") from error
    if not lines or any(not line.strip() for line in lines):
        raise ValueError("observation JSONL requires one non-empty JSON object per line")
    records = [_strict_json(line, f"observation JSONL line {index + 1}") for index, line in enumerate(lines)]
    header = _require_exact_fields(records[0], _RUN_FIELDS, "observation run header")
    if (
        header["record_type"] != "run"
        or type(header["schema_version"]) is not int
        or header["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("observation JSONL must begin with a schema-v1 run header")
    expected_header = {
        "plan_id": plan["plan_id"],
        **plan["runtime"],
    }
    for field, expected in expected_header.items():
        if header[field] != expected:
            raise ValueError(f"observation run identity mismatch: {field}")
    if len(records) != len(plan["rows"]) + 1:
        raise ValueError("observation JSONL has missing or extra rows")
    logits = []
    latencies = []
    for expected_index, (record, row) in enumerate(zip(records[1:], plan["rows"])):
        record = _require_exact_fields(record, _OBSERVATION_FIELDS, "observation record")
        if record["record_type"] != "observation":
            raise ValueError("every record after the run header must be an observation")
        if type(record["index"]) is not int or record["index"] != expected_index:
            raise ValueError("observations must be complete and in plan order")
        if record["image_sha256"] != row["image_sha256"]:
            raise ValueError("observation image identity or order mismatch")
        if not _is_number(record["logit"]):
            raise ValueError("observation logit must be a finite number, not bool")
        if not _is_number(record["inference_ms"]) or record["inference_ms"] <= 0:
            raise ValueError("observation inference_ms must be positive and finite, not bool")
        logits.append(float(record["logit"]))
        latencies.append(float(record["inference_ms"]))
    return np.asarray(logits, dtype=np.float64), np.asarray(latencies, dtype=np.float64)


def evaluate_hardware(
    *,
    plan: str | Path,
    candidate_onnx: str | Path,
    runtime_artifact: str | Path,
    observations: str | Path,
    output: str | Path,
) -> dict:
    """Evaluate strict observations against a hash-bound hardware plan."""
    validated_plan = load_hardware_plan(plan)
    candidate_path = Path(candidate_onnx)
    runtime_path = Path(runtime_artifact)
    if not candidate_path.is_file():
        raise ValueError("candidate ONNX must be an existing file")
    if not runtime_path.is_file():
        raise ValueError("runtime artifact must be an existing file")
    sidecar = load_student_candidate_sidecar(candidate_path)
    candidate = validated_plan["candidate"]
    candidate_expectations = {
        "candidate_sha256": sidecar["candidate_sha256"],
        "onnx_sha256": file_sha256(candidate_path),
        "source_manifest_sha256": sidecar["manifest_sha256"],
        "teacher_artifact_sha256": sidecar["teacher_artifact_sha256"],
    }
    for field, expected in candidate_expectations.items():
        if candidate[field] != expected:
            raise ValueError(f"candidate identity mismatch: {field}")
    sidecar_threshold = _require_number(
        sidecar["validation_operating_point"]["threshold"],
        "candidate source threshold",
        minimum=0.0,
        maximum=1.0,
    )
    if sidecar_threshold != validated_plan["source_threshold"]:
        raise ValueError("candidate source threshold mismatch")
    if validated_plan["runtime"]["runtime_artifact_sha256"] != file_sha256(runtime_path):
        raise ValueError("runtime artifact hash mismatch")

    hardware_logits, latencies = _load_observations(observations, validated_plan)
    rows = validated_plan["rows"]
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    reference_logits = np.asarray([row["reference_logit"] for row in rows], dtype=np.float64)
    reference_probabilities = _sigmoid(reference_logits)
    hardware_probabilities = _sigmoid(hardware_logits)
    source_threshold = validated_plan["source_threshold"]
    hardware_ap = float(evaluate_proba(labels, hardware_probabilities)["ap"])
    hardware_operating_point = select_f1_threshold(labels, hardware_probabilities)
    reference_fixed = threshold_metrics(labels, reference_probabilities, source_threshold)
    hardware_fixed = threshold_metrics(labels, hardware_probabilities, source_threshold)
    absolute_logit_error = np.abs(hardware_logits - reference_logits)
    absolute_probability_error = np.abs(hardware_probabilities - reference_probabilities)
    agreement = float(
        np.mean(
            (hardware_probabilities >= source_threshold)
            == (reference_probabilities >= source_threshold)
        )
    )
    latency = {
        "min": float(np.min(latencies)),
        "mean": float(np.mean(latencies)),
        "p50": float(np.percentile(latencies, 50, method="linear")),
        "p95": float(np.percentile(latencies, 95, method="linear")),
        "p99": float(np.percentile(latencies, 99, method="linear")),
        "max": float(np.max(latencies)),
    }
    parity = {
        "mean_absolute_logit_error": float(np.mean(absolute_logit_error)),
        "max_absolute_logit_error": float(np.max(absolute_logit_error)),
        "mean_absolute_probability_error": float(np.mean(absolute_probability_error)),
        "max_absolute_probability_error": float(np.max(absolute_probability_error)),
        "prediction_agreement_at_source_threshold": agreement,
    }
    declared = validated_plan["acceptance_gates"]
    gate_results = {
        "min_average_precision": {
            "required": declared["min_average_precision"],
            "actual": hardware_ap,
            "passed": hardware_ap >= declared["min_average_precision"],
        },
        "max_mean_absolute_probability_error": {
            "required": declared["max_mean_absolute_probability_error"],
            "actual": parity["mean_absolute_probability_error"],
            "passed": parity["mean_absolute_probability_error"]
            <= declared["max_mean_absolute_probability_error"],
        },
        "max_latency_p95_ms": {
            "required": declared["max_latency_p95_ms"],
            "actual": latency["p95"],
            "passed": latency["p95"] <= declared["max_latency_p95_ms"],
        },
    }
    status = "pass" if all(gate["passed"] for gate in gate_results.values()) else "fail"
    result = {
        "schema_version": SCHEMA_VERSION,
        "artifact_role": RESULT_ROLE,
        "deployment_approved": False,
        "status": status,
        "plan_id": validated_plan["plan_id"],
        "plan_sha256": file_sha256(plan),
        "observations_sha256": file_sha256(observations),
        "candidate": dict(validated_plan["candidate"]),
        "runtime": dict(validated_plan["runtime"]),
        "row_count": len(rows),
        "source_threshold": source_threshold,
        "hardware_selected_threshold": float(hardware_operating_point["threshold"]),
        "metrics": {
            "hardware_average_precision": hardware_ap,
            "reference_at_source_threshold": reference_fixed,
            "hardware_at_source_threshold": hardware_fixed,
            "hardware_at_selected_threshold": hardware_operating_point,
            "parity": parity,
            "latency_ms": latency,
        },
        "acceptance_gates": gate_results,
    }
    _atomic_write_json(output, result)
    return result
