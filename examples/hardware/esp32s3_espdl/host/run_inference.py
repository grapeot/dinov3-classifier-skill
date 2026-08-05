#!/usr/bin/env python3
"""Host runner for the public ESP32-S3 ESP-DL scalar classifier example.

Produces hardware-validator observation JSONL matching
``dinov3_classifier.hardware_validation`` schema v1:

* one run header copied from plan identity/runtime
* observation records: {record_type, index, image_sha256, logit, inference_ms}

Richer device telemetry may be printed to stderr only.
"""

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
import time
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, TextIO

from PIL import Image

MAGIC = b"EDL1"
PROTOCOL_PREFIX_READY = "EDL1_READY "
PROTOCOL_PREFIX_RESULT = "EDL1_RESULT "
PROTOCOL_PREFIX_ERROR = "EDL1_ERROR "
LETTERBOX_FILL_RGB = (114, 114, 114)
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
SUPPORTED_PREPROCESSING = {
    "resize": "letterbox",
    "letterbox_fill_rgb": [114, 114, 114],
    "interpolation": "bilinear",
    "input_range": [0.0, 1.0],
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "channel_order": "RGB",
}


def fnv1a(payload: bytes) -> int:
    """32-bit FNV-1a checksum used on the RGB888 payload."""
    value = 2166136261
    for byte in payload:
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def letterbox_rgb_image(
    image: Image.Image,
    width: int,
    height: int,
    *,
    fill_rgb: tuple[int, int, int] = LETTERBOX_FILL_RGB,
) -> Image.Image:
    """Fixed RGB bilinear letterbox matching the student candidate sidecar contract."""
    if width < 1 or height < 1:
        raise ValueError("letterbox width and height must be positive")
    if len(fill_rgb) != 3 or any(type(channel) is not int or channel < 0 or channel > 255 for channel in fill_rgb):
        raise ValueError("fill_rgb must be three integers in [0, 255]")
    rgb = image.convert("RGB")
    working = rgb.copy()
    working.thumbnail((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), fill_rgb)
    canvas.paste(working, ((width - working.width) // 2, (height - working.height) // 2))
    return canvas


def letterbox_rgb_bytes(
    path: str | Path,
    width: int,
    height: int,
    *,
    fill_rgb: tuple[int, int, int] = LETTERBOX_FILL_RGB,
) -> bytes:
    with Image.open(path) as source:
        canvas = letterbox_rgb_image(source, width, height, fill_rgb=fill_rgb)
    payload = canvas.tobytes("raw", "RGB")
    expected = width * height * 3
    if len(payload) != expected:
        raise ValueError(f"unexpected payload size for {path}: {len(payload)} != {expected}")
    return payload


def encode_frame(index: int, payload: bytes) -> bytes:
    """Build one binary request frame: magic + index + FNV-1a + RGB888 HWC."""
    if type(index) is not int or index < 0:
        raise ValueError("index must be a non-negative integer")
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError("payload must be bytes")
    checksum = fnv1a(bytes(payload))
    return MAGIC + struct.pack("<II", index, checksum) + bytes(payload)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str, description: str = "JSON") -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid {description}: {error}") from error


def parse_protocol_line(line: str) -> tuple[str, dict[str, Any]]:
    """Parse one firmware text line into (kind, payload)."""
    text = line.strip()
    if not text:
        raise ValueError("empty protocol line")
    for prefix, kind in (
        (PROTOCOL_PREFIX_READY, "ready"),
        (PROTOCOL_PREFIX_RESULT, "result"),
        (PROTOCOL_PREFIX_ERROR, "error"),
    ):
        if text.startswith(prefix):
            body = text[len(prefix) :]
            payload = strict_json_loads(body, f"{kind} payload")
            if not isinstance(payload, dict):
                raise ValueError(f"{kind} payload must be a JSON object")
            return kind, payload
    raise ValueError(f"unrecognized protocol line: {text[:80]}")


def validate_ready(
    payload: dict[str, Any],
    *,
    width: int,
    height: int,
    runtime_artifact_sha256: str,
) -> dict[str, Any]:
    required = {"payload_bytes", "width", "height", "channels", "dtype", "model_sha256"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"READY missing fields: {sorted(missing)}")
    if type(payload["width"]) is not int or type(payload["height"]) is not int:
        raise ValueError("READY width/height must be integers")
    if payload["width"] != width or payload["height"] != height:
        raise ValueError(
            f"READY dimension mismatch: device={payload['width']}x{payload['height']} "
            f"host={width}x{height}"
        )
    if type(payload["channels"]) is not int or payload["channels"] != 3:
        raise ValueError("READY channels must be 3")
    expected_bytes = width * height * 3
    if type(payload["payload_bytes"]) is not int or payload["payload_bytes"] != expected_bytes:
        raise ValueError(
            f"READY payload_bytes mismatch: {payload['payload_bytes']} != {expected_bytes}"
        )
    if not isinstance(payload["dtype"], str) or not payload["dtype"]:
        raise ValueError("READY dtype must be a non-empty string")
    _require_sha256(payload["model_sha256"], "READY model_sha256")
    if payload["model_sha256"] != runtime_artifact_sha256:
        raise ValueError("READY model_sha256 does not match the planned runtime artifact")
    return payload


def validate_result(payload: dict[str, Any], *, index: int, input_checksum: int) -> dict[str, Any]:
    required = {"index", "logit", "inference_us"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"RESULT missing fields: {sorted(missing)}")
    if type(payload["index"]) is not int or payload["index"] != index:
        raise ValueError(f"RESULT index mismatch: {payload.get('index')} != {index}")
    checksum = payload.get("input_checksum", payload.get("input_hash"))
    if type(checksum) is not int or checksum != input_checksum:
        raise ValueError(f"RESULT input checksum mismatch: {checksum} != {input_checksum}")
    if type(payload.get("request_index", index)) is not int or payload.get("request_index", index) != index:
        raise ValueError("RESULT request_index mismatch")
    logit = payload["logit"]
    if type(logit) not in {int, float} or isinstance(logit, bool) or not math.isfinite(float(logit)):
        raise ValueError("RESULT logit must be a finite number")
    inference_us = payload["inference_us"]
    if (
        type(inference_us) not in {int, float}
        or isinstance(inference_us, bool)
        or not math.isfinite(float(inference_us))
        or float(inference_us) <= 0
    ):
        raise ValueError("RESULT inference_us must be a positive finite number")
    if "temperature_c" in payload:
        temperature = payload["temperature_c"]
        if temperature is not None and (
            type(temperature) not in {int, float}
            or isinstance(temperature, bool)
            or not math.isfinite(float(temperature))
        ):
            raise ValueError("RESULT temperature_c must be null or a finite number")
    return payload


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_exact_fields(value: Any, fields: set[str], description: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        actual = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ValueError(f"{description} fields must be exactly {sorted(fields)}; got {actual}")
    return value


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
        raise ValueError(f"{field} must be a safe non-path ASCII identifier")
    return value


def _is_number(value: Any) -> bool:
    return type(value) in {int, float} and not isinstance(value, bool) and math.isfinite(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _ordered_paths_sha256(paths: list[str]) -> str:
    return hashlib.sha256(json.dumps(paths, separators=(",", ":")).encode("utf-8")).hexdigest()


def _require_number(value: Any, field: str, *, minimum: float, maximum: float | None = None) -> float:
    if not _is_number(value) or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{field} is outside the supported range")
    return float(value)


def load_hardware_plan(path: str | Path) -> dict[str, Any]:
    """Strictly load a schema-v1 path-free hardware validation plan."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError("hardware plan is not readable") from error
    plan = strict_json_loads(text, "hardware plan JSON")
    plan = _require_exact_fields(plan, _PLAN_FIELDS, "hardware plan")
    if plan["schema_version"] != 1 or type(plan["schema_version"]) is not int:
        raise ValueError("unsupported hardware plan schema")
    if plan["artifact_role"] != "hardware_validation_plan":
        raise ValueError("hardware plan artifact_role mismatch")
    if plan["deployment_approved"] is not False:
        raise ValueError("hardware plan must set deployment_approved=false")
    _require_sha256(plan["plan_id"], "plan_id")
    candidate = _require_exact_fields(plan["candidate"], _CANDIDATE_FIELDS, "candidate identity")
    for field in _CANDIDATE_FIELDS:
        _require_sha256(candidate[field], f"candidate.{field}")
    runtime = _require_exact_fields(plan["runtime"], _RUNTIME_FIELDS, "runtime identity")
    _require_sha256(runtime["runtime_artifact_sha256"], "runtime.runtime_artifact_sha256")
    for field in ("target", "runtime_name", "runtime_version"):
        _require_identifier(runtime[field], f"runtime.{field}")
    selection = _require_exact_fields(plan["selection"], _SELECTION_FIELDS, "selection identity")
    _require_sha256(selection["score_artifact_sha256"], "selection.score_artifact_sha256")
    _require_sha256(selection["manifest_sha256"], "selection.manifest_sha256")
    _require_sha256(selection["ordered_paths_sha256"], "selection.ordered_paths_sha256")
    split = _require_identifier(selection["split"], "selection.split")
    if type(selection["row_count"]) is not int or selection["row_count"] < 1:
        raise ValueError("selection.row_count must be a positive integer")
    _require_number(plan["source_threshold"], "source_threshold", minimum=0.0, maximum=1.0)
    gates = _require_exact_fields(plan["acceptance_gates"], _GATE_FIELDS, "acceptance gates")
    minimum_ap = _require_number(
        gates["min_average_precision"], "min_average_precision", minimum=0.0, maximum=1.0
    )
    if minimum_ap <= 0:
        raise ValueError("min_average_precision must be positive")
    _require_number(
        gates["max_mean_absolute_probability_error"],
        "max_mean_absolute_probability_error",
        minimum=0.0,
        maximum=1.0,
    )
    if _require_number(gates["max_latency_p95_ms"], "max_latency_p95_ms", minimum=0.0) <= 0:
        raise ValueError("max_latency_p95_ms must be positive")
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


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError("manifest is not readable") from error
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        record = strict_json_loads(line, f"manifest line {line_number}")
        if not isinstance(record, dict):
            raise ValueError(f"manifest line {line_number} must be a JSON object")
        records.append(record)
    if not records:
        raise ValueError("manifest is empty")
    return records


def align_manifest_to_plan(
    plan: dict[str, Any],
    manifest_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select manifest rows by plan split and order; re-hash images against plan."""
    split = plan["selection"]["split"]
    selected = [record for record in manifest_records if record.get("split") == split]
    if len(selected) != len(plan["rows"]):
        raise ValueError(
            f"manifest split {split!r} has {len(selected)} rows; plan expects {len(plan['rows'])}"
        )
    selected_paths = [record.get("image") for record in selected]
    if any(not isinstance(path, str) or not path.strip() for path in selected_paths):
        raise ValueError("manifest rows require non-empty image paths")
    if len(selected_paths) != len(set(selected_paths)):
        raise ValueError("manifest selected image paths must be unique")
    if _ordered_paths_sha256(selected_paths) != plan["selection"]["ordered_paths_sha256"]:
        raise ValueError("selected manifest path order does not match plan ordered_paths_sha256")
    aligned: list[dict[str, Any]] = []
    for row, record in zip(plan["rows"], selected):
        image = record.get("image")
        if not isinstance(image, str) or not image.strip():
            raise ValueError("manifest rows require a non-empty image path")
        path = Path(image)
        if not path.is_file():
            raise ValueError(f"manifest image is missing: {image}")
        digest = file_sha256(path)
        if digest != row["image_sha256"]:
            raise ValueError(
                f"image hash mismatch at plan index {row['index']}: "
                f"file={digest} plan={row['image_sha256']}"
            )
        aligned.append({"index": row["index"], "image": str(path), "image_sha256": digest})
    return aligned


def load_dimensions(
    *,
    width: int | None,
    height: int | None,
    sidecar: str | Path | None,
) -> tuple[int, int]:
    side_width: int | None = None
    side_height: int | None = None
    if sidecar is not None:
        try:
            payload = strict_json_loads(Path(sidecar).read_text(encoding="utf-8"), "sidecar JSON")
        except OSError as error:
            raise ValueError("sidecar is not readable") from error
        if not isinstance(payload, dict):
            raise ValueError("sidecar must be a JSON object")
        size = payload.get("image_size_hw")
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(type(value) is not int or value < 1 for value in size)
        ):
            raise ValueError("sidecar image_size_hw must be [height, width] positive integers")
        side_height, side_width = size

    if width is not None and height is not None:
        if width < 1 or height < 1:
            raise ValueError("width and height must be positive")
        if side_width is not None and width != side_width:
            raise ValueError("explicit --width does not match sidecar image_size_hw")
        if side_height is not None and height != side_height:
            raise ValueError("explicit --height does not match sidecar image_size_hw")
        return width, height

    if side_width is None or side_height is None:
        raise ValueError("provide --width/--height or --sidecar with image_size_hw")
    if width is not None and width != side_width:
        raise ValueError("explicit --width does not match sidecar image_size_hw")
    if height is not None and height != side_height:
        raise ValueError("explicit --height does not match sidecar image_size_hw")
    return side_width, side_height


def validate_candidate_sidecar(path: str | Path, plan: dict[str, Any]) -> None:
    try:
        payload = strict_json_loads(Path(path).read_text(encoding="utf-8"), "sidecar JSON")
    except OSError as error:
        raise ValueError("sidecar is not readable") from error
    if not isinstance(payload, dict):
        raise ValueError("sidecar must be a JSON object")
    if payload.get("artifact_role") != "candidate" or payload.get("deployment_approved") is not False:
        raise ValueError("sidecar must describe an unapproved candidate")
    if payload.get("preprocessing") != SUPPORTED_PREPROCESSING:
        raise ValueError("sidecar preprocessing does not match the ESP host contract")
    bindings = {
        "candidate_sha256": "candidate_sha256",
        "onnx_sha256": "onnx_sha256",
        "manifest_sha256": "source_manifest_sha256",
        "teacher_artifact_sha256": "teacher_artifact_sha256",
    }
    for sidecar_field, plan_field in bindings.items():
        _require_sha256(payload.get(sidecar_field), f"sidecar.{sidecar_field}")
        if payload[sidecar_field] != plan["candidate"][plan_field]:
            raise ValueError(f"sidecar.{sidecar_field} does not match the hardware plan")


def build_run_header(plan: dict[str, Any]) -> dict[str, Any]:
    header = {
        "record_type": "run",
        "schema_version": 1,
        "plan_id": plan["plan_id"],
        **plan["runtime"],
    }
    return _require_exact_fields(header, _RUN_FIELDS, "observation run header")


def build_observation(
    *,
    index: int,
    image_sha256: str,
    logit: float,
    inference_ms: float,
) -> dict[str, Any]:
    record = {
        "record_type": "observation",
        "index": index,
        "image_sha256": image_sha256,
        "logit": float(logit),
        "inference_ms": float(inference_ms),
    }
    return _require_exact_fields(record, _OBSERVATION_FIELDS, "observation record")


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write text atomically; interrupted runs leave the destination untouched."""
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


class SerialTransport:
    """Thin pyserial wrapper with lazy import."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 2.0) -> None:
        try:
            import serial  # type: ignore
        except ImportError as error:
            raise RuntimeError(
                "pyserial is required for device I/O; install with: uv pip install pyserial"
            ) from error
        self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)
        self._buffer = bytearray()

    def close(self) -> None:
        self._serial.close()

    def write(self, data: bytes) -> None:
        self._serial.write(data)
        self._serial.flush()

    def readline(self, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                line = bytes(self._buffer[:newline])
                del self._buffer[: newline + 1]
                return line.decode("utf-8", errors="replace").strip()
            remaining = max(0.0, deadline - time.monotonic())
            self._serial.timeout = min(0.2, remaining) if remaining > 0 else 0
            chunk = self._serial.read(4096)
            if chunk:
                self._buffer.extend(chunk)
        raise TimeoutError("timed out waiting for serial line")


class FakeSerial:
    """In-memory fragmented serial transport for tests."""

    def __init__(self, response_chunks: Iterable[bytes]) -> None:
        self._chunks = list(response_chunks)
        self.writes: list[bytes] = []
        self._buffer = bytearray()
        self._closed = False

    def close(self) -> None:
        self._closed = True

    def write(self, data: bytes) -> None:
        if self._closed:
            raise RuntimeError("serial closed")
        self.writes.append(bytes(data))

    def readline(self, timeout: float) -> str:
        del timeout
        deadline_steps = 0
        while deadline_steps < 1000:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                line = bytes(self._buffer[:newline])
                del self._buffer[: newline + 1]
                return line.decode("utf-8", errors="replace").strip()
            if self._chunks:
                self._buffer.extend(self._chunks.pop(0))
            else:
                raise TimeoutError("timed out waiting for serial line")
            deadline_steps += 1
        raise TimeoutError("timed out waiting for serial line")


def wait_for_kind(
    readline: Callable[[float], str],
    kind: str,
    timeout: float,
    *,
    index: int | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = readline(max(0.05, deadline - time.monotonic()))
        try:
            parsed_kind, payload = parse_protocol_line(line)
        except ValueError:
            continue
        if parsed_kind == "error":
            raise RuntimeError(f"device error: {payload}")
        if parsed_kind != kind:
            continue
        if index is not None and payload.get("index") != index:
            continue
        return payload
    raise TimeoutError(f"timed out waiting for {kind}")


def run_plan_on_transport(
    *,
    plan: dict[str, Any],
    aligned_images: list[dict[str, Any]],
    width: int,
    height: int,
    write: Callable[[bytes], None],
    readline: Callable[[float], str],
    ready_timeout: float,
    result_timeout: float,
    progress: TextIO | None = None,
) -> list[dict[str, Any]]:
    ready = wait_for_kind(readline, "ready", ready_timeout)
    validate_ready(
        ready,
        width=width,
        height=height,
        runtime_artifact_sha256=plan["runtime"]["runtime_artifact_sha256"],
    )

    records: list[dict[str, Any]] = [build_run_header(plan)]
    for item in aligned_images:
        index = item["index"]
        payload = letterbox_rgb_bytes(item["image"], width, height)
        frame = encode_frame(index, payload)
        checksum = fnv1a(payload)
        write(frame)
        result = wait_for_kind(readline, "result", result_timeout, index=index)
        validate_result(result, index=index, input_checksum=checksum)
        inference_ms = float(result["inference_us"]) / 1000.0
        observation = build_observation(
            index=index,
            image_sha256=item["image_sha256"],
            logit=float(result["logit"]),
            inference_ms=inference_ms,
        )
        records.append(observation)
        if progress is not None:
            # Richer telemetry stays off the validator transcript.
            extras = {
                key: result[key]
                for key in (
                    "raw",
                    "dtype",
                    "temperature_c",
                    "internal_free_bytes",
                    "spiram_free_bytes",
                    "model_sha256",
                )
                if key in result
            }
            print(
                f"[{index + 1}/{len(aligned_images)}] index={index} "
                f"logit={observation['logit']:.6g} inference_ms={observation['inference_ms']:.3f} "
                f"telemetry={json.dumps(extras, sort_keys=True)}",
                file=progress,
            )
    return records


def records_to_jsonl(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n" for record in records)


def run_inference(
    *,
    plan_path: str | Path,
    manifest_path: str | Path,
    port: str,
    output_path: str | Path,
    width: int | None = None,
    height: int | None = None,
    sidecar: str | Path | None = None,
    ready_timeout: float = 30.0,
    result_timeout: float = 60.0,
    baudrate: int = 115200,
    transport: Any | None = None,
    progress: TextIO | None = sys.stderr,
) -> list[dict[str, Any]]:
    plan = load_hardware_plan(plan_path)
    if file_sha256(manifest_path) != plan["selection"]["manifest_sha256"]:
        raise ValueError("manifest file hash does not match the hardware plan")
    manifest = load_manifest(manifest_path)
    aligned = align_manifest_to_plan(plan, manifest)
    if sidecar is not None:
        validate_candidate_sidecar(sidecar, plan)
    resolved_width, resolved_height = load_dimensions(width=width, height=height, sidecar=sidecar)

    owns_transport = transport is None
    serial = transport if transport is not None else SerialTransport(port, baudrate=baudrate)
    try:
        records = run_plan_on_transport(
            plan=plan,
            aligned_images=aligned,
            width=resolved_width,
            height=resolved_height,
            write=serial.write,
            readline=serial.readline,
            ready_timeout=ready_timeout,
            result_timeout=result_timeout,
            progress=progress,
        )
        atomic_write_text(output_path, records_to_jsonl(records))
        return records
    finally:
        if owns_transport:
            serial.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="schema-v1 hardware validation plan JSON")
    parser.add_argument("--manifest", type=Path, required=True, help="image manifest JSONL with split field")
    parser.add_argument("--port", required=True, help="USB Serial/JTAG device path, e.g. /dev/cu.usbmodem*")
    parser.add_argument("--output", type=Path, required=True, help="observation JSONL path (atomic replace)")
    parser.add_argument("--width", type=int, help="model input width (pixels)")
    parser.add_argument("--height", type=int, help="model input height (pixels)")
    parser.add_argument(
        "--sidecar",
        type=Path,
        help="candidate sidecar JSON providing image_size_hw [height, width]",
    )
    parser.add_argument("--ready-timeout", type=float, default=30.0, help="seconds to wait for EDL1_READY")
    parser.add_argument("--result-timeout", type=float, default=60.0, help="seconds to wait per EDL1_RESULT")
    parser.add_argument("--baudrate", type=int, default=115200)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if (args.width is None) ^ (args.height is None):
        if args.sidecar is None:
            parser.error("provide both --width and --height, or --sidecar")
    try:
        records = run_inference(
            plan_path=args.plan,
            manifest_path=args.manifest,
            port=args.port,
            output_path=args.output,
            width=args.width,
            height=args.height,
            sidecar=args.sidecar,
            ready_timeout=args.ready_timeout,
            result_timeout=args.result_timeout,
            baudrate=args.baudrate,
        )
    except Exception as error:  # noqa: BLE001 - CLI boundary
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {"output": str(args.output), "observations": len(records) - 1},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
