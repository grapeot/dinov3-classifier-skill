#!/usr/bin/env python3
"""Convert a student candidate ONNX graph to an RK3588 RKNN artifact (public-safe)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TARGET_PLATFORM = "rk3588"
SIDECAR_SCHEMA_VERSION = 1
SIDECAR_ARTIFACT_ROLE = "rknn_runtime_candidate"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _strict_json(text: str, description: str) -> Any:
    try:
        return json.loads(text, parse_constant=lambda _v: (_ for _ in ()).throw(ValueError("non-finite")))
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid {description}: {error}") from error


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


def load_onnx_sidecar(onnx_path: str | Path) -> dict:
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        raise ValueError(f"ONNX model is missing: {onnx_path}")
    sidecar_path = onnx_path.with_suffix(onnx_path.suffix + ".json")
    if not sidecar_path.is_file():
        raise ValueError(f"ONNX sidecar is missing: {sidecar_path}")
    try:
        sidecar = _strict_json(sidecar_path.read_text(encoding="utf-8"), "ONNX sidecar")
    except OSError as error:
        raise ValueError(f"ONNX sidecar is not readable: {sidecar_path}") from error
    if not isinstance(sidecar, dict):
        raise ValueError("ONNX sidecar must be a JSON object")
    if sidecar.get("artifact_role") != "candidate":
        raise ValueError("source ONNX sidecar artifact_role must be candidate")
    if sidecar.get("deployment_approved") is not False:
        raise ValueError("source ONNX sidecar must set deployment_approved=false")
    _require_sha256(sidecar.get("onnx_sha256"), "sidecar.onnx_sha256")
    _require_sha256(sidecar.get("candidate_sha256"), "sidecar.candidate_sha256")
    image_size = sidecar.get("image_size_hw")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or any(type(value) is not int or value < 1 for value in image_size)
    ):
        raise ValueError("source ONNX sidecar requires positive image_size_hw values")
    actual = file_sha256(onnx_path)
    if sidecar["onnx_sha256"] != actual:
        raise ValueError("source ONNX hash does not match sidecar.onnx_sha256")
    return sidecar


def load_calibration_list(path: str | Path) -> tuple[list[str], str]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError("calibration list is not readable") from error
    lines = text.splitlines()
    if not lines:
        raise ValueError("calibration list is empty")
    entries: list[str] = []
    for index, line in enumerate(lines):
        item = line.strip()
        if not item:
            raise ValueError(f"calibration list line {index + 1} is empty")
        if item != line.rstrip("\n").rstrip("\r"):
            # allow trailing newline only; reject leading/trailing whitespace rows
            if item != line.strip():
                raise ValueError(f"calibration list line {index + 1} has surrounding whitespace")
        entries.append(item)
        if not Path(item).is_file():
            raise ValueError(f"calibration tensor is missing: {item}")
    digest = hashlib.sha256(
        json.dumps(entries, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return entries, digest


def default_rknn_factory() -> Any:
    """Lazy-import the vendor RKNN API. Tests inject a fake factory instead."""
    try:
        from rknn.api import RKNN  # type: ignore
    except ImportError as error:
        raise RuntimeError(
            "rknn-toolkit2 is not installed. Install Rockchip RKNN-Toolkit2 in an "
            "x86_64 Linux environment, then retry."
        ) from error
    return RKNN()


def _check_rc(code: Any, step: str) -> None:
    if code != 0:
        raise RuntimeError(f"RKNN {step} failed with return code {code}")


def convert_rknn(
    *,
    onnx_path: str | Path,
    calibration_list: str | Path,
    output_rknn: str | Path,
    do_quantization: bool = True,
    rknn_factory: Callable[[], Any] | None = None,
) -> dict:
    onnx_path = Path(onnx_path)
    output_rknn = Path(output_rknn)
    sidecar = load_onnx_sidecar(onnx_path)
    _entries, calibration_digest = load_calibration_list(calibration_list)

    factory = rknn_factory or default_rknn_factory
    rknn = factory()
    released = False
    temp_export: Path | None = None
    try:
        # Identity Toolkit preprocessing: calibration tensors are already normalized float inputs.
        _check_rc(
            rknn.config(
                target_platform=TARGET_PLATFORM,
                mean_values=[[0, 0, 0]],
                std_values=[[1, 1, 1]],
            ),
            "config",
        )
        height, width = sidecar["image_size_hw"]
        _check_rc(
            rknn.load_onnx(
                model=str(onnx_path),
                inputs=["image"],
                input_size_list=[[1, 3, height, width]],
            ),
            "load_onnx",
        )
        _check_rc(
            rknn.build(do_quantization=do_quantization, dataset=str(calibration_list)),
            "build",
        )

        output_rknn.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=output_rknn.parent,
            prefix=f".{output_rknn.name}.",
            suffix=".tmp.rknn",
        )
        os.close(descriptor)
        temp_export = Path(temporary_name)
        _check_rc(rknn.export_rknn(str(temp_export)), "export_rknn")

        toolkit_version = None
        for attr in ("get_sdk_version", "sdk_version", "version"):
            value = getattr(rknn, attr, None)
            if callable(value):
                try:
                    toolkit_version = value()
                except Exception:  # noqa: BLE001 - best-effort metadata only
                    toolkit_version = None
                break
            if isinstance(value, str) and value.strip():
                toolkit_version = value
                break
        if not isinstance(toolkit_version, str) or not toolkit_version.strip():
            toolkit_version = "unknown"

        rknn_bytes = temp_export.read_bytes()
        if not rknn_bytes:
            raise RuntimeError("exported RKNN artifact is empty")
        rknn_sha = hashlib.sha256(rknn_bytes).hexdigest()
        _atomic_write_bytes(output_rknn, rknn_bytes)

        public_sidecar = {
            "schema_version": SIDECAR_SCHEMA_VERSION,
            "artifact_role": SIDECAR_ARTIFACT_ROLE,
            "deployment_approved": False,
            "candidate": True,
            "unapproved": True,
            "target": TARGET_PLATFORM,
            "source_onnx_sha256": sidecar["onnx_sha256"],
            "source_candidate_sha256": sidecar["candidate_sha256"],
            "rknn_sha256": rknn_sha,
            "rknn_toolkit_version": toolkit_version,
            "calibration_list_digest": calibration_digest,
            "quantized": bool(do_quantization),
            "preprocessing": {
                "toolkit_mean_values": [[0, 0, 0]],
                "toolkit_std_values": [[1, 1, 1]],
                "note": "identity Toolkit preprocessing; calibration tensors are already normalized",
            },
        }
        sidecar_path = output_rknn.with_suffix(output_rknn.suffix + ".json")
        _atomic_write_text(
            sidecar_path,
            json.dumps(public_sidecar, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
        return {
            "output_rknn": str(output_rknn),
            "output_sidecar": str(sidecar_path),
            "rknn_sha256": rknn_sha,
            "calibration_list_digest": calibration_digest,
            "target": TARGET_PLATFORM,
            "deployment_approved": False,
        }
    finally:
        if temp_export is not None:
            try:
                temp_export.unlink()
            except FileNotFoundError:
                pass
        if not released:
            try:
                rknn.release()
            except Exception as error:  # noqa: BLE001
                print(f"warning: rknn.release() failed: {error}", file=sys.stderr)
            released = True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a candidate ONNX model to an RK3588 RKNN runtime artifact. "
        "Requires rknn-toolkit2. Calibration tensors must already be normalized; "
        "Toolkit mean/std are identity."
    )
    parser.add_argument("--onnx", required=True, help="source candidate ONNX path")
    parser.add_argument(
        "--calibration-list",
        required=True,
        help="text file listing one calibration tensor path per line",
    )
    parser.add_argument("--output", required=True, help="output .rknn path")
    parser.add_argument(
        "--no-quantization",
        action="store_true",
        help="disable RKNN quantization (default: quantized INT8 build)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = convert_rknn(
            onnx_path=args.onnx,
            calibration_list=args.calibration_list,
            output_rknn=args.output,
            do_quantization=not args.no_quantization,
        )
    except (ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
