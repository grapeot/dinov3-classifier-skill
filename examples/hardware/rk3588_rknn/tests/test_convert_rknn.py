#!/usr/bin/env python3
"""Tests for convert_rknn.py with a fake RKNN API (no vendor install required)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import convert_rknn as cr  # noqa: E402


class FakeRKNN:
    def __init__(self, *, fail_at: str | None = None, export_payload: bytes = b"RKNNFAKE") -> None:
        self.fail_at = fail_at
        self.export_payload = export_payload
        self.calls: list[str] = []
        self.released = False
        self.config_kwargs = None
        self.load_onnx_kwargs = None

    def config(self, **kwargs):
        self.calls.append("config")
        self.config_kwargs = kwargs
        if self.fail_at == "config":
            return 1
        return 0

    def load_onnx(self, **kwargs):
        self.calls.append("load_onnx")
        self.load_onnx_kwargs = kwargs
        if self.fail_at == "load_onnx":
            return 2
        return 0

    def build(self, do_quantization: bool, dataset: str):
        self.calls.append("build")
        self.do_quantization = do_quantization
        self.dataset = dataset
        if self.fail_at == "build":
            return 3
        return 0

    def export_rknn(self, path: str):
        self.calls.append("export_rknn")
        if self.fail_at == "export_rknn":
            return 4
        Path(path).write_bytes(self.export_payload)
        return 0

    def get_sdk_version(self):
        return "fake-toolkit-1.2.3"

    def release(self):
        self.calls.append("release")
        self.released = True


class ConvertRknnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.onnx_path = self.root / "student_candidate.onnx"
        self.onnx_path.write_bytes(b"fake-onnx-bytes")
        self.sidecar = {
            "artifact_role": "candidate",
            "deployment_approved": False,
            "candidate_sha256": "a" * 64,
            "onnx_sha256": cr.file_sha256(self.onnx_path),
            "image_size_hw": [128, 224],
        }
        self.onnx_path.with_suffix(self.onnx_path.suffix + ".json").write_text(
            json.dumps(self.sidecar, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        # Calibration "tensors" are just existing files (normalized float dumps in real use).
        self.cal_a = self.root / "cal0.bin"
        self.cal_b = self.root / "cal1.bin"
        self.cal_a.write_bytes(b"\x00\x01")
        self.cal_b.write_bytes(b"\x02\x03")
        self.cal_list = self.root / "calibration.txt"
        self.cal_list.write_text(f"{self.cal_a}\n{self.cal_b}\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_success_writes_public_sidecar_and_releases(self) -> None:
        fake = FakeRKNN(export_payload=b"RKNN-PAYLOAD-OK")
        out = self.root / "out" / "model.rknn"
        result = cr.convert_rknn(
            onnx_path=self.onnx_path,
            calibration_list=self.cal_list,
            output_rknn=out,
            rknn_factory=lambda: fake,
        )
        self.assertTrue(out.is_file())
        self.assertEqual(out.read_bytes(), b"RKNN-PAYLOAD-OK")
        self.assertTrue(fake.released)
        self.assertEqual(fake.calls[0], "config")
        self.assertEqual(fake.calls[-1], "release")
        self.assertEqual(fake.config_kwargs["target_platform"], "rk3588")
        self.assertEqual(fake.config_kwargs["mean_values"], [[0, 0, 0]])
        self.assertEqual(fake.config_kwargs["std_values"], [[1, 1, 1]])
        self.assertEqual(
            fake.load_onnx_kwargs,
            {
                "model": str(self.onnx_path),
                "inputs": ["image"],
                "input_size_list": [[1, 3, 128, 224]],
            },
        )

        sidecar_path = Path(result["output_sidecar"])
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        self.assertEqual(sidecar["artifact_role"], "rknn_runtime_candidate")
        self.assertIs(sidecar["deployment_approved"], False)
        self.assertIs(sidecar["candidate"], True)
        self.assertIs(sidecar["unapproved"], True)
        self.assertEqual(sidecar["target"], "rk3588")
        self.assertEqual(sidecar["source_onnx_sha256"], self.sidecar["onnx_sha256"])
        self.assertEqual(sidecar["source_candidate_sha256"], self.sidecar["candidate_sha256"])
        self.assertEqual(sidecar["rknn_sha256"], cr.file_sha256(out))
        self.assertEqual(sidecar["rknn_toolkit_version"], "fake-toolkit-1.2.3")
        self.assertEqual(sidecar["calibration_list_digest"], result["calibration_list_digest"])
        # Public-safe: no absolute host paths, labels, or private filenames beyond hashes.
        text = sidecar_path.read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), text)
        self.assertNotIn("label", text.lower())

    def test_build_failure_still_releases(self) -> None:
        fake = FakeRKNN(fail_at="build")
        out = self.root / "fail.rknn"
        with self.assertRaises(RuntimeError):
            cr.convert_rknn(
                onnx_path=self.onnx_path,
                calibration_list=self.cal_list,
                output_rknn=out,
                rknn_factory=lambda: fake,
            )
        self.assertTrue(fake.released)
        self.assertFalse(out.exists())

    def test_export_failure_still_releases(self) -> None:
        fake = FakeRKNN(fail_at="export_rknn")
        with self.assertRaises(RuntimeError):
            cr.convert_rknn(
                onnx_path=self.onnx_path,
                calibration_list=self.cal_list,
                output_rknn=self.root / "x.rknn",
                rknn_factory=lambda: fake,
            )
        self.assertTrue(fake.released)

    def test_onnx_hash_mismatch(self) -> None:
        bad_sidecar = dict(self.sidecar)
        bad_sidecar["onnx_sha256"] = "0" * 64
        self.onnx_path.with_suffix(self.onnx_path.suffix + ".json").write_text(
            json.dumps(bad_sidecar, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            cr.convert_rknn(
                onnx_path=self.onnx_path,
                calibration_list=self.cal_list,
                output_rknn=self.root / "x.rknn",
                rknn_factory=lambda: FakeRKNN(),
            )

    def test_non_candidate_rejected(self) -> None:
        bad_sidecar = dict(self.sidecar)
        bad_sidecar["artifact_role"] = "approved"
        bad_sidecar["deployment_approved"] = True
        self.onnx_path.with_suffix(self.onnx_path.suffix + ".json").write_text(
            json.dumps(bad_sidecar, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            cr.convert_rknn(
                onnx_path=self.onnx_path,
                calibration_list=self.cal_list,
                output_rknn=self.root / "x.rknn",
                rknn_factory=lambda: FakeRKNN(),
            )

    def test_missing_calibration_file(self) -> None:
        self.cal_list.write_text(f"{self.cal_a}\n{self.root / 'missing.bin'}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            cr.convert_rknn(
                onnx_path=self.onnx_path,
                calibration_list=self.cal_list,
                output_rknn=self.root / "x.rknn",
                rknn_factory=lambda: FakeRKNN(),
            )


if __name__ == "__main__":
    unittest.main()
