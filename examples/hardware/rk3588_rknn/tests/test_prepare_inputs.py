#!/usr/bin/env python3
"""Tests for prepare_inputs.py using only generated synthetic images."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import prepare_inputs as pi  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ordered_paths_sha256(paths: list[str]) -> str:
    return hashlib.sha256(json.dumps(paths, separators=(",", ":")).encode("utf-8")).hexdigest()


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(value) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


class PrepareInputsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.height, self.width = 8, 12
        self.images = []
        self.manifest_path = self.root / "manifest.jsonl"
        records = []
        # two labels required by plan validation
        specs = [
            ("a.png", (20, 40, 60), "yes", "validation"),
            ("b.png", (200, 10, 30), "no", "validation"),
            ("c.png", (5, 5, 5), "yes", "train"),
        ]
        for name, color, label, split in specs:
            path = self.root / name
            Image.new("RGB", (17, 9), color).save(path)
            self.images.append(path)
            records.append({"image": str(path), "label": label, "split": split})
        self.manifest_path.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8",
        )
        selected = [record for record in records if record["split"] == "validation"]
        selected_paths = [record["image"] for record in selected]
        hashes = [_file_sha256(Path(path)) for path in selected_paths]

        self.sidecar_path = self.root / "student_candidate.onnx.json"
        self.sidecar = {
            "schema_version": 1,
            "artifact_role": "candidate",
            "deployment_approved": False,
            "candidate_sha256": "a" * 64,
            "onnx_sha256": "b" * 64,
            "manifest_sha256": "c" * 64,
            "teacher_artifact_sha256": "d" * 64,
            "image_size_hw": [self.height, self.width],
            "preprocessing": dict(pi.SUPPORTED_PREPROCESSING),
        }
        self.sidecar_path.write_text(
            json.dumps(self.sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        plan_without_id = {
            "schema_version": 1,
            "artifact_role": "hardware_validation_plan",
            "deployment_approved": False,
            "candidate": {
                "candidate_sha256": self.sidecar["candidate_sha256"],
                "onnx_sha256": self.sidecar["onnx_sha256"],
                "source_manifest_sha256": self.sidecar["manifest_sha256"],
                "teacher_artifact_sha256": self.sidecar["teacher_artifact_sha256"],
            },
            "selection": {
                "score_artifact_sha256": "e" * 64,
                "manifest_sha256": _file_sha256(self.manifest_path),
                "split": "validation",
                "ordered_paths_sha256": _ordered_paths_sha256(selected_paths),
                "row_count": len(selected_paths),
            },
            "runtime": {
                "runtime_artifact_sha256": "f" * 64,
                "target": "rk3588",
                "runtime_name": "rknn",
                "runtime_version": "2.0.0",
            },
            "source_threshold": 0.5,
            "acceptance_gates": {
                "min_average_precision": 0.9,
                "max_mean_absolute_probability_error": 0.05,
                "max_latency_p95_ms": 10.0,
            },
            "rows": [
                {
                    "index": 0,
                    "image_sha256": hashes[0],
                    "label": 1,
                    "reference_logit": 0.25,
                },
                {
                    "index": 1,
                    "image_sha256": hashes[1],
                    "label": 0,
                    "reference_logit": -0.5,
                },
            ],
        }
        self.plan = {**plan_without_id, "plan_id": _sha256_json(plan_without_id)}
        self.plan_path = self.root / "plan.json"
        self.plan_path.write_text(
            json.dumps(self.plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_letterbox_and_pack_layout(self) -> None:
        pack_path = self.root / "inputs.pack"
        rows_path = self.root / "rows.tsv"
        result = pi.prepare_inputs(
            plan_path=self.plan_path,
            manifest_path=self.manifest_path,
            candidate_sidecar_path=self.sidecar_path,
            output_pack=pack_path,
            output_rows=rows_path,
        )
        self.assertEqual(result["n_rows"], 2)
        self.assertEqual(result["height"], self.height)
        self.assertEqual(result["width"], self.width)
        self.assertEqual(result["channels"], 3)

        raw = pack_path.read_bytes()
        self.assertEqual(raw[:8], b"RKNNIN01")
        n_rows, height, width, channels = struct.unpack_from("<QQQQ", raw, 8)
        self.assertEqual((n_rows, height, width, channels), (2, self.height, self.width, 3))
        floats = struct.unpack_from(f"<{n_rows * height * width * channels}f", raw, 40)
        self.assertEqual(len(floats), 2 * self.height * self.width * 3)
        self.assertEqual(len(raw), 40 + len(floats) * 4)

        # Independently recompute first image NHWC and compare at float32 precision.
        with Image.open(self.images[0]) as image:
            expected = pi.preprocess_nhwc(image, self.height, self.width)
        expected_f32 = list(struct.unpack(f"<{len(expected)}f", struct.pack(f"<{len(expected)}f", *expected)))
        self.assertEqual(list(floats[: len(expected_f32)]), expected_f32)

        self.assertEqual(
            rows_path.read_text(encoding="utf-8").splitlines(),
            [
                "index\timage_sha256",
                f"0\t{self.plan['rows'][0]['image_sha256']}",
                f"1\t{self.plan['rows'][1]['image_sha256']}",
            ],
        )
        # Path-free: no filesystem paths leaked into rows TSV.
        blob = rows_path.read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), blob)
        self.assertNotIn(".png", blob)

    def test_hash_mismatch_fails(self) -> None:
        # Corrupt one image after plan creation.
        Image.new("RGB", (17, 9), (1, 2, 3)).save(self.images[0])
        with self.assertRaises(ValueError):
            pi.prepare_inputs(
                plan_path=self.plan_path,
                manifest_path=self.manifest_path,
                candidate_sidecar_path=self.sidecar_path,
                output_pack=self.root / "x.pack",
                output_rows=self.root / "x.tsv",
            )

    def test_unsupported_preprocessing_fails(self) -> None:
        bad = dict(self.sidecar)
        bad["preprocessing"] = {
            **pi.SUPPORTED_PREPROCESSING,
            "interpolation": "nearest",
        }
        bad_path = self.root / "bad_sidecar.json"
        bad_path.write_text(json.dumps(bad, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            pi.prepare_inputs(
                plan_path=self.plan_path,
                manifest_path=self.manifest_path,
                candidate_sidecar_path=bad_path,
                output_pack=self.root / "x.pack",
                output_rows=self.root / "x.tsv",
            )

    def test_cli_success(self) -> None:
        pack_path = self.root / "cli.pack"
        rows_path = self.root / "cli_rows.tsv"
        code = pi.main(
            [
                "--plan",
                str(self.plan_path),
                "--manifest",
                str(self.manifest_path),
                "--candidate-sidecar",
                str(self.sidecar_path),
                "--output-pack",
                str(pack_path),
                "--output-rows",
                str(rows_path),
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue(pack_path.is_file())
        self.assertTrue(rows_path.is_file())


if __name__ == "__main__":
    unittest.main()
