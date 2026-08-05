from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST_DIR = ROOT / "host"
if str(HOST_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_DIR))

import run_inference as ri  # noqa: E402


class ProtocolTests(unittest.TestCase):
    def test_fnv1a_known_vector(self) -> None:
        self.assertEqual(ri.fnv1a(b"hello"), 0x4F9F2CAB)

    def test_encode_frame_layout(self) -> None:
        payload = bytes([1, 2, 3, 4, 5, 6])
        frame = ri.encode_frame(7, payload)
        self.assertEqual(frame[:4], b"EDL1")
        index, checksum = struct.unpack_from("<II", frame, 4)
        self.assertEqual(index, 7)
        self.assertEqual(checksum, ri.fnv1a(payload))
        self.assertEqual(frame[12:], payload)

    def test_parse_ready_and_result(self) -> None:
        kind, payload = ri.parse_protocol_line(
            'EDL1_READY {"payload_bytes":12,"width":2,"height":2,"channels":3,'
            '"dtype":"int8","model_sha256":"' + "3" * 64 + '"}'
        )
        self.assertEqual(kind, "ready")
        ri.validate_ready(payload, width=2, height=2, runtime_artifact_sha256="3" * 64)

        kind, result = ri.parse_protocol_line(
            'EDL1_RESULT {"index":1,"input_hash":99,"request_index":1,'
            '"input_checksum":99,"logit":0.5,"inference_us":1234,"temperature_c":null}'
        )
        self.assertEqual(kind, "result")
        ri.validate_result(result, index=1, input_checksum=99)
        self.assertIsNone(result["temperature_c"])

    def test_parse_rejections(self) -> None:
        with self.assertRaises(ValueError):
            ri.parse_protocol_line("HELLO {}")
        with self.assertRaises(ValueError):
            ri.parse_protocol_line('EDL1_READY {"payload_bytes":NaN}')
        with self.assertRaises(ValueError):
            ri.validate_ready(
                {
                    "payload_bytes": 12,
                    "width": 2,
                    "height": 2,
                    "channels": 3,
                    "dtype": "int8",
                    "model_sha256": "3" * 64,
                },
                width=4,
                height=2,
                runtime_artifact_sha256="3" * 64,
            )
        with self.assertRaisesRegex(ValueError, "planned runtime artifact"):
            ri.validate_ready(
                {
                    "payload_bytes": 12,
                    "width": 2,
                    "height": 2,
                    "channels": 3,
                    "dtype": "int8",
                    "model_sha256": "4" * 64,
                },
                width=2,
                height=2,
                runtime_artifact_sha256="3" * 64,
            )
        with self.assertRaises(ValueError):
            ri.validate_result(
                {"index": 0, "input_checksum": 1, "logit": 0.1, "inference_us": 10},
                index=0,
                input_checksum=2,
            )
        with self.assertRaises(ValueError):
            ri.validate_result(
                {"index": 0, "input_checksum": 1, "logit": True, "inference_us": 10},
                index=0,
                input_checksum=1,
            )
        with self.assertRaises(ValueError):
            ri.validate_result(
                {
                    "index": 0,
                    "input_checksum": 1,
                    "logit": 0.1,
                    "inference_us": 10,
                    "temperature_c": "hot",
                },
                index=0,
                input_checksum=1,
            )
        with self.assertRaises(RuntimeError):
            ri.wait_for_kind(lambda _t: 'EDL1_ERROR {"error":"checksum_mismatch"}', "ready", 0.2)

    def _write_plan_and_images(self, directory: Path, digests: list[str], paths: list[Path]) -> Path:
        manifest = directory / "manifest.jsonl"
        manifest.write_text(
            "".join(
                json.dumps({"image": str(image), "split": "validation", "label": "yes" if index % 2 else "no"})
                + "\n"
                for index, image in enumerate(paths)
            ),
            encoding="utf-8",
        )
        plan_without_id = {
            "schema_version": 1,
            "artifact_role": "hardware_validation_plan",
            "deployment_approved": False,
            "candidate": {
                "candidate_sha256": "b" * 64,
                "onnx_sha256": "c" * 64,
                "source_manifest_sha256": "d" * 64,
                "teacher_artifact_sha256": "e" * 64,
            },
            "selection": {
                "score_artifact_sha256": "f" * 64,
                "manifest_sha256": ri.file_sha256(manifest),
                "split": "validation",
                "ordered_paths_sha256": ri._ordered_paths_sha256([str(path) for path in paths]),
                "row_count": len(digests),
            },
            "runtime": {
                "runtime_artifact_sha256": "3" * 64,
                "target": "esp32s3",
                "runtime_name": "esp-dl",
                "runtime_version": "3.3.0",
            },
            "source_threshold": 0.5,
            "acceptance_gates": {
                "min_average_precision": 0.9,
                "max_mean_absolute_probability_error": 0.05,
                "max_latency_p95_ms": 1000.0,
            },
            "rows": [
                {
                    "index": index,
                    "image_sha256": digest,
                    "label": index % 2,
                    "reference_logit": float(index) - 0.5,
                }
                for index, digest in enumerate(digests)
            ],
        }
        # Ensure both labels present.
        plan_without_id["rows"][0]["label"] = 0
        plan_without_id["rows"][-1]["label"] = 1
        plan = {**plan_without_id, "plan_id": ri._sha256_json(plan_without_id)}
        path = directory / "plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        return path

    def test_plan_manifest_hash_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            images = []
            digests = []
            for index in range(2):
                image = directory / f"img-{index}.bin"
                image.write_bytes(f"payload-{index}".encode())
                images.append(image)
                digests.append(ri.file_sha256(image))
            plan_path = self._write_plan_and_images(directory, digests, images)
            plan = ri.load_hardware_plan(plan_path)
            aligned = ri.align_manifest_to_plan(plan, ri.load_manifest(directory / "manifest.jsonl"))
            self.assertEqual([item["image_sha256"] for item in aligned], digests)

            # Corrupt one image after plan creation.
            images[1].write_bytes(b"mutated")
            with self.assertRaises(ValueError):
                ri.align_manifest_to_plan(plan, ri.load_manifest(directory / "manifest.jsonl"))

    def test_plan_id_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            images = []
            digests = []
            for index in range(2):
                image = directory / f"img-{index}.bin"
                image.write_bytes(f"payload-{index}".encode())
                images.append(image)
                digests.append(ri.file_sha256(image))
            plan_path = self._write_plan_and_images(directory, digests, images)
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            plan["source_threshold"] = 0.25
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "plan_id"):
                ri.load_hardware_plan(plan_path)

    def test_fake_fragmented_serial_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            from PIL import Image

            images = []
            digests = []
            for index in range(2):
                image_path = directory / f"img-{index}.png"
                Image.new("RGB", (4, 3), (index * 40, 10, 200)).save(image_path)
                images.append(image_path)
                digests.append(ri.file_sha256(image_path))
            plan_path = self._write_plan_and_images(directory, digests, images)
            plan = ri.load_hardware_plan(plan_path)
            aligned = ri.align_manifest_to_plan(plan, ri.load_manifest(directory / "manifest.jsonl"))

            width, height = 2, 2
            responses: list[bytes] = []
            # Fragment READY across chunks.
            ready = (
                b'EDL1_READY {"payload_bytes":12,"width":2,"height":2,'
                b'"channels":3,"dtype":"int8","model_sha256":"'
                + b"3" * 64
                + b'"}\n'
            )
            responses.extend([ready[:11], ready[11:20], ready[20:]])
            for item in aligned:
                payload = ri.letterbox_rgb_bytes(item["image"], width, height)
                checksum = ri.fnv1a(payload)
                body = (
                    f'EDL1_RESULT {{"index":{item["index"]},"input_hash":{checksum},'
                    f'"request_index":{item["index"]},"input_checksum":{checksum},'
                    f'"logit":{0.25 + item["index"]},'
                    f'"inference_us":{1500 + item["index"] * 100},'
                    f'"raw":{item["index"]},"temperature_c":null,'
                    f'"internal_free_bytes":1000,"spiram_free_bytes":2000}}\n'
                ).encode()
                # Fragment result lines.
                mid = len(body) // 2
                responses.extend([body[:mid], body[mid:]])

            transport = ri.FakeSerial(responses)
            output = directory / "observations.jsonl"
            # Pre-seed a destination that must survive failure paths and be replaced only on success.
            output.write_text("stale\n", encoding="utf-8")
            records = ri.run_inference(
                plan_path=plan_path,
                manifest_path=directory / "manifest.jsonl",
                port="fake",
                output_path=output,
                width=width,
                height=height,
                transport=transport,
                progress=None,
            )
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0]["record_type"], "run")
            self.assertEqual(set(records[0]), ri._RUN_FIELDS)
            self.assertEqual(records[0]["plan_id"], plan["plan_id"])
            self.assertEqual(records[0]["target"], "esp32s3")
            for index, record in enumerate(records[1:]):
                self.assertEqual(set(record), ri._OBSERVATION_FIELDS)
                self.assertEqual(record["index"], index)
                self.assertEqual(record["image_sha256"], digests[index])
                self.assertNotIn("probability", record)
                self.assertNotIn("temperature_c", record)
                self.assertNotIn("image", record)
            text = output.read_text(encoding="utf-8")
            self.assertNotIn("stale", text)
            self.assertEqual(len(transport.writes), 2)
            self.assertTrue(transport.writes[0].startswith(b"EDL1"))

    def test_atomic_failure_preserves_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            from PIL import Image

            images = []
            digests = []
            for index in range(2):
                image_path = directory / f"img-{index}.png"
                Image.new("RGB", (3, 3), (index * 10, 20, 30)).save(image_path)
                images.append(image_path)
                digests.append(ri.file_sha256(image_path))
            plan_path = self._write_plan_and_images(directory, digests, images)
            output = directory / "observations.jsonl"
            output.write_text("keep-me\n", encoding="utf-8")

            # READY only; never emits RESULT -> timeout before atomic replace.
            transport = ri.FakeSerial(
                [
                    b'EDL1_READY {"payload_bytes":12,"width":2,"height":2,'
                    b'"channels":3,"dtype":"int8","model_sha256":"'
                    + b"3" * 64
                    + b'"}\n'
                ]
            )
            with self.assertRaises(TimeoutError):
                ri.run_inference(
                    plan_path=plan_path,
                    manifest_path=directory / "manifest.jsonl",
                    port="fake",
                    output_path=output,
                    width=2,
                    height=2,
                    transport=transport,
                    result_timeout=0.05,
                    progress=None,
                )
            self.assertEqual(output.read_text(encoding="utf-8"), "keep-me\n")


if __name__ == "__main__":
    unittest.main()
