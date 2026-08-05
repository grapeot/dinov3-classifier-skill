from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dinov3_classifier import hardware_validation as hv
from dinov3_classifier.data import file_sha256
from dinov3_classifier.training import select_f1_threshold


def _sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-values))


@pytest.fixture
def hardware_inputs(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate.onnx"
    candidate.write_bytes(b"synthetic-onnx")
    runtime = tmp_path / "runtime.bin"
    runtime.write_bytes(b"synthetic-runtime")
    images = []
    for index in range(4):
        image = tmp_path / f"image-{index}.bin"
        image.write_bytes(f"image-{index}".encode())
        images.append(image)
    manifest = tmp_path / "manifest.jsonl"
    labels = ["no", "yes", "no", "yes"]
    manifest.write_text(
        "".join(
            json.dumps({"image": str(image), "split": "validation", "label": label}) + "\n"
            for image, label in zip(images, labels)
        ),
        encoding="utf-8",
    )
    sidecar = {
        "candidate_sha256": "c" * 64,
        "onnx_sha256": file_sha256(candidate),
        "manifest_sha256": "a" * 64,
        "teacher_artifact_sha256": "b" * 64,
        "image_size_hw": [16, 32],
        "preprocessing": {"resize": "letterbox"},
        "validation_operating_point": {"threshold": 0.5},
    }
    monkeypatch.setattr(hv, "load_student_candidate_sidecar", lambda path: dict(sidecar))
    logits = np.asarray([-4.0, 4.0, -1.0, 1.0], dtype=np.float32)
    paths = [str(path) for path in images]
    ordered_paths_sha256 = hv._ordered_paths_sha256(paths)
    scores = tmp_path / "scores.npz"
    np.savez(
        scores,
        schema_version=np.asarray(1),
        artifact_role=np.asarray("candidate_score"),
        deployment_approved=np.asarray(False),
        paths=np.asarray(paths),
        image_sha256=np.asarray([file_sha256(path) for path in images]),
        ordered_paths_sha256=np.asarray(ordered_paths_sha256),
        universe_sha256=np.asarray(ordered_paths_sha256),
        logits=logits,
        probs=_sigmoid(logits).astype(np.float32),
        candidate_sha256=np.asarray(sidecar["candidate_sha256"]),
        candidate_artifact_sha256=np.asarray(file_sha256(candidate)),
        classifier_sha256=np.asarray(sidecar["candidate_sha256"]),
        candidate_format=np.asarray("onnx"),
        manifest_sha256=np.asarray(file_sha256(manifest)),
        source_manifest_sha256=np.asarray(sidecar["manifest_sha256"]),
        teacher_artifact_sha256=np.asarray(sidecar["teacher_artifact_sha256"]),
        split=np.asarray("validation"),
        image_size_hw=np.asarray(sidecar["image_size_hw"], dtype=np.int64),
        preprocessing=np.asarray(json.dumps(sidecar["preprocessing"], sort_keys=True)),
        runtime=np.asarray(json.dumps({"backend": "onnxruntime", "device": "cpu"})),
        onnx_sha256=np.asarray(file_sha256(candidate)),
    )
    return {
        "candidate": candidate,
        "runtime": runtime,
        "images": images,
        "manifest": manifest,
        "scores": scores,
        "sidecar": sidecar,
        "logits": logits,
    }


def _create_plan(inputs, output: Path, **overrides):
    arguments = {
        "candidate_onnx": inputs["candidate"],
        "scores": inputs["scores"],
        "manifest": inputs["manifest"],
        "split": "validation",
        "runtime_artifact": inputs["runtime"],
        "target": "synthetic-target",
        "runtime_name": "vendor-runtime",
        "runtime_version": "1.2.3",
        "min_average_precision": 0.9,
        "max_mean_absolute_probability_error": 0.01,
        "max_latency_p95_ms": 10.0,
        "output": output,
    }
    arguments.update(overrides)
    return hv.create_hardware_plan(**arguments)


def _write_observations(path: Path, plan: dict, logits=None, latencies=None, mutate=None):
    logits = np.asarray(logits if logits is not None else [row["reference_logit"] for row in plan["rows"]])
    latencies = np.asarray(latencies if latencies is not None else [1.0, 2.0, 3.0, 4.0])
    records = [
        {
            "record_type": "run",
            "schema_version": 1,
            "plan_id": plan["plan_id"],
            **plan["runtime"],
        }
    ]
    records.extend(
        {
            "record_type": "observation",
            "index": row["index"],
            "image_sha256": row["image_sha256"],
            "logit": float(logit),
            "inference_ms": float(latency),
        }
        for row, logit, latency in zip(plan["rows"], logits, latencies)
    )
    if mutate:
        mutate(records)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_create_plan_is_deterministic_strict_and_path_free(hardware_inputs, tmp_path):
    first = _create_plan(hardware_inputs, tmp_path / "first.json")
    second = _create_plan(hardware_inputs, tmp_path / "second.json")

    assert first == second
    assert first["artifact_role"] == "hardware_validation_plan"
    assert first["deployment_approved"] is False
    assert first["plan_id"] == hv._sha256_json({key: value for key, value in first.items() if key != "plan_id"})
    assert first["selection"]["score_artifact_sha256"] == file_sha256(hardware_inputs["scores"])
    assert [row["index"] for row in first["rows"]] == list(range(4))
    assert all(set(row) == hv._ROW_FIELDS for row in first["rows"])
    rendered = json.dumps(first)
    assert str(tmp_path) not in rendered
    assert all("image" not in key or key == "image_sha256" for row in first["rows"] for key in row)


def test_evaluate_hardware_passes_and_reports_path_free_metrics(hardware_inputs, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path)
    observations = tmp_path / "observations.jsonl"
    _write_observations(observations, plan)
    result_path = tmp_path / "result.json"

    result = hv.evaluate_hardware(
        plan=plan_path,
        candidate_onnx=hardware_inputs["candidate"],
        runtime_artifact=hardware_inputs["runtime"],
        observations=observations,
        output=result_path,
    )

    assert result["status"] == "pass"
    assert result["deployment_approved"] is False
    assert result["plan_sha256"] == file_sha256(plan_path)
    assert result["observations_sha256"] == file_sha256(observations)
    assert result["metrics"]["hardware_average_precision"] == pytest.approx(1.0)
    assert result["metrics"]["parity"]["mean_absolute_probability_error"] == 0.0
    assert result["metrics"]["latency_ms"] == pytest.approx(
        {"min": 1.0, "mean": 2.5, "p50": 2.5, "p95": 3.85, "p99": 3.97, "max": 4.0}
    )
    assert all(gate["passed"] for gate in result["acceptance_gates"].values())
    rendered = result_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in rendered
    assert '"rows"' not in rendered and '"label"' not in rendered


def test_gate_failure_writes_result_and_cli_returns_one(hardware_inputs, tmp_path):
    from dinov3_classifier import cli

    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path, max_latency_p95_ms=1.0)
    observations = tmp_path / "observations.jsonl"
    _write_observations(observations, plan)
    output = tmp_path / "result.json"

    exit_code = cli.main(
        [
            "evaluate-hardware",
            "--plan",
            str(plan_path),
            "--candidate-onnx",
            str(hardware_inputs["candidate"]),
            "--runtime-artifact",
            str(hardware_inputs["runtime"]),
            "--observations",
            str(observations),
            "--output",
            str(output),
        ]
    )

    assert exit_code == 1
    result = json.loads(output.read_text())
    assert result["status"] == "fail"
    assert result["acceptance_gates"]["max_latency_p95_ms"]["passed"] is False


def test_hardware_threshold_is_reselected_independently(hardware_inputs, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path, max_mean_absolute_probability_error=1.0)
    observations = tmp_path / "observations.jsonl"
    hardware_logits = np.asarray([-3.0, 0.2, -2.0, 2.0])
    _write_observations(observations, plan, logits=hardware_logits)

    result = hv.evaluate_hardware(
        plan=plan_path,
        candidate_onnx=hardware_inputs["candidate"],
        runtime_artifact=hardware_inputs["runtime"],
        observations=observations,
        output=tmp_path / "result.json",
    )
    expected = select_f1_threshold(np.asarray([0, 1, 0, 1]), _sigmoid(hardware_logits))["threshold"]
    assert result["hardware_selected_threshold"] == pytest.approx(expected)
    assert result["hardware_selected_threshold"] != result["source_threshold"]
    assert result["metrics"]["reference_at_source_threshold"]["threshold"] == 0.5
    assert result["metrics"]["hardware_at_source_threshold"]["threshold"] == 0.5


def test_hardware_cli_parser_dispatches_both_commands(monkeypatch):
    from dinov3_classifier import cli

    calls = []

    def fake_create(args):
        calls.append((args.command, vars(args)))
        return 7

    def fake_evaluate(args):
        calls.append((args.command, vars(args)))
        return 8

    monkeypatch.setattr(cli, "cmd_create_hardware_plan", fake_create)
    monkeypatch.setattr(cli, "cmd_evaluate_hardware", fake_evaluate)
    assert cli.main(
        [
            "create-hardware-plan",
            "--candidate-onnx", "candidate.onnx",
            "--scores", "scores.npz",
            "--manifest", "manifest.jsonl",
            "--split", "validation",
            "--runtime-artifact", "runtime.bin",
            "--target", "target",
            "--runtime-name", "runtime",
            "--runtime-version", "1.0",
            "--min-average-precision", "0.9",
            "--max-mean-absolute-probability-error", "0.1",
            "--max-latency-p95-ms", "10",
            "--output", "plan.json",
        ]
    ) == 7
    assert cli.main(
        [
            "evaluate-hardware",
            "--plan", "plan.json",
            "--candidate-onnx", "candidate.onnx",
            "--runtime-artifact", "runtime.bin",
            "--observations", "observations.jsonl",
            "--output", "result.json",
        ]
    ) == 8
    assert [call[0] for call in calls] == ["create-hardware-plan", "evaluate-hardware"]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda records: records[1].update(extra=True), "fields must be exactly"),
        (lambda records: records[1].update(logit=True), "finite number, not bool"),
        (lambda records: records[1].update(inference_ms=0), "positive and finite"),
        (lambda records: records.pop(), "missing or extra"),
        (lambda records: records.__setitem__(slice(1, 3), [records[2], records[1]]), "plan order"),
        (lambda records: records[0].update(target="other-target"), "identity mismatch"),
    ],
)
def test_observation_schema_and_coverage_fail_without_result(
    hardware_inputs, tmp_path, mutation, message
):
    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path)
    observations = tmp_path / "observations.jsonl"
    _write_observations(observations, plan, mutate=mutation)
    output = tmp_path / "result.json"

    with pytest.raises(ValueError, match=message):
        hv.evaluate_hardware(
            plan=plan_path,
            candidate_onnx=hardware_inputs["candidate"],
            runtime_artifact=hardware_inputs["runtime"],
            observations=observations,
            output=output,
        )
    assert not output.exists()


def test_observation_nonfinite_json_is_rejected(hardware_inputs, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path)
    observations = tmp_path / "observations.jsonl"
    _write_observations(observations, plan)
    text = observations.read_text().replace('"logit": -4.0', '"logit": NaN', 1)
    observations.write_text(text)
    output = tmp_path / "result.json"

    with pytest.raises(ValueError, match="non-finite JSON number"):
        hv.evaluate_hardware(
            plan=plan_path,
            candidate_onnx=hardware_inputs["candidate"],
            runtime_artifact=hardware_inputs["runtime"],
            observations=observations,
            output=output,
        )
    assert not output.exists()


def test_evaluation_rejects_artifact_hash_drift_without_result(hardware_inputs, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path)
    observations = tmp_path / "observations.jsonl"
    _write_observations(observations, plan)
    hardware_inputs["runtime"].write_bytes(b"changed-runtime")
    output = tmp_path / "result.json"

    with pytest.raises(ValueError, match="runtime artifact hash mismatch"):
        hv.evaluate_hardware(
            plan=plan_path,
            candidate_onnx=hardware_inputs["candidate"],
            runtime_artifact=hardware_inputs["runtime"],
            observations=observations,
            output=output,
        )
    assert not output.exists()


def test_evaluation_rejects_sidecar_threshold_drift_without_result(hardware_inputs, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path)
    observations = tmp_path / "observations.jsonl"
    _write_observations(observations, plan)
    hardware_inputs["sidecar"]["validation_operating_point"]["threshold"] = 0.4
    output = tmp_path / "result.json"

    with pytest.raises(ValueError, match="source threshold mismatch"):
        hv.evaluate_hardware(
            plan=plan_path,
            candidate_onnx=hardware_inputs["candidate"],
            runtime_artifact=hardware_inputs["runtime"],
            observations=observations,
            output=output,
        )
    assert not output.exists()


def test_create_rejects_stale_image_hash_and_reordered_paths(hardware_inputs, tmp_path):
    hardware_inputs["images"][0].write_bytes(b"changed-image")
    with pytest.raises(ValueError, match="current image contents"):
        _create_plan(hardware_inputs, tmp_path / "stale.json")
    assert not (tmp_path / "stale.json").exists()

    hardware_inputs["images"][0].write_bytes(b"image-0")
    with np.load(hardware_inputs["scores"], allow_pickle=False) as current:
        payload = {key: current[key] for key in current.files}
    payload["paths"] = payload["paths"][[1, 0, 2, 3]]
    np.savez(hardware_inputs["scores"], **payload)
    with pytest.raises(ValueError, match="selected manifest path order"):
        _create_plan(hardware_inputs, tmp_path / "reordered.json")


def test_create_rejects_nonfinite_scores_unknown_fields_and_unsafe_identity(
    hardware_inputs, tmp_path
):
    with pytest.raises(ValueError, match="non-path ASCII identifier"):
        _create_plan(hardware_inputs, tmp_path / "unsafe.json", target="/private/device")

    with np.load(hardware_inputs["scores"], allow_pickle=False) as current:
        payload = {key: current[key] for key in current.files}
    payload["unknown"] = np.asarray("field")
    np.savez(hardware_inputs["scores"], **payload)
    with pytest.raises(ValueError, match="exact current score-student"):
        _create_plan(hardware_inputs, tmp_path / "unknown.json")

    payload.pop("unknown")
    payload["logits"] = payload["logits"].copy()
    payload["logits"][0] = np.nan
    np.savez(hardware_inputs["scores"], **payload)
    with pytest.raises(ValueError, match="must be finite"):
        _create_plan(hardware_inputs, tmp_path / "nonfinite.json")


def test_plan_unknown_field_and_id_tampering_fail_without_result(hardware_inputs, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _create_plan(hardware_inputs, plan_path)
    observations = tmp_path / "observations.jsonl"
    _write_observations(observations, plan)
    output = tmp_path / "result.json"

    plan["unknown"] = True
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="fields must be exactly"):
        hv.evaluate_hardware(
            plan=plan_path,
            candidate_onnx=hardware_inputs["candidate"],
            runtime_artifact=hardware_inputs["runtime"],
            observations=observations,
            output=output,
        )
    assert not output.exists()

    plan.pop("unknown")
    plan["source_threshold"] = 0.25
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="plan_id"):
        hv.evaluate_hardware(
            plan=plan_path,
            candidate_onnx=hardware_inputs["candidate"],
            runtime_artifact=hardware_inputs["runtime"],
            observations=observations,
            output=output,
        )
