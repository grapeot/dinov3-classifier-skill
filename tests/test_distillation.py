"""Synthetic contracts for CNN student distillation."""

from __future__ import annotations

import json
import hashlib
from argparse import Namespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn


def _save_probe(path, in_dim: int = 2, *, manifest=None, split="train", training_paths=None):
    from dinov3_classifier.training import LinearProbe

    probe = LinearProbe(in_dim=in_dim)
    with torch.no_grad():
        probe.heads[0].weight.copy_(torch.tensor([[2.0, -1.0]]))
        probe.heads[0].bias.copy_(torch.tensor([0.5]))
    metadata = {"image_size": "32x16"}
    if manifest is not None:
        normalized_paths = sorted(str(value) for value, _ in training_paths)
        metadata.update(
            {
                "training_split": split,
                "training_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "training_paths_sha256": hashlib.sha256(
                    json.dumps(normalized_paths, separators=(",", ":")).encode()
                ).hexdigest(),
                "training_rows_sha256": hashlib.sha256(
                    json.dumps(
                        [
                            {"image": value, "label": label, "split": split}
                            for value, label in sorted(training_paths)
                        ],
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
            }
        )
    probe.save(str(path), metadata=metadata)


def test_export_teacher_selects_complete_train_strata(tmp_path):
    from dinov3_classifier.distillation import export_teacher_artifact, load_teacher_artifact

    embeddings = tmp_path / "embeddings.npz"
    paths = np.array(
        [
            "/frames/20260724/a.jpg",
            "/frames/20260724/b.jpg",
            "/frames/20260725/c.jpg",
        ]
    )
    features = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    np.savez(
        embeddings,
        features=features,
        paths=paths,
        image_sha256=np.array(["hash-a", "hash-b", "hash-c"]),
        image_size=np.array("32x16"),
    )
    probe = tmp_path / "probe.pt"
    _save_probe(probe)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": paths[0], "date": "20260724", "split": "train", "label": "yes"})
        + "\n"
        + json.dumps({"image": paths[2], "date": "20260725", "split": "validation", "label": "no"})
        + "\n"
    )
    _save_probe(probe, manifest=manifest, training_paths=[(paths[0], "yes")])

    output = tmp_path / "teacher.npz"
    metadata = export_teacher_artifact(embeddings, probe, manifest, output)
    artifact = load_teacher_artifact(output)

    assert metadata["rows"] == 2
    assert artifact["paths"].tolist() == paths[:2].tolist()
    np.testing.assert_allclose(artifact["logits"], np.array([0.5, 2.5], dtype=np.float32))
    assert set(artifact["splits"]) == {"train"}
    assert metadata["classifier_sha256"]
    assert metadata["embeddings_sha256"]


def test_export_teacher_labeled_only_uses_exact_manifest_paths(tmp_path):
    from dinov3_classifier.distillation import export_teacher_artifact, load_teacher_artifact

    paths = np.array(["/frames/20260724/a.jpg", "/frames/20260724/b.jpg"])
    embeddings = tmp_path / "embeddings.npz"
    np.savez(
        embeddings,
        features=np.ones((2, 2), dtype=np.float32),
        paths=paths,
        image_sha256=np.array(["hash-a", "hash-b"]),
        image_size=np.array("32x16"),
    )
    probe = tmp_path / "probe.pt"
    _save_probe(probe)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": paths[1], "date": "20260724", "split": "train", "label": "no"})
        + "\n"
    )
    _save_probe(probe, manifest=manifest, training_paths=[(paths[1], "no")])
    output = tmp_path / "teacher.npz"

    export_teacher_artifact(embeddings, probe, manifest, output, labeled_only=True)
    artifact = load_teacher_artifact(output)
    assert artifact["paths"].tolist() == [paths[1]]


def test_export_teacher_rejects_stratum_crossing_splits(tmp_path):
    from dinov3_classifier.distillation import export_teacher_artifact

    embeddings = tmp_path / "embeddings.npz"
    np.savez(
        embeddings,
        features=np.ones((2, 2), dtype=np.float32),
        paths=np.array(["/frames/20260724/a.jpg", "/frames/20260724/b.jpg"]),
        image_sha256=np.array(["hash-a", "hash-b"]),
        image_size=np.array("32x16"),
    )
    probe = tmp_path / "probe.pt"
    _save_probe(probe)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": "a.jpg", "date": "20260724", "split": "train", "label": "yes"})
        + "\n"
        + json.dumps({"image": "b.jpg", "date": "20260724", "split": "validation", "label": "no"})
        + "\n"
    )

    with pytest.raises(ValueError, match="cross split boundaries"):
        export_teacher_artifact(embeddings, probe, manifest, tmp_path / "teacher.npz")


def test_export_teacher_rejects_missing_labeled_embedding(tmp_path):
    from dinov3_classifier.distillation import export_teacher_artifact

    embedded_path = "/frames/20260724/a.jpg"
    missing_path = "/frames/20260724/b.jpg"
    embeddings = tmp_path / "embeddings.npz"
    np.savez(
        embeddings,
        features=np.ones((1, 2), dtype=np.float32),
        paths=np.array([embedded_path]),
        image_sha256=np.array(["hash-a"]),
        image_size=np.array("32x16"),
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": embedded_path, "date": "20260724", "split": "train", "label": "yes"})
        + "\n"
        + json.dumps({"image": missing_path, "date": "20260724", "split": "train", "label": "no"})
        + "\n"
    )
    probe = tmp_path / "probe.pt"
    _save_probe(
        probe,
        manifest=manifest,
        training_paths=[(embedded_path, "yes"), (missing_path, "no")],
    )

    with pytest.raises(ValueError, match="missing from the embedding cache"):
        export_teacher_artifact(embeddings, probe, manifest, tmp_path / "teacher.npz")


def test_export_teacher_supports_full_universe_session_strata(tmp_path):
    from dinov3_classifier.distillation import export_teacher_artifact, load_teacher_artifact

    paths = np.array(["/frames/a.jpg", "/frames/b.jpg", "/frames/c.jpg"])
    embeddings = tmp_path / "embeddings.npz"
    np.savez(
        embeddings,
        features=np.ones((3, 2), dtype=np.float32),
        paths=paths,
        image_sha256=np.array(["hash-a", "hash-b", "hash-c"]),
        image_size=np.array("32x16"),
    )
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"image": paths[0], "session": "s1", "split": "train", "label": "yes"},
        {"image": paths[1], "session": "s1", "split": "train"},
        {"image": paths[2], "session": "s2", "split": "validation", "label": "no"},
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    probe = tmp_path / "probe.pt"
    _save_probe(probe, manifest=manifest, training_paths=[(paths[0], "yes")])

    output = tmp_path / "teacher.npz"
    export_teacher_artifact(embeddings, probe, manifest, output, strata_key="session")

    assert load_teacher_artifact(output)["paths"].tolist() == paths[:2].tolist()


def test_distillation_loss_masks_unlabeled_rows_and_backpropagates():
    from dinov3_classifier.distillation import compute_distillation_loss

    student_logits = torch.tensor([0.2, -0.4], requires_grad=True)
    projected = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    teacher_logits = torch.tensor([1.0, -1.0])
    teacher_features = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    hard_labels = torch.tensor([1.0, float("nan")])
    loss, components = compute_distillation_loss(
        student_logits,
        projected,
        teacher_logits,
        teacher_features,
        hard_labels,
        torch.zeros(2),
        hard_weight=1.0,
        logit_weight=1.0,
        embedding_weight=0.25,
        temperature=2.0,
    )
    loss.backward()

    assert set(components) == {"hard", "logit", "embedding"}
    assert components["embedding"] == pytest.approx(0.0)
    assert student_logits.grad is not None
    assert projected.grad is not None


def test_distillation_loss_rejects_invalid_temperature():
    from dinov3_classifier.distillation import compute_distillation_loss

    with pytest.raises(ValueError, match="temperature"):
        compute_distillation_loss(
            torch.zeros(1),
            None,
            torch.zeros(1),
            torch.zeros(1, 2),
            torch.tensor([float("nan")]),
            torch.zeros(2),
            hard_weight=0,
            logit_weight=1,
            embedding_weight=0,
            temperature=0,
        )


def test_distillation_loss_rejects_nonfinite_weight():
    from dinov3_classifier.distillation import compute_distillation_loss

    with pytest.raises(ValueError, match="finite"):
        compute_distillation_loss(
            torch.zeros(1),
            None,
            torch.zeros(1),
            torch.zeros(1, 2),
            torch.tensor([float("nan")]),
            torch.zeros(2),
            hard_weight=0,
            logit_weight=float("nan"),
            embedding_weight=0,
            temperature=2,
        )


def test_sparse_hard_loss_has_global_weighting():
    from dinov3_classifier.distillation import compute_distillation_loss

    logits = torch.zeros(4)
    loss, components = compute_distillation_loss(
        logits,
        None,
        torch.zeros(4),
        torch.zeros(4, 2),
        torch.tensor([1.0, float("nan"), float("nan"), float("nan")]),
        torch.zeros(2),
        hard_weight=1,
        logit_weight=0,
        embedding_weight=0,
        temperature=2,
        hard_label_fraction=0.25,
    )

    assert float(loss) == pytest.approx(float(np.log(2)))
    assert components["hard"] == pytest.approx(float(loss))


def test_teacher_subsample_is_deterministic_and_keeps_labels():
    from dinov3_classifier.distillation import subsample_teacher_artifact

    artifact = {
        "features": np.arange(40, dtype=np.float32).reshape(20, 2),
        "logits": np.linspace(-3, 3, 20, dtype=np.float32),
        "paths": np.array([f"image-{index}" for index in range(20)]),
        "image_sha256": np.array([f"hash-{index}" for index in range(20)]),
        "strata": np.array(["a"] * 10 + ["b"] * 10),
        "splits": np.array(["train"] * 20),
        "metadata": {"rows": 20},
    }
    hard_labels = {"image-1": 1.0, "image-18": 0.0}

    first, first_metadata = subsample_teacher_artifact(
        artifact, hard_labels, 12, seed=42, logit_bins=4
    )
    second, second_metadata = subsample_teacher_artifact(
        artifact, hard_labels, 12, seed=42, logit_bins=4
    )

    assert first["paths"].tolist() == second["paths"].tolist()
    assert {"image-1", "image-18"}.issubset(first["paths"].tolist())
    assert set(first["strata"]) == {"a", "b"}
    assert first_metadata == second_metadata
    assert first_metadata["selected_rows"] == 12
    assert sum(first_metadata["selected_cell_counts"].values()) == 10
    assert all(count >= 1 for count in first_metadata["selected_cell_counts"].values())


def test_teacher_subsample_rejects_partial_cell_coverage():
    from dinov3_classifier.distillation import subsample_teacher_artifact

    artifact = {
        "features": np.ones((8, 2), dtype=np.float32),
        "logits": np.arange(8, dtype=np.float32),
        "paths": np.array([f"image-{index}" for index in range(8)]),
        "image_sha256": np.array([f"hash-{index}" for index in range(8)]),
        "strata": np.array(["a"] * 4 + ["b"] * 4),
        "splits": np.array(["train"] * 8),
        "metadata": {"rows": 8},
    }

    with pytest.raises(ValueError, match="each of the"):
        subsample_teacher_artifact(artifact, {}, 1, seed=42, logit_bins=2)


def test_distill_cli_forwards_teacher_sampling(monkeypatch, capsys):
    from dinov3_classifier import cli, distillation

    captured = {}

    def fake_train(**kwargs):
        captured.update(kwargs)
        return {"best_epoch": 1, "best_validation": {"ap": 0.9}}

    monkeypatch.setattr(distillation, "train_distillation_student", fake_train)
    args = Namespace(
        teacher_artifact="teacher.npz",
        manifest="manifest.jsonl",
        output_dir="run",
        architecture="tiny",
        image_size="224x128",
        train_split="train",
        validation_split="validation",
        epochs=2,
        batch_size=8,
        learning_rate=3e-4,
        weight_decay=1e-4,
        hard_weight=1.0,
        logit_weight=1.0,
        embedding_weight=0.25,
        temperature=2.0,
        balanced_hard=True,
        seed=73,
        patience=2,
        device="cpu",
        no_pretrained=True,
        no_augment=True,
        max_teacher_rows=12000,
        selection_seed=42,
    )

    cli.cmd_distill(args)

    assert captured["max_teacher_rows"] == 12000
    assert captured["selection_seed"] == 42
    assert captured["seed"] == 73
    assert captured["image_size"] == (128, 224)
    assert '"best_epoch": 1' in capsys.readouterr().out


def test_no_singleton_batch_sampler_keeps_every_row():
    from dinov3_classifier.distillation import NoSingletonBatchSampler

    batches = list(NoSingletonBatchSampler(list(range(3)), batch_size=2, seed=42))

    assert len(batches) == 1
    assert sorted(batches[0]) == [0, 1, 2]


def test_teacher_image_validation_rejects_mutation(tmp_path):
    from dinov3_classifier.distillation import sha256_file, validate_teacher_images

    image = tmp_path / "image.jpg"
    Image.new("RGB", (8, 8), "black").save(image)
    artifact = {
        "paths": np.array([str(image)]),
        "image_sha256": np.array([sha256_file(image)]),
    }
    Image.new("RGB", (8, 8), "white").save(image)

    with pytest.raises(ValueError, match="modified images"):
        validate_teacher_images(artifact)


class TinyBackbone(nn.Module):
    num_features = 4

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)

    def forward(self, images):
        return self.conv(images).mean(dim=(2, 3))


def _candidate_payload(distillation, model, timm_version: str, image_size=(16, 32)):
    return {
        "schema_version": distillation.STUDENT_CHECKPOINT_SCHEMA,
        "artifact_role": "candidate",
        "deployment_approved": False,
        "architecture": "tiny",
        "teacher_dim": 2,
        "student_feature_dim": model.feature_dim,
        "image_size_hw": image_size,
        "teacher_artifact_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "seed": 42,
        "teacher_selection": {"mode": "all", "selected_rows": 2},
        "timm_version": timm_version,
        "pretrained": False,
        "labels": {"negative": "no", "positive": "yes"},
        "preprocessing": distillation.STUDENT_PREPROCESSING,
        "validation_operating_point": {"threshold": 0.5},
        "training_config": {"epochs_requested": 1},
        "state_dict": distillation._candidate_state_dict(model),
    }


def test_student_cli_parser_and_dispatch(monkeypatch):
    from dinov3_classifier import cli

    calls = []

    def fake_command(args):
        calls.append((args.command, vars(args)))
        return 17

    monkeypatch.setattr(cli, "cmd_inspect_student", fake_command)
    assert cli.main(["inspect-student", "--checkpoint", "candidate.pt"]) == 17
    monkeypatch.setattr(cli, "cmd_export_student_candidate", fake_command)
    assert cli.main(
        [
            "export-student-candidate",
            "--checkpoint",
            "candidate.pt",
            "--output",
            "candidate.onnx",
        ]
    ) == 17
    monkeypatch.setattr(cli, "cmd_score_student", fake_command)
    assert cli.main(
        [
            "score-student",
            "--onnx",
            "candidate.onnx",
            "--manifest",
            "manifest.jsonl",
            "--split",
            "validation",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--output",
            "scores.npz",
        ]
    ) == 17

    assert [command for command, _ in calls] == [
        "inspect-student",
        "export-student-candidate",
        "score-student",
    ]
    assert calls[-1][1]["onnx"] == "candidate.onnx"
    assert calls[-1][1]["checkpoint"] is None


def test_inspect_student_validates_and_writes_machine_json(tmp_path, monkeypatch):
    from dinov3_classifier import distillation
    from dinov3_classifier.cli import cmd_inspect_student

    monkeypatch.setattr(distillation, "_create_backbone", lambda architecture, pretrained: TinyBackbone())
    monkeypatch.setattr(distillation, "_package_version", lambda name: "test-timm")
    model = distillation.DistillationStudent(
        "tiny", teacher_dim=2, image_size=(16, 32), pretrained=False, include_projector=False
    )
    checkpoint = tmp_path / "student_candidate.pt"
    torch.save(_candidate_payload(distillation, model, "test-timm"), checkpoint)
    output = tmp_path / "inspection.json"

    assert cmd_inspect_student(Namespace(checkpoint=str(checkpoint), output=str(output))) == 0
    report = json.loads(output.read_text())
    assert report["artifact_role"] == "candidate"
    assert report["deployment_approved"] is False
    assert report["checkpoint_sha256"] == distillation.sha256_file(checkpoint)
    assert report["validation"]["timm_runtime"] == "exact_match"
    assert report["state_dict"]["contains_projector"] is False


def test_inspect_student_rejects_schema_timm_and_metadata_mismatch(tmp_path, monkeypatch):
    from dinov3_classifier import distillation

    monkeypatch.setattr(distillation, "_create_backbone", lambda architecture, pretrained: TinyBackbone())
    model = distillation.DistillationStudent(
        "tiny", teacher_dim=2, image_size=(16, 32), pretrained=False, include_projector=False
    )
    checkpoint = tmp_path / "student_candidate.pt"
    payload = _candidate_payload(distillation, model, "required-timm")
    payload["artifact_role"] = "deployment"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="artifact_role"):
        distillation.inspect_student_candidate(checkpoint)

    payload["artifact_role"] = "candidate"
    torch.save(payload, checkpoint)
    monkeypatch.setattr(distillation, "_package_version", lambda name: "other-timm")
    with pytest.raises(ValueError, match="runtime has other-timm"):
        distillation.inspect_student_candidate(checkpoint)


def test_student_scoring_rejects_duplicate_and_missing_manifest_paths(tmp_path):
    from dinov3_classifier.distillation import score_student_candidate

    image = tmp_path / "image.jpg"
    Image.new("RGB", (32, 16), "black").save(image)
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        json.dumps({"image": str(image)}) + "\n" + json.dumps({"image": str(image)}) + "\n"
    )
    with pytest.raises(ValueError, match="duplicate image paths"):
        score_student_candidate(
            tmp_path / "unused.pt",
            duplicate,
            tmp_path / "scores.npz",
            candidate_format="checkpoint",
        )

    missing = tmp_path / "missing.jsonl"
    missing.write_text(json.dumps({"image": str(tmp_path / "absent.jpg")}) + "\n")
    with pytest.raises(ValueError, match="missing images"):
        score_student_candidate(
            tmp_path / "unused.pt",
            missing,
            tmp_path / "scores.npz",
            candidate_format="checkpoint",
        )


def test_checkpoint_student_scoring_records_provenance(tmp_path, monkeypatch):
    from dinov3_classifier import distillation

    monkeypatch.setattr(distillation, "_create_backbone", lambda architecture, pretrained: TinyBackbone())
    monkeypatch.setattr(distillation, "_package_version", lambda name: "test-timm")
    model = distillation.DistillationStudent(
        "tiny", teacher_dim=2, image_size=(16, 32), pretrained=False, include_projector=False
    ).eval()
    checkpoint = tmp_path / "student_candidate.pt"
    torch.save(_candidate_payload(distillation, model, "test-timm"), checkpoint)
    image = tmp_path / "image.jpg"
    Image.new("RGB", (32, 16), "black").save(image)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"image": str(image), "split": "validation"}) + "\n")
    output = tmp_path / "scores.npz"

    summary = distillation.score_student_candidate(
        checkpoint,
        manifest,
        output,
        candidate_format="checkpoint",
        split="validation",
        device_name="cpu",
    )

    scores = np.load(output)
    assert summary["rows"] == 1
    assert scores["artifact_role"].item() == "candidate_score"
    assert scores["deployment_approved"].item() is False
    assert scores["candidate_sha256"].item() == distillation.sha256_file(checkpoint)
    assert scores["manifest_sha256"].item() == distillation.sha256_file(manifest)
    assert scores["logits"].shape == scores["probs"].shape == (1,)


def test_checkpoint_and_onnx_student_scoring_parity(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from dinov3_classifier import distillation

    monkeypatch.setattr(distillation, "_create_backbone", lambda architecture, pretrained: TinyBackbone())
    timm_version = distillation._package_version("timm")
    assert timm_version is not None
    torch.manual_seed(9)
    model = distillation.DistillationStudent(
        "tiny", teacher_dim=2, image_size=(16, 32), pretrained=False, include_projector=False
    ).eval()
    checkpoint = tmp_path / "student_candidate.pt"
    torch.save(_candidate_payload(distillation, model, timm_version), checkpoint)
    onnx_path = distillation.export_student_onnx(checkpoint, tmp_path / "student_candidate.onnx")
    images = []
    for index, color in enumerate((20, 180, 250)):
        path = tmp_path / f"image_{index}.jpg"
        Image.new("RGB", (24 + index, 12 + index), (color, color // 2, 5)).save(path)
        images.append(path)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"image": str(path), "split": "validation"}) + "\n"
            for path in images
        )
    )

    checkpoint_scores = tmp_path / "checkpoint_scores.npz"
    onnx_scores = tmp_path / "onnx_scores.npz"
    distillation.score_student_candidate(
        checkpoint,
        manifest,
        checkpoint_scores,
        candidate_format="checkpoint",
        split="validation",
        batch_size=2,
        device_name="cpu",
    )
    distillation.score_student_candidate(
        onnx_path,
        manifest,
        onnx_scores,
        candidate_format="onnx",
        split="validation",
        batch_size=2,
        device_name="cpu",
    )
    checkpoint_data = np.load(checkpoint_scores)
    onnx_data = np.load(onnx_scores)
    np.testing.assert_allclose(onnx_data["logits"], checkpoint_data["logits"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(onnx_data["probs"], checkpoint_data["probs"], rtol=1e-5, atol=1e-6)
    assert checkpoint_data["paths"].tolist() == [str(path) for path in images]
    assert checkpoint_data["candidate_sha256"].item() == distillation.sha256_file(checkpoint)
    assert onnx_data["candidate_sha256"].item() == distillation.sha256_file(checkpoint)
    assert checkpoint_data["manifest_sha256"].item() == distillation.sha256_file(manifest)
    assert json.loads(checkpoint_data["preprocessing"].item()) == distillation.STUDENT_PREPROCESSING
    assert json.loads(onnx_data["runtime"].item())["backend"] == "onnxruntime"


def test_student_onnx_rejects_sidecar_and_graph_hash_mismatch(tmp_path, monkeypatch):
    from dinov3_classifier import distillation
    from dinov3_classifier.cli import cmd_export_student_candidate

    monkeypatch.setattr(distillation, "_create_backbone", lambda architecture, pretrained: TinyBackbone())
    monkeypatch.setattr(distillation, "_package_version", lambda name: "test-timm")
    timm_version = "test-timm"
    model = distillation.DistillationStudent(
        "tiny", teacher_dim=2, image_size=(16, 32), pretrained=False, include_projector=False
    )
    checkpoint = tmp_path / "student_candidate.pt"
    torch.save(_candidate_payload(distillation, model, timm_version), checkpoint)
    onnx_path = tmp_path / "student_candidate.onnx"
    assert cmd_export_student_candidate(
        Namespace(checkpoint=str(checkpoint), output=str(onnx_path))
    ) == 0
    sidecar_path = onnx_path.with_suffix(".onnx.json")
    sidecar = json.loads(sidecar_path.read_text())
    original = dict(sidecar)

    sidecar["checkpoint_sha256"] = "c" * 64
    sidecar_path.write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        distillation.load_student_candidate_sidecar(onnx_path)

    sidecar_path.write_text(json.dumps(original))
    onnx_path.write_bytes(onnx_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="ONNX hash mismatch"):
        distillation.load_student_candidate_sidecar(onnx_path)


def test_one_epoch_training_excludes_projector_from_candidate(tmp_path, monkeypatch):
    from dinov3_classifier import distillation

    monkeypatch.setattr(
        distillation, "_create_backbone", lambda architecture, pretrained: TinyBackbone()
    )
    monkeypatch.setattr(distillation, "_package_version", lambda name: "test-timm")
    image_paths = []
    for index, color in enumerate((0, 64, 128, 192, 255)):
        path = tmp_path / f"image_{index}.jpg"
        Image.new("RGB", (32, 16), (color, color, color)).save(path)
        image_paths.append(str(path))

    metadata = {
        "schema_version": distillation.TEACHER_ARTIFACT_SCHEMA,
        "rows": 2,
        "teacher_dim": 2,
        "split": "train",
        "strata_key": "session",
        "image_size": "32x16",
        "split_manifest_sha256": "placeholder",
        "classifier_sha256": "test-classifier",
        "embeddings_sha256": "test-embeddings",
    }
    teacher = tmp_path / "teacher.npz"
    np.savez(
        teacher,
        features=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        logits=np.array([1.0, -1.0], dtype=np.float32),
        paths=np.array(image_paths[:2]),
        image_sha256=np.array([distillation.sha256_file(path) for path in image_paths[:2]]),
        strata=np.array(["a", "a"]),
        splits=np.array(["train", "train"]),
        metadata=np.array(json.dumps(metadata)),
    )
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"image": image_paths[0], "label": "yes", "split": "train", "session": "train-a"},
        {"image": image_paths[1], "label": "no", "split": "train", "session": "train-a"},
        {"image": image_paths[2], "label": "yes", "split": "validation", "session": "val-a"},
        {"image": image_paths[3], "label": "no", "split": "validation", "session": "val-a"},
        {"image": image_paths[4], "split": "validation", "session": "val-a"},
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    metadata["split_manifest_sha256"] = distillation.sha256_file(manifest)
    np.savez(
        teacher,
        features=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        logits=np.array([1.0, -1.0], dtype=np.float32),
        paths=np.array(image_paths[:2]),
        image_sha256=np.array([distillation.sha256_file(path) for path in image_paths[:2]]),
        strata=np.array(["train-a", "train-a"]),
        splits=np.array(["train", "train"]),
        metadata=np.array(json.dumps(metadata)),
    )

    output = tmp_path / "run"
    summary = distillation.train_distillation_student(
        teacher,
        manifest,
        output,
        architecture="tiny",
        image_size=(16, 32),
        epochs=1,
        batch_size=2,
        patience=1,
        device_name="cpu",
        pretrained=False,
        augment=False,
    )
    training = torch.load(output / "student_training.pt", weights_only=False)
    candidate = torch.load(output / "student_candidate.pt", weights_only=True)

    assert summary["best_epoch"] == 1
    assert any(key.startswith("projector.") for key in training["state_dict"])
    assert training["teacher_center"].shape == (2,)
    assert not any(key.startswith("projector.") for key in candidate["state_dict"])
    assert summary["projector_in_candidate"] is False
    assert candidate["artifact_role"] == "candidate"
    assert candidate["deployment_approved"] is False
    assert candidate["preprocessing"]["letterbox_fill_rgb"] == [114, 114, 114]
    assert candidate["validation_operating_point"] == summary["best_validation"]["operating_point"]

    onnx_path = distillation.export_student_onnx(
        output / "student_candidate.pt", output / "student_candidate.onnx"
    )
    import onnx

    exported = onnx.load(onnx_path)
    graph_names = [value.name for value in exported.graph.initializer]
    assert not any("projector" in name for name in graph_names)
    sidecar = json.loads((output / "student_candidate.onnx.json").read_text())
    assert sidecar["artifact_role"] == "candidate"
    assert sidecar["deployment_approved"] is False
    assert sidecar["onnx_sha256"] == distillation.sha256_file(onnx_path)
    assert sidecar["teacher_artifact_sha256"] == candidate["teacher_artifact_sha256"]
    assert sidecar["manifest_sha256"] == candidate["manifest_sha256"]
    assert sidecar["operating_point"] == summary["best_validation"]["operating_point"]


def test_real_mobilenet_onnxruntime_parity(tmp_path):
    timm = pytest.importorskip("timm")
    ort = pytest.importorskip("onnxruntime")
    from dinov3_classifier import distillation

    torch.manual_seed(7)
    architecture = "mobilenetv4_conv_small_050.e3000_r224_in1k"
    image_size = (64, 64)
    model = distillation.DistillationStudent(
        architecture,
        teacher_dim=2,
        image_size=image_size,
        pretrained=False,
        include_projector=False,
    ).eval()
    checkpoint = tmp_path / "student.pt"
    torch.save(
        {
            "schema_version": distillation.STUDENT_CHECKPOINT_SCHEMA,
            "artifact_role": "candidate",
            "deployment_approved": False,
            "architecture": architecture,
            "teacher_dim": 2,
            "student_feature_dim": model.feature_dim,
            "image_size_hw": image_size,
            "teacher_artifact_sha256": "a" * 64,
            "manifest_sha256": "b" * 64,
            "seed": 7,
            "teacher_selection": {"mode": "all", "selected_rows": 2},
            "timm_version": timm.__version__,
            "pretrained": False,
            "labels": {"negative": "no", "positive": "yes"},
            "preprocessing": distillation.STUDENT_PREPROCESSING,
            "validation_operating_point": {"threshold": 0.5},
            "training_config": {"epochs_requested": 1},
            "state_dict": distillation._candidate_state_dict(model),
        },
        checkpoint,
    )
    onnx_path = distillation.export_student_onnx(checkpoint, tmp_path / "student.onnx")
    image = torch.rand(2, 3, *image_size)
    with torch.no_grad():
        expected = model(image)[0].numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    actual = session.run(["logit"], {"image": image.numpy()})[0]

    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
