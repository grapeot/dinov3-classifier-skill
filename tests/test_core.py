"""Tests for feature extraction module."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path


def test_parse_image_size_square():
    from dinov3_classifier.cli import parse_image_size
    assert parse_image_size("224") == 224


def test_parse_image_size_wxh():
    from dinov3_classifier.cli import parse_image_size
    assert parse_image_size("224x126") == (126, 224)


def test_parse_image_size_uppercase():
    from dinov3_classifier.cli import parse_image_size
    assert parse_image_size("640X360") == (360, 640)


def test_canonical_image_size():
    from dinov3_classifier.cli import canonical_image_size

    assert canonical_image_size("224x126") == "224x126"
    assert canonical_image_size(224) == "224x224"


def test_embedding_provenance_rejects_mismatch(tmp_path):
    from dinov3_classifier.cli import validate_embedding_provenance
    from dinov3_classifier.training import LinearProbe

    cache = tmp_path / "cache.npz"
    np.savez(cache, features=np.zeros((1, 4)), paths=np.array(["a.jpg"]), image_size=np.array("224x126"))
    probe = LinearProbe(in_dim=4)
    probe.metadata = {"image_size": "384x210"}
    with pytest.raises(ValueError, match="provenance mismatch"):
        validate_embedding_provenance(probe, str(cache))


def test_score_uses_ordered_paths_as_universe_identity(tmp_path):
    import hashlib
    import json
    from argparse import Namespace

    from dinov3_classifier.cli import cmd_score
    from dinov3_classifier.data import file_sha256
    from dinov3_classifier.training import LinearProbe

    paths = ["second.jpg", "first.jpg"]
    cache = tmp_path / "cache.npz"
    np.savez(
        cache,
        features=np.zeros((2, 3), dtype=np.float32),
        paths=np.asarray(paths),
        image_size=np.asarray("32x16"),
    )
    classifier = tmp_path / "probe.pt"
    LinearProbe(in_dim=3).save(classifier, metadata={"image_size": "32x16"})
    output = tmp_path / "scores.npz"

    assert cmd_score(
        Namespace(
            embeddings=str(cache),
            classifier=str(classifier),
            image_size="32x16",
            batch_size=2,
            output=str(output),
        )
    ) == 0

    expected = hashlib.sha256(
        json.dumps(paths, separators=(",", ":")).encode()
    ).hexdigest()
    scores = np.load(output)
    assert scores["paths"].tolist() == paths
    assert scores["universe_sha256"].item() == expected
    assert scores["ordered_paths_sha256"].item() == expected
    assert scores["source_embeddings_sha256"].item() == file_sha256(cache)


def test_linear_probe_creation():
    from dinov3_classifier.training import LinearProbe
    probe = LinearProbe(in_dim=384, num_heads=1)
    assert len(probe.heads) == 1
    assert probe.heads[0].in_features == 384


def test_linear_probe_dual_head():
    from dinov3_classifier.training import LinearProbe
    probe = LinearProbe(in_dim=384, num_heads=2)
    assert len(probe.heads) == 2


def test_linear_probe_save_load(tmp_path):
    from dinov3_classifier.training import LinearProbe
    probe = LinearProbe(in_dim=384, num_heads=1)
    path = tmp_path / "probe.pt"
    probe.save(str(path), metadata={"image_size": "224x126"})
    loaded = LinearProbe.load(str(path))
    assert loaded.heads[0].in_features == 384
    assert len(loaded.heads) == 1
    assert loaded.metadata == {"image_size": "224x126"}


def test_evaluate_proba():
    from dinov3_classifier.training import evaluate_proba
    y_true = np.array([0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9, 0.95])
    result = evaluate_proba(y_true, y_proba)
    assert "ap" in result
    assert "precision" in result
    assert "recall" in result
    assert result["ap"] > 0.9


def test_select_f1_threshold():
    from dinov3_classifier.training import select_f1_threshold

    result = select_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert result["f1"] == 1.0
    assert 0.2 < result["threshold"] <= 0.8


def test_select_f1_threshold_rejects_single_class():
    from dinov3_classifier.training import select_f1_threshold

    with pytest.raises(ValueError, match="both positive and negative"):
        select_f1_threshold(np.array([0, 0]), np.array([0.1, 0.2]))


def test_label_to_binary():
    from dinov3_classifier.data import label_to_binary
    assert label_to_binary("yes") == 1
    assert label_to_binary("no") == 0
    assert label_to_binary("yes", "yes") == 1
    assert label_to_binary("no", "yes") == 0


def test_split_by_strata():
    from dinov3_classifier.data import split_by_strata
    records = [
        {"image": "a.jpg", "label": "yes", "date": "20260724"},
        {"image": "b.jpg", "label": "no", "date": "20260724"},
        {"image": "c.jpg", "label": "yes", "date": "20260725"},
        {"image": "d.jpg", "label": "no", "date": "20260725"},
        {"image": "e.jpg", "label": "yes", "date": "20260726"},
    ]
    splits = split_by_strata(records, "date")
    assert "train" in splits
    assert "validation" in splits
    train_dates = {r["date"] for r in splits["train"]}
    val_dates = {r["date"] for r in splits["validation"]}
    assert train_dates.isdisjoint(val_dates)


def test_split_by_strata_rejects_one_stratum():
    from dinov3_classifier.data import split_by_strata

    with pytest.raises(ValueError, match="at least two"):
        split_by_strata([{"image": "a.jpg", "date": "20260724", "label": "yes"}])


def test_infer_iso_date():
    from dinov3_classifier.data import infer_strata_value

    assert infer_strata_value({"captured_at": "2026-07-24T08:00:00Z"}, "date") == "20260724"
    assert infer_strata_value({"image": "/frames/2026-07-25/a.jpg"}, "date") == "20260725"
    assert infer_strata_value({"date": "2026-07-26T08:00:00Z"}, "date") == "20260726"


def test_contact_sheet(tmp_path):
    from PIL import Image
    from dinov3_classifier.contact_sheet import make_contact_sheet

    # Create fake images
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    labels = []
    for i in range(3):
        img_path = img_dir / f"img_{i}.jpg"
        Image.new("RGB", (320, 180), (i * 50, 0, 0)).save(img_path)
        labels.append({"image": str(img_path), "label": "yes" if i % 2 == 0 else "no"})

    output_dir = tmp_path / "sheets"
    pages = make_contact_sheet(labels, output_dir, grid_cols=3, grid_rows=1)
    assert len(pages) >= 1
    assert pages[0].exists()
    assert pages[0].with_suffix(".jsonl").exists()


def test_blind_contact_sheet_hides_proposed_label(tmp_path):
    import json
    from PIL import Image
    from dinov3_classifier.contact_sheet import make_contact_sheet

    image = tmp_path / "image.jpg"
    Image.new("RGB", (32, 32)).save(image)
    page = make_contact_sheet([{"image": str(image), "label": "yes"}], tmp_path / "sheet", blind=True)[0]
    sidecar = json.loads(page.with_suffix(".jsonl").read_text())
    assert sidecar["label"] == "?"


def test_balanced_probe_requires_both_classes():
    from dinov3_classifier.training import train_torch_probe

    with pytest.raises(ValueError, match="both positive and negative"):
        train_torch_probe(np.zeros((3, 4), dtype=np.float32), np.ones(3), in_dim=4, balanced=True)


def test_active_sample_excludes_labeled():
    from dinov3_classifier.sampling import active_sample

    rng = np.random.RandomState(0)
    features = rng.randn(30, 4).astype(np.float32)
    probs = np.linspace(0, 1, 30)
    selected = active_sample(features, probs, 10, excluded_indices={0, 1, 28, 29})
    assert len(selected) == 10
    assert not set(selected) & {0, 1, 28, 29}


def test_active_sample_reports_acquisition_strata():
    from dinov3_classifier.sampling import active_sample

    rng = np.random.RandomState(1)
    selected, acquisition = active_sample(
        rng.randn(100, 4).astype(np.float32), np.linspace(0, 1, 100), 20, return_acquisition=True
    )
    assert len(selected) == len(acquisition) == 20
    assert set(acquisition) == {"top_positive", "boundary", "low_negative"}
    assert {name: acquisition.count(name) for name in set(acquisition)} == {
        "top_positive": 8,
        "boundary": 8,
        "low_negative": 4,
    }


def test_active_sample_rejects_nearly_exhausted_universe():
    from dinov3_classifier.sampling import active_sample

    with pytest.raises(ValueError, match="at least twice"):
        active_sample(np.zeros((30, 4)), np.linspace(0, 1, 30), 20)


def test_diversity_sample_has_unique_indices_for_identical_features():
    from dinov3_classifier.sampling import kmeans_pp_sample

    selected = kmeans_pp_sample(np.zeros((10, 4)), 5)
    assert len(set(selected)) == 5


def test_load_manifest_features_from_universe(tmp_path):
    from dinov3_classifier.cli import load_manifest_features

    path = tmp_path / "embeddings.npz"
    np.savez(path, features=np.arange(12).reshape(3, 4), paths=np.array(["a.jpg", "b.jpg", "c.jpg"]))
    features, records = load_manifest_features(
        [{"image": "c.jpg"}, {"image": "a.jpg"}], None, str(path)
    )
    assert [record["image"] for record in records] == ["c.jpg", "a.jpg"]
    assert features.tolist() == [[8, 9, 10, 11], [0, 1, 2, 3]]


def test_load_manifest_features_rejects_missing_path(tmp_path):
    from dinov3_classifier.cli import load_manifest_features

    path = tmp_path / "embeddings.npz"
    np.savez(path, features=np.zeros((1, 4)), paths=np.array(["a.jpg"]))
    with pytest.raises(ValueError, match="missing from the embedding cache"):
        load_manifest_features([{"image": "missing.jpg"}], None, str(path))


def test_load_extracted_features_filters_after_alignment(tmp_path):
    from dinov3_classifier.cli import load_manifest_features

    path = tmp_path / "features.npz"
    np.savez(path, features=np.array([[8], [2]]), indices=np.array([2, 0]))
    records = [
        {"image": "a.jpg", "split": "train"},
        {"image": "b.jpg", "split": "validation"},
        {"image": "c.jpg", "split": "validation"},
    ]
    features, matched = load_manifest_features(records, str(path), None, split="validation")
    assert features.tolist() == [[8]]
    assert [record["image"] for record in matched] == ["c.jpg"]


def test_merge_audits_overrides_and_infers_date(tmp_path):
    import json
    from dinov3_classifier.data import merge_audit_manifests

    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    image = "/frames/20260724/frame.jpg"
    first.write_text(json.dumps({"image": image, "label": "no"}) + "\n")
    second.write_text(json.dumps({"image": image, "label": "yes", "audit_id": "A1"}) + "\n")
    records = merge_audit_manifests([first, second])
    assert records == [{"image": image, "label": "yes", "audit_id": "A1", "date": "20260724"}]


def test_merge_audits_preserves_candidate_metadata(tmp_path):
    import json
    from dinov3_classifier.data import merge_audit_manifests

    audit = tmp_path / "audit.jsonl"
    audit.write_text(json.dumps({"audit_id": "A1", "image": "a.jpg", "label": "yes"}) + "\n")
    metadata = {"a.jpg": {"image": "a.jpg", "acquisition": "low_negative", "score": 0.01}}
    records = merge_audit_manifests([audit], metadata_by_image=metadata)
    assert records[0]["acquisition"] == "low_negative"
    assert records[0]["score"] == 0.01


def test_merge_audits_rejects_uncertain(tmp_path):
    import json
    from dinov3_classifier.data import merge_audit_manifests

    audit = tmp_path / "audit.jsonl"
    audit.write_text(json.dumps({"image": "a.jpg", "label": "uncertain"}) + "\n")
    with pytest.raises(ValueError, match="unresolved uncertain"):
        merge_audit_manifests([audit])


def test_validate_audit_coverage_rejects_missing_id(tmp_path):
    import json
    from dinov3_classifier.data import validate_audit_coverage

    expected = tmp_path / "expected.jsonl"
    audit = tmp_path / "audit.jsonl"
    expected.write_text(
        json.dumps({"audit_id": "A1", "image": "a.jpg"}) + "\n" +
        json.dumps({"audit_id": "A2", "image": "b.jpg"}) + "\n"
    )
    audit.write_text(json.dumps({"audit_id": "A1", "image": "a.jpg", "label": "yes"}) + "\n")
    with pytest.raises(ValueError, match="missing=.*A2"):
        validate_audit_coverage([audit], [expected])


def test_apply_label_overrides_preserves_provenance():
    from dinov3_classifier.data import apply_label_overrides

    records, changed = apply_label_overrides(
        [{"image": "a.jpg", "label": "no"}, {"image": "b.jpg", "label": "yes"}],
        [{"image": "a.jpg", "label": "yes", "reason": "owner confirmed partial opening"}],
        signoff_id="signed",
    )
    assert changed == 1
    assert records[0] == {
        "image": "a.jpg",
        "label": "yes",
        "previous_label": "no",
        "previous_label_source": None,
        "label_history": [{"label": "no", "label_source": None, "override_reason": None, "owner_signoff_id": None}],
        "label_source": "owner_review",
        "override_reason": "owner confirmed partial opening",
        "owner_signoff_history": [],
        "owner_signoff_id": "signed",
    }
    assert records[1]["owner_signoff_id"] == "signed"
    assert records[1]["owner_signoff_history"] == []


def test_apply_label_overrides_is_idempotent_and_source_is_authoritative():
    from dinov3_classifier.data import apply_label_overrides

    original = [{"image": "a.jpg", "label": "no", "label_source": "visual_audit"}]
    overrides = [{"image": "a.jpg", "label": "yes", "label_source": "forged"}]
    first, changed = apply_label_overrides(original, overrides, source="owner_review", signoff_id="signed")
    second, repeated_changed = apply_label_overrides(first, overrides, source="owner_review", signoff_id="signed")

    assert changed == 1
    assert repeated_changed == 0
    assert second == first
    assert second[0]["label_source"] == "owner_review"
    assert second[0]["previous_label"] == "no"


@pytest.mark.parametrize("image", [None, "", "   "])
def test_apply_label_overrides_rejects_missing_image(image):
    from dinov3_classifier.data import apply_label_overrides

    with pytest.raises(ValueError, match="non-empty image paths"):
        apply_label_overrides([{"image": image, "label": "no"}], [], signoff_id="signed")


def test_load_owner_signoff_has_stable_content_id(tmp_path):
    import json
    from dinov3_classifier.data import load_owner_signoff

    path = tmp_path / "signoff.json"
    path.write_text(json.dumps({
        "approved": True,
        "reviewer": "owner",
        "business_rule": "Any visible opening is yes.",
        "reviewed_at": "2026-08-04",
    }))
    first = load_owner_signoff(path)
    second = load_owner_signoff(path)
    assert first["signoff_id"] == second["signoff_id"]


def test_apply_overrides_cli_rejects_source_overwrite(tmp_path):
    from argparse import Namespace
    from dinov3_classifier.cli import cmd_apply_overrides

    manifest = tmp_path / "manifest.jsonl"
    args = Namespace(
        manifest=str(manifest),
        overrides=str(tmp_path / "overrides.jsonl"),
        source="owner_review",
        signoff=str(tmp_path / "signoff.json"),
        output=str(manifest),
    )
    with pytest.raises(ValueError, match="must not overwrite"):
        cmd_apply_overrides(args)


def test_apply_overrides_cli_rejects_hardlink_alias(tmp_path):
    import os
    from argparse import Namespace
    from dinov3_classifier.cli import cmd_apply_overrides

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"image":"a.jpg","label":"no"}\n')
    alias = tmp_path / "alias.jsonl"
    os.link(manifest, alias)
    args = Namespace(
        manifest=str(manifest),
        overrides=str(tmp_path / "overrides.jsonl"),
        source="owner_review",
        signoff=str(tmp_path / "signoff.json"),
        output=str(alias),
    )
    with pytest.raises(ValueError, match="must not overwrite"):
        cmd_apply_overrides(args)


def test_export_rejects_classifier_without_matching_signoff(tmp_path):
    import json
    from argparse import Namespace
    from dinov3_classifier.cli import cmd_export
    from dinov3_classifier.training import LinearProbe

    signoff = tmp_path / "signoff.json"
    signoff.write_text(json.dumps({
        "approved": True,
        "reviewer": "owner",
        "business_rule": "Any visible opening is yes.",
        "reviewed_at": "2026-08-04",
    }))
    classifier = tmp_path / "probe.pt"
    LinearProbe(2).save(str(classifier), metadata={"image_size": "224x126"})
    args = Namespace(
        signoff=str(signoff),
        classifier=str(classifier),
        image_size="224x126",
        backbone="unused",
        output=str(tmp_path / "model.onnx"),
        export_prompt=False,
    )
    with pytest.raises(ValueError, match="not bound"):
        cmd_export(args)


def test_train_rejects_partially_signed_manifest(tmp_path):
    import json
    from argparse import Namespace
    import numpy as np
    from dinov3_classifier.cli import cmd_train

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": "a.jpg", "label": "yes", "owner_signoff_id": "signed"}) + "\n" +
        json.dumps({"image": "b.jpg", "label": "no"}) + "\n"
    )
    features = tmp_path / "features.npz"
    np.savez(features, features=np.ones((2, 2), dtype=np.float32), indices=np.array([0, 1]))
    args = Namespace(
        manifest=str(manifest),
        features=str(features),
        embeddings=None,
        split=None,
        dual_head=False,
        balanced=False,
        image_size="224x126",
        output=str(tmp_path / "probe.pt"),
        signoff=str(tmp_path / "signoff.json"),
        seed=42,
    )
    with pytest.raises(ValueError, match="every manifest row"):
        cmd_train(args)


def test_train_accepts_dual_head_labels(tmp_path):
    import json
    from argparse import Namespace
    import numpy as np
    from dinov3_classifier.cli import cmd_train
    from dinov3_classifier.training import LinearProbe

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": "a.jpg", "label_black": "yes", "label_white": "no"}) + "\n"
        + json.dumps({"image": "b.jpg", "label_black": "no", "label_white": "yes"}) + "\n"
    )
    features = tmp_path / "features.npz"
    np.savez(features, features=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), indices=np.array([0, 1]))
    output = tmp_path / "probe.pt"
    args = Namespace(
        manifest=str(manifest),
        features=str(features),
        embeddings=None,
        split=None,
        dual_head=True,
        balanced=False,
        image_size="224x126",
        output=str(output),
        signoff=None,
        seed=42,
    )

    cmd_train(args)

    assert len(LinearProbe.load(str(output)).heads) == 2


def test_export_rejects_truncated_review_cohort(tmp_path):
    import json
    from argparse import Namespace
    from dinov3_classifier.cli import cmd_export
    from dinov3_classifier.data import file_sha256
    from dinov3_classifier.training import LinearProbe

    classifier = tmp_path / "probe.pt"
    LinearProbe(2).save(str(classifier), metadata={"image_size": "224x126", "owner_signoff_id": "calibration"})
    queue = tmp_path / "queue.jsonl"
    queue.write_text(json.dumps({
        "image": "a.jpg",
        "owner_reviewed": True,
        "comparison_id": "comparison",
        "comparison_complete": True,
        "total_disagreements": 2,
        "classifier_sha256": {"candidate": file_sha256(classifier)},
    }) + "\n")
    signoff = tmp_path / "deployment.json"
    signoff.write_text(json.dumps({
        "approved": True,
        "reviewer": "owner",
        "business_rule": "Any visible opening is yes.",
        "reviewed_at": "2026-08-04",
        "calibration_signoff_id": "calibration",
        "classifier_sha256": file_sha256(classifier),
        "review_queue_sha256": file_sha256(queue),
        "comparison_id": "comparison",
    }))
    args = Namespace(
        signoff=str(signoff),
        classifier=str(classifier),
        review_queue=str(queue),
        model_name="candidate",
        image_size="224x126",
        backbone="unused",
        output=str(tmp_path / "model.onnx"),
        export_prompt=False,
    )
    with pytest.raises(ValueError, match="complete model-comparison cohort"):
        cmd_export(args)


def test_export_accepts_complete_signed_review_cohort(tmp_path, monkeypatch):
    import hashlib
    import json
    from argparse import Namespace
    from dinov3_classifier.cli import cmd_export
    from dinov3_classifier.data import file_sha256
    from dinov3_classifier.training import LinearProbe
    import dinov3_classifier.export as export_module
    from transformers import AutoModel

    classifier = tmp_path / "probe.pt"
    LinearProbe(2).save(str(classifier), metadata={"image_size": "224x126", "owner_signoff_id": "calibration"})
    models = {
        "reference": {"probability": 0.1, "prediction": "no", "threshold": 0.5},
        "candidate": {"probability": 0.9, "prediction": "yes", "threshold": 0.4},
    }
    cohort_payload = [{"image": "a.jpg", "models": models}]
    cohort_digest = hashlib.sha256(
        json.dumps(cohort_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    queue = tmp_path / "queue.jsonl"
    queue.write_text(json.dumps({
        "image": "a.jpg",
        "models": models,
        "owner_reviewed": True,
        "owner_label": "yes",
        "owner_reviewer": "task owner",
        "owner_reviewed_at": "2026-08-04",
        "comparison_id": "comparison",
        "comparison_complete": True,
        "total_disagreements": 1,
        "cohort_sha256": cohort_digest,
        "classifier_sha256": {"reference": "reference-hash", "candidate": file_sha256(classifier)},
        "universe_sha256": {"reference": "universe", "candidate": "universe"},
    }) + "\n")
    signoff = tmp_path / "deployment.json"
    signoff.write_text(json.dumps({
        "approved": True,
        "reviewer": "owner",
        "business_rule": "Any visible opening is yes.",
        "reviewed_at": "2026-08-04",
        "calibration_signoff_id": "calibration",
        "classifier_sha256": file_sha256(classifier),
        "review_queue_sha256": file_sha256(queue),
        "comparison_id": "comparison",
        "threshold": 0.4,
    }))
    output = tmp_path / "model.onnx"
    args = Namespace(
        signoff=str(signoff),
        classifier=str(classifier),
        review_queue=str(queue),
        model_name="candidate",
        image_size="224x126",
        threshold=0.4,
        backbone="unused",
        output=str(output),
        export_prompt=False,
    )
    review_record = json.loads(queue.read_text())
    review_record.pop("owner_label")
    queue.write_text(json.dumps(review_record) + "\n")
    signoff_data = json.loads(signoff.read_text())
    signoff_data["review_queue_sha256"] = file_sha256(queue)
    signoff.write_text(json.dumps(signoff_data))
    with pytest.raises(ValueError, match="explicit owner verdict"):
        cmd_export(args)

    review_record["owner_label"] = "yes"
    queue.write_text(json.dumps(review_record) + "\n")
    signoff_data["review_queue_sha256"] = file_sha256(queue)
    signoff.write_text(json.dumps(signoff_data))
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda _: object())
    monkeypatch.setattr(export_module, "export_onnx", lambda *unused, **kwargs: output)

    assert cmd_export(args) == 0


def test_deploy_prompt_uses_sigmoid_and_binary_label_semantics(tmp_path):
    from dinov3_classifier.export import export_deploy_prompt

    output = export_deploy_prompt(
        tmp_path / "deploy.md",
        "model.onnx",
        (126, 224),
        ["closed", "open"],
        num_heads=1,
        threshold=0.4,
    )
    content = output.read_text()
    assert "Apply sigmoid to the logit" in content
    assert "negative=`closed`, positive=`open`" in content
    assert "softmax" not in content.lower()
