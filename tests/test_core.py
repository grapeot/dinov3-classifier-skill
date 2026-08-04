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
    probe.save(str(path))
    loaded = LinearProbe.load(str(path))
    assert loaded.heads[0].in_features == 384
    assert len(loaded.heads) == 1


def test_evaluate_proba():
    from dinov3_classifier.training import evaluate_proba
    y_true = np.array([0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9, 0.95])
    result = evaluate_proba(y_true, y_proba)
    assert "ap" in result
    assert "precision" in result
    assert "recall" in result
    assert result["ap"] > 0.9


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