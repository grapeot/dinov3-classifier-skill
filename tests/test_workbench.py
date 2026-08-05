"""Tests for the static computer-vision workbench."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from dinov3_classifier.workbench import (
    create_static_server,
    generate_dataset_workbench,
    generate_model_workbench,
    parse_named_multi_specs,
    parse_named_specs,
)


def _fixture(tmp_path):
    images = []
    for index in range(6):
        path = tmp_path / f"image_{index}.jpg"
        Image.new("RGB", (64, 36), (index * 30, 20, 10)).save(path)
        images.append(str(path))
    paths = np.array(images, dtype=object)
    scores_a = tmp_path / "a.npz"
    scores_b = tmp_path / "b.npz"
    np.savez(scores_a, paths=paths, probs=np.array([0.1, 0.49, 0.51, 0.9, 0.2, 0.8]), universe_sha256="universe", classifier_sha256="old")
    np.savez(scores_b, paths=paths, probs=np.array([0.9, 0.6, 0.4, 0.1, 0.2, 0.8]), universe_sha256="universe", classifier_sha256="new")
    dataset_a = tmp_path / "dataset_a.jsonl"
    dataset_b = tmp_path / "dataset_b.jsonl"
    dataset_a.write_text("".join(json.dumps({"image": path, "label": "yes" if i % 2 else "no"}) + "\n" for i, path in enumerate(images[:4])))
    dataset_b.write_text("".join(json.dumps({"image": path, "label": "yes" if i % 2 else "no"}) + "\n" for i, path in enumerate(images[2:], 2)))
    audit = tmp_path / "audit.jsonl"
    audit.write_text(json.dumps({"image": images[0], "label": "yes", "reason": "visible opening"}) + "\n")
    return images, scores_a, scores_b, dataset_a, dataset_b, audit


def test_parse_named_specs():
    assert parse_named_specs(["old=a.npz", "new=b.npz"]) == {"old": "a.npz", "new": "b.npz"}
    assert parse_named_multi_specs(["set=a.jsonl", "set=b.jsonl"]) == {"set": ["a.jsonl", "b.jsonl"]}


def test_generate_dataset_workbench(tmp_path):
    _, scores_a, scores_b, dataset_a, dataset_b, audit = _fixture(tmp_path)
    output = tmp_path / "site"
    target = generate_dataset_workbench(
        datasets={"first": str(dataset_a), "second": str(dataset_b)},
        scores={"first": str(scores_a), "second": str(scores_b)},
        audits={"first": str(audit)},
        thresholds={"first": 0.5, "second": 0.5},
        output_dir=output,
        count=2,
        title="Boundary <review>",
    )
    content = target.read_text()
    assert "Boundary &lt;review&gt;" in content
    assert str(tmp_path) not in content
    assert "audited label conflicts" in content
    assert content.count('<article class="case') == 4
    assert len(list((output / "assets").glob("*.jpg"))) == 4
    assert (output / "index.html").exists()
    assert not (output / "dataset_cases.jsonl").exists()
    assert len((tmp_path / "site_private" / "dataset_cases.jsonl").read_text().splitlines()) == 4


def test_generate_model_workbench_only_shows_prediction_disagreements(tmp_path):
    _, scores_a, scores_b, dataset_a, dataset_b, audit = _fixture(tmp_path)
    output = tmp_path / "site"
    target = generate_model_workbench(
        models={"old": str(scores_a), "new": str(scores_b)},
        labels={"set-a": str(dataset_a), "set-b": str(dataset_b)},
        audit_paths=str(audit),
        thresholds={"old": 0.5, "new": 0.5},
        output_dir=output,
    )
    content = target.read_text()
    assert "4</strong><span>prediction disagreements" in content
    assert str(tmp_path) not in content
    assert content.count('<article class="case') == 4
    assert "old audited wins" in content
    assert "new audited wins" in content
    assert not (output / "model_cases.jsonl").exists()
    queue = [json.loads(line) for line in (tmp_path / "site_private" / "model_cases.jsonl").read_text().splitlines()]
    assert len(queue) == 4
    assert {record["total_disagreements"] for record in queue} == {4}
    assert {record["comparison_complete"] for record in queue} == {True}
    assert len({record["comparison_id"] for record in queue}) == 1
    assert len({record["cohort_sha256"] for record in queue}) == 1


def test_dataset_workbench_escapes_manifest_label_attribute(tmp_path):
    _, scores_a, _, dataset_a, _, _ = _fixture(tmp_path)
    records = [json.loads(line) for line in dataset_a.read_text().splitlines()]
    records[0]["label"] = 'yes" onmouseover="alert(1)'
    dataset_a.write_text("".join(json.dumps(record) + "\n" for record in records))
    target = generate_dataset_workbench(
        datasets={"set": str(dataset_a)},
        scores={"set": str(scores_a)},
        thresholds={"set": 0.5},
        output_dir=tmp_path / "site",
        count=4,
    )
    assert 'onmouseover="alert(1)' not in target.read_text()


def test_workbench_rejects_missing_threshold_and_invalid_scores(tmp_path):
    images, scores_a, _, dataset_a, _, _ = _fixture(tmp_path)
    try:
        generate_dataset_workbench(
            datasets={"set": str(dataset_a)}, scores={"set": str(scores_a)}, output_dir=tmp_path / "site"
        )
        raise AssertionError("missing threshold should fail")
    except ValueError as error:
        assert "threshold names" in str(error)
    invalid = tmp_path / "invalid.npz"
    np.savez(invalid, paths=np.array(images, dtype=object), probs=np.array([np.nan] * len(images)))
    try:
        generate_dataset_workbench(
            datasets={"set": str(dataset_a)},
            scores={"set": str(invalid)},
            thresholds={"set": 0.5},
            output_dir=tmp_path / "site",
        )
        raise AssertionError("NaN scores should fail")
    except ValueError as error:
        assert "finite values" in str(error)


def test_static_server_serves_generated_page(tmp_path):
    (tmp_path / "index.html").write_text("workbench-ready")
    (tmp_path / "private.jsonl").write_text('{"image":"/private/path.jpg"}')
    (tmp_path / "secret.jpg").write_bytes(b"secret")
    assets = tmp_path / "assets"
    assets.mkdir()
    outside = tmp_path.parent / "outside-workbench.jpg"
    outside.write_bytes(b"outside")
    (assets / "link.jpg").symlink_to(outside)
    server = create_static_server(tmp_path, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/", timeout=2) as response:
            assert response.read() == b"workbench-ready"
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/private.jsonl", timeout=2)
            raise AssertionError("private JSONL should not be served")
        except urllib.error.HTTPError as error:
            assert error.code == 404
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/private.jsonl", method="HEAD")
        try:
            urllib.request.urlopen(request, timeout=2)
            raise AssertionError("private JSONL HEAD should not be served")
        except urllib.error.HTTPError as error:
            assert error.code == 404
        for path in ("/assets/%2e%2e/secret.jpg", "/assets/link.jpg"):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=2)
                raise AssertionError(f"unsafe asset path should not be served: {path}")
            except urllib.error.HTTPError as error:
                assert error.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
