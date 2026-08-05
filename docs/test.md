# Test Strategy

## Unit Tests

- `tests/test_core.py`: image-size parsing/provenance, probe save/load, balanced training, threshold selection, date-safe splits, contact-sheet audit contracts, active sampling, cache alignment, and audit merging.
- Owner override tests verify unique image validation, yes/no enforcement, prior-label preservation, source provenance, and changed-label counts.
- `tests/test_workbench.py`: named input parsing, unique dataset boundary selection, model disagreement filtering, HTML escaping, image asset generation, JSONL review queues, and HTTP allowlisting.

## Integration Tests

- Real garage run: 121,467 cached embeddings, two probes, 444/839 manifests, and full-universe score comparison.
- Generated dataset page must contain 40 unique boundary cases (20 per dataset after deduplication).
- Generated model page must contain every different predicted label at the configured thresholds and no matching predictions.
- HTTP smoke test must load `/`, `/dataset.html`, `/models.html`, and an asset while returning 404 for JSONL.

## Manual Verification

- PR curve images visually inspected
- ONNX model loads in `onnxruntime.InferenceSession` and produces correct predictions
- Deployment prompt file is readable and sufficient for a downstream agent
- Dataset page inspected on desktop and phone-sized layouts
- All displayed model disagreements receive an independent visual verdict before drawing winner counts
- Both LAN URLs load from a second device while the server listens on `0.0.0.0`
- Owner reviews the surfaced boundary definitions and failure cases before deployment sign-off; retraining results are compared at a newly calibrated threshold
