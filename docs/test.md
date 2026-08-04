# Test Strategy

## Unit Tests

- `tests/test_feature_extraction.py`: mock DINOv3 backbone, verify CLS token extraction, batch handling, non-square input support, feature caching.
- `tests/test_training.py`: mock feature cache, verify linear probe training, single-head and dual-head, loss computation, model save/load.
- `tests/test_evaluation.py`: verify PR curve computation, AP metric, threshold derivation, three-curve output.
- `tests/test_labeling.py`: mock LM Studio API, verify labeling request/response parsing, JSONL output format.
- `tests/test_contact_sheet.py`: verify grid layout, image arrangement, output format.
- `tests/test_export.py`: verify ONNX export, input/output shapes, combined backbone+probe graph.
- `tests/test_cli.py`: verify CLI argument parsing, subcommand routing, exit codes.

## Integration Tests

- `tests/test_pipeline.py`: end-to-end with a small fixture dataset (10 images), verify extract → train → evaluate → export produces valid artifacts. Requires DINOv3 weights downloaded.

## Manual Verification

- PR curve images visually inspected
- ONNX model loads in `onnxruntime.InferenceSession` and produces correct predictions
- Deployment prompt file is readable and sufficient for a downstream agent