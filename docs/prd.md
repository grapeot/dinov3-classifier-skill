# PRD — DINOv3 Classifier Skill

## Goal

Give a builder with unlabeled images and a detection goal a path to a lightweight vision classifier that runs 3-4 orders of magnitude cheaper than the LLM it replaces.

## Target User

A builder who currently uses an LLM (local or API) for visual detection and wants to make it faster, cheaper, or deployable on edge devices. They have data (images or video frames) but no labels. They are comfortable with Python and CLI tools but may not know DINOv3 or linear probing.

## Problem

LLM-based visual detection works but is expensive: 35B parameters, seconds of latency per image, requires a GPU. Many detection tasks ("is the door open", "is the cat on the couch", "is the parking spot empty") are simple enough that a 22M frozen backbone + <1K linear probe can solve them. The bottlenecks are getting trustworthy labels and understanding where datasets or models disagree, not the model architecture.

## Solution

A 5-phase workflow:

1. **Setup**: HuggingFace + LM Studio + DINOv3 weights
2. **Mining**: Local LLM labels a subset → contact sheet audit → initial classifier → score full dataset → iterate 2-3 rounds → balanced dataset with train/validation split
3. **Training**: DINOv3 frozen CLS token + linear probe, resolution sweep (aspect-ratio preserved), PR curves
4. **Workbench and owner gate**: Static, mobile-friendly dataset-boundary and model-disagreement pages, explicit owner calibration, retraining, and final-cohort review
5. **Deployment**: Sign-off-bound single ONNX (backbone + probe) + deployment prompt file

## Workbench User Stories

- As a builder, I can inspect the N labels nearest each model's decision boundary for multiple datasets without opening a notebook.
- As a builder, I can compare two score artifacts across their full shared universe and see only prediction-label disagreements.
- As a reviewer, I can attach one or more independent visual-audit JSONL files and filter which model wins each disagreement.
- As an agent, I can consume the generated sibling `workbench_private/dataset_cases.jsonl` and `model_cases.jsonl` as the next review queue without placing source paths in the served bundle.
- As a mobile user, I can open both pages over a LAN HTTP server; source manifests and local filesystem paths are not served.
- As the task owner, I am asked to confirm the positive/negative business definition on boundary cases before the agent declares convergence.
- As the task owner, I can override mislabeled or policy-ambiguous examples and require retraining without manually editing the base manifest.

## Success Criteria

- CLI covers all steps; no manual one-off scripts needed
- End-to-end run on a real dataset produces AP > 0.95
- Output ONNX runs on CPU with ONNX Runtime, < 500ms latency
- Deployment prompt file is sufficient for a downstream agent to use the model without reading the skill
- Dataset visualization selects unique boundary cases, preserves labels/probabilities/audit evidence, and works on mobile
- Model visualization scores the full shared universe, omits matching predictions, and ranks all disagreements by probability gap
- Static server defaults to localhost, supports explicit `0.0.0.0` binding, and serves only HTML and optimized image assets
- The workflow pauses for an explicit owner sign-off artifact on business semantics and representative failure cases before final deployment
- Owner overrides retain append-only label provenance, bind the corrected manifest and trained probe to the sign-off content ID, then trigger split-safe retraining, threshold recalibration, and refreshed workbench pages
- ONNX export fails closed when the classifier has no matching owner sign-off ID
- Deployment sign-off binds the exact classifier and completed final review queue, preventing export after an unreviewed retraining cohort
