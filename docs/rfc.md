# RFC - DINOv3 Classifier Skill

## Architecture

```text
Human task owner
  defines business semantics and approves edge cases
                 |
                 v
AI agent reads skills/skill.md and orchestrates the workflow
                 |
                 v
dinov3-classifier CLI
  frames -> embeddings -> sampling -> blind audit -> manifest
                 |
                 v
frozen DINOv3 ViT-S/16 -> 384-dimensional CLS token -> linear probe
                 |
                 +-> validation metrics and operating threshold
                 +-> dataset/model workbench and private review queues
                 +-> signed combined ONNX export
                 +-> split-safe embeddings/raw logits -> inspect/score optional CNN student candidate
                 +-> path-free plan -> external hardware harness -> strict observation evaluation
```

The agent manages sequencing and decision boundaries. The CLI handles deterministic transformations, validation, provenance tracking, and export verification. The task owner holds ultimate authority over positive and negative business definitions.

## Components

### Agent workflow

`skills/skill.md` is the canonical execution guide. It defines the reference firewall, blind-audit standards, stopping criteria, human calibration gates, and deployment gates. There is intentionally no single-command autonomous loop because visual inspection and task-owner reviews serve as explicit checkpoint pauses.

### Data and feature layer

The CLI extracts video frames, enumerates image directories, and caches frozen DINOv3 CLS embeddings. Embedding caches store ordered file paths alongside image-size provenance metadata, allowing downstream sampling and scoring commands to detect resolution mismatches.

### Mining and audit layer

Initial sampling maximizes embedding diversity. Subsequent active sampling batches combine diversified likely positives, decision-boundary cases, and low-negative checks. Candidate labels can originate from LM Studio or another agent-accessible vision model, but blind visual auditing forms an independent layer of evidence. Blind rendering prevents proposal anchoring; stable audit IDs and sidecar files preserve exact thumbnail-to-source mapping.

### Training and evaluation layer

The trainable classifier is a deterministic PyTorch linear probe fitted over frozen CLS features. Class-balanced binary cross-entropy loss prevents rare-positive seed probes from collapsing into all-negative predictions. Dataset splits are partitioned by session, date, location, or another leakage-resistant group. Operating thresholds are derived exclusively from validation predictions and become invalid whenever the classifier is retrained.

### Optional distillation layer

`export-teacher` creates a single-split NPZ containing ordered image paths, per-image SHA-256 values, DINO features, raw single-head probe logits, strata, and source hashes. Export verifies that the probe was trained on the exact labeled paths and values in the requested split. Student training re-hashes selected images before loading them. The manifest assigns complete leakage-resistant strata; unknown groups, cross-split groups, missing labels, duplicate paths, modified images, and provenance mismatches fail closed. Unlabeled universe rows may exist in train and validation strata, while evaluation uses only explicit validation labels.

The student is a timm CNN with a binary classifier head and an optional training-only linear projector into teacher-feature space. Its objective is:

```text
L = hard_weight * BCE(owner labels)
  + logit_weight * T^2 * BCE(student_logit / T, sigmoid(teacher_logit / T))
  + embedding_weight * centered_cosine(projected_feature, teacher_feature)
```

Sparse hard labels use a global-density correction so their configured loss weight does not depend on random per-batch label counts. Class balancing remains a separate option. The projector and teacher center are retained in the training checkpoint; the projector is excluded from `student_candidate.pt` and its ONNX graph.

MobileNet-style pooled BatchNorm cannot train on a singleton batch. A deterministic batch sampler merges a final singleton into the preceding batch instead of dropping it, so every selected row remains present in every epoch.

When the complete teacher universe is too expensive, `--max-teacher-rows` retains every labeled row and samples unlabeled rows proportionally by `(stratum, teacher-logit decile)`. Every non-empty cell receives at least one row whenever unlabeled rows are requested. `--selection-seed` controls this fixed dataset transformation independently from the student training seed. Checkpoints record source and selected row counts, ordered selected-path digest, selected-cell counts, and both seeds.

Student checkpoints also bind architecture, exact timm version, image dimensions, letterbox and normalization contract, labels, validation-derived operating point, source artifact hashes, and training hyperparameters. `distill` emits `student_candidate.pt` with `artifact_role: candidate` and `deployment_approved: false`.

`inspect-student` validates the candidate schema, exact runtime timm version, required metadata, source hashes, preprocessing, and projector-free state without constructing the network or opening manifest images. `export-student-candidate` wraps the candidate exporter and writes a single-logit ONNX graph plus a sidecar that repeats the candidate flags, checkpoint and graph hashes, and source provenance. This export exists for parity measurement and disagreement review; it does not approve deployment.

`score-student` accepts either a checkpoint or a hash-bound ONNX candidate. It rejects duplicate manifest paths, missing selected images, unsupported preprocessing or dimensions, sidecar substitution, and graph hash drift. Rows retain manifest order. The versioned NPZ stores one raw logit and sigmoid probability per image, ordered paths and image hashes, candidate and manifest hashes, source provenance, preprocessing, split, and runtime. Its `paths`, `probs`, `classifier_sha256`, and ordered-path `universe_sha256` fields remain consumable by the existing workbench. Checkpoint and ONNX scores must pass parity before review.

No CLI promotes a student to an approved deployment. The complete teacher-versus-student disagreement cohort still requires explicit owner verdicts and owner approval, and any later deployment export requires a separate gated design.

### Target-neutral hardware validation layer

`create-hardware-plan` accepts only a hash-bound ONNX candidate, its current ONNX `score-student` NPZ, an exact manifest split, a runtime artifact, safe target/runtime identifiers, and three numeric gates. It revalidates sidecar and score provenance, ordered unique paths, current image hashes, aligned finite logits/probabilities, sigmoid semantics, and both labels. The resulting schema-v1 plan replaces paths with sequential indices and image hashes, while retaining the exact score artifact digest. Its `plan_id` is the SHA-256 of canonical plan JSON before adding the ID.

Runtime execution is deliberately out of process and target-neutral. Public examples under `examples/hardware/` implement the contract for ESP32-S3 / ESP-DL and RK3588 / RKNN without coupling either vendor SDK to the Python package. The first observation JSONL row is one exact run identity; every following row is one exact indexed image hash, finite raw logit, and positive inference latency. Unknown fields, non-standard JSON numbers, booleans used as numbers, identity drift, and any missing, extra, duplicate, or reordered row fail before output.

`evaluate-hardware` strictly reloads the plan, verifies its canonical ID, re-hashes the candidate ONNX and runtime artifact, and validates the candidate sidecar again. It derives hardware sigmoid probabilities, AP, a fresh maximum-F1 threshold, source-threshold reference/hardware metrics, logit/probability parity, prediction agreement, and NumPy linear latency percentiles. The result binds the exact plan and observation files by SHA-256. AP is compared with `>=`; mean absolute probability error and p95 latency use `<=`. A valid failed gate writes a result and exits `1`; schema or integrity failures write no result. Passing and failing artifacts both remain path-free, omit labels and per-row outputs, and set `deployment_approved: false`.

### Visual workbench

The `visualize-dataset` command ranks labelled samples by distance to a supplied decision threshold. The `visualize-models` command compares score artifacts from two models evaluated over the same ordered image universe, outputting every disagreeing prediction when `--count 0` is specified. Score files use the ordered-path digest as universe identity and retain their source embedding, manifest, or candidate provenance separately. Review queues embed classifier, universe, comparison, and cohort digests.

Generated workbench pages contain optimized JPEG assets and display filenames rather than absolute paths. Machine-readable queues are saved to a separate private directory outside the static web root.

### Sign-off and export

Task-owner overrides generate a new manifest while preserving append-only historical provenance. The `preview-overrides` command calculates the corrected semantic dataset digest before the calibration sign-off is generated. Signed training requires every manifest entry to share the identical sign-off ID and verifies dataset integrity prior to fitting.

Following retraining, the complete model disagreement cohort must be reviewed. Deployment sign-off binds:

- Calibration sign-off ID
- Classifier checkpoint digest
- Completed review queue digest
- Comparison ID
- Reviewed operating threshold

Export requires an explicit owner label, reviewer, review date, and completion flag on every row. It verifies cohort membership, model and universe hashes, threshold equality, image-size provenance, and sign-off contents before loading the backbone for ONNX conversion.

## Design Decisions

### Frozen backbone instead of fine-tuning

Small audited datasets suffice for training linear probes, but are generally too small for stable backbone fine-tuning. Caching frozen embeddings makes repeated training runs and active sampling passes fast and reproducible.

### CLS token instead of patch tokens

The product targets image-level binary classification. The CLS token supplies a global semantic representation. Patch tokens would introduce additional complexity suitable for localization or dense prediction, which fall outside the scope of this skill.

### Resolution sweep instead of a fixed shape

DINOv3 supports non-square inputs via Rotary Position Embeddings (RoPE). The workflow maintains the original aspect ratio as a candidate, rather than assuming that square resizing or native resolution is optimal. Validation AP selects the winning resolution from an explicit candidate sweep.

### Provider-neutral audit, optional LM Studio adapter

Visual auditing is capability-based rather than provider-specific. The agent can use any strong vision model available in its environment or rely on a human reviewer. The built-in `label` command provides an OpenAI-compatible LM Studio adapter for low-cost candidate proposals; it is not the sole acceptable source for audited manifests.

### Static workbench instead of a notebook

Static web pages are portable, viewable on mobile viewports, and easy to serve via a strict path allowlist. They intentionally refrain from modifying source manifests directly. All corrections remain explicit JSONL artifacts processed through the CLI.

### Fail-closed deployment

Cryptographic hashes do not guarantee that a human decision was correct. They ensure that the reviewed data, evaluated model, and exported artifacts are identical. This prevents accidental exports following retraining, queue truncation, threshold drift, or artifact substitution.

### Deterministic capping instead of ad hoc frame dropping

Dense video universes can make multi-seed distillation cost scale with redundant adjacent frames. A one-epoch full-universe benchmark establishes whether capping is necessary. If it is, a fixed stratum/logit selection preserves group coverage, score-distribution coverage, and every owner label while making comparative experiments tractable. This is subsampling rather than upsampling: labels become denser only because unlabeled rows are capped. Changing the cap or selection seed defines a different experiment and invalidates direct comparisons.

## Privacy And Security

- The `data/` and `models/` directories are gitignored and must store all private or generated artifacts.
- The workbench web server defaults to loopback (`127.0.0.1`) and serves only allowlisted HTML and JPEG files.
- Access to JSONL, NPZ, model checkpoints, path traversal patterns, query-string overrides, and symlinks is denied.
- Generated HTML files do not contain absolute file system paths.
- Binding to `0.0.0.0` requires explicit user consent and does not provide authentication or encryption.
- Agents must inspect staged files before committing; `.gitignore` rules do not prevent committing previously tracked files.

## Boundaries And Future Work

Current system boundaries:

- No backbone fine-tuning
- No general object detection or segmentation
- No real-time video serving or universal NPU conversion layer
- No browser-side manifest editing
- Comparison restricted to exactly two models
- No public real-backbone end-to-end integration test in CI
- No approved student deployment export; candidate scoring feeds the existing disagreement workbench, but complete owner review and a separate approval-bound export remain mandatory
- Hardware validation records measured compatibility but does not approve deployment or execute target/vendor commands

Future extensions may include multi-crop feature averaging, a resumable active-learning loop orchestrator, support for comparing more than two models, browser-based review exports, gated student deployment, and hardware-specific deployment acceleration.
