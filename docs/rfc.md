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

### Visual workbench

The `visualize-dataset` command ranks labelled samples by distance to a supplied decision threshold. The `visualize-models` command compares score artifacts from two models evaluated over the same ordered embedding universe, outputting every disagreeing prediction when `--count 0` is specified. Score files and review queues embed classifier, universe, comparison, and cohort digests.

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
- No real-time video serving or NPU conversion
- No browser-side manifest editing
- Comparison restricted to exactly two models
- No public real-backbone end-to-end integration test in CI

Future extensions may include multi-crop feature averaging, a resumable active-learning loop orchestrator, support for comparing more than two models, browser-based review exports, and hardware-specific deployment acceleration.
