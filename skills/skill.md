# DINOv3 Classifier Skill

## Metadata

- **Type**: agent workflow
- **Use when**: a user has an unlabeled image collection or video and wants a lightweight binary visual classifier
- **Primary output**: a reviewed ONNX model containing a frozen DINOv3 backbone and linear probe
- **Optional output**: a provenance-bound CNN student candidate for hardware-specific evaluation
- **Companion output**: an optional deployment prompt for a downstream agent

## Mission

Convert a narrow, repeated visual question into a local classifier without treating proposed vision-model labels, aggregate metrics, or existing reference datasets as ground truth.

You are the workflow orchestrator. Use the repository CLI for reproducible transformations. Pause for visual or task-owner judgment whenever required by this skill.

## Required Outcomes

Before declaring the task complete, verify all of the following:

1. The positive and negative classes have an explicit visible-evidence rubric.
2. Any pre-existing labeled reference set was sealed during mining, training, threshold selection, and stopping.
3. Candidate labels passed a blind, independent visual audit with exact image path coverage.
4. Train and validation data are separated by date, session, location, or another leakage-resistant stratum.
5. The probe was trained deterministically on frozen DINOv3 CLS features.
6. Input resolution was selected through validation evidence rather than a hardcoded default.
7. The operating threshold was selected on validation data and frozen alongside the evaluated probe.
8. Dataset boundaries and complete two-model disagreement cohorts were surfaced in the workbench.
9. The human task owner confirmed business semantics and reviewed the final post-retraining cohort.
10. Calibration data, classifier checkpoint, threshold, review queue, and deployment sign-off all match before ONNX export.
11. If a CNN student was trained, its teacher rows, sampling contract, preprocessing, threshold, and hardware validation status are reported separately from the reviewed teacher.

## Non-Negotiable Boundaries

- Never commit images, video, labels, embeddings, review queues, model weights, ONNX files, credentials, or absolute private paths.
- Keep private artifacts under gitignored `data/` and `models/` directories.
- Never use a sealed external reference set to choose samples, labels, model settings, thresholds, or stopping criteria.
- Never show candidate labels or model score colors to an independent visual auditor.
- Never treat a vision-model proposal as an authoritative ground-truth label.
- Never infer business policy from pixels. Ask the task owner.
- Never reuse an old threshold or reviewed cohort after retraining.
- Never bind the workbench server to `0.0.0.0` without explicit, intentional user approval.
- The classifier is not a replacement for human judgment in safety-critical decisions.

## Roles And Authority

Use this authority order for label decisions:

1. **Task owner**: Defines business semantics and approves ambiguous states.
2. **Independent visual auditor**: Judges visible evidence without seeing proposed labels.
3. **Proposal model**: Cheaply suggests candidate labels for later visual audit.

A capable visual model can act as the auditor if it can inspect images reliably. If the current agent lacks vision capabilities, delegate visual inspection to a vision-capable model or request a human audit. Do not enforce a specific model provider as a correctness requirement.

## Phase 0: Inspect And Set Up

### Read the repository

Read `AGENTS.md`, this file, `docs/rfc.md`, and `docs/test.md`. Inspect the current worktree before modifying any file. Do not assume private data is absent merely because a path is gitignored.

### Create the environment

```bash
uv venv
source .venv/bin/activate
uv pip install -e '.[dev,inference,distillation]'
pytest -q
```

### Obtain DINOv3

The recommended backbone is the gated Hugging Face DINOv3 ViT-S/16 model. The user must accept its license terms and authenticate before downloading.

```bash
hf auth login
dinov3-classifier download \
  --model-id facebook/dinov3-vits16-pretrain-lvd1689m \
  --output ./models/dinov3-vits16
```

### Choose a proposal and audit route

Candidate labels are optional. The CLI provides a local LM Studio adapter, but the workflow is provider-neutral:

- Use `label` with LM Studio for inexpensive candidate proposals.
- Use a vision-capable agent or tool to generate the same JSONL contract.
- Or skip proposal generation and audit strategic samples directly.

The independent auditor must never see candidate label proposals.

## Phase 1: Define The Task

Ask the user for:

- The source image or video directory location
- One binary visual question
- What visible evidence counts as positive
- Known confounders and ambiguous visual states
- The business cost of false positives versus false negatives
- A grouping field that prevents data leakage
- Whether any existing labeled dataset must be sealed as an external reference

Write a concise rubric before sampling, covering `yes`, `no`, and `uncertain` guidelines. The rubric describes visible evidence, but only the task owner can decide policy-sensitive edge cases.

If the input is video, extract frames at a rate aligned with scene changes rather than generating excessive adjacent duplicates:

```bash
dinov3-classifier extract-frames \
  --video-dir ./data/video \
  --output ./data/raw \
  --fps <frames-per-second>
```

## Phase 2: Build The Audited Dataset

### Embed the full universe

Choose an initial aspect-ratio-preserving resolution that is computationally reasonable. Record it; do not present it as final until the resolution sweep.

```bash
dinov3-classifier embed \
  --data-dir ./data/raw \
  --model ./models/dinov3-vits16 \
  --image-size <width>x<height> \
  --output ./data/all_embeddings.npz
```

The embedding cache stores ordered file paths, frozen CLS features, and image-size provenance metadata. Reuse it for sampling, probe training, and universe scoring at that resolution.

### Select diverse seeds

```bash
dinov3-classifier sample \
  --embeddings ./data/all_embeddings.npz \
  --count <seed-count> \
  --method diversity \
  --seed 42 \
  --output ./data/candidates_round1.jsonl
```

### Optionally propose labels

For the built-in LM Studio adapter:

```bash
dinov3-classifier label \
  --sample-file ./data/candidates_round1.jsonl \
  --query "<binary visual question>" \
  --model <local-vision-model> \
  --output ./data/proposals_round1.jsonl
```

This command writes incrementally and supports resuming. If the proposal model shows systematic visual errors, stop repeating it and proceed directly to independent auditing.

### Run a blind visual audit

```bash
dinov3-classifier contact-sheet \
  --labels ./data/proposals_round1.jsonl \
  --expected ./data/candidates_round1.jsonl \
  --output ./data/contact_sheets/round1 \
  --cols 4 \
  --rows 4 \
  --blind
```

If no proposal file exists, pass the candidate manifest as both `--labels` and `--expected`. In blind mode, missing labels are rendered as `?` and carry no evidentiary weight.

Audit requirements:

- Judge every `audit_id` purely from visible image evidence.
- Inspect the original image whenever the thumbnail is ambiguous.
- Emit exactly one `yes`, `no`, or `uncertain` result for every expected ID.
- Include a concise reason for every decision.
- Resolve every `uncertain` decision through a second review or adjacent-frame context.
- Reject missing, duplicate, invented, or remapped file paths.

Merge results only after the visual audit is complete:

```bash
dinov3-classifier merge-audits \
  --expected ./data/contact_sheets/round1/page_*.jsonl \
  --metadata ./data/candidates_round1.jsonl \
  --inputs ./data/audits/round1_*.jsonl \
  --output ./data/labels_round1_audited.jsonl
```

For subsequent mining rounds, pass the prior audited manifest via `--base` while `--expected`, `--metadata`, and `--inputs` describe only the newly audited cohort.

### Train a seed probe and score the universe

```bash
dinov3-classifier train \
  --embeddings ./data/all_embeddings.npz \
  --manifest ./data/labels_round1_audited.jsonl \
  --image-size <width>x<height> \
  --balanced \
  --seed 42 \
  --output ./models/probe_round1.pt

dinov3-classifier score \
  --classifier ./models/probe_round1.pt \
  --embeddings ./data/all_embeddings.npz \
  --image-size <width>x<height> \
  --output ./data/scores_round1.npz
```

Use class-balanced loss while positive examples are rare. An unweighted seed probe trained on rare positives can minimize loss by predicting negative for everything, making active sampling useless.

### Iterate with three acquisition strata

```bash
dinov3-classifier sample \
  --embeddings ./data/all_embeddings.npz \
  --method active \
  --scores ./data/scores_round1.npz \
  --exclude-labels ./data/labels_round1_audited.jsonl \
  --count <round-count> \
  --seed 42 \
  --output ./data/candidates_round2.jsonl
```

The active batch selects items across three strata:

- `top_positive`: Efficiently harvest likely positive examples.
- `boundary`: Expose errors near the classifier decision surface.
- `low_negative`: Estimate hidden false negatives and establish a stopping signal.

Perform a blind audit, merge results, retrain, and rescore after each round. Stop only when the audited dataset is balanced across leakage-resistant groups, decision-surface errors are manageable, and a fresh diversified low-negative sample meets the task owner's risk target. Do not stop based on average precision alone.

## Phase 3: Split, Sweep, And Evaluate

### Create a leakage-resistant split

```bash
dinov3-classifier split \
  --manifest ./data/labels_final_audited.jsonl \
  --strata <date-or-session-field> \
  --output ./data/manifest_split.jsonl
```

Inspect the output split. Both train and validation sets require positive and negative examples. Adjacent video frames from the same capture session must not cross split boundaries.

### Sweep explicit resolutions

```bash
dinov3-classifier sweep \
  --manifest ./data/manifest_split.jsonl \
  --model ./models/dinov3-vits16 \
  --resolutions <w1>x<h1>,<w2>x<h2>,<w3>x<h3> \
  --output ./models/sweep.json
```

Include aspect-ratio-preserving candidate resolutions, and let validation AP select the winner. Higher resolution is not automatically better. If the winning resolution differs from the mining cache, rerun `embed` and use only the matching embedding cache onward.

### Train the validation model

```bash
dinov3-classifier train \
  --embeddings ./data/all_embeddings_best_size.npz \
  --manifest ./data/manifest_split.jsonl \
  --split train \
  --image-size <winning-width>x<winning-height> \
  --balanced \
  --seed 42 \
  --output ./models/classifier_validation.pt

dinov3-classifier evaluate \
  --model ./models/classifier_validation.pt \
  --embeddings ./data/all_embeddings_best_size.npz \
  --image-size <winning-width>x<winning-height> \
  --manifest ./data/manifest_split.jsonl \
  --split validation \
  --output ./models/evaluation
```

Read `evaluation_summary.json`. Freeze the probe checkpoint and validation-derived threshold together. Retraining alters score calibration and invalidates any previously derived threshold.

Only after freezing both the model and validation threshold may you evaluate a sealed reference dataset once:

```bash
dinov3-classifier evaluate \
  --model ./models/classifier_validation.pt \
  --embeddings ./data/all_embeddings_best_size.npz \
  --image-size <winning-width>x<winning-height> \
  --manifest ./data/sealed_external_reference.jsonl \
  --threshold <validation-threshold> \
  --output ./models/external_evaluation
```

Present reference results strictly as external comparison evidence, not as the ground truth for task performance.

## Phase 4: Workbench And Human Calibration

### Generate dataset boundaries

```bash
dinov3-classifier visualize-dataset \
  --dataset candidate=./data/manifest_split.jsonl \
  --scores candidate=./data/candidate_scores.npz \
  --threshold candidate=<validation-threshold> \
  --audit candidate=./data/audits/all_rounds.jsonl \
  --count 20 \
  --output ./data/workbench
```

If comparing against a sealed reference set, add its manifest, score file, threshold, and audit records under a distinct name. The page selects unique samples nearest each supplied threshold.

### Generate the complete model disagreement cohort

Score both models over the identical embedding universe, then execute. If no sealed reference exists, compare the pre-calibration checkpoint with the corrected candidate rather than inventing a reference set:

```bash
dinov3-classifier visualize-models \
  --model-scores reference=./data/reference_scores.npz \
  --model-scores candidate=./data/candidate_scores.npz \
  --threshold reference=<reference-threshold> \
  --threshold candidate=<validation-threshold> \
  --labels reference=./data/reference_manifest.jsonl \
  --labels candidate=./data/manifest_split.jsonl \
  --count 0 \
  --output ./data/workbench
```

Setting `--count 0` is mandatory for deployment review. It records exact cohort identity and full disagreement counts in `workbench_private/model_cases.jsonl`.

### Serve safely

```bash
dinov3-classifier serve-workbench \
  --directory ./data/workbench \
  --host 127.0.0.1 \
  --port 8765
```

Use `0.0.0.0` only when the user explicitly requests local network or mobile access. The server provides no authentication or encryption. Confirm that private JSONL queue endpoints return `404`.

### Ask the task owner two separate questions

1. Do the positive and negative class definitions match business policy in partial, transitional, occluded, low-visibility, or ambiguous states?
2. Do dataset boundaries and prediction disagreements reveal incorrect labels or a directional blind spot?

Do not combine these questions. A visually accurate visual label can still violate business rules.

### Apply owner corrections

Record explicit task-owner decisions as a JSONL file containing `image`, `label`, and optional `reason`. Compute the corrected semantic digest before generating the calibration sign-off:

```bash
dinov3-classifier preview-overrides \
  --manifest ./data/labels_final_audited.jsonl \
  --overrides ./data/owner_overrides.jsonl
```

Create `owner_calibration_signoff.json`:

```json
{
  "approved": true,
  "reviewer": "task owner",
  "reviewed_at": "<ISO date>",
  "business_rule": "<owner-approved yes/no definition>",
  "dataset_sha256": "<preview-overrides output>"
}
```

Apply corrections without modifying the source manifest:

```bash
dinov3-classifier apply-overrides \
  --manifest ./data/labels_final_audited.jsonl \
  --overrides ./data/owner_overrides.jsonl \
  --source owner_business_review \
  --signoff ./data/owner_calibration_signoff.json \
  --output ./data/labels_owner_corrected.jsonl
```

Repeat splitting, training, validation threshold derivation, full-universe scoring, and workbench page generation. Train the corrected manifest using the calibration sign-off. If the retrained classifier surfaces a new disagreement cohort, pause again. Never transfer owner verdicts from a prior cohort based on score proximity or rank.

### Complete final cohort review

Copy the private model queue to a new reviewed artifact. For every row, preserve all identity fields and add `owner_label` (`yes` or `no`), `owner_reviewer`, `owner_reviewed_at`, and `"owner_reviewed": true`. Do not truncate, reorder, duplicate, or substitute cohort items. Re-generate the workbench if any label edit triggers another retraining cycle.

## Phase 5: Optional CNN Student Distillation

Use this phase when the reviewed DINOv3 model is too large or slow for the target device and a timm CNN is a plausible deployment architecture. Do not distill merely because a large unlabeled universe exists. First freeze a single-head teacher probe, leakage-resistant split manifest, and input-resolution provenance.

### Export a split-safe teacher artifact

The teacher probe must have been trained by the current CLI with an explicit `--split`; teacher export rejects legacy probes that cannot prove their exact training paths and labels. Current embedding caches include per-image SHA-256 values, and student training rejects selected images that were removed or modified after embedding/export.

```bash
dinov3-classifier export-teacher \
  --embeddings ./data/all_embeddings_best_size.npz \
  --classifier ./models/classifier_owner_corrected.pt \
  --split-manifest ./data/manifest_split.jsonl \
  --split train \
  --strata <date-or-session-field> \
  --output ./data/distillation/teacher_train.npz
```

For `date`, paths may encode the stratum. For fields such as `session` or `location`, the split manifest must include every embedding path because the value cannot be reconstructed safely from an arbitrary path. Universe rows may be unlabeled in both train and validation; student metrics use only explicitly labeled validation rows. Export fails on unknown strata, cross-split strata, missing owner-labeled images, duplicate paths, or mismatched probe provenance.

Use `--labeled-only` to create a small teacher artifact for hard-label and labeled-logit baselines. Use the full train-strata artifact for unlabeled logit or embedding distillation. Validation rows must never enter either artifact.

### Establish whether the full universe is practical

Run a one-epoch full-universe benchmark before launching a multi-recipe or multi-seed experiment. Estimate the complete matrix cost from measured wall time, not image count alone. Keep the full universe when it is affordable and materially diverse.

Use capped subsampling when the projected matrix exceeds the agreed compute budget or when dense video frames create substantial temporal redundancy:

```bash
dinov3-classifier distill \
  --teacher-artifact ./data/distillation/teacher_train.npz \
  --manifest ./data/manifest_split.jsonl \
  --architecture <timm-cnn-architecture> \
  --image-size <student-width>x<student-height> \
  --hard-weight 1 \
  --logit-weight 1 \
  --embedding-weight 0.25 \
  --temperature 2 \
  --balanced-hard \
  --max-teacher-rows <cap> \
  --selection-seed 42 \
  --seed <student-seed> \
  --output-dir ./data/distillation/runs/<recipe>-<student-seed>
```

The cap is deterministic stratified subsampling, not sample duplication. It always retains every owner-labeled train row, then allocates unlabeled rows proportionally across leakage-resistant strata and teacher-logit deciles. If any unlabeled rows are selected, every non-empty stratum/logit cell receives at least one row; an undersized cap fails closed. This increases the relative density of labels but does not replace `--balanced-hard` and does not change the train/validation split.

Keep `--selection-seed` fixed across loss recipes, architectures, and student seeds. Change only `--seed` when measuring training variance. Record the source-row count, selected-row count, ordered selected-path digest, selected cell counts, and both seeds from `summary.json`. If the cap changes, prior runs are not directly comparable.

### Compare losses before scaling the architecture

At minimum, distinguish these questions:

| Recipe | Teacher rows | Hard | Logit | Embedding |
|---|---|---:|---:|---:|
| H | labeled only | 1 | 0 | 0 |
| L-S | labeled only | 1 | 1 | 0 |
| L-U | selected/full train universe | 1 | 1 | 0 |
| E-U | selected/full train universe | 1 | 0 | nonzero |
| LE-U | selected/full train universe | 1 | 1 | nonzero |

Run multiple student seeds against the identical teacher selection. Compare validation AP and the validation-derived operating point; do not select a recipe from one favorable seed. Move only the accepted recipe to a larger student architecture.

The embedding projector is training-only. `student_candidate.pt` and candidate ONNX graphs exclude it. Candidate checkpoints bind the teacher artifact, manifest, timm version, preprocessing, label semantics, validation threshold, training configuration, and teacher selection. They explicitly carry `artifact_role: candidate` and `deployment_approved: false`.

Inspect the frozen checkpoint before using it. Inspection validates the schema, metadata, exact timm version, source provenance, preprocessing, and projector-free state without constructing the model or opening private images:

```bash
dinov3-classifier inspect-student \
  --checkpoint ./data/distillation/runs/<run>/student_candidate.pt \
  --output ./data/distillation/runs/<run>/student_candidate.inspect.json
```

Exporting a candidate ONNX enables parity tests and review; it is not deployment approval:

```bash
dinov3-classifier export-student-candidate \
  --checkpoint ./data/distillation/runs/<run>/student_candidate.pt \
  --output ./data/distillation/runs/<run>/student_candidate.onnx
```

The adjacent `.onnx.json` sidecar repeats the candidate/unapproved flags, checkpoint and graph hashes, source provenance, preprocessing, labels, and validation operating point. Never remove, replace, or bypass it.

Score the complete review manifest directly through the checkpoint and ONNX candidate. Manifest paths must be unique and present; row order is preserved. When comparing against `score` output in the workbench, the manifest order must exactly match the embedding-cache order so both artifacts have the same ordered-path universe digest:

```bash
dinov3-classifier score-student \
  --checkpoint ./data/distillation/runs/<run>/student_candidate.pt \
  --manifest ./data/full_universe_manifest.jsonl \
  --batch-size 32 \
  --device auto \
  --output ./data/distillation/runs/<run>/student_checkpoint_scores.npz

dinov3-classifier score-student \
  --onnx ./data/distillation/runs/<run>/student_candidate.onnx \
  --manifest ./data/full_universe_manifest.jsonl \
  --batch-size 32 \
  --device cpu \
  --output ./data/distillation/runs/<run>/student_onnx_scores.npz
```

Require checkpoint/ONNX raw-logit parity, then use `visualize-models --count 0` to produce the complete teacher-versus-student disagreement cohort. Every disagreement still needs an explicit owner verdict, followed by owner approval.

For a compiled or converted runtime artifact, create a target-neutral hardware plan only from the current ONNX score artifact:

```bash
dinov3-classifier create-hardware-plan \
  --candidate-onnx ./data/distillation/runs/<run>/student_candidate.onnx \
  --scores ./data/distillation/runs/<run>/student_onnx_scores.npz \
  --manifest ./data/manifest_split.jsonl \
  --split validation \
  --runtime-artifact ./data/distillation/runs/<run>/<compiled-artifact> \
  --target <safe-target-id> \
  --runtime-name <safe-runtime-id> \
  --runtime-version <safe-version-id> \
  --min-average-precision <minimum-ap> \
  --max-mean-absolute-probability-error <maximum-mean-error> \
  --max-latency-p95-ms <maximum-p95-ms> \
  --output ./data/distillation/runs/<run>/hardware_plan.json
```

Run the identified artifact with a separate target-specific harness. Do not add a vendor command or arbitrary runner to this CLI. Bootstrap implementations are available for [ESP32-S3 / ESP-DL](../examples/hardware/esp32s3_espdl/) and [RK3588 / RKNN](../examples/hardware/rk3588_rknn/); their READMEs document vendor tooling and device setup. The harness must write exactly one run header followed by one observation per plan row, in order:

```json
{"record_type":"run","schema_version":1,"plan_id":"<plan-id>","runtime_artifact_sha256":"<sha256>","target":"<id>","runtime_name":"<id>","runtime_version":"<id>"}
{"record_type":"observation","index":0,"image_sha256":"<sha256>","logit":0.0,"inference_ms":1.0}
```

Evaluate the returned observations:

```bash
dinov3-classifier evaluate-hardware \
  --plan ./data/distillation/runs/<run>/hardware_plan.json \
  --candidate-onnx ./data/distillation/runs/<run>/student_candidate.onnx \
  --runtime-artifact ./data/distillation/runs/<run>/<compiled-artifact> \
  --observations ./data/distillation/runs/<run>/hardware_observations.jsonl \
  --output ./data/distillation/runs/<run>/hardware_result.json
```

The evaluator selects a fresh maximum-F1 threshold from hardware logits and separately reports parity at the candidate source threshold. Exit `0` means all three inclusive gates passed. Exit `1` means a valid result was written with `status: fail`; schema or integrity errors write no result and raise. Plans and results are path-free and always retain `deployment_approved: false`.

No command in this repository converts a student candidate or hardware result into an approved deployment, and the existing reviewed DINO `export` gate must not be bypassed or repurposed. Quantized models require their own hardware-derived validation threshold; never inherit the float threshold automatically.

## Phase 6: Deployment

Create a deployment sign-off only after completing final cohort review. It must contain:

```json
{
  "approved": true,
  "reviewer": "task owner",
  "reviewed_at": "<ISO date>",
  "business_rule": "<owner-approved yes/no definition>",
  "calibration_signoff_id": "<ID emitted by apply-overrides>",
  "classifier_sha256": "<SHA-256 of classifier checkpoint>",
  "review_queue_sha256": "<SHA-256 of completed queue>",
  "comparison_id": "<comparison_id from the queue>",
  "threshold": <reviewed-validation-threshold>
}
```

Export with explicit business label names:

```bash
dinov3-classifier export \
  --backbone ./models/dinov3-vits16 \
  --classifier ./models/classifier_owner_corrected.pt \
  --image-size <winning-width>x<winning-height> \
  --review-queue ./data/model_cases_owner_reviewed.jsonl \
  --model-name candidate \
  --signoff ./data/deployment_signoff.json \
  --threshold <reviewed-validation-threshold> \
  --labels <negative-label>,<positive-label> \
  --output ./models/deployable.onnx \
  --export-prompt
```

Export must fail if the classifier, review queue, cohort, universe, operating threshold, image size, or sign-off files do not match. Do not bypass this safety gate.

Load the exported ONNX model in ONNX Runtime and compare predicted probabilities against the PyTorch probe on at least one owner-confirmed positive frame and one owner-confirmed negative frame. Record smoke-test verification without committing private image paths or assets.

## Stopping And Reporting

Report:

- Source universe size and number of active sampling rounds
- Audited label counts and split group compositions
- Validation AP alongside precision, recall, and F1 at the reviewed operating point
- External comparison metrics only if a sealed reference set existed
- Task-owner label corrections and whether retraining modified the review cohort
- ONNX Runtime smoke-test status
- Identified blind spots and deployment fallback policy
- Any workflow steps remaining blocked on task-owner review

Do not claim universal model accuracy, production readiness, or a fixed cost reduction from a single task. Scope performance and resource claims strictly to the measured dataset, image size, hardware environment, and inference stage.

## Common Failure Modes

| Failure | Required response |
|---|---|
| Proposal labels are visible during audit | Re-generate blind contact sheets and repeat the audit |
| Auditor lacks reliable vision capabilities | Delegate visual decisions or request a human audit |
| Seed probe predicts almost all negatives | Use class-balanced loss and collect audited positives |
| Active sampling audits only high scores | Restore boundary and low-negative sampling strata |
| Adjacent video frames cross train/validation splits | Re-split data by session, date, or capture location |
| Reference labels influenced data mining | Invalidate the run and restart with a sealed reference |
| Resolution or embedding provenance differs | Re-embed and retrain at one verified image size |
| Owner updates business definition | Apply explicit overrides and re-run downstream steps |
| Retraining alters boundary or disagreement cases | Generate and review the new disagreement cohort |
| Full-universe distillation exceeds the compute budget | Benchmark one epoch, agree on a cap, and freeze one selection seed across every comparison |
| A teacher cap drops a stratum/logit cell | Increase the cap; do not silently compare different coverage |
| Student seeds use different teacher rows | Invalidate the comparison and rerun with one fixed selection seed |
| Quantization shifts student scores | Re-evaluate and derive the operating threshold on the quantized model |
| Export threshold differs from reviewed queue | Use the reviewed validation threshold and re-sign |
| Workbench needs mobile access | Bind to LAN only with user approval; note unauthenticated exposure |
| Hugging Face download returns 403 | Confirm license acceptance and authentication status |

## Validation Evidence

The workflow was validated on a private garage-door dataset. That case study demonstrated rare-positive active mining, reference set isolation, owner semantic calibration, deterministic retraining, and why post-retraining disagreement cohorts must block export. See [`docs/case-study-garage.md`](docs/case-study-garage.md) for empirical evidence and limitations. Do not reuse its resolution, threshold, class labels, or performance metrics for another task.
