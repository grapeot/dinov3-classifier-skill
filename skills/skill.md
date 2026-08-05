# DINOv3 Classifier Skill

## Metadata

- **Type**: Workflow
- **Use case**: A builder has a pile of unlabeled images (or video frames) and a detection goal, and wants to compress a slow LLM-based visual check into a lightweight classifier deployable on edge devices.
- **Output**: A single ONNX module (frozen DINOv3 backbone + linear probe) + a prompt file describing how to use it.

## Goal

Turn "I have images and a question" into "I have a 22M-parameter classifier that answers that question in milliseconds."

## Acceptance Criteria

1. A roughly balanced dataset of a few hundred images, independently audited by a strong vision model or human, split into train/validation by a stratum that prevents leakage (date, session, or location).
2. A linear probe trained on DINOv3 CLS tokens, with PR curves for single-head (binary) and dual-head (per-class) configurations.
3. Resolution sweep completed; the best-resolution model is the one shipped.
4. A single ONNX file combining the frozen DINOv3 backbone and the trained linear probe, runnable on CPU with ONNX Runtime.
5. A `deploy_prompt.md` file that tells a downstream agent how to load and run the ONNX, what input preprocessing to apply, and what the output means.
6. All CLI steps reproducible from the skill's commands; no manual one-off scripts.
7. Any pre-existing ground-truth dataset remains sealed until the classifier and operating threshold are frozen. It is an external test set, never mining or training input.
8. Dataset boundaries and model disagreements are inspectable in a static mobile-friendly workbench, with machine-readable review queues.
9. The task owner has explicitly confirmed both the business label definition and representative failure cases before deployment.

## Available Resources

- **DINOv3 weights**: `facebook/dinov3-vits16-pretrain-lvd1689m` on HuggingFace (gated, requires license acceptance). ViT-S/16, ~22M params, 384-dim CLS token.
- **Local LLM**: LM Studio with a vision-capable model (e.g., Qwen 3 VL). It may cheaply propose labels, but its labels are not authoritative.
- **Strong visual auditor**: GPT-5.6 SOL or an equivalently capable vision model. A strong visual model is mandatory for final label audit. Non-visual or weaker models may implement code and orchestrate commands, but must delegate visual judgment.
- **CLI**: `dinov3-classifier` with subcommands including `label`, `contact-sheet`, `merge-audits`, `embed`, `sample`, `train`, `score`, `evaluate`, `sweep`, `export`, `visualize-dataset`, `visualize-models`, and `serve-workbench`.
- **Python package**: `src/dinov3_classifier/` — feature extraction, training, evaluation, labeling, contact sheet, export.

## Boundaries

- This skill does **not** fine-tune the DINOv3 backbone. The backbone is always frozen.
- This skill does **not** handle NPU-specific conversion (RKNN, etc.). ONNX export is CPU-targeted. NPU deployment is a separate concern.
- This skill does **not** replace the LLM for safety-critical decisions. The classifier is a fast pre-filter; the LLM or a human should handle edge cases.
- Private data (videos, images, labels) must stay in `data/` (gitignored). Never commit it.
- A reference or legacy ground-truth manifest must not influence sampling, audit, training, threshold selection, or stopping. Open it only for the final frozen external evaluation.

## Phase 0: Setup

### HuggingFace

1. Register at https://huggingface.co if the user doesn't have an account.
2. Go to `https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m`, fill in the form, accept the DINOv3 License Agreement.
3. Wait for the approval email (can take a few days).
4. Create an access token at `https://huggingface.co/settings/tokens` (type: Read).
5. Run `hf auth login` and paste the token.

### LM Studio

1. Download and install LM Studio from https://lmstudio.ai.
2. Download a vision-capable model (e.g., Qwen 3 VL or any model with vision support).
3. Start the local server (default: `http://localhost:1234/v1`).
4. Verify: `curl http://localhost:1234/v1/models` returns a model list.

### DINOv3 Weights

```bash
dinov3-classifier download --model-id facebook/dinov3-vits16-pretrain-lvd1689m --output models/dinov3-vits16
```

## Phase 1: Mining

The goal is to produce a balanced, visually audited dataset from the unlabeled universe. The loop is not complete until labels have passed an independent visual audit; accepting LLM labels directly is a failed run.

### Define the visual rubric and seal references

Before sampling, write a concrete yes/no rubric based on visible evidence. Include common confounders and when to use `uncertain`. If a legacy labeled dataset exists, record its location as a sealed external reference and do not read it during mining. This reference firewall is essential: using reference labels to select candidates is evaluation leakage, even if those labels are not copied into the training manifest.

### Embed all frames first (cost optimization)

DINOv3 feature extraction is fast (~2ms/frame on MPS, ~10ms on CPU). Embed all frames before labeling to enable strategic sampling:

```bash
dinov3-classifier embed \
  --data-dir ./data/raw \
  --model ./models/dinov3-vits16 \
  --image-size 224x126 \
  --output ./data/all_embeddings.npz
```

This caches 384-dim CLS tokens for every frame. 121K frames takes ~4 minutes on MPS.

### Strategic sampling (minimize LLM cost)

Instead of random sampling (which wastes LLM calls on near-duplicate frames), use embedding-based diversity sampling:

```bash
dinov3-classifier sample \
  --embeddings ./data/all_embeddings.npz \
  --count 200 \
  --method diversity \
  --output ./data/sample_round1.jsonl
```

This selects frames that are maximally spread in embedding space, covering the full visual variety with fewer LLM calls.

### Propose labels (optional)

```bash
dinov3-classifier label \
  --sample-file ./data/sample_round1.jsonl \
  --query "is any garage door open?" \
  --output ./data/labels_round1.jsonl \
  --model qwen/qwen3.5-35b-a3b
```

The CLI writes incrementally and supports resume. Local VLM labels are candidate proposals only. If the local model has a systematic visual failure, skip repeated calls to the same model and move directly to strong visual audit.

### Blind visual audit (mandatory)

```bash
dinov3-classifier contact-sheet \
  --labels ./data/labels_round1.jsonl \
  --expected ./data/sample_round1.jsonl \
  --output ./data/contact_sheets/ \
  --cols 4 \
  --rows 4 \
  --blind
```

`--blind` removes proposed labels from the sheet and sidecar so the auditor is not anchored by red/green predictions. Each cell has a stable `audit_id`; each page has a JSONL sidecar mapping IDs to original images.

The primary agent must use GPT-5.6 SOL or an equivalently strong vision model for this step. If the primary model lacks strong vision, call a vision-capable supervisor. The auditor must:

- judge every cell independently from the image, not the proposed label or model score;
- open the original image when a thumbnail is ambiguous;
- write one `yes`, `no`, or `uncertain` record for every `audit_id`;
- resolve every `uncertain` through a second visual review, optionally using adjacent video frames as context;
- verify the output has no missing, duplicate, or invented IDs or paths.

Merge the reviewed files without one-off scripts:

```bash
dinov3-classifier merge-audits \
  --expected ./data/contact_sheets/page_001.jsonl ./data/contact_sheets/page_002.jsonl \
  --metadata ./data/sample_round1.jsonl \
  --inputs ./data/audit/page_group_1.jsonl ./data/audit/page_group_2.jsonl \
  --output ./data/labels_round1_audited.jsonl
```

The contact-sheet command first proves that local labeling covered the original candidate manifest. The merge command then rejects unresolved `uncertain` records, proves exact ID/path coverage against sidecars, restores score/acquisition lineage from `--metadata`, deduplicates by image, and infers date strata from image paths. On later rounds, add `--base ./data/labels_round1_audited.jsonl` so only the new audit is coverage-checked before being merged with prior labels.

### Train initial classifier and score full dataset

```bash
dinov3-classifier train \
  --embeddings ./data/all_embeddings.npz \
  --manifest ./data/labels_round1_audited.jsonl \
  --image-size 224x126 \
  --balanced \
  --output ./models/classifier_round1.pt

dinov3-classifier score \
  --classifier ./models/classifier_round1.pt \
  --embeddings ./data/all_embeddings.npz \
  --image-size 224x126 \
  --output ./data/scores_round1.npz
```

Training directly from the universe embedding cache avoids repeatedly running the backbone. Use `--balanced` while positives are rare; otherwise an unweighted BCE probe can minimize loss by predicting nearly everything negative and the mining loop stalls.

### Iterate

```bash
dinov3-classifier sample \
  --embeddings ./data/all_embeddings.npz \
  --method active \
  --scores ./data/scores_round1.npz \
  --exclude-labels ./data/labels_round1_audited.jsonl \
  --count 160 \
  --output ./data/candidates_round2.jsonl
```

Active batches are embedding-diversified within three acquisition strata, recorded in every output row:

- `top_positive` (40%): harvest likely positives without taking adjacent near-duplicate frames;
- `boundary` (40%): expose hard positives and hard negatives near the decision boundary;
- `low_negative` (20%): estimate hidden false negatives and provide an honest stopping signal.

Blind-audit the batch, merge it with prior audited labels, retrain, and repeat. Do not stop merely because AP looks good. Stop when the dataset is large enough, train/validation strata contain both classes, boundary errors are manageable, and a fresh diversified `low_negative` confirmation sample has an acceptably low false-negative rate. For rare or safety-relevant targets, require two confirmation rounds or a human-defined recall target.

### Validated case study

The garage-door validation run used 121,467 unlabeled frames and never used the sealed 444 labels for mining, training, threshold selection, or stopping. Both the 444 and 839 datasets were GPT-mined and visually audited; "reference" describes experimental isolation, not human curation or infallible truth:

- initial diversity/local-VLM pool: 295 images; strong blind audit found only 6 true positives;
- balanced seed probe, round 1: 180 new positives among 192 audited candidates;
- round 2: 154 positives and 38 negatives among 192 candidates;
- pre-confirmation dataset: 679 images, 340 positive / 339 negative;
- confirmation round: `top_positive` 40/64 positive, `boundary` 2/64 positive, `low_negative` 0/32 positive.
- final independent dataset: 839 images, 382 positive / 457 negative;
- final date-isolated train/validation: 655/184 images, validation AP 0.9767, validation-only threshold 0.4466304779;
- frozen external 444 test: AP 0.9970, precision 1.0000, recall 0.9700 at that untouched threshold;
- final combined backbone/probe ONNX loaded in ONNX Runtime and produced 0.9870 for an audited open frame and 0.0133 for an audited closed frame.

The decisive change was not another local-LM labeling pass. It was strong blind visual audit plus a class-balanced seed probe and acquisition-stratified active sampling.

### Split

```bash
dinov3-classifier split \
  --manifest ./data/labels_final.jsonl \
  --strata date \
  --output ./data/manifest_split.jsonl
```

Split by a strata (date, session, location) that prevents temporal or spatial leakage. Same strata must not appear in both train and validation.

## Phase 2: Training

### Resolution sweep

```bash
dinov3-classifier sweep \
  --manifest ./data/manifest_split.jsonl \
  --model ./models/dinov3-vits16 \
  --resolutions 224x126,384x210,480x270 \
  --output ./models/sweep.json
```

This runs the full extract -> train -> evaluate pipeline at each resolution and writes the winner. If the winner differs from the mining cache resolution, rerun `embed` at the winning size and use that new cache for final train/evaluate. Never export a probe at a different input size; classifier provenance makes `export` reject this mismatch.

**Key insight**: DINOv3 uses RoPE positional encoding and supports arbitrary input shapes. Do **not** force square resizing — preserve the original aspect ratio. For global/obvious classification tasks, lower resolution works better. For small-target detection, higher resolution may help. Let the sweep decide.

### Final training

```bash
dinov3-classifier train \
  --embeddings ./data/all_embeddings.npz \
  --manifest ./data/manifest_split.jsonl \
  --split train \
  --image-size 224x126 \
  --balanced \
  --output ./models/classifier_validation.pt

dinov3-classifier evaluate \
  --model ./models/classifier_validation.pt \
  --embeddings ./data/all_embeddings.npz \
  --image-size 224x126 \
  --manifest ./data/manifest_split.jsonl \
  --split validation \
  --output ./models/evaluation/
```

For a single head, `evaluate` selects a maximum-F1 operating threshold from validation predictions and writes it to `evaluation_summary.json`. Freeze both the model and threshold before opening any external reference labels. If the model is retrained on all rows afterward, its score calibration changes; reserve a calibration split and derive a new threshold rather than reusing the old one blindly.

An external reference may now be evaluated once with the frozen threshold:

```bash
dinov3-classifier evaluate \
  --model ./models/classifier_validation.pt \
  --embeddings ./data/all_embeddings.npz \
  --image-size 224x126 \
  --manifest ./data/sealed_external_reference.jsonl \
  --threshold 0.4466304779 \
  --output ./models/external_evaluation/
```

## Phase 3: Visual Workbench

Metrics alone hide label noise and directional model blind spots. Generate two inspectable pages after evaluation.

### Dataset boundary page

```bash
dinov3-classifier visualize-dataset \
  --dataset reference=./data/reference.jsonl \
  --scores reference=./data/reference_model_scores.npz \
  --threshold reference=0.5 \
  --audit reference=./data/reference_audit.jsonl \
  --dataset mined=./data/mined.jsonl \
  --scores mined=./data/mined_model_scores.npz \
  --threshold mined=0.4466304779 \
  --audit mined=./data/mined_audit_round1.jsonl \
  --audit mined=./data/mined_audit_round2.jsonl \
  --count 20 \
  --output ./data/workbench
```

For each dataset, this selects samples nearest that model's explicitly supplied decision threshold. Cross-dataset duplicate images are omitted. The page shows dataset label, probability, prediction, visual verdict, and audit reason. The machine-readable follow-up queue is written outside the static root at `workbench_private/dataset_cases.jsonl`.

### Model disagreement page

First score the same full embedding universe with both models, then compare:

```bash
dinov3-classifier visualize-models \
  --model-scores old=./data/old_scores.npz \
  --model-scores new=./data/new_scores.npz \
  --threshold old=0.5 \
  --threshold new=0.4466304779 \
  --labels reference=./data/reference.jsonl \
  --labels mined=./data/mined.jsonl \
  --audit ./data/disagreement_audit_round1.jsonl \
  --audit ./data/disagreement_audit_round2.jsonl \
  --count 0 \
  --output ./data/workbench
```

The score artifacts must contain identical ordered paths. The page evaluates the full universe but shows only different predicted labels, sorted by absolute probability gap. `--count 0` shows every disagreement. Audit each pending case before using model-win counts as evidence. `workbench_private/model_cases.jsonl` remains outside the served bundle for subsequent review.

### Serve on desktop or phone

```bash
dinov3-classifier serve-workbench \
  --directory ./data/workbench \
  --host 0.0.0.0 \
  --port 8765
```

The server defaults to localhost; bind `0.0.0.0` only when LAN access is intended. The HTTP allowlist serves the two HTML pages and optimized JPEG assets, but returns 404 for JSONL queues, score artifacts, and source manifests.

### Human calibration gate (mandatory)

Do not interpret excellent AP, a completed AI audit, or an empty low-negative sample as permission to skip the user. Before final deployment, pause and ask the task owner to inspect the workbench for two distinct decisions:

1. **Business semantics**: confirm exactly what yes and no mean in corner cases. Examples include partially open, transitioning, occluded, low-visibility, or safety-relevant states. The correct policy cannot be inferred from pixels alone.
2. **Label and failure quality**: inspect boundary cases and model disagreements for auto-label errors and directional blind spots. AI visual review is scalable but fallible.

Record explicit corrections as JSONL and apply them reproducibly:

```bash
dinov3-classifier preview-overrides \
  --manifest ./data/labels_audited.jsonl \
  --overrides ./data/owner_overrides.jsonl
```

Put the emitted `dataset_sha256` in the calibration sign-off:

```json
{
  "approved": true,
  "reviewer": "task owner",
  "reviewed_at": "2026-08-04",
  "business_rule": "State the owner-approved yes/no rule here.",
  "dataset_sha256": "SHA-256 of the sorted corrected image/label pairs"
}
```

```bash
dinov3-classifier apply-overrides \
  --manifest ./data/labels_audited.jsonl \
  --overrides ./data/owner_overrides.jsonl \
  --source owner_business_review \
  --signoff ./data/owner_signoff.json \
  --output ./data/labels_owner_corrected.jsonl
```

Each override requires `image` and `label`, with an optional `reason`. The output preserves full label history, records owner provenance, binds every output row to the stable sign-off content ID, verifies the corrected dataset digest, and leaves the source manifest unchanged. Train the corrected manifest with the same `--signoff`; training rejects partial or mismatched signatures and carries the ID and dataset digest into probe metadata. Then repeat split -> train -> validation threshold -> full score -> workbench. If the new model surfaces a different boundary cohort, pause for owner review again rather than treating another AI pass as ground truth.

## Phase 4: Deployment

### Export combined ONNX

```bash
dinov3-classifier export \
  --backbone ./models/dinov3-vits16 \
  --classifier ./models/classifier_validation.pt \
  --image-size 224x126 \
  --review-queue ./data/model_cases_owner_reviewed.jsonl \
  --model-name owner-corrected \
  --signoff ./data/deployment_signoff.json \
  --output ./models/deployable.onnx \
  --threshold 0.4466304779 \
  --export-prompt
```

Every final review-queue row must contain `owner_reviewed: true`. The deployment sign-off must contain the probe's `calibration_signoff_id`, the exact `classifier_sha256`, exact `review_queue_sha256`, and queue `comparison_id`, in addition to the common approval fields. Export verifies that the queue is the complete untruncated disagreement cohort generated from the named deployment classifier. The command then merges the frozen DINOv3 backbone and linear probe into one ONNX graph. The generated deployment prompt records preprocessing, labels, threshold, and the model's role as a fast pre-filter rather than a safety-critical decision-maker.

The garage case demonstrated why this gate is required. The owner clarified that any visible opening, including a slightly or half-open door or one that is about to close, is `yes` because it remains a security risk. Twenty inspected mined-boundary cases produced 12 owner label changes (11 no-to-yes, 1 yes-to-no). After retraining:

- deterministic sign-off-bound validation AP changed from 0.9767 to 0.9731, with F1 0.9500 and recall 0.9779 at the recalibrated threshold;
- frozen external AP reached 0.9984, with precision 1.0000 and recall 0.9700;
- deterministic retraining surfaced 35 full-universe prediction disagreements, which remained pending rather than inheriting verdicts from an earlier checkpoint's disagreement cohort.

This is a reminder that AP is not the product definition. A small metric decrease can accompany a better safety operating point after semantics are corrected.

## Known Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Square resizing | AP drops significantly when forcing 224x224 on 16:9 images | Use `default_to_square=False` and preserve aspect ratio; 224x126 outperforms 224x224 by a wide margin |
| Higher resolution ≠ better | 384x384 and 512x512 underperform 224x126 on small datasets (< 500 images) | Small datasets can't exploit higher-resolution feature spaces; let the sweep decide |
| Dual-head black-side failure | One class has very low AP despite overall good performance | Usually caused by visual occlusion (e.g., car blocking the door) or too few positive samples; collect more hard positives rather than increasing resolution |
| Weak or non-visual audit model | Mining appears to run, then silently falls back to a legacy labeled set | Require GPT-5.6 SOL or equivalent for visual audit; implementation can use weaker models, label judgment cannot |
| Proposed labels shown during audit | Auditor repeats the local VLM's systematic mistakes | Use `contact-sheet --blind`; inspect originals for ambiguity |
| Rare-positive seed probe predicts all negatives | Active learning finds no additional positives | Train with `--balanced`, then sample diversified top-positive and boundary pools |
| Only high-score candidates are audited | Precision looks good but hidden false negatives are never measured | Reserve 20% of each active batch for diversified `low_negative` confirmation |
| Reference labels leak into mining | Excellent metrics cannot establish reproduction from unlabeled data | Seal references until model and validation threshold are frozen |
| Contact-sheet corrections cannot be mapped reliably | Grid positions and filenames drift between reviewers | Use stable `audit_id` sidecars and `merge-audits`; reject unresolved or missing IDs |
| LM Studio model not loaded | `label` command returns connection errors | Verify `curl http://localhost:1234/v1/models` returns a model; start the LM Studio server before labeling |
| HuggingFace download fails | `hf download` returns 403 | The DINOv3 License approval may still be pending; check email for approval notification |
