# RFC — DINOv3 Classifier Skill

## Architecture

```
Unlabeled images ──► Local LLM (label) ──► Contact sheet (audit) ──► Balanced dataset
                                                                          │
                                                                          ▼
                                              DINOv3 ViT-S/16 (frozen) ──► CLS token (384-dim)
                                                                          │
                                                                          ▼
                                                    Linear probe (trainable, <1K params)
                                                                          │
                                                                          ▼
                                                    ONNX export (backbone + probe merged)
                                                                          │
                                                                          ▼
                                                     deploy_prompt.md (for downstream agents)
                                                                           │
                         score NPZ + manifests + audits ────────────────────┤
                                                                           ▼
                                      Static CV workbench (HTML + JPEG assets + local JSONL queues)
```

## Key Design Decisions

### Frozen backbone + linear probe, not fine-tuning

- 444 images is enough for a linear probe but not for fine-tuning a 22M backbone.
- Feature extraction is done once and cached; training takes seconds.
- The backbone generalizes from self-supervised pretraining on 1.7B images; the probe only learns the task-specific boundary.

### CLS token, not patch tokens

- The CLS token is a global representation designed for classification.
- DINOv3's paper uses CLS token for linear probe evaluation on ImageNet.
- Patch tokens are for dense prediction (segmentation, detection) — not needed here.

### Aspect-ratio preserved, not square

- DINOv3 uses RoPE positional encoding, natively supporting non-square inputs.
- Forcing square resize on 16:9 images distorts spatial relationships and degrades CLS token quality.
- Empirically, 224x126 (16:9) achieves AP=1.0 vs 224x224 AP=0.98 on the garage door dataset.
- The CLI defaults to a resolution sweep; the best resolution is selected by AP.

### Local LLM for labeling, not API

- Labeling requires sending images to a vision-capable model. A local LLM (LM Studio + Qwen 3 VL) avoids per-image API costs during iteration.
- The LLM is only needed during mining, never during inference.
- The CLI calls LM Studio's OpenAI-compatible API (`http://localhost:1234/v1`).

### Single ONNX export

- The frozen backbone and the linear probe are merged into one ONNX graph.
- Input: raw image tensor (after resize + normalize). Output: classification logits.
- This simplifies deployment: one file, one `onnxruntime.InferenceSession`, no PyTorch dependency at inference time.

### Mini computer vision workbench, not a notebook

- `visualize-dataset` accepts repeated `NAME=manifest`, `NAME=scores`, and optional repeatable `NAME=audit` inputs.
- For each dataset it ranks labeled images by `abs(probability - threshold)`, takes N unique cases, and omits cross-dataset duplicates.
- `visualize-models` requires two score artifacts with identical ordered paths. It evaluates the full shared universe, retains only different predicted labels, and ranks them by absolute probability gap.
- Both commands copy optimized JPEG assets into a portable static directory and emit machine-readable queues into a non-served sibling directory named `<output>_private`.
- Audit files are evidence layers, not immutable truth. Later audit files override earlier records by image, supporting iterative review and disagreement resolution.

### Static serving and privacy boundary

- `serve-workbench` defaults to `127.0.0.1`; users must explicitly choose `0.0.0.0` for phone/LAN access.
- The HTTP handler allows only the index, the two HTML pages, and generated JPEG assets.
- JSONL queues, score artifacts, source manifests, and absolute filesystem paths remain outside the static root or return HTTP 404.
- The HTML itself displays only image filenames and review metadata, never raw source paths.

### Dataset provenance

- Both garage validation datasets are GPT-mined and visually audited. The 444 set is not human-curated ground truth.
- "Reference" means it was sealed as an external comparison set during the independent 839 mining run, not that its labels are infallible.

### Human calibration gate and label precedence

- AI visual audit is a scalable proposal and review layer, not the final authority on product semantics.
- Before declaring mining complete, the agent presents boundary cases and representative model disagreements to the task owner and asks two separate questions:
  1. Does the current yes/no definition match the business and safety policy, including partial, transitional, occluded, or otherwise ambiguous states?
  2. Do the surfaced failure cases reveal incorrect auto-labels or a systematic blind spot?
- Label precedence is `owner_business_review` over independent visual audit over local-VLM proposal. Overrides preserve an append-only `label_history`; the CLI-supplied source is authoritative and cannot be replaced by override content.
- `apply-overrides` requires an approved calibration sign-off artifact, rejects source/output aliases including hardlinks, materializes a new manifest rather than mutating the source, and verifies its semantic image/label digest. It binds every output record to the sign-off content ID.
- Training requires all rows in a signed manifest to carry the same calibration sign-off ID, verifies the dataset digest again, and propagates both into probe metadata.
- `preview-overrides` computes the corrected semantic digest before the owner creates the calibration sign-off, so no external helper script is required.
- Retraining creates a new final review queue whose comparison identity includes score-artifact hashes, thresholds, shared-universe size, and full disagreement count. Deployment waits until every row is explicitly owner-reviewed. A separate deployment sign-off binds the calibration sign-off ID, classifier file digest, completed review-queue digest, and comparison ID; ONNX export rejects truncated, stale, or mismatched cohorts.
- The new manifest must be split, trained, calibrated, scored, and visualized again.
- The loop pauses again if retraining reveals a materially different set of boundary cases. The agent must not silently promote a second AI audit to owner truth.

## Boundaries

- No backbone fine-tuning.
- No NPU-specific conversion (RKNN, etc.).
- No real-time video inference (batch/frame-by-frame only).
- The classifier is a fast pre-filter, not a safety-critical decision-maker.
- The workbench is static and read-only; it does not edit manifests in the browser.

## Future Extensions

- Augmentation: multi-pass Inception-crop feature extraction (average CLS tokens across augmented passes).
- ConvNeXt distilled variant for NPU-friendly deployment.
- Browser-side label correction with a reviewed JSONL export.
- More than two simultaneous model score artifacts.
