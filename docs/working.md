# Working - DINOv3 Classifier Skill

## Changelog

### 2026-08-04 - Audited mining loop reproduced from unlabeled data

- Sealed the legacy 444-image ground-truth manifest until final external evaluation.
- Re-audited all 295 seed labels with GPT-5.6 SOL-class vision: 6 positive, 289 negative.
- Added class-balanced probe training and scored all 121,467 cached embeddings.
- Round 1 strong visual audit: 180 positive, 12 negative from 192 active candidates.
- Round 2 strong visual audit: 154 positive, 38 negative from 192 candidates; one uncertain image was resolved by independent second review.
- Produced an independent pre-confirmation dataset of 679 images: 340 positive, 339 negative.
- Pre-confirmation date-isolated validation: AP 0.9967. Validation-only maximum-F1 threshold: 0.888214.
- Pre-confirmation frozen external 444 evaluation: AP 0.9920, precision 1.0000, recall 0.9500, F1 0.9744 at the untouched validation threshold.
- Round 3 convergence audit: top-positive 40/64 positive, boundary 2/64 positive, low-negative 0/32 positive.
- Merged the confirmation round through the new coverage-checked CLI: 839 images, 382 positive / 457 negative.
- Final date split: 655 train / 184 validation. Validation AP 0.9767; validation-only threshold 0.4466304779; precision 0.9143; recall 0.9697.
- Frozen external 444 evaluation after Round 3: AP 0.9970; precision 1.0000; recall 0.9700; F1 0.9848 at the untouched validation threshold.
- Exported the final combined backbone/probe ONNX and verified ONNX Runtime probabilities on audited validation images: open 0.9870, closed 0.0133.
- Added `python -m dinov3_classifier` support.
- Added blind contact sheets, stable audit IDs and sidecars, audit coverage validation, audit merging, cached-embedding training, balanced loss, full-universe scoring, acquisition-stratified active sampling, split filtering, and validation-only threshold derivation.
- Expanded tests from 10 to 46 unit/workflow tests, including idempotent owner overrides, artifact-bound sign-off gates, exact cohort validation, static workbench generation, and HTTP allowlisting.
- Made data contracts fail closed: cache paths must match exactly, manifests cannot silently drop images, active score paths must align, audit coverage is mandatory, and date splits/threshold selection reject empty or single-class validation.
- Added image-size provenance to embedding caches and probe checkpoints; ONNX export now rejects resolution mismatches, and sweep writes a machine-readable winner.
- Corrected provenance: the sealed 444 reference was also GPT-mined and visually audited, not human-curated. Its role was external comparison, not infallible ground truth.
- Added a mini computer vision workbench: responsive dataset-boundary and model-disagreement HTML, optimized assets, repeatable audit overlays, machine-readable case queues, and an HTTP allowlist.
- Full-universe artifact comparison found 33 different predicted labels at deployment thresholds; all 33 received independent visual review.
- In that disagreement slice, the reference-444 model matched the independent visual pass on 18 cases and the mined-839 model on 15. At each model's deployed threshold, the dataset boundary page found 20/20 agreement for the sealed 444 labels and 15/20 for the independent 839 boundary review; these are visual-review outcomes, not human ground truth.
- Owner calibration established the business rule that any visible opening, including slightly open, half open, opening, or nearly closed, is `yes` because it remains a household security risk.
- The owner reviewed 20 mined boundary cases and produced 12 label changes: 11 `no -> yes` and 1 `yes -> no`. `apply-overrides` now preserves append-only history, rejects source/output aliasing, and binds its new manifest to an explicit owner sign-off content ID.
- Deterministic seed-42, calibration-sign-off-bound retraining: validation AP 0.9731, threshold 0.3895591199, precision 0.9236, recall 0.9779, F1 0.9500. This supersedes the earlier unbound corrected checkpoints.
- Frozen 444 external evaluation reached AP 0.9984, precision 1.0000, recall 0.9700, and F1 0.9848 at the untouched validation threshold.
- Full-universe comparison after deterministic retraining found 35 prediction disagreements. All 35 are a fresh pending review cohort; prior audit verdicts were deliberately not transferred by proximity or rank.
- `preview-overrides` removes calibration-signing circularity by computing the corrected semantic digest before sign-off. Training rejects partial signatures. Score artifacts carry classifier/universe hashes; complete workbench queues carry a comparison identity and total disagreement count. Deployment requires a second sign-off bound to the exact classifier and completed, untruncated owner-review cohort.
- A provisional ONNX was smoke-tested before the stricter final-cohort gate was added, but it is not the current deterministic classifier and must not be treated as final. Current export is intentionally blocked until the 35 new disagreements receive explicit owner review.

### 2026-08-04 - Initial implementation

- Scaffolded the public skill, CLI, package, tests, and documentation.
- Embedded 121,467 garage frames at 224x126 in about four minutes on MPS.
- Ran local LM Studio labeling and found 23 false positives among 29 proposed positives.
- Exported a combined DINOv3 backbone and probe to ONNX and verified ONNX Runtime predictions.
- The first validation incorrectly fell back to the pre-existing 444 labels for training. That result did not prove the mining loop and has now been superseded by the independent run above.

## Validated Best Practices

### Visual audit is a capability boundary

- Local VLM output is a proposal, not a label. Repeating a model with a systematic visual error does not create convergence.
- Final visual audit requires GPT-5.6 SOL or an equivalently strong vision model. Weaker or non-visual models may implement and orchestrate the workflow but must delegate label judgment.
- Audit must be blind. Showing proposed labels or score colors anchors the reviewer to the model's errors.
- Every contact-sheet cell needs a stable ID and sidecar path mapping. Ambiguous thumbnails must be checked in the original image; unresolved cases need independent second review.
- Strong vision still cannot define product policy. The workflow must ask the owner to calibrate corner-case semantics and inspect failure cases before declaring completion.

### Mining needs three acquisition strata

- `top_positive` efficiently harvests rare positives after a seed probe exists.
- `boundary` finds the mistakes that improve the decision surface.
- `low_negative` is required to estimate hidden false negatives and justify stopping. Auditing only high scores measures precision but says little about recall.
- Diversity selection inside each stratum avoids spending audit calls on adjacent video frames.
- Rare-positive seed probes need balanced loss. With only 6 positives and 289 negatives, unweighted BCE can collapse toward all-negative predictions.

### Evaluation needs a reference firewall

- A legacy labeled set is not a convenient source of seeds. It must remain unread until model weights and validation threshold are frozen.
- Train/validation must be isolated by date, session, location, or another leakage-resistant group. Random frame splits are invalid for video.
- Thresholds come from validation predictions, not the external reference and not a hardcoded 0.5.
- Retraining on all labels changes score calibration. Do not reuse a threshold derived from a different fitted probe without a reserved calibration set.

### DINOv3 and deployment

- Preserve source aspect ratio. DINOv3 RoPE supports arbitrary shapes; 224x126 substantially outperformed forced-square inputs for the 16:9 garage view.
- Higher resolution is not automatically better for a small linear-probe dataset. Use a resolution sweep.
- Cache the full embedding universe once. Training, scoring, and repeated active sampling should not rerun the backbone.
- The combined ONNX backbone and probe loaded successfully in ONNX Runtime with input shape `(batch, 3, 126, 224)`.

## Remaining Gaps

- No augmentation or multi-crop feature averaging support.
- No single `iterate` orchestrator. The individual commands now cover the loop reproducibly, but an agent still sequences visual-audit rounds.
- No end-to-end fixture test that runs a miniature embed-to-export pipeline with a real backbone; current tests cover workflow data contracts without downloading model weights.
- Resolution sweep and frame extraction exist but have not been rerun end-to-end in this public repository.
- ONNX export still emits a PyTorch dynamo `dynamic_axes` deprecation warning.
- The final ONNX has not yet replaced the private production garage classifier; production rollout remains a separate change.

## Pitfalls

| Pitfall | Consequence | Prevention |
|---|---|---|
| Weak or non-visual final auditor | Mining silently fails and falls back to legacy labels | Require GPT-5.6 SOL or equivalent for audit |
| Visible proposed labels during audit | Reviewer repeats model bias | Use `contact-sheet --blind` |
| Missing audit IDs or sidecars | Corrections cannot be mapped reliably | Validate exact coverage with `merge-audits --expected` |
| Unweighted seed training | Rare positives disappear | Use `train --balanced` |
| No low-negative audit | Recall is unknown despite strong AP | Reserve 20% of active batches for `low_negative` |
| Random frame split | Temporal duplicates inflate metrics | Split by date/session/location |
| Reference used during mining | Reproduction claim becomes invalid | Seal reference until model and threshold are frozen |
| Hardcoded threshold 0.5 | Deployment operating point is arbitrary | Derive threshold on validation only |
| Square resize | Aspect distortion and lower AP | Preserve aspect ratio, e.g. `224x126` |
| LM Studio reasoning consumes output tokens | Empty label response | Use at least 512 tokens and resumable incremental writes |
