# Case Study - Garage Door State

## Purpose

This private-data case study validates the workflow on a rare-positive video classification task. It provides empirical evidence supporting technical design choices, rather than offering a reusable threshold, resolution setting, label policy, or universal accuracy claim.

## Task And Data

The source universe comprised 121,467 garage-camera frames. The active mining run constructed a new 839-image dataset without accessing a pre-existing 444-image reference manifest. Both datasets were originally mined using vision models and visually audited. The 444-image set was sealed to maintain experimental isolation, not treated as an infallible ground truth.

The task owner subsequently clarified the underlying business rule: any visible continuous opening constituted a positive example, including slightly open, transitioning, or nearly closed states. Only a completely closed door qualified as negative.

## Mining Run

- A diverse 295-image seed audit yielded only 6 positive examples.
- Class-balanced seed probe training enabled active acquisition, preventing probe collapse into predicting all negatives.
- Round 1 added 180 positives and 12 negatives from 192 audited active candidates.
- Round 2 added 154 positives and 38 negatives from 192 audited candidates; one uncertain frame was resolved through an independent second review.
- The pre-confirmation dataset totaled 679 images, divided almost equally by class label.
- The confirmation active batch identified 40 positives among 64 likely positive candidates, 2 positives among 64 boundary cases, and 0 positives among 32 diversified low-negative checks.
- The resulting independent audited manifest contained 839 images prior to task-owner corrections.

The train/validation split was partitioned by capture date: 655 training images and 184 validation images.

## Initial Frozen Result

Before task-owner semantic corrections, the independent classifier achieved a validation AP of 0.9767. Its validation-only maximum-F1 threshold was 0.4466304779. Evaluated at that frozen threshold, the sealed 444-image reference set yielded AP 0.9970, precision 1.0000, recall 0.9700, and F1 0.9848.

These results superseded an earlier invalid trial that had mistakenly referenced legacy labels during training.

## Owner Calibration

The task owner reviewed 20 mined boundary cases, producing 12 explicit label corrections: 11 changed from negative to positive, and 1 changed from positive to negative. Corrected labels were recorded as explicit overrides rather than modifying the source manifest in place.

Deterministic seed-42 retraining on the calibration-sign-off-bound manifest yielded:

- Validation AP: 0.9731
- Validation operating threshold: 0.3895591199
- Precision: 0.9236
- Recall: 0.9779
- F1 score: 0.9500

Evaluated at the untouched validation threshold, the sealed external comparison produced AP 0.9984, precision 1.0000, recall 0.9700, and F1 0.9848.

The slight decrease in validation AP did not invalidate the owner's corrections. AP measures ranking consistency against label assignments; it does not dictate domain security policy.

## Current Gate

Deterministic retraining surfaced 35 new full-universe prediction disagreements between models. These 35 items represent a new cohort requiring task-owner review and cannot inherit verdicts from the earlier checkpoint. The deployment gate blocks final model export until all 35 cases undergo explicit owner review and receive a matching deployment sign-off.

A provisional ONNX model exported from an earlier corrected checkpoint passed an ONNX Runtime smoke test, but it is not the current deterministic classifier and must not be treated as the final deployable artifact.

## Lessons

- Blind visual auditing proved far more critical than repeatedly running a weak proposal model.
- Class-balanced seed probe training was essential for active learning on rare positive classes.
- Positive, boundary, and low-negative acquisition strata fulfilled distinct structural roles.
- Maintaining a sealed reference set preserved the validity of the mining results.
- Capable vision models could identify visual features, but could not define the owner's domain security policy.
- Retraining invalidated the previous boundary cohort, requiring a fresh review gate.

## Unified Handoff

After the independent mining and owner-calibration experiments, the two garage label sets were merged into one retained training set:

- 1241 unique images
- 456 positive / 785 negative
- date-safe split: 961 train / 280 validation
- 4 overlap conflicts resolved by preferring the owner-corrected-839 label

The resulting production candidate was trained at 224x126 with balanced loss and seed 42:

- validation AP 0.9765
- threshold 0.2917941213
- precision 0.9298
- recall 0.9755
- F1 0.9521

This unified set is now the only garage training track. Temporary mining intermediates were removed, while continuous accumulation remains in a private incoming queue.

## Privacy

Source video files, extracted frames, labels, embeddings, review queues, model checkpoints, workbench assets, and ONNX models remain inside gitignored local directories. This document presents aggregate counts and summary evaluation metrics only.
