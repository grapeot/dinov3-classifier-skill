# DINOv3 Classifier Skill

A skill for building lightweight vision classifiers from unlabeled data using strong visual audit, active learning, and frozen DINOv3 features.

## What it does

Given a pile of images (or video frames) and a natural-language detection goal ("is the garage door open", "is there a cat on the couch"), this skill guides an AI agent through:

1. **Setup** — register on HuggingFace, accept the DINOv3 License, get an access token, install LM Studio, download a local vision LLM
2. **Mining** — embed the universe, propose seed labels, run blind audit with GPT-5.6 SOL-class vision, then iterate acquisition-stratified active learning until low-negative audits converge
3. **Training** — extract DINOv3 CLS tokens (frozen backbone), train a linear probe, sweep resolutions keeping aspect ratio, produce PR curves
4. **Workbench and owner gate** — inspect dataset boundaries and every full-universe model disagreement, calibrate semantics, retrain, and review the final cohort
5. **Deployment** — export a sign-off-bound ONNX module combining backbone + classifier, with a prompt file for downstream agents

The result is a custom vision classifier that runs 3-4 orders of magnitude cheaper than the LLM it replaces (22M frozen backbone + <1K linear probe vs 35B LLM).

## Installation

This is a Markdown-based skill, not a packaged plugin. To install:

1. Clone this repo.
2. Install Python deps: `uv venv && uv pip install -e '.[dev]'`
3. Point your AI agent (OpenCode, Claude Code, Codex, etc.) at `skills/skill.md`.

The skill file tells the agent everything it needs to know. No special plugin system required.

## CLI

```bash
# Label a subset of images using LM Studio
python -m dinov3_classifier label --data-dir ./data/raw --query "is the garage door open?" --count 100

# Generate contact sheets for audit
python -m dinov3_classifier contact-sheet --labels ./data/labels.jsonl --expected ./data/candidates.jsonl --output ./data/contact_sheets/ --blind

# Merge complete visual audits into a leakage-aware manifest
python -m dinov3_classifier merge-audits --expected ./data/contact_sheets/page_001.jsonl --metadata ./data/candidates.jsonl --inputs ./data/audit_001.jsonl --output ./data/audited.jsonl

# Extract DINOv3 CLS tokens
python -m dinov3_classifier extract --manifest ./data/manifest.jsonl --model ./models/dinov3-vits16

# Train a class-balanced probe from the cached embedding universe
python -m dinov3_classifier train --embeddings ./data/all_embeddings.npz --manifest ./data/audited.jsonl --image-size 224x126 --balanced --output ./models/classifier.pt

# Score the universe and select the next active-learning batch
python -m dinov3_classifier score --classifier ./models/classifier.pt --embeddings ./data/all_embeddings.npz --image-size 224x126 --output ./data/scores.npz
python -m dinov3_classifier sample --embeddings ./data/all_embeddings.npz --method active --scores ./data/scores.npz --exclude-labels ./data/audited.jsonl --count 160 --output ./data/candidates.jsonl

# Evaluate and derive an operating threshold on the validation split
python -m dinov3_classifier evaluate --model ./models/classifier.pt --embeddings ./data/all_embeddings.npz --image-size 224x126 --manifest ./data/split.jsonl --split validation --output ./models/evaluation

# Resolution sweep
python -m dinov3_classifier sweep --manifest ./data/manifest.jsonl --model ./models/dinov3-vits16 --resolutions 224x126,384x210,480x270

# Visualize two datasets' hardest labels
python -m dinov3_classifier visualize-dataset \
  --dataset old=./data/old.jsonl --scores old=./data/old_scores.npz \
  --dataset new=./data/new.jsonl --scores new=./data/new_scores.npz \
  --threshold old=0.5 --threshold new=0.5 \
  --count 20 --output ./data/workbench

# Show every different predicted label between two models
python -m dinov3_classifier visualize-models \
  --model-scores old=./data/old_scores.npz --model-scores new=./data/new_scores.npz \
  --threshold old=0.5 --threshold new=0.5 \
  --labels old=./data/old.jsonl --labels new=./data/new.jsonl \
  --count 0 --output ./data/workbench

# Serve locally; use 0.0.0.0 only when LAN/mobile access is intended
python -m dinov3_classifier serve-workbench --directory ./data/workbench --host 0.0.0.0 --port 8765

# Apply task-owner corrections without mutating the source manifest
python -m dinov3_classifier preview-overrides \
  --manifest ./data/mined.jsonl \
  --overrides ./data/owner_overrides.jsonl

python -m dinov3_classifier apply-overrides \
  --manifest ./data/mined.jsonl \
  --overrides ./data/owner_overrides.jsonl \
  --source owner_business_review \
  --signoff ./data/owner_signoff.json \
  --output ./data/mined_owner_corrected.jsonl

# Train the corrected manifest; its calibration sign-off ID enters probe metadata
python -m dinov3_classifier train \
  --embeddings ./data/all_embeddings.npz \
  --manifest ./data/mined_owner_corrected.jsonl \
  --image-size 224x126 --balanced \
  --signoff ./data/owner_signoff.json \
  --output ./models/classifier_owner_corrected.pt

# After reviewing the final model queue, export with a separate deployment sign-off
python -m dinov3_classifier export \
  --backbone ./models/dinov3-vits16 \
  --classifier ./models/classifier_owner_corrected.pt \
  --image-size 224x126 \
  --review-queue ./data/model_cases_owner_reviewed.jsonl \
  --model-name owner-corrected \
  --signoff ./data/deployment_signoff.json \
  --output ./models/deployable.onnx
```

Use `preview-overrides` to obtain the corrected semantic digest before creating the calibration sign-off. That sign-off must contain `approved: true`, non-empty `reviewer`, `reviewed_at`, and `business_rule`, plus `dataset_sha256`. Its content ID is bound to every corrected row and the trained probe. After retraining, every final review-queue row needs `owner_reviewed: true`. A separate deployment sign-off binds `calibration_signoff_id`, `classifier_sha256`, `review_queue_sha256`, and the workbench `comparison_id`; export rejects incomplete, truncated, stale, or mismatched cohorts.

## License

MIT. See [LICENSE](LICENSE).
