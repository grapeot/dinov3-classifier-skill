# DINOv3 Classifier Skill

A skill for building lightweight vision classifiers from unlabeled data using strong visual audit, active learning, and frozen DINOv3 features.

## What it does

Given a pile of images (or video frames) and a natural-language detection goal ("is the garage door open", "is there a cat on the couch"), this skill guides an AI agent through:

1. **Setup** — register on HuggingFace, accept the DINOv3 License, get an access token, install LM Studio, download a local vision LLM
2. **Mining** — embed the universe, propose seed labels, run blind audit with GPT-5.6 SOL-class vision, then iterate acquisition-stratified active learning until low-negative audits converge
3. **Training** — extract DINOv3 CLS tokens (frozen backbone), train a linear probe, sweep resolutions keeping aspect ratio, produce PR curves
4. **Deployment** — export a single ONNX module combining backbone + classifier, ship with a prompt file for downstream agents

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

# Export combined ONNX (backbone + classifier)
python -m dinov3_classifier export --backbone ./models/dinov3-vits16 --classifier ./models/classifier.pt --image-size 224x126 --output ./models/deployable.onnx
```

## License

MIT. See [LICENSE](LICENSE).
