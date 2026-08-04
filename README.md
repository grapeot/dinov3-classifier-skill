# DINOv3 Classifier Skill

A skill for building lightweight vision classifiers from unlabeled data using a local LLM for labeling and DINOv3 frozen features for classification.

## What it does

Given a pile of images (or video frames) and a natural-language detection goal ("is the garage door open", "is there a cat on the couch"), this skill guides an AI agent through:

1. **Setup** — register on HuggingFace, accept the DINOv3 License, get an access token, install LM Studio, download a local vision LLM
2. **Mining** — use the local LLM to label a random subset, generate contact sheets for human/agent audit, correct mislabels, iterate 2-3 rounds until a balanced dataset of a few hundred images is reached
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
python -m dinov3_classifier contact-sheet --labels ./data/labels.jsonl --output ./data/contact_sheets/

# Extract DINOv3 CLS tokens
python -m dinov3_classifier extract --manifest ./data/manifest.jsonl --model ./models/dinov3-vits16

# Train linear probe
python -m dinov3_classifier train --features ./data/features.npz --output ./models/classifier.pt

# Evaluate and draw PR curves
python -m dinov3_classifier evaluate --model ./models/classifier.pt --features ./data/val_features.npz

# Resolution sweep
python -m dinov3_classifier sweep --manifest ./data/manifest.jsonl --resolutions 224x126,384x210,480x270

# Export combined ONNX (backbone + classifier)
python -m dinov3_classifier export --backbone ./models/dinov3-vits16 --classifier ./models/classifier.pt --output ./models/deployable.onnx
```

## License

MIT. See [LICENSE](LICENSE).