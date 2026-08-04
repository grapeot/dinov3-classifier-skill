# DINOv3 Classifier Skill

## Metadata

- **Type**: Workflow
- **Use case**: A builder has a pile of unlabeled images (or video frames) and a detection goal, and wants to compress a slow LLM-based visual check into a lightweight classifier deployable on edge devices.
- **Output**: A single ONNX module (frozen DINOv3 backbone + linear probe) + a prompt file describing how to use it.

## Goal

Turn "I have images and a question" into "I have a 22M-parameter classifier that answers that question in milliseconds."

## Acceptance Criteria

1. A balanced dataset of a few hundred images with human-audited labels, split into train/validation by a strata that prevents leakage (date, session, or location).
2. A linear probe trained on DINOv3 CLS tokens, with PR curves for single-head (binary) and dual-head (per-class) configurations.
3. Resolution sweep completed; the best-resolution model is the one shipped.
4. A single ONNX file combining the frozen DINOv3 backbone and the trained linear probe, runnable on CPU with ONNX Runtime.
5. A `deploy_prompt.md` file that tells a downstream agent how to load and run the ONNX, what input preprocessing to apply, and what the output means.
6. All CLI steps reproducible from the skill's commands; no manual one-off scripts.

## Available Resources

- **DINOv3 weights**: `facebook/dinov3-vits16-pretrain-lvd1689m` on HuggingFace (gated, requires license acceptance). ViT-S/16, ~22M params, 384-dim CLS token.
- **Local LLM**: LM Studio with a vision-capable model (e.g., Qwen 3 VL). Used only for labeling, never for inference.
- **CLI**: `dinov3-classifier` with subcommands: `label`, `contact-sheet`, `extract`, `train`, `evaluate`, `sweep`, `export`.
- **Python package**: `src/dinov3_classifier/` — feature extraction, training, evaluation, labeling, contact sheet, export.

## Boundaries

- This skill does **not** fine-tune the DINOv3 backbone. The backbone is always frozen.
- This skill does **not** handle NPU-specific conversion (RKNN, etc.). ONNX export is CPU-targeted. NPU deployment is a separate concern.
- This skill does **not** replace the LLM for safety-critical decisions. The classifier is a fast pre-filter; the LLM or a human should handle edge cases.
- Private data (videos, images, labels) must stay in `data/` (gitignored). Never commit it.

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

The goal is to produce a balanced, audited dataset of a few hundred images with correct labels.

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

### Label the selected subset

```bash
dinov3-classifier label \
  --sample-file ./data/sample_round1.jsonl \
  --query "is any garage door open?" \
  --output ./data/labels_round1.jsonl \
  --model qwen/qwen3.5-35b-a3b
```

The CLI writes incrementally (flush after each image) and supports resume — if interrupted, re-run the same command to continue from where it stopped.

```bash
dinov3-classifier contact-sheet \
  --labels ./data/labels_round1.jsonl \
  --output ./data/contact_sheets/ \
  --grid 8x6
```

The agent (if it has vision capability) should review each contact sheet and flag mislabeled images. If the agent lacks vision, it should call a vision-capable supervisor agent to audit. Flagged images are corrected and written to an override file.

### Train initial classifier and score full dataset

```bash
dinov3-classifier extract \
  --manifest ./data/labels_round1.jsonl \
  --model ./models/dinov3-vits16 \
  --output ./data/features_round1.npz

dinov3-classifier train \
  --features ./data/features_round1.npz \
  --output ./models/classifier_round1.pt

dinov3-classifier score \
  --model ./models/classifier_round1.pt \
  --data-dir ./data/raw \
  --model-backbone ./models/dinov3-vits16 \
  --output ./data/scores_round1.jsonl
```

### Iterate

Use the scores to find high-confidence positives and hard negatives. Add them to the training set. Re-label, re-audit, re-train. 2-3 rounds is typically sufficient. The acceptance criterion is a roughly balanced dataset (not necessarily perfectly balanced) of a few hundred images.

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
  --resolutions 224x126,384x210,480x270
```

This runs the full extract → train → evaluate pipeline at each resolution and reports AP. The best resolution is selected automatically.

**Key insight**: DINOv3 uses RoPE positional encoding and supports arbitrary input shapes. Do **not** force square resizing — preserve the original aspect ratio. For global/obvious classification tasks, lower resolution works better. For small-target detection, higher resolution may help. Let the sweep decide.

### Final training

```bash
dinov3-classifier extract \
  --manifest ./data/manifest_split.jsonl \
  --model ./models/dinov3-vits16 \
  --image-size 224x126 \
  --output ./data/features_final.npz

dinov3-classifier train \
  --features ./data/features_final.npz \
  --output ./models/classifier_final.pt \
  --dual-head

dinov3-classifier evaluate \
  --model ./models/classifier_final.pt \
  --features ./data/features_final.npz \
  --output ./models/evaluation/
```

Produces three PR curves: single-head (binary), dual-head per-class. AP should be > 0.95 for a well-defined task.

## Phase 3: Deployment

### Export combined ONNX

```bash
dinov3-classifier export \
  --backbone ./models/dinov3-vits16 \
  --classifier ./models/classifier_final.pt \
  --image-size 224x126 \
  --output ./models/deployable.onnx
```

This merges the frozen DINOv3 backbone and the linear probe into a single ONNX graph. The input is a raw image tensor (after resizing to the specified resolution), the output is the classification logits.

### Generate deployment prompt

```bash
dinov3-classifier export-prompt \
  --onnx ./models/deployable.onnx \
  --image-size 224x126 \
  --labels "closed,open" \
  --output ./models/deploy_prompt.md
```

The prompt file tells a downstream agent:
- What the model detects
- Input preprocessing (resize to WxH, normalize with ImageNet mean/std)
- Output format (logits → softmax → threshold)
- Confidence threshold (derived from the PR curve)
- That this is a fast pre-filter, not a replacement for human judgment on safety-critical decisions

## Known Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Square resizing | AP drops significantly when forcing 224x224 on 16:9 images | Use `default_to_square=False` and preserve aspect ratio; 224x126 outperforms 224x224 by a wide margin |
| Higher resolution ≠ better | 384x384 and 512x512 underperform 224x126 on small datasets (< 500 images) | Small datasets can't exploit higher-resolution feature spaces; let the sweep decide |
| Dual-head black-side failure | One class has very low AP despite overall good performance | Usually caused by visual occlusion (e.g., car blocking the door) or too few positive samples; collect more hard positives rather than increasing resolution |
| LM Studio model not loaded | `label` command returns connection errors | Verify `curl http://localhost:1234/v1/models` returns a model; start the LM Studio server before labeling |
| HuggingFace download fails | `hf download` returns 403 | The DINOv3 License approval may still be pending; check email for approval notification |