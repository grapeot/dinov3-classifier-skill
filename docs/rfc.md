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

## Boundaries

- No backbone fine-tuning.
- No NPU-specific conversion (RKNN, etc.).
- No real-time video inference (batch/frame-by-frame only).
- The classifier is a fast pre-filter, not a safety-critical decision-maker.

## Future Extensions

- Augmentation: multi-pass Inception-crop feature extraction (average CLS tokens across augmented passes).
- ConvNeXt distilled variant for NPU-friendly deployment.
- Active learning: score incoming data, flag low-confidence samples for re-labeling.