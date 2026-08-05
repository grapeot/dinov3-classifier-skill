"""ONNX export: merge frozen DINOv3 backbone + linear probe into a single graph."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .training import LinearProbe


class CombinedModel(nn.Module):
    """Wraps DINOv3 backbone + linear probe into a single nn.Module for ONNX export."""

    def __init__(self, backbone, probe: LinearProbe, image_height: int, image_width: int):
        super().__init__()
        self.backbone = backbone
        self.probe = probe
        self.image_height = image_height
        self.image_width = image_width

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=pixel_values)
        cls_token = outputs.last_hidden_state[:, 0, :]
        logits = self.probe(cls_token)
        return torch.stack(logits, dim=1) if len(logits) > 1 else logits[0].unsqueeze(1)


def export_onnx(
    backbone,
    probe: LinearProbe,
    image_size: tuple[int, int],
    output_path: str | Path,
    opset: int = 18,
) -> Path:
    """Export a combined DINOv3 + linear probe model to a single ONNX file.

    Args:
        backbone: HuggingFace DINOv3 model (already loaded).
        probe: Trained LinearProbe.
        image_size: (height, width) of the input.
        output_path: Where to save the ONNX file.
    """
    h, w = image_size
    combined = CombinedModel(backbone, probe, h, w)
    combined.eval()

    dummy_input = torch.randn(1, 3, h, w)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        combined,
        dummy_input,
        str(output_path),
        opset_version=opset,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
    )

    return output_path


def export_deploy_prompt(
    output_path: str | Path,
    onnx_path: str,
    image_size: tuple[int, int],
    labels: list[str],
    num_heads: int = 1,
    threshold: float = 0.5,
    description: str = "Custom vision classifier built with DINOv3 + linear probe.",
) -> Path:
    """Generate a deployment prompt file for downstream AI agents.

    The prompt tells a downstream agent how to load, preprocess, and run the ONNX model.
    """
    h, w = image_size
    labels_str = ", ".join(labels)
    if num_heads == 1:
        output_description = f"- Tensor shape: (batch, 1)\n- Apply sigmoid to the logit. Labels: negative=`{labels[0]}`, positive=`{labels[1]}`."
    else:
        output_description = f"- Tensor shape: (batch, {num_heads})\n- Apply sigmoid independently to each head. Head labels (index order): [{labels_str}]."
    content = f"""# Deployment Prompt — DINOv3 Vision Classifier

## Model

{description}

## Files

- ONNX model: `{onnx_path}`
- This prompt file

## Input

- Image preprocessed to {w}x{h} (width x height), RGB, normalized with ImageNet mean/std:
  - mean = [0.485, 0.456, 0.406]
  - std = [0.229, 0.224, 0.225]
- Tensor shape: (1, 3, {h}, {w}), dtype float32

## Output

{output_description}

## Threshold

- Confidence threshold: {threshold:.9g}
- Predictions above this threshold are considered positive.
- For binary single-head: prediction = 1 (positive) if sigmoid(logit) >= {threshold:.9g}

## Usage

```python
import onnxruntime as ort
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor

session = ort.InferenceSession("{onnx_path}")
processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov3-vits16-pretrain-lvd1689m",
    size={{"height": {h}, "width": {w}}},
    default_to_square=False,
)

img = Image.open("input.jpg").convert("RGB")
inputs = processor(images=img, return_tensors="np")
logits = session.run(None, {{"pixel_values": inputs["pixel_values"]}})[0]
probabilities = 1 / (1 + np.exp(-logits))  # sigmoid
prediction = probabilities >= {threshold:.9g}
```

## Important

- This is a fast pre-filter, not a replacement for human judgment on safety-critical decisions.
- The model was trained on a small dataset and may have blind spots.
- For edge cases or low-confidence predictions, fall back to a vision LLM or human review.
"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path
