"""DINOv3 CLS token feature extraction with frozen backbone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class DINOv3FeatureExtractor:
    """Extract CLS tokens from a frozen DINOv3 ViT backbone.

    Supports arbitrary input resolutions via RoPE positional encoding.
    Always preserves aspect ratio when image_size is a (H, W) tuple.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        image_size: int | tuple[int, int] | None = None,
    ):
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.model = AutoModel.from_pretrained(str(model_path))
        if image_size is not None:
            if isinstance(image_size, int):
                size = {"height": image_size, "width": image_size}
            else:
                size = {"height": image_size[0], "width": image_size[1]}
            self.processor = AutoImageProcessor.from_pretrained(
                str(model_path), size=size, default_to_square=False
            )
        else:
            self.processor = AutoImageProcessor.from_pretrained(str(model_path))
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def extract(self, image_path: str | Path) -> np.ndarray:
        """Extract CLS token from a single image. Returns shape (hidden_dim,)."""
        img = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        outputs = self.model(pixel_values=pixel_values)
        cls_token = outputs.last_hidden_state[:, 0, :]
        return cls_token.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def extract_batch(self, image_paths: list[str | Path]) -> np.ndarray:
        """Extract CLS tokens from a batch of images. Returns shape (N, hidden_dim)."""
        images = [Image.open(p).convert("RGB") for p in image_paths]
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        outputs = self.model(pixel_values=pixel_values)
        cls_tokens = outputs.last_hidden_state[:, 0, :]
        return cls_tokens.cpu().numpy()

    def extract_manifest(
        self,
        records: list[dict],
        cache_path: str | Path | None = None,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract CLS tokens for all records in a manifest.

        Returns (features, valid_indices) where valid_indices maps features back
        to manifest rows (skipping rows with missing images).
        """
        if cache_path is not None:
            cache_path = Path(cache_path)
            if cache_path.exists():
                data = np.load(cache_path)
                return data["features"], data["indices"]

        all_features = []
        valid_indices = []
        batch_paths = []
        batch_indices = []

        for i, record in enumerate(records):
            img_path = record.get("image", "")
            if not img_path:
                continue
            batch_paths.append(img_path)
            batch_indices.append(i)
            if len(batch_paths) == batch_size:
                feats = self.extract_batch(batch_paths)
                all_features.append(feats)
                valid_indices.extend(batch_indices)
                batch_paths = []
                batch_indices = []

        if batch_paths:
            feats = self.extract_batch(batch_paths)
            all_features.append(feats)
            valid_indices.extend(batch_indices)

        features = np.concatenate(all_features, axis=0)
        indices = np.array(valid_indices)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, features=features, indices=indices)

        return features, indices
