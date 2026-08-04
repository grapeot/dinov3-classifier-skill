"""Labeling via LM Studio's OpenAI-compatible API."""

from __future__ import annotations

import json
import random
from pathlib import Path

import base64
import io
import requests
from PIL import Image


def encode_image_b64(path: str | Path) -> str:
    """Encode an image as base64 JPEG for the API."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def label_image(
    image_path: str | Path,
    query: str,
    base_url: str = "http://localhost:1234/v1",
    model: str = "qwen/qwen3-vl-35b",
    timeout: int = 120,
) -> dict:
    """Send an image + query to LM Studio and return the label result.

    Returns dict with keys: image, label, raw_response, confidence.
    label is "yes" or "no" based on whether the LLM thinks the condition is true.
    """
    b64 = encode_image_b64(image_path)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                    {
                        "type": "text",
                        "text": f"Look at this image. Answer this question with exactly one word - 'yes' or 'no': {query}\n\nAnswer directly without reasoning. Just say 'yes' or 'no'.",
                    },
                ],
            }
        ],
        "max_tokens": 512,
        "temperature": 0.1,
    }

    resp = requests.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    answer = data["choices"][0]["message"]["content"].strip().lower()
    # Some reasoning models put the actual answer in content after reasoning
    # If content is empty, try to extract from reasoning_content
    if not answer:
        reasoning = data["choices"][0]["message"].get("reasoning_content", "")
        answer = reasoning.strip().lower()
    # Extract first yes/no occurrence
    if "yes" in answer:
        label = "yes"
    elif "no" in answer:
        label = "no"
    else:
        label = "unknown"
    confidence = 1.0 if label in ("yes", "no") else 0.0

    return {
        "image": str(image_path),
        "query": query,
        "label": label,
        "raw_response": answer[:200] if answer else "(empty)",
        "confidence": confidence,
    }


def label_subset(
    data_dir: str | Path | None = None,
    query: str = "",
    count: int = 100,
    output: str | Path | None = None,
    base_url: str = "http://localhost:1234/v1",
    model: str = "qwen/qwen3.5-35b-a3b",
    seed: int = 42,
    sample_file: str | Path | None = None,
) -> list[dict]:
    """Label a subset of images.

    Either sample randomly from data_dir, or use a pre-selected sample file
    (JSONL with 'image' fields, e.g. from `dinov3-classifier sample`).
    Writes JSONL to output if provided. Returns list of label records.
    """
    if sample_file is not None:
        with open(sample_file, encoding="utf-8") as f:
            sample_records = [json.loads(line) for line in f if line.strip()]
        print(f"Loaded {len(sample_records)} images from {sample_file}")
    else:
        data_dir = Path(data_dir)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        all_images = sorted(
            p for p in data_dir.rglob("*") if p.suffix.lower() in extensions and p.is_file()
        )
        if not all_images:
            raise ValueError(f"no images found in {data_dir}")
        rng = random.Random(seed)
        sample_records = [{"image": str(path)} for path in rng.sample(all_images, min(count, len(all_images)))]

    sample = [record["image"] for record in sample_records]

    # Skip already-labeled images if output file exists (resume support)
    already_labeled = set()
    out_file = None
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            with open(output, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        already_labeled.add(json.loads(line)["image"])
        out_file = open(output, "a", encoding="utf-8")

    results = []
    for i, (img_path, sample_record) in enumerate(zip(sample, sample_records)):
        if str(img_path) in already_labeled:
            continue
        try:
            result = label_image(img_path, query, base_url, model)
            result = {**sample_record, **result}
            results.append(result)
            if out_file is not None:
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_file.flush()
            print(f"  [{i+1}/{len(sample)}] {Path(img_path).name}: {result['label']} (conf={result['confidence']:.2f})")
        except Exception as exc:
            print(f"  [{i+1}/{len(sample)}] {Path(img_path).name}: ERROR {exc}")
            result = {**sample_record, "image": str(img_path), "query": query, "label": "error", "raw_response": str(exc), "confidence": 0.0}
            results.append(result)
            if out_file is not None:
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_file.flush()

    if out_file is not None:
        out_file.close()

    return results


def load_labels(path: str | Path) -> list[dict]:
    """Load JSONL labels file."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def apply_overrides(labels: list[dict], overrides_path: str | Path) -> list[dict]:
    """Apply human/agent label corrections from an overrides JSONL file.

    Override format: {"image": "/path/to/img.jpg", "label": "yes"}
    """
    overrides = {}
    if Path(overrides_path).exists():
        for record in load_labels(overrides_path):
            overrides[record["image"]] = record["label"]

    for record in labels:
        if record["image"] in overrides:
            record["label"] = overrides[record["image"]]
            record["label_source"] = "override"

    return labels
