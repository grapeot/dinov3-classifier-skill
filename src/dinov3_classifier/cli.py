"""CLI entry point for the DINOv3 classifier skill."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_image_size(s: str) -> int | tuple[int, int]:
    """Parse '224' (square) or '224x126' (WxH) into the appropriate format."""
    if "x" in s.lower():
        w, h = s.lower().split("x")
        return (int(h), int(w))
    return int(s)


def cmd_label(args):
    from .labeling import label_subset
    label_subset(
        data_dir=args.data_dir,
        query=args.query,
        count=args.count,
        output=args.output,
        base_url=args.base_url,
        model=args.model,
        seed=args.seed,
    )
    return 0


def cmd_contact_sheet(args):
    from .labeling import load_labels
    from .contact_sheet import make_contact_sheet
    labels = load_labels(args.labels)
    pages = make_contact_sheet(labels, args.output, grid_cols=args.cols, grid_rows=args.rows)
    print(f"Generated {len(pages)} contact sheet pages in {args.output}")
    return 0


def cmd_extract(args):
    from .data import load_manifest
    from .feature_extraction import DINOv3FeatureExtractor
    records = load_manifest(args.manifest)
    image_size = parse_image_size(args.image_size) if args.image_size else None
    extractor = DINOv3FeatureExtractor(args.model, device=args.device, image_size=image_size)
    features, indices = extractor.extract_manifest(records, cache_path=args.output)
    print(f"Extracted {features.shape[0]} features, dim={features.shape[1]}")
    return 0


def cmd_train(args):
    from .training import train_torch_probe, LinearProbe
    data = np.load(args.features)
    features = data["features"]
    indices = data["indices"]
    from .data import load_manifest
    records = load_manifest(args.manifest)
    valid_records = [records[i] for i in indices]

    if args.dual_head:
        labels_black = np.array([1 if r.get("label_black") == "yes" else 0 for r in valid_records])
        labels_white = np.array([1 if r.get("label_white") == "yes" else 0 for r in valid_records])
        probe = train_torch_probe(features, [labels_black, labels_white], in_dim=features.shape[1])
    else:
        labels = np.array([1 if r.get("label") == "yes" else 0 for r in valid_records])
        probe = train_torch_probe(features, labels, in_dim=features.shape[1])

    probe.save(args.output)
    print(f"Trained {'dual-head' if args.dual_head else 'single-head'} probe, saved to {args.output}")
    return 0


def cmd_evaluate(args):
    from .training import LinearProbe, evaluate_proba
    from .data import load_manifest

    probe = LinearProbe.load(args.model)
    data = np.load(args.features)
    features = data["features"]
    indices = data["indices"]
    records = load_manifest(args.manifest)
    valid_records = [records[i] for i in indices]

    import torch
    x = torch.from_numpy(features).float()
    with torch.no_grad():
        logits_list = probe(x)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(logits_list) == 1:
        y_proba = torch.sigmoid(logits_list[0]).numpy()
        y_true = np.array([1 if r.get("label") == "yes" else 0 for r in valid_records])
        result = evaluate_proba(y_true, y_proba)
        _plot_pr({"single": result}, output_dir)
        print(f"Single-head AP: {result['ap']:.4f}")
    else:
        results = {}
        for i, name in enumerate(["black", "white"]):
            y_proba = torch.sigmoid(logits_list[i]).numpy()
            y_true = np.array([1 if r.get(f"label_{name}") == "yes" else 0 for r in valid_records])
            results[f"dual_{name}"] = evaluate_proba(y_true, y_proba)
            print(f"Dual {name} AP: {results[f'dual_{name}']['ap']:.4f}")
        _plot_pr(results, output_dir)

    summary = {k: {"ap": v["ap"]} for k, v in (results if len(logits_list) > 1 else {"single": result}).items()}
    with open(output_dir / "evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return 0


def _plot_pr(results: dict, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"single": "blue", "dual_black": "orange", "dual_white": "green"}
    for key, res in results.items():
        ax.plot(res["recall"], res["precision"], color=colors.get(key, "gray"),
                label=f"{key} AP={res['ap']:.4f}", linewidth=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR Curves (DINOv3 ViT-S/16 CLS token + linear probe)")
    ax.legend()
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / "pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def cmd_sweep(args):
    from .data import load_manifest, save_manifest
    from .feature_extraction import DINOv3FeatureExtractor
    from .training import train_torch_probe, evaluate_proba
    import torch

    records = load_manifest(args.manifest)
    train_records = [r for r in records if r.get("split") == "train"]
    val_records = [r for r in records if r.get("split") == "validation"]

    resolutions = args.resolutions.split(",")
    results = {}

    for res_str in resolutions:
        image_size = parse_image_size(res_str)
        print(f"\n=== Resolution: {res_str} ===")
        extractor = DINOv3FeatureExtractor(args.model, device=args.device, image_size=image_size)
        train_feats, train_idx = extractor.extract_manifest(train_records)
        val_feats, val_idx = extractor.extract_manifest(val_records)
        train_valid = [train_records[i] for i in train_idx]
        val_valid = [val_records[i] for i in val_idx]

        y_train = np.array([1 if r.get("label") == "yes" else 0 for r in train_valid])
        y_val = np.array([1 if r.get("label") == "yes" else 0 for r in val_valid])

        probe = train_torch_probe(train_feats, y_train, in_dim=train_feats.shape[1])
        x_val = torch.from_numpy(val_feats).float()
        with torch.no_grad():
            logits = probe(x_val)[0]
        y_proba = torch.sigmoid(logits).numpy()
        result = evaluate_proba(y_val, y_proba)
        results[res_str] = result["ap"]
        print(f"  AP: {result['ap']:.4f}")

    print("\n=== Sweep Results ===")
    for res, ap in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {res}: AP={ap:.4f}")
    best = max(results, key=results.get)
    print(f"\nBest resolution: {best} (AP={results[best]:.4f})")
    return 0


def cmd_export(args):
    from transformers import AutoModel
    from .training import LinearProbe
    from .export import export_onnx, export_deploy_prompt

    backbone = AutoModel.from_pretrained(args.backbone)
    probe = LinearProbe.load(args.classifier)
    image_size = parse_image_size(args.image_size)

    onnx_path = export_onnx(backbone, probe, image_size, args.output)
    print(f"Exported ONNX to {onnx_path}")

    if args.export_prompt:
        labels = args.labels.split(",") if args.labels else ["closed", "open"]
        prompt_path = export_deploy_prompt(
            output_path=Path(args.output).with_suffix(".md"),
            onnx_path=str(onnx_path),
            image_size=image_size,
            labels=labels,
            threshold=args.threshold,
        )
        print(f"Exported deployment prompt to {prompt_path}")
    return 0


def cmd_download(args):
    import subprocess
    cmd = ["hf", "download", args.model_id, "--local-dir", args.output]
    subprocess.run(cmd, check=True)
    print(f"Downloaded {args.model_id} to {args.output}")
    return 0


def cmd_split(args):
    from .data import load_manifest, save_manifest
    records = load_manifest(args.manifest)
    splits = split_by_strata_pub(records, args.strata)
    save_manifest(records, args.output)
    print(f"Split: train={len(splits['train'])}, validation={len(splits['validation'])}")
    return 0


def split_by_strata_pub(records, strata_key):
    from .data import split_by_strata
    return split_by_strata(records, strata_key)


def main():
    parser = argparse.ArgumentParser(prog="dinov3-classifier", description="Build lightweight vision classifiers from unlabeled data")
    sub = parser.add_subparsers(dest="command", required=True)

    p_label = sub.add_parser("label", help="Label a subset of images using LM Studio")
    p_label.add_argument("--data-dir", required=True)
    p_label.add_argument("--query", required=True)
    p_label.add_argument("--count", type=int, default=100)
    p_label.add_argument("--output", default=None)
    p_label.add_argument("--base-url", default="http://localhost:1234/v1")
    p_label.add_argument("--model", default="qwen/qwen3-vl-35b")
    p_label.add_argument("--seed", type=int, default=42)
    p_label.set_defaults(func=cmd_label)

    p_cs = sub.add_parser("contact-sheet", help="Generate contact sheets for label auditing")
    p_cs.add_argument("--labels", required=True)
    p_cs.add_argument("--output", required=True)
    p_cs.add_argument("--cols", type=int, default=8)
    p_cs.add_argument("--rows", type=int, default=6)
    p_cs.set_defaults(func=cmd_contact_sheet)

    p_ext = sub.add_parser("extract", help="Extract DINOv3 CLS tokens")
    p_ext.add_argument("--manifest", required=True)
    p_ext.add_argument("--model", required=True)
    p_ext.add_argument("--image-size", default=None, help="e.g. 224 or 224x126")
    p_ext.add_argument("--device", default="mps")
    p_ext.add_argument("--output", default=None)
    p_ext.set_defaults(func=cmd_extract)

    p_tr = sub.add_parser("train", help="Train linear probe")
    p_tr.add_argument("--features", required=True)
    p_tr.add_argument("--manifest", required=True)
    p_tr.add_argument("--output", required=True)
    p_tr.add_argument("--dual-head", action="store_true")
    p_tr.set_defaults(func=cmd_train)

    p_ev = sub.add_parser("evaluate", help="Evaluate and draw PR curves")
    p_ev.add_argument("--model", required=True)
    p_ev.add_argument("--features", required=True)
    p_ev.add_argument("--manifest", required=True)
    p_ev.add_argument("--output", default="models/evaluation")
    p_ev.set_defaults(func=cmd_evaluate)

    p_sw = sub.add_parser("sweep", help="Resolution sweep")
    p_sw.add_argument("--manifest", required=True)
    p_sw.add_argument("--model", required=True)
    p_sw.add_argument("--resolutions", default="224x126,384x210,480x270")
    p_sw.add_argument("--device", default="mps")
    p_sw.set_defaults(func=cmd_sweep)

    p_ex = sub.add_parser("export", help="Export combined ONNX + deployment prompt")
    p_ex.add_argument("--backbone", required=True)
    p_ex.add_argument("--classifier", required=True)
    p_ex.add_argument("--image-size", required=True)
    p_ex.add_argument("--output", required=True)
    p_ex.add_argument("--labels", default=None)
    p_ex.add_argument("--threshold", type=float, default=0.5)
    p_ex.add_argument("--export-prompt", action="store_true")
    p_ex.set_defaults(func=cmd_export)

    p_dl = sub.add_parser("download", help="Download DINOv3 weights from HuggingFace")
    p_dl.add_argument("--model-id", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p_dl.add_argument("--output", required=True)
    p_dl.set_defaults(func=cmd_download)

    p_sp = sub.add_parser("split", help="Split manifest into train/validation by strata")
    p_sp.add_argument("--manifest", required=True)
    p_sp.add_argument("--strata", default="date")
    p_sp.add_argument("--output", required=True)
    p_sp.set_defaults(func=cmd_split)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())