"""CLI entry point for the DINOv3 classifier skill."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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


def canonical_image_size(size: int | tuple[int, int] | str) -> str:
    """Return a stable WxH string for cache and classifier provenance."""
    parsed = parse_image_size(size) if isinstance(size, str) else size
    if isinstance(parsed, tuple):
        height, width = parsed
        return f"{width}x{height}"
    return f"{parsed}x{parsed}"


def validate_embedding_provenance(probe, embeddings_path: str, declared_size: str | None = None) -> str:
    """Require classifier and embedding cache image-size provenance to agree."""
    cache = np.load(embeddings_path, allow_pickle=True)
    cached_size = str(cache["image_size"].item()) if "image_size" in cache.files else None
    probe_size = probe.metadata.get("image_size")
    declared = canonical_image_size(declared_size) if declared_size else None
    known = {size for size in (cached_size, probe_size, declared) if size}
    if len(known) > 1:
        raise ValueError(f"image-size provenance mismatch: cache={cached_size}, probe={probe_size}, declared={declared}")
    if not cached_size and not declared:
        raise ValueError("legacy embedding caches require --image-size provenance")
    return known.pop()


def load_manifest_features(
    records: list[dict],
    features_path: str | None,
    embeddings_path: str | None,
    split: str | None = None,
):
    """Load extracted features or select manifest rows from a universe embedding cache."""
    source = np.load(embeddings_path or features_path, allow_pickle=True)
    if embeddings_path:
        paths = [str(path) for path in source["paths"]]
        if len(paths) != len(set(paths)):
            raise ValueError("embedding cache contains duplicate image paths")
        path_to_index = {path: i for i, path in enumerate(paths)}
        target_records = [record for record in records if split is None or record.get("split") == split]
        missing = [record["image"] for record in target_records if record["image"] not in path_to_index]
        if missing:
            raise ValueError(f"{len(missing)} manifest images are missing from the embedding cache: {missing[:3]}")
        indices = [path_to_index[record["image"]] for record in target_records]
        return source["features"][indices], target_records

    indices = source["indices"]
    if len(indices) != len(source["features"]) or any(index < 0 or index >= len(records) for index in indices):
        raise ValueError("feature indices do not match the manifest")
    aligned_records = [records[i] for i in indices]
    if split is None:
        return source["features"], aligned_records
    mask = np.array([record.get("split") == split for record in aligned_records])
    return source["features"][mask], [record for record, keep in zip(aligned_records, mask) if keep]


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
        sample_file=args.sample_file,
    )
    return 0


def cmd_contact_sheet(args):
    from .labeling import load_labels
    from .data import validate_image_coverage
    from .contact_sheet import make_contact_sheet
    labels = load_labels(args.labels)
    if args.expected:
        validate_image_coverage(labels, load_labels(args.expected))
    pages = make_contact_sheet(labels, args.output, grid_cols=args.cols, grid_rows=args.rows, blind=args.blind)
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
    from .data import file_sha256, load_manifest, load_owner_signoff, manifest_semantic_sha256
    records = load_manifest(args.manifest)
    features, valid_records = load_manifest_features(records, args.features, args.embeddings, split=args.split)
    seed = getattr(args, "seed", 42)

    if args.dual_head:
        if any(
            record.get("label_black") not in {"yes", "no"}
            or record.get("label_white") not in {"yes", "no"}
            for record in valid_records
        ):
            raise ValueError("dual-head training requires explicit yes/no labels for both heads")
        labels_black = np.array([1 if r.get("label_black") == "yes" else 0 for r in valid_records])
        labels_white = np.array([1 if r.get("label_white") == "yes" else 0 for r in valid_records])
        probe = train_torch_probe(features, [labels_black, labels_white], in_dim=features.shape[1], balanced=args.balanced, seed=seed)
    else:
        if any(record.get("label") not in {"yes", "no"} for record in valid_records):
            raise ValueError("single-head training requires explicit yes/no labels")
        labels = np.array([1 if r.get("label") == "yes" else 0 for r in valid_records])
        probe = train_torch_probe(features, labels, in_dim=features.shape[1], balanced=args.balanced, seed=seed)

    training_paths = sorted(str(record["image"]) for record in valid_records)
    training_rows = sorted(
        (
            {
                "image": str(record["image"]),
                **(
                    {"labels": [record["label_black"], record["label_white"]]}
                    if args.dual_head
                    else {"label": record["label"]}
                ),
                "split": args.split,
            }
            for record in valid_records
        ),
        key=lambda record: record["image"],
    )
    metadata = {
        "training_split": args.split,
        "training_manifest_sha256": file_sha256(args.manifest),
        "training_paths_sha256": hashlib.sha256(
            json.dumps(training_paths, separators=(",", ":")).encode()
        ).hexdigest(),
        "training_rows_sha256": hashlib.sha256(
            json.dumps(training_rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    record_signoff_ids = [record.get("owner_signoff_id") for record in records]
    signoff_ids = {value for value in record_signoff_ids if value}
    if len(signoff_ids) > 1:
        raise ValueError("manifest contains multiple owner sign-off IDs")
    signoff_path = getattr(args, "signoff", None)
    if signoff_ids:
        if any(not value for value in record_signoff_ids) or not signoff_path:
            raise ValueError("signed training requires every manifest row and --signoff")
        signoff = load_owner_signoff(signoff_path)
        signoff_id = signoff_ids.pop()
        dataset_digest = manifest_semantic_sha256(records)
        if signoff_id != signoff["signoff_id"] or signoff.get("dataset_sha256") != dataset_digest:
            raise ValueError("manifest does not match the supplied owner calibration sign-off")
        metadata["owner_signoff_id"] = signoff_id
        metadata["dataset_sha256"] = dataset_digest
    elif signoff_path:
        raise ValueError("unsigned manifest cannot be trained with an owner sign-off")
    if args.embeddings:
        cache = np.load(args.embeddings, allow_pickle=True)
        cached_size = str(cache["image_size"].item()) if "image_size" in cache.files else None
        declared_size = canonical_image_size(args.image_size) if args.image_size else None
        if cached_size and declared_size and cached_size != declared_size:
            raise ValueError(f"declared image size {declared_size} does not match embedding cache {cached_size}")
        if not cached_size and not declared_size:
            raise ValueError("legacy embedding caches require --image-size provenance")
        metadata["image_size"] = cached_size or declared_size
    elif args.image_size:
        metadata["image_size"] = canonical_image_size(args.image_size)
    else:
        raise ValueError("training requires --image-size provenance")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    probe.save(args.output, metadata=metadata)
    print(f"Trained {'dual-head' if args.dual_head else 'single-head'} probe, saved to {args.output}")
    return 0


def cmd_evaluate(args):
    from .training import LinearProbe, evaluate_proba, select_f1_threshold, threshold_metrics
    from .data import load_manifest

    probe = LinearProbe.load(args.model)
    if args.embeddings:
        validate_embedding_provenance(probe, args.embeddings, args.image_size)
    records = load_manifest(args.manifest)
    features, valid_records = load_manifest_features(records, args.features, args.embeddings, split=args.split)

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
        operating_point = (
            threshold_metrics(y_true, y_proba, args.threshold)
            if args.threshold is not None
            else select_f1_threshold(y_true, y_proba)
        )
        _plot_pr({"single": result}, output_dir)
        print(f"Single-head AP: {result['ap']:.4f}")
        print(
            f"Operating point: threshold={operating_point['threshold']:.6f}, "
            f"precision={operating_point['precision']:.4f}, "
            f"recall={operating_point['recall']:.4f}, f1={operating_point['f1']:.4f}"
        )
    else:
        results = {}
        for i, name in enumerate(["black", "white"]):
            y_proba = torch.sigmoid(logits_list[i]).numpy()
            y_true = np.array([1 if r.get(f"label_{name}") == "yes" else 0 for r in valid_records])
            results[f"dual_{name}"] = evaluate_proba(y_true, y_proba)
            print(f"Dual {name} AP: {results[f'dual_{name}']['ap']:.4f}")
        _plot_pr(results, output_dir)

    summary = {k: {"ap": v["ap"]} for k, v in (results if len(logits_list) > 1 else {"single": result}).items()}
    if len(logits_list) == 1:
        summary["single"]["operating_point"] = operating_point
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
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"best_resolution": best, "ap": results}, indent=2) + "\n")
    return 0


def cmd_export(args):
    from .data import file_sha256, load_manifest, load_owner_signoff
    from .training import LinearProbe
    from .export import export_onnx, export_deploy_prompt
    from transformers import AutoModel

    signoff = load_owner_signoff(args.signoff)
    probe = LinearProbe.load(args.classifier)
    calibration_id = signoff.get("calibration_signoff_id")
    if not calibration_id or probe.metadata.get("owner_signoff_id") != calibration_id:
        raise ValueError("classifier is not bound to the deployment sign-off's calibration")
    if signoff.get("classifier_sha256") != file_sha256(args.classifier):
        raise ValueError("deployment sign-off does not match the classifier artifact")
    if signoff.get("review_queue_sha256") != file_sha256(args.review_queue):
        raise ValueError("deployment sign-off does not match the owner review queue")
    queue = load_manifest(args.review_queue)
    comparison_ids = {record.get("comparison_id") for record in queue}
    totals = {record.get("total_disagreements") for record in queue}
    if not queue or len(comparison_ids) != 1 or None in comparison_ids or totals != {len(queue)}:
        raise ValueError("review queue must be one complete model-comparison cohort")
    required_owner_fields = ("owner_label", "owner_reviewer", "owner_reviewed_at")
    if any(
        record.get("owner_reviewed") is not True
        or record.get("owner_label") not in {"yes", "no"}
        or any(not isinstance(record.get(field), str) or not record[field].strip() for field in required_owner_fields[1:])
        for record in queue
    ):
        raise ValueError("every deployment review case requires an explicit owner verdict")
    if any(record.get("comparison_complete") is not True for record in queue):
        raise ValueError("truncated model-comparison queues cannot be deployed")
    images = [record.get("image") for record in queue]
    if any(not isinstance(image, str) or not image for image in images) or len(images) != len(set(images)):
        raise ValueError("review queue requires unique non-empty cohort images")
    cohort_payload = [{"image": record["image"], "models": record.get("models")} for record in queue]
    cohort_digest = hashlib.sha256(
        json.dumps(cohort_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if {record.get("cohort_sha256") for record in queue} != {cohort_digest}:
        raise ValueError("review queue members do not match the complete disagreement cohort")
    universe_values = {
        value
        for record in queue
        for value in record.get("universe_sha256", {}).values()
    }
    if len(universe_values) != 1 or None in universe_values:
        raise ValueError("review queue models must share one identified embedding universe")
    classifier_digest = file_sha256(args.classifier)
    if any(record.get("classifier_sha256", {}).get(args.model_name) != classifier_digest for record in queue):
        raise ValueError("review queue was not generated by the deployment classifier")
    if signoff.get("comparison_id") != next(iter(comparison_ids)):
        raise ValueError("deployment sign-off does not match the model comparison")
    reviewed_thresholds = {
        record.get("models", {}).get(args.model_name, {}).get("threshold")
        for record in queue
    }
    if (
        len(reviewed_thresholds) != 1
        or None in reviewed_thresholds
        or not math.isclose(float(next(iter(reviewed_thresholds))), args.threshold, abs_tol=1e-12)
        or not math.isclose(float(signoff.get("threshold", float("nan"))), args.threshold, abs_tol=1e-12)
    ):
        raise ValueError("export threshold does not match the reviewed cohort and deployment sign-off")
    image_size = parse_image_size(args.image_size)
    expected_size = probe.metadata.get("image_size")
    requested_size = canonical_image_size(image_size)
    if expected_size and expected_size != requested_size:
        raise ValueError(f"classifier was trained at {expected_size}, cannot export at {requested_size}")

    backbone = AutoModel.from_pretrained(args.backbone)
    onnx_path = export_onnx(backbone, probe, image_size, args.output)
    print(f"Exported ONNX to {onnx_path}")

    if args.export_prompt:
        num_heads = len(probe.heads)
        if not args.labels:
            raise ValueError("--labels is required with --export-prompt")
        labels = args.labels.split(",")
        expected_labels = 2 if num_heads == 1 else num_heads
        if len(labels) != expected_labels:
            raise ValueError(f"expected {expected_labels} labels for a {num_heads}-head classifier")
        prompt_path = export_deploy_prompt(
            output_path=Path(args.output).with_suffix(".md"),
            onnx_path=str(onnx_path),
            image_size=image_size,
            labels=labels,
            num_heads=num_heads,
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


def cmd_extract_frames(args):
    from .frame_extraction import extract_frames_batch
    results = extract_frames_batch(
        video_dir=args.video_dir,
        output_dir=args.output,
        fps=args.fps,
        quality=args.quality,
    )
    total = sum(len(v) for v in results.values())
    print(f"\nExtracted {total} frames from {len(results)} videos")
    return 0


def cmd_embed(args):
    """Extract DINOv3 features for ALL frames in a directory and cache them."""
    from pathlib import Path
    import os
    from .data import file_sha256
    from .feature_extraction import DINOv3FeatureExtractor

    data_dir = Path(args.data_dir)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_frames = sorted(
        str(p) for p in data_dir.rglob("*") if p.suffix.lower() in extensions and p.is_file()
    )
    print(f"Found {len(all_frames)} images in {data_dir}")

    image_size = parse_image_size(args.image_size) if args.image_size else None
    extractor = DINOv3FeatureExtractor(args.model, device=args.device, image_size=image_size)

    all_features = []
    batch_size = args.batch_size
    for i in range(0, len(all_frames), batch_size):
        batch = all_frames[i : i + batch_size]
        feats = extractor.extract_batch(batch)
        all_features.append(feats)
        if (i // batch_size) % 10 == 0:
            print(f"  {i + len(batch)}/{len(all_frames)} done")

    features = np.concatenate(all_features, axis=0)
    print(f"Extracted {features.shape[0]} features, dim={features.shape[1]}")

    # Save features + frame paths
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        features=features,
        paths=np.array(all_frames, dtype=object),
        image_sha256=np.array([file_sha256(path) for path in all_frames]),
        image_size=np.array(canonical_image_size(image_size)),
    )
    print(f"Saved to {output}")
    return 0


def cmd_sample(args):
    """Strategic sample from cached embeddings to minimize LLM labeling cost."""
    from .sampling import active_sample, kmeans_pp_sample, cluster_sample

    data = np.load(args.embeddings, allow_pickle=True)
    features = data["features"]
    paths = data["paths"]
    acquisitions = None
    probs = None

    if args.method == "diversity":
        indices = kmeans_pp_sample(features, args.count, seed=args.seed)
        acquisitions = ["diversity"] * len(indices)
    elif args.method == "cluster":
        indices = cluster_sample(features, args.clusters, per_cluster=args.per_cluster, seed=args.seed)
        acquisitions = ["cluster"] * len(indices)
    elif args.method == "active":
        if not args.scores:
            raise ValueError("--scores is required for active sampling")
        score_data = np.load(args.scores, allow_pickle=True)
        probs = score_data["probs"]
        score_paths = [str(path) for path in score_data["paths"]]
        embedding_paths = [str(path) for path in paths]
        if score_paths != embedding_paths:
            raise ValueError("score paths do not exactly match the embedding cache paths")
        excluded = set()
        if args.exclude_labels:
            with open(args.exclude_labels, encoding="utf-8") as f:
                labeled_paths = {json.loads(line)["image"] for line in f if line.strip()}
            excluded = {i for i, path in enumerate(paths) if str(path) in labeled_paths}
        indices, acquisitions = active_sample(
            features,
            probs,
            args.count,
            seed=args.seed,
            excluded_indices=excluded,
            return_acquisition=True,
        )
    else:
        raise ValueError(f"unknown method: {args.method}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for position, idx in enumerate(indices):
            record = {"image": str(paths[idx]), "feature_index": int(idx)}
            if acquisitions is not None:
                record["acquisition"] = acquisitions[position]
            if probs is not None:
                record["score"] = float(probs[idx])
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Sampled {len(indices)} frames from {len(features)} total -> {output}")
    return 0


def cmd_score(args):
    """Score cached embeddings with a trained probe."""
    from .data import file_sha256
    from .sampling import score_with_classifier
    from .training import LinearProbe

    data = np.load(args.embeddings, allow_pickle=True)
    ordered_paths = [str(path) for path in data["paths"]]
    if len(ordered_paths) != len(set(ordered_paths)):
        raise ValueError("embedding cache contains duplicate image paths")
    probe = LinearProbe.load(args.classifier)
    validate_embedding_provenance(probe, args.embeddings, args.image_size)
    probs = score_with_classifier(data["features"], probe, batch_size=args.batch_size)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        probs=probs,
        paths=data["paths"],
        classifier_sha256=file_sha256(args.classifier),
        universe_sha256=hashlib.sha256(
            json.dumps(ordered_paths, separators=(",", ":")).encode()
        ).hexdigest(),
        ordered_paths_sha256=hashlib.sha256(
            json.dumps(ordered_paths, separators=(",", ":")).encode()
        ).hexdigest(),
        source_embeddings_sha256=file_sha256(args.embeddings),
    )
    print(f"Scored {len(probs)} embeddings -> {output}")
    return 0


def cmd_export_teacher(args):
    from .distillation import export_teacher_artifact

    metadata = export_teacher_artifact(
        embeddings_path=args.embeddings,
        classifier_path=args.classifier,
        split_manifest_path=args.split_manifest,
        output_path=args.output,
        split=args.split,
        strata_key=args.strata,
        labeled_only=args.labeled_only,
        batch_size=args.batch_size,
        image_size=canonical_image_size(args.image_size) if args.image_size else None,
    )
    print(json.dumps(metadata, sort_keys=True))
    return 0


def cmd_distill(args):
    from .distillation import train_distillation_student

    parsed_size = parse_image_size(args.image_size)
    image_size = parsed_size if isinstance(parsed_size, tuple) else (parsed_size, parsed_size)
    summary = train_distillation_student(
        teacher_artifact_path=args.teacher_artifact,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        architecture=args.architecture,
        image_size=image_size,
        train_split=args.train_split,
        validation_split=args.validation_split,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        hard_weight=args.hard_weight,
        logit_weight=args.logit_weight,
        embedding_weight=args.embedding_weight,
        temperature=args.temperature,
        balanced_hard=args.balanced_hard,
        seed=args.seed,
        patience=args.patience,
        device_name=args.device,
        pretrained=not args.no_pretrained,
        augment=not args.no_augment,
        max_teacher_rows=args.max_teacher_rows,
        selection_seed=args.selection_seed,
    )
    print(json.dumps({key: summary[key] for key in ("best_epoch", "best_validation")}, sort_keys=True))
    return 0


def cmd_inspect_student(args):
    from .distillation import inspect_student_candidate

    report = inspect_student_candidate(args.checkpoint)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


def cmd_export_student_candidate(args):
    from .distillation import export_student_onnx

    output = Path(args.output)
    if output.suffix.lower() != ".onnx":
        raise ValueError("student candidate export output must use the .onnx suffix")
    exported = export_student_onnx(args.checkpoint, output)
    print(
        json.dumps(
            {
                "artifact_role": "candidate",
                "deployment_approved": False,
                "onnx": str(exported),
                "sidecar": str(exported.with_suffix(exported.suffix + ".json")),
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_score_student(args):
    from .distillation import score_student_candidate

    candidate_path = args.checkpoint or args.onnx
    candidate_format = "checkpoint" if args.checkpoint else "onnx"
    summary = score_student_candidate(
        candidate_path,
        args.manifest,
        args.output,
        candidate_format=candidate_format,
        split=args.split,
        batch_size=args.batch_size,
        device_name=args.device,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


def cmd_create_hardware_plan(args):
    from .hardware_validation import create_hardware_plan

    plan = create_hardware_plan(
        candidate_onnx=args.candidate_onnx,
        scores=args.scores,
        manifest=args.manifest,
        split=args.split,
        runtime_artifact=args.runtime_artifact,
        target=args.target,
        runtime_name=args.runtime_name,
        runtime_version=args.runtime_version,
        min_average_precision=args.min_average_precision,
        max_mean_absolute_probability_error=args.max_mean_absolute_probability_error,
        max_latency_p95_ms=args.max_latency_p95_ms,
        output=args.output,
    )
    print(json.dumps({"plan_id": plan["plan_id"]}, sort_keys=True))
    return 0


def cmd_evaluate_hardware(args):
    from .hardware_validation import evaluate_hardware

    result = evaluate_hardware(
        plan=args.plan,
        candidate_onnx=args.candidate_onnx,
        runtime_artifact=args.runtime_artifact,
        observations=args.observations,
        output=args.output,
    )
    print(json.dumps({"plan_id": result["plan_id"], "status": result["status"]}, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


def cmd_merge_audits(args):
    """Merge visual-audit files into a deduplicated training manifest."""
    from .data import (
        load_manifest,
        merge_audit_manifests,
        save_manifest,
        validate_audit_coverage,
        validate_image_coverage,
    )

    if args.expected:
        validate_audit_coverage(args.inputs, args.expected)
    paths = ([args.base] if args.base else []) + args.inputs
    metadata_records = [record for path in args.metadata for record in load_manifest(path)]
    expected_records = [record for path in args.expected for record in load_manifest(path)]
    validate_image_coverage(metadata_records, expected_records)
    if any(not record.get("acquisition") for record in metadata_records):
        raise ValueError("every metadata record must contain an acquisition stratum")
    metadata_by_image = {record["image"]: record for record in metadata_records}
    records = merge_audit_manifests(
        paths,
        allow_uncertain=args.allow_uncertain,
        metadata_by_image=metadata_by_image,
    )
    save_manifest(records, args.output)
    labels = {label: sum(record["label"] == label for record in records) for label in ("yes", "no", "uncertain")}
    print(f"Merged {len(records)} audited images -> {args.output} ({labels})")
    return 0


def cmd_apply_overrides(args):
    from .data import apply_label_overrides, load_manifest, load_owner_signoff, manifest_semantic_sha256, save_manifest

    input_path = Path(args.manifest)
    output_path = Path(args.output)
    same_file = input_path.resolve() == output_path.resolve()
    if input_path.exists() and output_path.exists():
        same_file = same_file or os.path.samefile(input_path, output_path)
    if same_file:
        raise ValueError("override output must not overwrite the source manifest")
    signoff = load_owner_signoff(args.signoff)

    records, changed = apply_label_overrides(
        load_manifest(args.manifest),
        load_manifest(args.overrides),
        source=args.source,
        signoff_id=signoff["signoff_id"],
    )
    if signoff.get("dataset_sha256") != manifest_semantic_sha256(records):
        raise ValueError("owner sign-off does not match the corrected dataset")
    save_manifest(records, args.output)
    print(f"Applied {changed} label changes from {args.overrides} -> {args.output}; signoff_id={signoff['signoff_id']}")
    return 0


def cmd_preview_overrides(args):
    from .data import apply_label_overrides, load_manifest, manifest_semantic_sha256

    records, changed = apply_label_overrides(
        load_manifest(args.manifest),
        load_manifest(args.overrides),
        source=args.source,
        signoff_id="preview",
    )
    print(json.dumps({"dataset_sha256": manifest_semantic_sha256(records), "label_changes": changed}))
    return 0


def cmd_visualize_dataset(args):
    from .workbench import generate_dataset_workbench, parse_named_multi_specs, parse_named_specs

    target = generate_dataset_workbench(
        datasets=parse_named_specs(args.dataset),
        scores=parse_named_specs(args.scores),
        audits=parse_named_multi_specs(args.audit),
        thresholds=parse_named_specs(args.threshold, float),
        output_dir=args.output,
        count=args.count,
        title=args.title,
    )
    print(f"Generated dataset workbench: {target}")
    return 0


def cmd_visualize_models(args):
    from .workbench import generate_model_workbench, parse_named_specs

    target = generate_model_workbench(
        models=parse_named_specs(args.model_scores),
        labels=parse_named_specs(args.labels),
        audit_paths=args.audit,
        thresholds=parse_named_specs(args.threshold, float),
        output_dir=args.output,
        count=args.count,
        title=args.title,
    )
    print(f"Generated model workbench: {target}")
    return 0


def cmd_serve_workbench(args):
    from .workbench import serve_workbench

    serve_workbench(args.directory, args.host, args.port)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dinov3-classifier", description="Build lightweight vision classifiers from unlabeled data")
    sub = parser.add_subparsers(dest="command", required=True)

    p_label = sub.add_parser("label", help="Label a subset of images using LM Studio")
    p_label_source = p_label.add_mutually_exclusive_group(required=True)
    p_label_source.add_argument("--data-dir")
    p_label_source.add_argument("--sample-file", help="Pre-selected sample JSONL (from 'sample' command)")
    p_label.add_argument("--query", required=True)
    p_label.add_argument("--count", type=int, default=100)
    p_label.add_argument("--output", default=None)
    p_label.add_argument("--base-url", default="http://localhost:1234/v1")
    p_label.add_argument("--model", default="qwen/qwen3.5-35b-a3b")
    p_label.add_argument("--seed", type=int, default=42)
    p_label.set_defaults(func=cmd_label)

    p_cs = sub.add_parser("contact-sheet", help="Generate contact sheets for label auditing")
    p_cs.add_argument("--labels", required=True)
    p_cs.add_argument("--output", required=True)
    p_cs.add_argument("--cols", type=int, default=8)
    p_cs.add_argument("--rows", type=int, default=6)
    p_cs.add_argument("--blind", action="store_true", help="Hide proposed labels to prevent audit anchoring")
    p_cs.add_argument("--expected", default=None, help="Candidate manifest requiring exact image coverage")
    p_cs.set_defaults(func=cmd_contact_sheet)

    p_ext = sub.add_parser("extract", help="Extract DINOv3 CLS tokens")
    p_ext.add_argument("--manifest", required=True)
    p_ext.add_argument("--model", required=True)
    p_ext.add_argument("--image-size", default=None, help="e.g. 224 or 224x126")
    p_ext.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_ext.add_argument("--output", default=None)
    p_ext.set_defaults(func=cmd_extract)

    p_tr = sub.add_parser("train", help="Train linear probe")
    p_tr_source = p_tr.add_mutually_exclusive_group(required=True)
    p_tr_source.add_argument("--features")
    p_tr_source.add_argument("--embeddings", help="Universe embedding NPZ; rows are matched by image path")
    p_tr.add_argument("--manifest", required=True)
    p_tr.add_argument("--output", required=True)
    p_tr.add_argument("--image-size", default=None, help="Training feature provenance, e.g. 224x126")
    p_tr.add_argument("--split", default=None, help="Only train records with this split value")
    p_tr.add_argument("--dual-head", action="store_true")
    p_tr.add_argument("--balanced", action="store_true", help="Balance BCE loss for rare positive labels")
    p_tr.add_argument("--signoff", default=None, help="Calibration sign-off required for signed manifests")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.set_defaults(func=cmd_train)

    p_ev = sub.add_parser("evaluate", help="Evaluate and draw PR curves")
    p_ev.add_argument("--model", required=True)
    p_ev_source = p_ev.add_mutually_exclusive_group(required=True)
    p_ev_source.add_argument("--features")
    p_ev_source.add_argument("--embeddings", help="Universe embedding NPZ; rows are matched by image path")
    p_ev.add_argument("--manifest", required=True)
    p_ev.add_argument("--split", default=None, help="Only evaluate records with this split value")
    p_ev.add_argument("--output", default="models/evaluation")
    p_ev.add_argument("--image-size", default=None, help="Legacy embedding cache provenance")
    p_ev.add_argument("--threshold", type=float, default=None, help="Evaluate a fixed threshold instead of selecting max-F1")
    p_ev.set_defaults(func=cmd_evaluate)

    p_sw = sub.add_parser("sweep", help="Resolution sweep")
    p_sw.add_argument("--manifest", required=True)
    p_sw.add_argument("--model", required=True)
    p_sw.add_argument("--resolutions", required=True, help="Comma-separated sizes, e.g. 224x126,384x216")
    p_sw.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_sw.add_argument("--output", default=None, help="Write machine-readable sweep result JSON")
    p_sw.set_defaults(func=cmd_sweep)

    p_ex = sub.add_parser("export", help="Export combined ONNX + deployment prompt")
    p_ex.add_argument("--backbone", required=True)
    p_ex.add_argument("--classifier", required=True)
    p_ex.add_argument("--image-size", required=True)
    p_ex.add_argument("--output", required=True)
    p_ex.add_argument("--labels", default=None)
    p_ex.add_argument("--threshold", type=float, required=True)
    p_ex.add_argument("--signoff", required=True, help="Deployment sign-off bound to calibration, classifier, and review queue")
    p_ex.add_argument("--review-queue", required=True, help="Completed owner-reviewed final model queue")
    p_ex.add_argument("--model-name", required=True, help="Compared-model name for the deployment classifier")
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

    p_ef = sub.add_parser("extract-frames", help="Extract frames from MP4 video files")
    p_ef.add_argument("--video-dir", required=True, help="Directory containing MP4 files")
    p_ef.add_argument("--output", required=True, help="Output directory for frames")
    p_ef.add_argument("--fps", type=float, default=0.1, help="Frames per second (default: 0.1 = 1 per 10s)")
    p_ef.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100")
    p_ef.set_defaults(func=cmd_extract_frames)

    p_emb = sub.add_parser("embed", help="Extract DINOv3 features for all images in a directory")
    p_emb.add_argument("--data-dir", required=True)
    p_emb.add_argument("--model", required=True)
    p_emb.add_argument("--image-size", required=True, help="e.g. 224 or 224x126")
    p_emb.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_emb.add_argument("--batch-size", type=int, default=32)
    p_emb.add_argument("--output", required=True)
    p_emb.set_defaults(func=cmd_embed)

    p_smp = sub.add_parser("sample", help="Strategic sample from cached embeddings")
    p_smp.add_argument("--embeddings", required=True)
    p_smp.add_argument("--count", type=int, default=100)
    p_smp.add_argument("--method", choices=["diversity", "cluster", "active"], default="diversity")
    p_smp.add_argument("--clusters", type=int, default=20)
    p_smp.add_argument("--per-cluster", type=int, default=5)
    p_smp.add_argument("--seed", type=int, default=42)
    p_smp.add_argument("--scores", default=None, help="Score NPZ from the score command (active sampling)")
    p_smp.add_argument("--exclude-labels", default=None, help="Existing label JSONL to exclude (active sampling)")
    p_smp.add_argument("--output", required=True)
    p_smp.set_defaults(func=cmd_sample)

    p_score = sub.add_parser("score", help="Score cached embeddings with a trained probe")
    p_score.add_argument("--embeddings", required=True)
    p_score.add_argument("--classifier", required=True)
    p_score.add_argument("--batch-size", type=int, default=1024)
    p_score.add_argument("--image-size", default=None, help="Legacy embedding cache provenance")
    p_score.add_argument("--output", required=True)
    p_score.set_defaults(func=cmd_score)

    p_teacher = sub.add_parser(
        "export-teacher",
        help="Export split-safe DINO embeddings and raw probe logits for student distillation",
    )
    p_teacher.add_argument("--embeddings", required=True, help="Universe embedding NPZ")
    p_teacher.add_argument("--classifier", required=True, help="Single-head DINO linear probe")
    p_teacher.add_argument(
        "--split-manifest",
        required=True,
        help="Universe split manifest; non-date strata require every embedding path",
    )
    p_teacher.add_argument("--split", default="train")
    p_teacher.add_argument("--strata", default="date", help="Leakage-isolation field, e.g. date or session")
    p_teacher.add_argument("--labeled-only", action="store_true")
    p_teacher.add_argument("--batch-size", type=int, default=1024)
    p_teacher.add_argument("--image-size", default=None, help="Legacy embedding cache provenance")
    p_teacher.add_argument("--output", required=True)
    p_teacher.set_defaults(func=cmd_export_teacher)

    p_distill = sub.add_parser(
        "distill", help="Train a CNN student candidate from DINO embeddings and logits"
    )
    p_distill.add_argument("--teacher-artifact", required=True)
    p_distill.add_argument("--manifest", required=True, help="Hard-label train/validation manifest")
    p_distill.add_argument("--architecture", required=True, help="timm CNN architecture")
    p_distill.add_argument("--image-size", required=True, help="Student input size, e.g. 224x128")
    p_distill.add_argument("--output-dir", required=True)
    p_distill.add_argument("--train-split", default="train")
    p_distill.add_argument("--validation-split", default="validation")
    p_distill.add_argument("--epochs", type=int, default=30)
    p_distill.add_argument("--batch-size", type=int, default=32)
    p_distill.add_argument("--learning-rate", type=float, default=3e-4)
    p_distill.add_argument("--weight-decay", type=float, default=1e-4)
    p_distill.add_argument("--hard-weight", type=float, default=1.0)
    p_distill.add_argument("--logit-weight", type=float, default=1.0)
    p_distill.add_argument("--embedding-weight", type=float, default=0.25)
    p_distill.add_argument("--temperature", type=float, default=2.0)
    p_distill.add_argument("--balanced-hard", action="store_true")
    p_distill.add_argument("--seed", type=int, default=42)
    p_distill.add_argument("--patience", type=int, default=5)
    p_distill.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_distill.add_argument("--no-pretrained", action="store_true")
    p_distill.add_argument("--no-augment", action="store_true")
    p_distill.add_argument(
        "--max-teacher-rows",
        type=int,
        default=None,
        help="Keep all labels and stratify unlabeled rows by group and teacher-logit decile",
    )
    p_distill.add_argument(
        "--selection-seed",
        type=int,
        default=42,
        help="Fixed teacher-row sampling seed, independent of the student seed",
    )
    p_distill.set_defaults(func=cmd_distill)

    p_inspect_student = sub.add_parser(
        "inspect-student",
        help="Validate a student candidate checkpoint and emit metadata JSON without reading images",
    )
    p_inspect_student.add_argument("--checkpoint", required=True)
    p_inspect_student.add_argument(
        "--output", default=None, help="Write JSON to this file instead of stdout"
    )
    p_inspect_student.set_defaults(func=cmd_inspect_student)

    p_export_student = sub.add_parser(
        "export-student-candidate",
        help="Export an unapproved student candidate ONNX plus hash-bound sidecar; this is not deployment approval",
    )
    p_export_student.add_argument("--checkpoint", required=True)
    p_export_student.add_argument(
        "--output", required=True, help="Candidate .onnx output; does not create an approved deployment"
    )
    p_export_student.set_defaults(func=cmd_export_student_candidate)

    p_score_student = sub.add_parser(
        "score-student",
        help="Score manifest images with an unapproved student checkpoint or candidate ONNX",
    )
    p_score_student_source = p_score_student.add_mutually_exclusive_group(required=True)
    p_score_student_source.add_argument("--checkpoint", help="Validated student_candidate.pt")
    p_score_student_source.add_argument("--onnx", help="Candidate ONNX with adjacent .onnx.json sidecar")
    p_score_student.add_argument("--manifest", required=True, help="JSONL image manifest")
    p_score_student.add_argument("--split", default=None, help="Only score rows with this split value")
    p_score_student.add_argument("--batch-size", type=int, default=32)
    p_score_student.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    p_score_student.add_argument("--output", required=True, help="Versioned candidate score NPZ")
    p_score_student.set_defaults(func=cmd_score_student)

    p_hardware_plan = sub.add_parser(
        "create-hardware-plan",
        help="Create a path-free validation plan for a target-specific hardware runtime",
    )
    p_hardware_plan.add_argument("--candidate-onnx", required=True)
    p_hardware_plan.add_argument("--scores", required=True, help="Current score-student ONNX NPZ")
    p_hardware_plan.add_argument("--manifest", required=True)
    p_hardware_plan.add_argument("--split", required=True)
    p_hardware_plan.add_argument("--runtime-artifact", required=True)
    p_hardware_plan.add_argument("--target", required=True)
    p_hardware_plan.add_argument("--runtime-name", required=True)
    p_hardware_plan.add_argument("--runtime-version", required=True)
    p_hardware_plan.add_argument("--min-average-precision", required=True, type=float)
    p_hardware_plan.add_argument(
        "--max-mean-absolute-probability-error", required=True, type=float
    )
    p_hardware_plan.add_argument("--max-latency-p95-ms", required=True, type=float)
    p_hardware_plan.add_argument("--output", required=True)
    p_hardware_plan.set_defaults(func=cmd_create_hardware_plan)

    p_hardware_evaluate = sub.add_parser(
        "evaluate-hardware",
        help="Evaluate strict target observations without executing a vendor runtime",
    )
    p_hardware_evaluate.add_argument("--plan", required=True)
    p_hardware_evaluate.add_argument("--candidate-onnx", required=True)
    p_hardware_evaluate.add_argument("--runtime-artifact", required=True)
    p_hardware_evaluate.add_argument("--observations", required=True)
    p_hardware_evaluate.add_argument("--output", required=True)
    p_hardware_evaluate.set_defaults(func=cmd_evaluate_hardware)

    p_merge = sub.add_parser("merge-audits", help="Merge visual-audit JSONL files into a training manifest")
    p_merge.add_argument("--base", default=None, help="Previously audited manifest to retain")
    p_merge.add_argument("--inputs", nargs="+", required=True)
    p_merge.add_argument("--expected", nargs="+", required=True, help="Contact-sheet sidecars requiring exact ID/path coverage")
    p_merge.add_argument("--metadata", nargs="+", required=True, help="Candidate manifests supplying acquisition metadata")
    p_merge.add_argument("--output", required=True)
    p_merge.add_argument("--allow-uncertain", action="store_true")
    p_merge.set_defaults(func=cmd_merge_audits)

    p_override = sub.add_parser("apply-overrides", help="Apply owner-reviewed labels with provenance")
    p_override.add_argument("--manifest", required=True)
    p_override.add_argument("--overrides", required=True)
    p_override.add_argument("--source", default="owner_review")
    p_override.add_argument("--signoff", required=True, help="Owner-approved business-rule JSON")
    p_override.add_argument("--output", required=True)
    p_override.set_defaults(func=cmd_apply_overrides)

    p_preview = sub.add_parser("preview-overrides", help="Compute corrected dataset digest before owner sign-off")
    p_preview.add_argument("--manifest", required=True)
    p_preview.add_argument("--overrides", required=True)
    p_preview.add_argument("--source", default="owner_review")
    p_preview.set_defaults(func=cmd_preview_overrides)

    p_vd = sub.add_parser("visualize-dataset", help="Build a static dataset-boundary review workbench")
    p_vd.add_argument("--dataset", action="append", required=True, metavar="NAME=MANIFEST")
    p_vd.add_argument("--scores", action="append", required=True, metavar="NAME=SCORES_NPZ")
    p_vd.add_argument("--audit", action="append", default=[], metavar="NAME=AUDIT_JSONL")
    p_vd.add_argument("--threshold", action="append", required=True, metavar="NAME=FLOAT")
    p_vd.add_argument("--count", type=int, default=20)
    p_vd.add_argument("--title", default="Dataset boundary review")
    p_vd.add_argument("--output", required=True, help="Static workbench output directory")
    p_vd.set_defaults(func=cmd_visualize_dataset)

    p_vm = sub.add_parser("visualize-models", help="Build a static model-disagreement workbench")
    p_vm.add_argument("--model-scores", action="append", required=True, metavar="NAME=SCORES_NPZ")
    p_vm.add_argument("--labels", action="append", default=[], metavar="NAME=MANIFEST")
    p_vm.add_argument("--audit", action="append", default=[], help="Independent visual-audit JSONL; repeatable")
    p_vm.add_argument("--threshold", action="append", required=True, metavar="NAME=FLOAT")
    p_vm.add_argument("--count", type=int, default=0, help="Maximum disagreements to show; 0 shows all")
    p_vm.add_argument("--title", default="Model disagreement review")
    p_vm.add_argument("--output", required=True, help="Static workbench output directory")
    p_vm.set_defaults(func=cmd_visualize_models)

    p_serve = sub.add_parser("serve-workbench", help="Serve a static workbench over HTTP")
    p_serve.add_argument("--directory", required=True)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.set_defaults(func=cmd_serve_workbench)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
