"""Embedding-based strategic sampling to minimize LLM labeling cost.

Extract DINOv3 features for all frames, then use clustering or diversity
sampling to select a representative subset that covers the full visual variety
without wasting LLM calls on near-duplicate frames.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np


def kmeans_pp_sample(
    features: np.ndarray,
    n_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """K-means++ initialization-style diversity sampling.

    Greedily picks points that are maximally far from already-selected points.
    First point is random, subsequent points are chosen with probability
    proportional to squared distance to nearest selected point.

    Returns indices into the original features array.
    """
    n = features.shape[0]
    if n <= n_samples:
        return np.arange(n)

    rng = np.random.RandomState(seed)
    selected = [rng.randint(n)]
    min_dist_sq = np.full(n, np.inf)

    for _ in range(1, n_samples):
        diff = features - features[selected[-1]]
        dist_sq = np.sum(diff * diff, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

        # Pick the farthest point (deterministic) or sample proportional to dist_sq
        # Using farthest-first for better coverage
        next_idx = int(np.argmax(min_dist_sq))
        selected.append(next_idx)

    return np.array(selected)


def cluster_sample(
    features: np.ndarray,
    n_clusters: int,
    per_cluster: int = 1,
    seed: int = 42,
) -> np.ndarray:
    """Cluster features and sample from each cluster.

    Uses simple K-means (sklearn). Returns indices into the original array.
    """
    from sklearn.cluster import KMeans

    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(features)

    selected = []
    rng = random.Random(seed)
    for c in range(n_clusters):
        cluster_indices = np.where(labels == c)[0]
        if len(cluster_indices) == 0:
            continue
        # Sample closest to centroid + some random
        centroid = kmeans.cluster_centers_[c]
        dists = np.sum((features[cluster_indices] - centroid) ** 2, axis=1)
        # Pick closest + random for diversity
        closest = cluster_indices[np.argsort(dists)[:per_cluster // 2]]
        remaining = per_cluster - len(closest)
        if remaining > 0 and len(cluster_indices) > len(closest):
            available = np.setdiff1d(cluster_indices, closest)
            rand_pick = rng.sample(list(available), min(remaining, len(available)))
            closest = np.concatenate([closest, rand_pick])
        selected.extend(closest.tolist())

    return np.array(selected)


def build_embedding_manifest(
    all_frames: list[str | Path],
    features: np.ndarray,
    output_path: str | Path,
    extra_fields: dict | None = None,
) -> None:
    """Save a manifest mapping frames to their feature indices.

    This is the "universe" manifest — all frames with their embeddings cached.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for i, frame_path in enumerate(all_frames):
            record = {"image": str(frame_path), "feature_index": i}
            if extra_fields:
                record.update(extra_fields)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def score_with_classifier(
    features: np.ndarray,
    probe,
    batch_size: int = 256,
) -> np.ndarray:
    """Score all features with a trained linear probe. Returns probabilities."""
    import torch

    all_probs = []
    with torch.no_grad():
        for i in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[i : i + batch_size]).float()
            logits = probe(batch)[0]
            probs = torch.sigmoid(logits).numpy()
            all_probs.append(probs)
    return np.concatenate(all_probs)


def active_sample(
    features: np.ndarray,
    probs: np.ndarray,
    n_samples: int,
    uncertainty_threshold: float = 0.5,
    uncertainty_band: float = 0.2,
    seed: int = 42,
) -> np.ndarray:
    """Active learning sampling: prioritize uncertain + diverse samples.

    Selects frames where the classifier is least confident (prob near threshold)
    plus some high-confidence positives and negatives for balance.
    """
    n = len(features)
    rng = random.Random(seed)

    # Uncertain samples (prob near 0.5)
    uncertainty = np.abs(probs - uncertainty_threshold)
    uncertain_mask = uncertainty < uncertainty_band
    uncertain_indices = np.where(uncertain_mask)[0]
    rng.shuffle(list(uncertain_indices))

    # High confidence positives and negatives
    pos_indices = np.where(probs > 0.9)[0]
    neg_indices = np.where(probs < 0.1)[0]
    pos_list = pos_indices.tolist()
    neg_list = neg_indices.tolist()
    rng.shuffle(pos_list)
    rng.shuffle(neg_list)

    # Allocate: 50% uncertain, 25% positive, 25% negative
    n_uncertain = min(n_samples // 2, len(uncertain_indices))
    n_pos = min(n_samples // 4, len(pos_list))
    n_neg = n_samples - n_uncertain - n_pos
    n_neg = min(n_neg, len(neg_list))

    selected = list(uncertain_indices[:n_uncertain]) + pos_list[:n_pos] + neg_list[:n_neg]

    # Fill remaining with random
    remaining = n_samples - len(selected)
    if remaining > 0:
        all_remaining = np.setdiff1d(np.arange(n), selected)
        selected.extend(rng.sample(list(all_remaining), min(remaining, len(all_remaining))))

    return np.array(selected[:n_samples])