# PRD — DINOv3 Classifier Skill

## Goal

Give a builder with unlabeled images and a detection goal a path to a lightweight vision classifier that runs 3-4 orders of magnitude cheaper than the LLM it replaces.

## Target User

A builder who currently uses an LLM (local or API) for visual detection and wants to make it faster, cheaper, or deployable on edge devices. They have data (images or video frames) but no labels. They are comfortable with Python and CLI tools but may not know DINOv3 or linear probing.

## Problem

LLM-based visual detection works but is expensive: 35B parameters, seconds of latency per image, requires a GPU. Many detection tasks ("is the door open", "is the cat on the couch", "is the parking spot empty") are simple enough that a 22M frozen backbone + <1K linear probe can solve them. The bottleneck is getting labeled data, not the model architecture.

## Solution

A 4-phase workflow:

1. **Setup**: HuggingFace + LM Studio + DINOv3 weights
2. **Mining**: Local LLM labels a subset → contact sheet audit → initial classifier → score full dataset → iterate 2-3 rounds → balanced dataset with train/validation split
3. **Training**: DINOv3 frozen CLS token + linear probe, resolution sweep (aspect-ratio preserved), PR curves
4. **Deployment**: Single ONNX (backbone + probe) + deployment prompt file

## Success Criteria

- CLI covers all steps; no manual one-off scripts needed
- End-to-end run on a real dataset produces AP > 0.95
- Output ONNX runs on CPU with ONNX Runtime, < 500ms latency
- Deployment prompt file is sufficient for a downstream agent to use the model without reading the skill