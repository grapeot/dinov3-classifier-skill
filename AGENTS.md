# DINOv3 Classifier Skill — Agent Guide

## Project

Publishable skill + CLI for building lightweight vision classifiers from unlabeled data. Public GitHub repo, English working language, master branch.

## Structure

- `skills/skill.md` — the skill file (guides AI agents through the 4-phase workflow)
- `src/dinov3_classifier/` — Python package (feature extraction, training, evaluation, labeling, contact sheet, export)
- `scripts/` — CLI entry points
- `tests/` — unit + integration tests
- `data/` — gitignored; private validation data goes here
- `docs/` — prd, rfc, working, test

## Rules

- English only in all files (code, docs, skill, tests)
- Private data (videos, images, labels) must stay in `data/` which is gitignored
- Use `uv pip install` for dependencies
- Update `docs/working.md` after each meaningful change
- Only commit when the user explicitly asks
- Tests must pass before any commit that includes code changes

## Validation Data

Private validation data (garage door MP4 + frames) lives in `data/` and is gitignored. It exists only to verify the skill works end-to-end. Never commit it.