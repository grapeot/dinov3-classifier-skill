# Working — DINOv3 Classifier Skill

## Changelog

### 2026-08-04

- Scaffolded project: `docs/`, `src/dinov3_classifier/`, `scripts/`, `tests/`, `skills/`
- Wrote README, AGENTS.md, pyproject.toml, .gitignore, .env.example
- Wrote skill.md (4 phases: setup, mining, training, deployment)
- Wrote prd.md, rfc.md

## Lessons Learned

- DINOv3 ViT-S/16 uses RoPE positional encoding, supports arbitrary input resolutions. Do not force square resize; preserve aspect ratio. 224x126 (16:9) outperforms 224x224 on the garage door dataset by a significant margin.
- Higher resolution does not always help. On small datasets (< 500 images), 384x384 and 512x512 underperform 224x126. Let a resolution sweep decide.
- Dual-head (per-class) classifiers can expose class-specific weaknesses invisible to single-head binary. Black-side garage door detection fails when a car occludes the door — this is a data problem, not a resolution problem.