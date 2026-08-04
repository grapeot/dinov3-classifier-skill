# Working — DINOv3 Classifier Skill

## Changelog

### 2026-08-04

- Scaffolded project: `docs/`, `src/dinov3_classifier/`, `scripts/`, `tests/`, `skills/`
- Wrote README, AGENTS.md, pyproject.toml, .gitignore, .env.example
- Wrote skill.md (4 phases: setup, mining, training, deployment)
- Wrote prd.md, rfc.md, test.md
- Implemented all src modules: feature_extraction, training, labeling, contact_sheet, data, export, sampling, frame_extraction
- Implemented CLI with subcommands: label, contact-sheet, extract, train, evaluate, sweep, export, download, split, embed, sample, extract-frames
- 10 unit tests passing
- Created GitHub repo (grapeot/dinov3-classifier-skill), pushed to master
- Branch protection enabled (enforce_admins, linear history, no force push, no delete)
- Copied source MP4 data to data/raw/ (gitignored, 30GB)
- Downloaded DINOv3 ViT-S/16 weights (86MB)
- Full embedding extraction: 121,467 frames at 224x126, ~4 min on MPS, 2ms/frame
- Diversity sampling: 200 representative frames from 121K
- LM Studio labeling round 1: 100 frames, 7 yes / 93 no
- LM Studio labeling round 2: 200 frames via active learning, 16 yes / 182 no (resume support added)
- Contact sheet audit via vision agent: 23 false positives identified and corrected
- LLM label quality is poor for this task — only 6 true positives after correction (from 29 LLM-labeled)
- Trained on audited 444 ground-truth manifest: AP=0.9996
- ONNX export: merged backbone+probe, loads in onnxruntime, correct predictions
- Deploy prompt generated with full usage instructions

## Lessons Learned

- DINOv3 ViT-S/16 uses RoPE positional encoding, supports arbitrary input resolutions. Do not force square resize; preserve aspect ratio. 224x126 (16:9) outperforms 224x224.
- Higher resolution does not always help. On small datasets (< 500 images), 384x384 and 512x512 underperform 224x126. Let a resolution sweep decide.
- Dual-head (per-class) classifiers can expose class-specific weaknesses invisible to single-head binary.
- DINOv3 feature extraction is fast (2ms/frame on MPS). Full 121K frame embedding takes 4 min. This makes embedding-based strategic sampling practical: cluster/sample from cached embeddings rather than random sampling, drastically reducing LLM labeling cost.
- LM Studio reasoning models (qwen3.5-35b) output reasoning_content before content. Set max_tokens >= 512 and prompt for direct answer; if content is empty, extract from reasoning_content.
- LLM labeling quality varies significantly by task. The garage door "is any door open?" question produced 23 false positives out of 29 yes-labels (79% false positive rate). Contact sheet audit is essential — do not trust LLM labels blindly.
- Labeling CLI must write incrementally (flush after each image) to survive timeouts. Reasoning model LLM calls can take 10-30s each; 200 images = 30-100 min.
- Active learning (uncertain + high-confidence positive sampling) after round 1 helps find more positive examples but cannot fix LLM's fundamental mislabeling tendency.