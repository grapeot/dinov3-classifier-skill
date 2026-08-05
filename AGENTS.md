# DINOv3 Classifier Skill - Agent Guide

## Purpose

This repository provides an AI-agent skill and Python CLI for building lightweight binary visual classifiers from unlabeled image collections. The agent acts as the workflow orchestrator, while the CLI supplies reproducible operations and fail-closed artifact contracts.

Read `skills/skill.md` before executing any user task.

## Repository Map

- `skills/skill.md`: Canonical agent workflow and execution decision gates
- `src/dinov3_classifier/`: Python package and CLI implementation
- `scripts/`: Supporting operational scripts
- `tests/`: Automated unit and workflow contract tests
- `docs/prd.md`: Product requirements and operational scope
- `docs/rfc.md`: System architecture and technical design decisions
- `docs/test.md`: Verification strategy and test execution guide
- `docs/case-study-garage.md`: Private-data validation evidence
- `docs/working.md`: Engineering changelog, lessons, and known gaps
- `data/`: Gitignored private inputs, labels, embeddings, and review queues
- `models/`: Gitignored model weights and export artifacts

## Execution Rules

- Use English in all repository files.
- Keep source images, videos, labels, embeddings, review queues, model weights, and export files out of git.
- Use `uv venv` and `uv pip install`; do not install packages with bare `pip`.
- Treat vision-model predictions as proposals, never as ground truth.
- Perform blind visual audits with stable audit IDs and exact image path coverage.
- Keep pre-existing labeled reference sets sealed until model weights and validation thresholds are frozen.
- Split video data by session, date, or location to prevent leakage.
- Ask the human task owner to clarify ambiguous business rules and inspect surfaced failure cases.
- Do not export a retrained model until every item in the new disagreement cohort has an explicit owner label, reviewer identity, review date, and approval flag.
- Update `docs/working.md` after significant code or validation changes.
- Run the test suite before committing changes.
- Commit changes only when explicitly requested by the user.

## Privacy Boundary

Inspect staged paths and file contents for private filenames, absolute paths, labels, image assets, API keys, model files, and generated queues before every commit. A `.gitignore` entry does not protect files that are already tracked or explicitly staged.

The workbench HTTP server must default to `127.0.0.1`. Use `0.0.0.0` only when the user explicitly requests network access. Never place `workbench_private` inside the served static directory.

## Authority Order

Resolve label decisions using this precedence:

1. Task owner business decision
2. Independent visual audit
3. Candidate label proposed by a vision-language model

Visual evidence cannot establish business policy. If the task owner has not defined an ambiguous state, pause and ask for clarification rather than making assumptions.
