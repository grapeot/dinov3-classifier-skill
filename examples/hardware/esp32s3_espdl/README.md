# ESP32-S3 ESP-DL scalar classifier example

Bootstrap-ready host + firmware pair for running a **single-logit** ESP-DL model on ESP32-S3 over USB Serial/JTAG, then emitting observation JSONL that matches the `dinov3_classifier` hardware validation contract (`hardware_validation.py` schema v1).

This tree is public-safe: generic names only, no task labels, no private IDs, and **no model binary**.

## Prerequisites

- ESP-IDF **5.5.x** with `IDF_PATH` and the ESP32-S3 target installed
- ESP-DL **~3.3** (pulled via `firmware/main/idf_component.yml`)
- ESP32-S3 board with **USB Serial/JTAG** console (8 MB flash + Octal PSRAM recommended)
- Python 3.11+ with `Pillow` (repo `.venv` is enough for host tests and letterbox)
- Optional for live device I/O: `pyserial` (`uv pip install pyserial`)
- A target-specific `.espdl` with RGB888 HWC input and **exactly one scalar output** (INT8 or INT16)

## Model conversion boundary

Training exports (float ONNX student candidates) are produced by the parent skill. Converting ONNX → ESP32-S3 `.espdl` needs Espressif ESP-PPQ / ESP-DL tooling and a representative calibration set.

**This example does not bundle a converter** and does not promise a one-command path from ONNX to a board-ready artifact. Keep conversion scripts, calibration images, weights, and `.espdl` files outside git (see `model/README.md` and `.gitignore`).

## Layout

```text
README.md
.gitignore
model/README.md          # where to put .espdl (not committed)
firmware/                # ESP-IDF project
host/run_inference.py    # plan-driven host runner
tests/                   # no serial hardware or ESP-IDF required
```

## Build and flash

From `firmware/` after sourcing the ESP-IDF export script:

```bash
idf.py set-target esp32s3

idf.py \
  -DESPDL_MODEL_FILE=/absolute/path/to/model.espdl \
  -DESPDL_MODEL_WIDTH=<width> \
  -DESPDL_MODEL_HEIGHT=<height> \
  build

idf.py -p /dev/cu.usbmodemXXXX flash
```

`ESPDL_MODEL_FILE`, `ESPDL_MODEL_WIDTH`, and `ESPDL_MODEL_HEIGHT` are **required**. CMake embeds the model under a stable basename (`model.espdl`) and compiles its SHA-256 into the firmware. The host rejects a READY line whose model hash differs from the plan's runtime artifact hash.

## Create a hardware plan (parent skill)

On a machine with the parent package installed:

```bash
python -m dinov3_classifier create-hardware-plan \
  --candidate-onnx /path/to/candidate.onnx \
  --scores /path/to/scores.npz \
  --manifest /path/to/manifest.jsonl \
  --split validation \
  --runtime-artifact /absolute/path/to/model.espdl \
  --target esp32s3 \
  --runtime-name esp-dl \
  --runtime-version 3.3.0 \
  --min-average-precision 0.90 \
  --max-mean-absolute-probability-error 0.05 \
  --max-latency-p95-ms 1000 \
  --output /path/to/hardware_plan.json
```

The plan is path-free. The host re-selects manifest rows by the plan’s `selection.split` and verifies each image SHA-256 against the plan before sending frames.

## Run host inference

```bash
python host/run_inference.py \
  --plan /path/to/hardware_plan.json \
  --manifest /path/to/manifest.jsonl \
  --port /dev/cu.usbmodemXXXX \
  --output /path/to/observations.jsonl \
  --width <width> \
  --height <height>
```

Dimensions may also come from a candidate sidecar:

```bash
python host/run_inference.py \
  --plan /path/to/hardware_plan.json \
  --manifest /path/to/manifest.jsonl \
  --port /dev/cu.usbmodemXXXX \
  --output /path/to/observations.jsonl \
  --sidecar /path/to/candidate.onnx.json
```

Timeouts: `--ready-timeout` (default 30s), `--result-timeout` (default 60s per frame).

The runner writes observations **atomically** (temp file + replace). An interrupted run does not replace an existing `--output`.

## Protocol (EDL1)

Binary request frame (host → device):

| Field | Size | Notes |
|-------|------|--------|
| magic | 4 | `EDL1` |
| request index | u32 LE | matches plan row order |
| input checksum | u32 LE | FNV-1a of payload |
| payload | W×H×3 | RGB888 HWC, letterboxed |

Text response lines (device → host), one JSON object after the prefix:

- `EDL1_READY {...}` — `payload_bytes`, `width`, `height`, `channels`, `dtype`, `model_sha256`
- `EDL1_RESULT {...}` — `index` / `request_index`, `input_hash` / `input_checksum`, `raw`, `logit`, `inference_us`, exponents, dtype, optional heap fields, `temperature_c` as a number or JSON `null`
- `EDL1_ERROR {...}` — fail-closed errors (`checksum_mismatch`, `incomplete_frame`, `unsupported_tensor_shape`, …)

Host preprocessing matches the student candidate sidecar contract: RGB, bilinear letterbox, fill `(114, 114, 114)`. Device-side quantization applies ImageNet mean/std then INT8/INT16 quantize via ESP-DL scales.

## Validator transcript vs telemetry scope

`--output` JSONL contains **only**:

1. Run header: `{record_type, schema_version, plan_id, runtime_artifact_sha256, target, runtime_name, runtime_version}` copied from the plan
2. One observation per plan row: `{record_type, index, image_sha256, logit, inference_ms}`

It does **not** include source paths, probabilities, labels, memory counters, or temperature. Richer device fields may appear on **stderr** only.

Evaluate with the parent skill:

```bash
python -m dinov3_classifier evaluate-hardware \
  --plan /path/to/hardware_plan.json \
  --candidate-onnx /path/to/candidate.onnx \
  --runtime-artifact /absolute/path/to/model.espdl \
  --observations /path/to/observations.jsonl \
  --output /path/to/hardware_result.json
```

## Threshold reselection / non-approval warning

`evaluate-hardware` always selects a **fresh** maximum-F1 threshold from device logits. That selected threshold is a measurement of the quantized runtime distribution, **not** an approval to deploy.

Passing AP / parity / latency gates still leaves `deployment_approved: false`. Do not treat gate pass, a new threshold, or this example as production sign-off. Deployment remains a separate, explicit human gate.

## Tests

No serial hardware or ESP-IDF required. Generated images only:

```bash
# from the dinov3_classifier_skill repo root, with .venv active
.venv/bin/python -m unittest discover \
  -s examples/hardware/esp32s3_espdl/tests \
  -v
```

Coverage includes FNV known vector, frame encoding, protocol parse/rejections, deterministic letterbox (wide/tall/fill/channel order), plan–manifest hash alignment, fragmented fake serial success, and atomic output preservation on failure.

## Gitignored artifacts

Build trees, managed components, sdkconfig locals, `.espdl` / ONNX / weights under `model/`, partial outputs, and observation/result JSONL are ignored. Commit only the public scaffold.
