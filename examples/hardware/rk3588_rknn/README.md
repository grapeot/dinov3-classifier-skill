# RK3588 / RKNPU2 Scalar Classifier Example

Public-safe, bootstrap-ready harness for running a **single-input / single-scalar-logit** student candidate on Rockchip RK3588 (RKNPU2) and emitting the exact observation JSONL contract consumed by `dinov3-classifier evaluate-hardware`.

This directory contains **no** vendor headers, libraries, model weights, wheels, or binaries. You supply the RKNN-Toolkit2 conversion environment, the RKNPU2 runtime SDK, and your own candidate ONNX.

## What this example does

1. **`tools/prepare_inputs.py`** — Validates a path-free hardware plan against the original manifest and candidate ONNX sidecar, applies the supported static RGB bilinear letterbox + ImageNet normalization contract, and writes:
   - a canonical little-endian float32 **NHWC** input pack (`RKNNIN01`)
   - a path-free rows TSV (`index`, `image_sha256` only)
2. **`tools/convert_rknn.py`** — Lazy-imports `rknn.api.RKNN`, converts the candidate ONNX for `target_platform=rk3588` with **identity Toolkit mean/std** (calibration tensors are already normalized), checks every return code, always `release()`s, and atomically writes a public-safe `.rknn` + `.rknn.json` sidecar.
3. **`src/rknn_benchmark.cpp`** — Device runner: one input / one scalar output, queries tensor attrs, loads the pack + TSV rows, warms up, times **only** `rknn_run`, prints hardware-validator JSONL on **stdout**, diagnostics / stability summary on **stderr**.

Nothing here sets `deployment_approved: true`. A passing evaluate-hardware result is still a non-approval; quantized models need a freshly selected hardware threshold.

## Observation contract (stdout only)

Exactly one run header, then one observation per plan row, in order:

```json
{"record_type":"run","schema_version":1,"plan_id":"<plan-id>","runtime_artifact_sha256":"<sha256>","target":"<id>","runtime_name":"<id>","runtime_version":"<id>"}
{"record_type":"observation","index":0,"image_sha256":"<sha256>","logit":0.0,"inference_ms":1.0}
```

Redirect stdout to the observations file. Keep stderr (diagnostics / `stability_summary:`) out of that file.

## Input pack format

| Offset | Type | Field |
|--------|------|--------|
| 0 | 8 bytes | magic `RKNNIN01` |
| 8 | u64 LE | `n_rows` |
| 16 | u64 LE | `height` |
| 24 | u64 LE | `width` |
| 32 | u64 LE | `channels` (must be 3) |
| 40 | f32 LE × N | NHWC floats, row-major `[n_rows, height, width, 3]` |

## Rows file for the C++ runner

`prepare_inputs.py` writes the path-free **TSV** consumed directly by the runner:

```text
index	image_sha256
0	<64-hex>
1	<64-hex>
```

## Supported preprocessing

Only the student contract used by `dinov3_classifier` distillation:

- resize: letterbox (PIL bilinear thumbnail + centered paste)
- fill RGB: `(114, 114, 114)`
- input range: `[0, 1]` then ImageNet mean/std
- channel order: RGB
- layout for RKNN: float32 **NHWC**

Any other sidecar preprocessing is rejected.

## 1. Host tests (no SDK, no board)

```bash
# From this directory
python3 -m unittest discover -s tests -v

cmake -S . -B build -DRKNN_BUILD_RUNNER=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

`RKNN_BUILD_RUNNER` defaults to `OFF`, so macOS/x86 Linux CI can build `benchmark_stats` CTest without Rockchip headers.

## 2. ONNX → RKNN conversion (x86_64 Linux)

Rockchip RKNN-Toolkit2 is typically installed in an **x86_64 Linux** Python environment (Docker is fine). Do not commit toolkit wheels into this repo.

```bash
# Inside your toolkit venv / container
python3 tools/convert_rknn.py \
  --onnx /path/to/student_candidate.onnx \
  --calibration-list /path/to/calibration.txt \
  --output /path/to/student_candidate.rknn
```

`calibration.txt` lists one already-normalized calibration tensor path per line (for example float dumps matching the NHWC pack rows). Toolkit `mean_values` / `std_values` are forced to identity so the toolkit does not double-normalize.

On success you get:

- `student_candidate.rknn`
- `student_candidate.rknn.json` — public-safe sidecar binding source ONNX hash, RKNN hash, target `rk3588`, toolkit version, calibration list digest, and `deployment_approved: false` / `unapproved: true`

Conversion return codes are fail-closed; `release()` always runs.

## 3. Build the device runner

### Native build on RK3588

```bash
export RKNN_SDK_ROOT=/path/to/rknn-toolkit2-or-rknpu2-runtime
cmake -S . -B build-device \
  -DRKNN_BUILD_RUNNER=ON \
  -DRKNN_SDK_ROOT="${RKNN_SDK_ROOT}"
cmake --build build-device
```

### Cross-compile from x86 Linux

Use an aarch64 toolchain file and point `RKNN_SDK_ROOT` at the **aarch64** `librknnrt` + `rknn_api.h` tree:

```bash
cmake -S . -B build-cross \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/aarch64-toolchain.cmake \
  -DRKNN_BUILD_RUNNER=ON \
  -DRKNN_SDK_ROOT="${RKNN_SDK_ROOT}"
cmake --build build-cross
```

### Runtime library setup on device

```bash
# Example — adjust to your SDK layout
export LD_LIBRARY_PATH="/path/to/librknnrt/dir:${LD_LIBRARY_PATH}"
# Confirm: ldd build-device/rknn_benchmark | grep rknn
```

No sysfs paths, board hostnames, or product IDs are hard-coded in the runner.

## 4. End-to-end validation flow

### Create a hardware plan (parent package)

```bash
dinov3-classifier create-hardware-plan \
  --candidate-onnx ./student_candidate.onnx \
  --scores ./student_onnx_scores.npz \
  --manifest ./manifest_split.jsonl \
  --split validation \
  --runtime-artifact ./student_candidate.rknn \
  --target rk3588 \
  --runtime-name rknn \
  --runtime-version <toolkit-or-runtime-id> \
  --min-average-precision <min-ap> \
  --max-mean-absolute-probability-error <max-mae> \
  --max-latency-p95-ms <max-p95-ms> \
  --output ./hardware_plan.json
```

### Prepare inputs on a machine that can read the images

```bash
python3 tools/prepare_inputs.py \
  --plan ./hardware_plan.json \
  --manifest ./manifest_split.jsonl \
  --candidate-sidecar ./student_candidate.onnx.json \
  --output-pack ./inputs.pack \
  --output-rows ./rows.tsv
```

Copy `inputs.pack`, `rows.tsv`, and `student_candidate.rknn` to the board. Prefer not to copy raw images or labeled manifests to shared devices.

### Run on device (transcript redirection)

```bash
PLAN_ID=$(python3 -c 'import json;print(json.load(open("hardware_plan.json"))["plan_id"])')
RKNN_SHA=$(sha256sum student_candidate.rknn | awk '{print $1}')

./rknn_benchmark \
  --model ./student_candidate.rknn \
  --input-pack ./inputs.pack \
  --rows ./rows.tsv \
  --plan-id "${PLAN_ID}" \
  --runtime-artifact-sha256 "${RKNN_SHA}" \
  --target rk3588 \
  --runtime-name rknn \
  --runtime-version <same-id-as-plan> \
  --warmup 10 \
  --sustained-seconds 0 \
  1> observations.jsonl \
  2> runner_stderr.log
```

- **`--warmup N`** runs N untimed inferences before the measured pass.
- **`inference_ms`** is the wall time of `rknn_run` only (not including `inputs_set` / `outputs_get` bookkeeping beyond the timed span around `rknn_run`).
- Optional `--sustained-seconds S` and `--telemetry-out PATH` exercise longer runs; sustained stats go to stderr / telemetry, never to the observation JSONL.

### Evaluate (parent package)

```bash
dinov3-classifier evaluate-hardware \
  --plan ./hardware_plan.json \
  --candidate-onnx ./student_candidate.onnx \
  --runtime-artifact ./student_candidate.rknn \
  --observations ./observations.jsonl \
  --output ./hardware_result.json
```

Exit `0`: all inclusive gates passed. Exit `1`: valid result with `status: fail`. Schema/integrity errors raise and write no result.

## Threshold reselection and non-approval

`evaluate-hardware` always:

- derives a **new** maximum-F1 threshold from hardware logits
- reports parity at the candidate **source** threshold separately
- keeps `deployment_approved: false` on both plans and results

Never reuse a float ONNX threshold as a quantized deployment threshold. This example does not provide an approval or export gate.

## Gitignored outputs

Build trees, packs, RKNN artifacts, observations, calibration dumps, and local venvs are listed in `.gitignore`. Keep private images, labels, and production models outside git.

## Layout

```text
examples/hardware/rk3588_rknn/
  README.md
  .gitignore
  CMakeLists.txt
  src/benchmark_stats.hpp
  src/rknn_benchmark.cpp
  tools/prepare_inputs.py
  tools/convert_rknn.py
  tests/test_benchmark_stats.cpp
  tests/test_prepare_inputs.py
  tests/test_convert_rknn.py
```
