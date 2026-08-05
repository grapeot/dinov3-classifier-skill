# Model placement

This example does not ship a model binary.

## Expected input

Provide a target-specific ESP-DL artifact (`.espdl`) produced for **ESP32-S3** with:

- RGB888 HWC input at a fixed height/width
- INT8 or INT16 quantized activations
- **exactly one scalar output** (single logit)

Place the file anywhere outside git if you prefer. Pass its path at build time:

```bash
-DESPDL_MODEL_FILE=/absolute/path/to/model.espdl \
-DESPDL_MODEL_WIDTH=<width> \
-DESPDL_MODEL_HEIGHT=<height>
```

## Conversion boundary

Upstream training in `dinov3_classifier` exports a float ONNX student candidate. Turning that ONNX into an ESP32-S3 `.espdl` requires Espressif’s ESP-PPQ / ESP-DL conversion tools and a representative calibration set.

This example **does not bundle a converter**. Do not assume a one-command path from ONNX to board-ready `.espdl` exists here. Keep conversion scripts, calibration images, and private weights outside this tree and out of git.

## Sidecar dimensions

If you keep a candidate ONNX sidecar from `export-student-candidate`, its `image_size_hw` is `[height, width]`. The host runner accepts those dimensions via `--height` / `--width` or `--sidecar`.
