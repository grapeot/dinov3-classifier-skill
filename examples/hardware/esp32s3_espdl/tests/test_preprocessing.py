from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HOST_DIR = ROOT / "host"
if str(HOST_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_DIR))

import run_inference as ri  # noqa: E402


class PreprocessingTests(unittest.TestCase):
    def test_letterbox_wide_image(self) -> None:
        # 8x2 wide source into 4x4 canvas: scale by min(4/8, 4/2)=0.5 -> 4x1, centered vertically.
        source = Image.new("RGB", (8, 2), (0, 0, 0))
        for x in range(8):
            source.putpixel((x, 0), (255, 0, 0))
            source.putpixel((x, 1), (0, 255, 0))
        canvas = ri.letterbox_rgb_image(source, 4, 4)
        self.assertEqual(canvas.size, (4, 4))
        self.assertEqual(canvas.getpixel((0, 0)), ri.LETTERBOX_FILL_RGB)
        self.assertEqual(canvas.getpixel((0, 3)), ri.LETTERBOX_FILL_RGB)
        # Content band should occupy one centered row pair after thumbnail.
        non_fill = {
            (x, y): canvas.getpixel((x, y))
            for y in range(4)
            for x in range(4)
            if canvas.getpixel((x, y)) != ri.LETTERBOX_FILL_RGB
        }
        self.assertTrue(non_fill)
        ys = {y for (_, y) in non_fill}
        self.assertTrue(min(ys) >= 1)
        self.assertTrue(max(ys) <= 2)

    def test_letterbox_tall_image(self) -> None:
        # 2x8 tall source into 4x4: scale by min(4/2, 4/8)=0.5 -> 1x4, centered horizontally.
        source = Image.new("RGB", (2, 8), (0, 0, 0))
        for y in range(8):
            source.putpixel((0, y), (0, 0, 255))
            source.putpixel((1, y), (255, 255, 0))
        canvas = ri.letterbox_rgb_image(source, 4, 4)
        self.assertEqual(canvas.size, (4, 4))
        non_fill_xs = {
            x
            for y in range(4)
            for x in range(4)
            if canvas.getpixel((x, y)) != ri.LETTERBOX_FILL_RGB
        }
        self.assertTrue(non_fill_xs)
        self.assertLessEqual(max(non_fill_xs) - min(non_fill_xs), 1)
        self.assertEqual(canvas.getpixel((0, 0)), ri.LETTERBOX_FILL_RGB)
        self.assertEqual(canvas.getpixel((3, 0)), ri.LETTERBOX_FILL_RGB)

    def test_letterbox_fill_and_channel_order(self) -> None:
        # Exact-fit source: no fill bars; RGB channel order preserved in raw bytes.
        source = Image.new("RGB", (2, 2))
        source.putpixel((0, 0), (10, 20, 30))
        source.putpixel((1, 0), (40, 50, 60))
        source.putpixel((0, 1), (70, 80, 90))
        source.putpixel((1, 1), (100, 110, 120))
        canvas = ri.letterbox_rgb_image(source, 2, 2)
        self.assertEqual(canvas.getpixel((0, 0)), (10, 20, 30))
        self.assertEqual(canvas.getpixel((1, 1)), (100, 110, 120))
        payload = canvas.tobytes("raw", "RGB")
        self.assertEqual(
            list(payload),
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.png"
            source.save(path)
            raw = ri.letterbox_rgb_bytes(path, 2, 2)
            self.assertEqual(raw, bytes(payload))

    def test_letterbox_is_deterministic(self) -> None:
        source = Image.new("RGB", (5, 3), (12, 34, 56))
        first = ri.letterbox_rgb_image(source, 4, 4).tobytes()
        second = ri.letterbox_rgb_image(source, 4, 4).tobytes()
        self.assertEqual(first, second)

    def test_load_dimensions_from_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp) / "candidate.onnx.json"
            sidecar.write_text(
                json.dumps({"image_size_hw": [240, 320], "preprocessing": {"resize": "letterbox"}}),
                encoding="utf-8",
            )
            width, height = ri.load_dimensions(width=None, height=None, sidecar=sidecar)
            self.assertEqual((width, height), (320, 240))
            width, height = ri.load_dimensions(width=320, height=240, sidecar=sidecar)
            self.assertEqual((width, height), (320, 240))
            with self.assertRaises(ValueError):
                ri.load_dimensions(width=160, height=240, sidecar=sidecar)
            with self.assertRaises(ValueError):
                ri.load_dimensions(width=None, height=None, sidecar=None)


if __name__ == "__main__":
    unittest.main()
