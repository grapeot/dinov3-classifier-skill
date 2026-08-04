"""Contact sheet generation for label auditing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def make_contact_sheet(
    labels: list[dict],
    output_dir: str | Path,
    grid_cols: int = 8,
    grid_rows: int = 6,
    thumb_size: tuple[int, int] = (160, 120),
    page_prefix: str = "page",
) -> list[Path]:
    """Generate contact sheet images from labeled images.

    Each page shows a grid of thumbnails with their labels printed on them.
    Returns list of generated contact sheet file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_page = grid_cols * grid_rows
    pages = []
    cell_w, cell_h = thumb_size
    label_bar_h = 20
    sheet_w = grid_cols * cell_w
    sheet_h = grid_rows * (cell_h + label_bar_h)

    for page_idx in range(0, len(labels), per_page):
        page_labels = labels[page_idx : page_idx + per_page]
        sheet = Image.new("RGB", (sheet_w, sheet_h), (255, 255, 255))

        for i, record in enumerate(page_labels):
            row = i // grid_cols
            col = i % grid_cols
            x = col * cell_w
            y = row * (cell_h + label_bar_h)

            try:
                img = Image.open(record["image"]).convert("RGB")
                img.thumbnail((cell_w, cell_h))
                sheet.paste(img, (x, y))
            except Exception:
                pass

            from PIL import ImageDraw
            draw = ImageDraw.Draw(sheet)
            label = record.get("label", "?")
            color = (0, 200, 0) if label == "yes" else (200, 0, 0) if label == "no" else (128, 128, 128)
            draw.rectangle([x, y + cell_h, x + cell_w, y + cell_h + label_bar_h], fill=color)
            draw.text((x + 5, y + cell_h + 2), label, fill=(255, 255, 255))

        page_num = page_idx // per_page + 1
        sheet_path = output_dir / f"{page_prefix}_{page_num:03d}.jpg"
        sheet.save(sheet_path, "JPEG", quality=90)
        pages.append(sheet_path)

    return pages