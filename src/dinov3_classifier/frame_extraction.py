"""Video frame extraction from MP4 timelapse files."""

from __future__ import annotations

import subprocess
from pathlib import Path


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    fps: float = 1.0,
    quality: int = 95,
    prefix: str = "frame",
) -> list[Path]:
    """Extract frames from a video file using ffmpeg.

    Args:
        video_path: Path to the MP4 file.
        output_dir: Directory to save extracted frames.
        fps: Frames per second to extract (1.0 = 1 frame per second).
        quality: JPEG quality (1-100).
        prefix: Filename prefix for extracted frames.

    Returns:
        List of paths to extracted frame files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pattern = str(output_dir / f"{prefix}_%06d.jpg")
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-q:v", str(max(1, min(31, 31 - quality * 30 // 100))),
        pattern,
        "-y",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")

    frames = sorted(output_dir.glob(f"{prefix}_*.jpg"))
    return frames


def extract_frames_batch(
    video_dir: str | Path,
    output_dir: str | Path,
    fps: float = 0.1,
    quality: int = 95,
) -> dict[str, list[Path]]:
    """Extract frames from all MP4 files in a directory.

    Args:
        video_dir: Directory containing MP4 files.
        output_dir: Root output directory; one subdir per video.
        fps: Frames per second (default 0.1 = 1 frame per 10 seconds).

    Returns:
        Dict mapping video stem to list of frame paths.
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    results = {}

    for mp4 in sorted(video_dir.glob("*.mp4")):
        date_dir = output_dir / mp4.stem
        frames = extract_frames(mp4, date_dir, fps=fps, quality=quality, prefix=mp4.stem)
        results[mp4.stem] = frames
        print(f"  {mp4.name}: {len(frames)} frames -> {date_dir}")

    return results