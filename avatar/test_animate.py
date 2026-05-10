"""
test_animate.py — Integration tests for the talking-head animation backend.

Tests download small public-domain assets if they are not already present,
then call animate() and validate the output.

Run:
    python -m pytest test_animate.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Make sure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

# ---------------------------------------------------------------------------
# Fixtures — small public-domain face image + short WAV tone
# ---------------------------------------------------------------------------

def _download(url: str, dest: Path) -> None:
    """Download *url* to *dest* if it does not already exist."""
    if dest.exists():
        return
    import urllib.request  # noqa: PLC0415
    print(f"  Downloading {url} → {dest.name} …")
    urllib.request.urlretrieve(url, dest)


SAMPLE_DIR = Path(tempfile.gettempdir()) / "avatar_test_assets"


@pytest.fixture(scope="session", autouse=True)
def sample_assets(tmp_path_factory):
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # Tiny synthetic face PNG (pixelated but MediaPipe-detectable)
    face_path = SAMPLE_DIR / "test_face.png"
    if not face_path.exists():
        _create_synthetic_face(face_path)

    # Short 1-second WAV tone (440 Hz)
    audio_path = SAMPLE_DIR / "test_audio.wav"
    if not audio_path.exists():
        _create_sine_wav(audio_path, duration=2.0, freq=440.0)

    return {"face": face_path, "audio": audio_path}


def _create_synthetic_face(out_path: Path) -> None:
    """
    Attempt to download a Creative-Commons face image.
    Fall back to drawing a very rough programmatic face if download fails.
    """
    # WikiMedia Commons — small free portrait (Lena Söderberg crop ≈ 50 KB)
    url = "https://upload.wikimedia.org/wikipedia/en/7/7d/Lena_%28image%29.png"
    try:
        _download(url, out_path)
        return
    except Exception:
        pass

    # Fallback: draw a cartoon face with OpenCV so tests can at least run
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    img = np.ones((300, 300, 3), dtype=np.uint8) * 200  # grey background
    # Face oval
    cv2.ellipse(img, (150, 150), (100, 130), 0, 0, 360, (220, 180, 140), -1)
    # Eyes
    cv2.ellipse(img, (110, 120), (18, 10), 0, 0, 360, (60, 40, 20), -1)
    cv2.ellipse(img, (190, 120), (18, 10), 0, 0, 360, (60, 40, 20), -1)
    # Nose
    cv2.circle(img, (150, 160), 6, (180, 130, 100), -1)
    # Mouth (closed)
    cv2.ellipse(img, (150, 195), (28, 10), 0, 0, 180, (150, 80, 80), -1)
    cv2.imwrite(str(out_path), img)


def _create_sine_wav(out_path: Path, duration: float = 2.0, freq: float = 440.0) -> None:
    """Create a simple sine-wave WAV file."""
    import struct  # noqa: PLC0415
    import math  # noqa: PLC0415

    sample_rate = 16000
    n_samples = int(sample_rate * duration)
    amplitude = 16000

    samples = [int(amplitude * math.sin(2 * math.pi * freq * i / sample_rate))
               for i in range(n_samples)]

    with open(out_path, "wb") as f:
        # WAV header
        data_size = n_samples * 2
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        for s in samples:
            f.write(struct.pack("<h", s))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAnimate:
    """Integration tests for animate()."""

    def test_output_file_created(self, sample_assets, tmp_path):
        """animate() must create a non-empty MP4 file."""
        from animate_face import animate  # noqa: PLC0415

        out = tmp_path / "result.mp4"
        returned_path = animate(
            image_path=str(sample_assets["face"]),
            audio_path=str(sample_assets["audio"]),
            output_path=str(out),
            fps=24,
            enable_blink=True,
            enable_jitter=True,
        )
        assert Path(returned_path).exists(), "Output file does not exist"
        assert Path(returned_path).stat().st_size > 10_000, "Output file is suspiciously small"

    def test_duration_matches_audio(self, sample_assets, tmp_path):
        """Output video duration must be within 0.5 s of audio duration."""
        from animate_face import animate  # noqa: PLC0415
        from moviepy import VideoFileClip, AudioFileClip  # noqa: PLC0415

        out = tmp_path / "result_dur.mp4"
        animate(
            image_path=str(sample_assets["face"]),
            audio_path=str(sample_assets["audio"]),
            output_path=str(out),
            fps=24,
        )

        audio_dur = AudioFileClip(str(sample_assets["audio"])).duration
        video_dur = VideoFileClip(str(out)).duration

        assert abs(video_dur - audio_dur) < 0.5, (
            f"Duration mismatch: video={video_dur:.2f}s, audio={audio_dur:.2f}s"
        )

    def test_output_has_audio_stream(self, sample_assets, tmp_path):
        """Output MP4 must contain an audio stream."""
        from animate_face import animate  # noqa: PLC0415
        from moviepy import VideoFileClip  # noqa: PLC0415

        out = tmp_path / "result_aud.mp4"
        animate(
            image_path=str(sample_assets["face"]),
            audio_path=str(sample_assets["audio"]),
            output_path=str(out),
            fps=24,
        )
        clip = VideoFileClip(str(out))
        assert clip.audio is not None, "Output video has no audio stream"
        clip.close()

    def test_invalid_image_path_raises(self, sample_assets, tmp_path):
        from animate_face import animate  # noqa: PLC0415

        with pytest.raises(FileNotFoundError):
            animate("non_existent_image.jpg", str(sample_assets["audio"]), str(tmp_path / "x.mp4"))

    def test_no_blink_no_jitter(self, sample_assets, tmp_path):
        """Should succeed with optional effects disabled."""
        from animate_face import animate  # noqa: PLC0415

        out = tmp_path / "result_plain.mp4"
        animate(
            image_path=str(sample_assets["face"]),
            audio_path=str(sample_assets["audio"]),
            output_path=str(out),
            fps=24,
            enable_blink=False,
            enable_jitter=False,
        )
        assert Path(out).exists()
