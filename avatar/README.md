# Talking Head Animation Backend

Animate a static face image to appear as if it is speaking, synchronized to an audio file. Generates a smooth MP4 with embedded audio — no GPU or deep-learning model required.

---

## How It Works

| Step | What happens |
|---|---|
| 1. Face detection | MediaPipe Face Mesh locates 468 landmarks on the input image (runs once) |
| 2. Audio analysis | `librosa` computes per-frame RMS amplitude → smoothed mouth-open curve |
| 3. Frame rendering | For each frame, the mouth region is warped open/closed, blended back with a feathered mask; optional random blinks and Perlin-noise micro-jitter are added |
| 4. Video assembly | Frames are written to a silent MP4, then `moviepy` muxes the original audio for an exact duration match |

---

## Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
.\venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt
```

> **Note:** `mediapipe` requires Python 3.9–3.11. Use `python --version` to check.

---

## Quick Start (CLI)

```bash
python animate_face.py --image face.jpg --audio speech.mp3 --output output.mp4
```

All CLI flags:

| Flag | Default | Description |
|---|---|---|
| `--image` | *(required)* | Path to face image (JPEG/PNG) |
| `--audio` | *(required)* | Path to audio file (MP3/WAV) |
| `--output` | `output.mp4` | Output video path |
| `--fps` | `30` | Frames per second |
| `--no-blink` | off | Disable subtle eye blinks |
| `--no-jitter` | off | Disable micro head-jitter |

---

## Python API

```python
from animate_face import animate

out_path = animate(
    image_path="face.jpg",
    audio_path="speech.mp3",
    output_path="output.mp4",
    fps=30,
    enable_blink=True,   # subtle random blinks
    enable_jitter=True,  # micro head-motion
)
print(f"Video saved to: {out_path}")
```

---

## REST API (Flask)

Start the server:

```bash
python api.py                          # localhost:5000
python api.py --host 0.0.0.0 --port 8080
```

**`POST /animate`**  `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `image` | file | ✅ | JPEG or PNG face image (max 20 MB) |
| `audio` | file | ✅ | MP3 or WAV audio (max 50 MB) |
| `fps` | string | ❌ | Frames per second, 10–60, default `30` |
| `blink` | string | ❌ | `"true"` / `"false"`, default `"true"` |
| `jitter` | string | ❌ | `"true"` / `"false"`, default `"true"` |

Returns: `video/mp4` binary stream (`animated_face.mp4`).

### Example cURL

```bash
curl -X POST http://localhost:5000/animate \
     -F "image=@face.jpg" \
     -F "audio=@speech.mp3" \
     --output result.mp4
```

**`GET /health`** — Returns `{"status": "ok"}`.

---

## Running Tests

```bash
python -m pytest test_animate.py -v
```

The test suite auto-generates a synthetic face image and a 2-second sine-wave WAV so no manual assets are needed. It validates:

- Output file is created and non-empty.
- Video duration matches audio duration (within 0.5 s).
- Output MP4 contains an audio track.
- Invalid input paths raise `FileNotFoundError`.
- Works correctly with blink and jitter disabled.

---

## Input Requirements

- **Image:** Clear, front-facing photo with the face filling most of the frame. JPEG or PNG, any resolution.
- **Audio:** MP3 or WAV, any sample rate. Output video duration will equal the audio duration exactly.

---

## Output

- Format: H.264 / AAC MP4
- Resolution: identical to input image
- Duration: equals audio length
- Frame rate: configurable (default 30 fps)

---

## Project Structure

```
avatar/
├── animate_face.py   # Core animation engine
├── api.py            # Flask REST API
├── test_animate.py   # Integration tests
├── requirements.txt  # Python dependencies
└── README.md
```
