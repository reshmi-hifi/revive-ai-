"""
api.py — Flask REST endpoint for the talking-head animation backend.

Endpoint
--------
POST /animate
  Content-Type: multipart/form-data
  Fields:
    image  : (file) JPEG or PNG face image
    audio  : (file) MP3 or WAV audio file
    fps    : (optional, int, default=30) frames per second
    blink  : (optional, bool, default=true) enable subtle blink
    jitter : (optional, bool, default=true) enable micro head-jitter

Response
--------
  200 OK  Content-Type: video/mp4  (streams the rendered MP4)
  400 Bad Request  (missing or invalid inputs)
  500 Internal Server Error  (face not detected, processing failed)

Usage
-----
  python api.py                        # default port 5000
  python api.py --port 8080
  python api.py --host 0.0.0.0 --port 5000
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from flask import Flask, Response, jsonify, request, stream_with_context

from animate_face import animate

app = Flask(__name__)

# Maximum upload sizes (bytes)
MAX_IMAGE_MB = 20
MAX_AUDIO_MB = 50
app.config["MAX_CONTENT_LENGTH"] = (MAX_IMAGE_MB + MAX_AUDIO_MB) * 1024 * 1024

ALLOWED_IMAGE = {".jpg", ".jpeg", ".png"}
ALLOWED_AUDIO = {".mp3", ".wav", ".m4a", ".ogg"}


def _save_upload(file_storage, allowed_exts: set[str], prefix: str) -> str:
    """Save a werkzeug FileStorage to a temp file, return its path."""
    suffix = Path(file_storage.filename).suffix.lower()
    if suffix not in allowed_exts:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Allowed: {', '.join(sorted(allowed_exts))}"
        )
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(fd)
    file_storage.save(path)
    return path


@app.route("/animate", methods=["POST"])
def animate_endpoint():
    """Accept image + audio, return animated MP4."""
    # ---- Validate inputs ---------------------------------------------------
    if "image" not in request.files:
        return jsonify({"error": "Missing 'image' field in multipart form."}), 400
    if "audio" not in request.files:
        return jsonify({"error": "Missing 'audio' field in multipart form."}), 400

    fps_str = request.form.get("fps", "30")
    try:
        fps = int(fps_str)
        if not (10 <= fps <= 60):
            raise ValueError()
    except ValueError:
        return jsonify({"error": "'fps' must be an integer between 10 and 60."}), 400

    enable_blink  = request.form.get("blink",  "true").lower() != "false"
    enable_jitter = request.form.get("jitter", "true").lower() != "false"

    image_tmp = audio_tmp = output_tmp = None
    try:
        # ---- Save uploads to temp files ------------------------------------
        try:
            image_tmp = _save_upload(request.files["image"], ALLOWED_IMAGE, "img_")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        try:
            audio_tmp = _save_upload(request.files["audio"], ALLOWED_AUDIO, "aud_")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        # ---- Run animation -------------------------------------------------
        fd, output_tmp = tempfile.mkstemp(prefix="anim_out_", suffix=".mp4")
        os.close(fd)

        try:
            animate(
                image_path=image_tmp,
                audio_path=audio_tmp,
                output_path=output_tmp,
                fps=fps,
                enable_blink=enable_blink,
                enable_jitter=enable_jitter,
            )
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 422   # face not detected

        # ---- Stream the MP4 back -------------------------------------------
        def generate():
            with open(output_tmp, "rb") as fh:
                while chunk := fh.read(64 * 1024):
                    yield chunk
            # Clean up after streaming
            for p in [image_tmp, audio_tmp, output_tmp]:
                try:
                    if p and os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass

        filename = "animated_face.mp4"
        headers = {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Type": "video/mp4",
        }
        return Response(stream_with_context(generate()), headers=headers, status=200)

    except Exception as exc:  # pylint: disable=broad-except
        for p in [image_tmp, audio_tmp, output_tmp]:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
        return jsonify({"error": f"Internal error: {exc}"}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the talking-head animation API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print(f"Starting API on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)
