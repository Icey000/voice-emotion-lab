"""Loopback-only microphone demo for the team's local integration check."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch

from .predictor import EmotionPredictor


def handler_for(predictor):
    assets = Path(__file__).with_name("web_assets")
    mutex = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, data):
            self.send_bytes(status, json.dumps(data, allow_nan=False).encode(), "application/json")

        def do_GET(self):
            if self.path == "/api/status":
                self.send_json(200, {"models": predictor.purposes})
            elif self.path in ("/", "/app.js", "/style.css"):
                name, mime = {"/": ("index.html", "text/html; charset=utf-8"),
                              "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                              "/style.css": ("style.css", "text/css; charset=utf-8")}[self.path]
                self.send_bytes(200, (assets/name).read_bytes(), mime)
            else:
                self.send_error(404)

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != "/api/predict":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/octet-stream":
                self.send_json(415, {"error": "Expected mono float32 PCM"})
                return
            try:
                rate = int(parse_qs(url.query).get("rate", ["0"])[0])
                size = int(self.headers.get("Content-Length", 0))
                if not 8000 <= rate <= 192000 or not 0 < size <= rate * 4 * 30 or size % 4:
                    raise ValueError("Send up to 30 seconds of mono float32 audio at 8–192 kHz")
                pcm = self.rfile.read(size)
                if len(pcm) != size:
                    raise ValueError("Incomplete audio")
                with mutex:
                    result = predictor.predict_wav(np.frombuffer(pcm, dtype="<f4"), rate)
                result["mel_db"] = result["mel_db"].round(3).tolist()
                self.send_json(200, result)
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("handoff/preview"),
                        help="Directory holding the model bundle, for example handoff/final_v2")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(EmotionPredictor(args.bundle))) as server:
        print(f"Voice Emotion Lab: http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
