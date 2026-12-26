"""Local page for demo/xray_demo.py. Runs on this machine only (127.0.0.1).

Usage: python demo/app.py --weights DIR [--log FILE] [--port 8000]
DIR holds <run>/best.pt for the 15 runs. The log (default ~/xray-demo/log.jsonl)
keeps the file name, hashes, your label and the answers, not the image.
"""

import argparse
import base64
import datetime
import hashlib
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib
import numpy as np
from PIL import Image

from xray_demo import CONFIGS, Demo, Refused, tally

MAX_BYTES = 40 * 1024 * 1024
LABELS = ("pneumonia", "normal", "unknown")
PAGE = Path(__file__).with_name("page.html")


def png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay(image, heat):
    """Heat map over the X-ray, viridis at 50 % (as in the study's figures)."""
    grey = np.repeat(image[..., None], 3, axis=2) / 255
    colour = matplotlib.colormaps["viridis"](heat)[..., :3]
    return np.round(255 * (0.5 * grey + 0.5 * colour)).astype(np.uint8)


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def answer(demo, log, data, name, label):
    """Run one image, append it to the log, return what the page shows."""
    entry = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "file": name,
             "file_sha256": hashlib.sha256(data).hexdigest(), "label": label}
    out = {"label": label}
    try:
        r = demo.run(data)
    except Refused as e:
        entry["refused"] = out["refused"] = str(e)
    else:
        entry |= {k: r[k] for k in ("seen_in", "best_rho", "warnings", "runs")}
        entry["pixels_sha256"] = hashlib.sha256(r["image"].tobytes()).hexdigest()
        out |= {"warnings": r["warnings"], "runs": r["runs"], "image": png(r["image"]), "maps": {}}
        for c in CONFIGS:                   # seed 0, as in the study's Grad-CAM figures
            run = f"{c}_seed0"
            heat = demo.models.heatmap(r["image"], run, r["runs"][run]["pneumonia"])
            out["maps"][c] = None if heat is None else png(overlay(r["image"], heat))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    out["tally"] = tally(read_log(log))
    return out


def make_handler(demo, log):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, code, obj):
            self.send(code, json.dumps(obj).encode(), "application/json")

        def local(self):
            # refuse pages from other sites that try to reach this server
            port = self.server.server_address[1]
            hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and origin in (None, *(f"http://{h}" for h in hosts))

        def do_GET(self):
            path = urlparse(self.path).path
            if not self.local():
                self.send_json(403, {"error": "local use only"})
            elif path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/tally":
                with lock:
                    self.send_json(200, {"tally": tally(read_log(log)), "configs": CONFIGS})
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            label = q.get("label", [""])[0]
            size = self.headers.get("Content-Length", "")
            if not self.local():
                return self.send_json(403, {"error": "local use only"})
            if url.path != "/run" or label not in LABELS or not size.isdigit():
                return self.send_json(400, {"error": "bad request"})
            if int(size) > MAX_BYTES:
                self.close_connection = True
                return self.send_json(413, {"error": "The file is larger than 40 MB."})
            data = self.rfile.read(int(size))
            with lock:
                self.send_json(200, answer(demo, log, data, q.get("name", [""])[0], label))

        def log_message(self, *args):
            pass

    return Handler


def main():
    p = argparse.ArgumentParser(description="Try the study's trained models on your own chest X-ray.")
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--log", type=Path, default=Path.home() / "xray-demo/log.jsonl")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    print("Loading 15 models and the dataset index ...", flush=True)
    demo = Demo(a.weights)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(demo, a.log))
    print(f"Open http://127.0.0.1:{a.port}   (Ctrl+C stops it; log: {a.log})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
