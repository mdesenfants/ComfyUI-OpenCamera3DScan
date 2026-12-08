"""Local interactive viewer for any GLB produced by this package.

    python viewer/serve.py --model path/to/model.glb [--meta model.viewer.json] [--up 0,1,0] [--port 8791]

Then open http://127.0.0.1:8791/. The server binds to 127.0.0.1 only and serves exactly four things: the
viewer page, the vendored three.js files, the selected GLB (as /model.glb) and its metadata (as /meta.json).
With no --model, the page starts empty and the user can open a local .glb with the file picker; the file
is read in the browser and never sent to the server.

Metadata comes from, in order: built-in defaults, then the sidecar ``<model>.viewer.json`` if one exists or
the file given by --meta, then --up / --title. Recognised keys: ``title``, ``up_world`` (gravity-up of the GLB;
the viewer rotates it onto +Y), ``scope`` (e.g. "final_descriptive_all, in-sample"), ``units``,
``uncertainty_note``, ``provenance_codes`` and free-text ``notes``.
"""
import argparse
import json
import mimetypes
import re
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIME = {".json": "application/json", ".js": "text/javascript", ".html": "text/html; charset=utf-8",
        ".glb": "model/gltf-binary", ".png": "image/png", ".txt": "text/plain; charset=utf-8"}
DEFAULT_META = {"title": None, "up_world": [0.0, 1.0, 0.0], "scope": None, "units": None,
                "uncertainty_note": None, "notes": None,
                "provenance_codes": {"0": "measured", "1": "measured+prior", "2": "prior-only"}}


def load_meta(model=None, meta=None, up=None, title=None):
    out = dict(DEFAULT_META)
    sidecar = Path(meta) if meta else (Path(model).with_suffix(".viewer.json") if model else None)
    if meta and not sidecar.is_file():
        raise FileNotFoundError(f"--meta file not found: {sidecar}")
    if sidecar and sidecar.is_file():
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{sidecar} must contain a JSON object")
        out.update({k: v for k, v in data.items() if k in DEFAULT_META or k in ("model", "attributes", "provenance_vertex_fractions")})
    if up is not None:
        out["up_world"] = list(up)
    vec = out["up_world"]
    if not (isinstance(vec, list) and len(vec) == 3 and all(isinstance(x, (int, float)) for x in vec) and any(vec)):
        raise ValueError(f"up_world must be three numbers, not all zero: {vec!r}")
    out["title"] = title or out.get("title") or (Path(model).name if model else None)
    out["has_model"] = model is not None
    return out


def make_handler(model=None, meta=None, allow_shots=False, shots_dir=None):
    model = Path(model).resolve() if model else None
    meta_bytes = json.dumps(meta or load_meta(model)).encode("utf-8")
    vendor = (HERE / "vendor").resolve()
    shots_dir = Path(shots_dir) if shots_dir else HERE / "previews"

    class Handler(BaseHTTPRequestHandler):
        def resolve(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return HERE / "index.html"
            if path == "/model.glb":
                return model
            if path.startswith("/vendor/"):
                p = (HERE / path.lstrip("/")).resolve()
                if vendor in p.parents and p.is_file():
                    return p
            return None

        def send_body(self, body, ctype, head_only):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body) if isinstance(body, bytes) else body.stat().st_size))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if head_only:
                return
            if isinstance(body, bytes):
                self.wfile.write(body)
                return
            with open(body, "rb") as f:
                while chunk := f.read(1 << 20):
                    try:
                        self.wfile.write(chunk)
                    except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                        return

        def serve(self, head_only):
            if self.path.split("?", 1)[0] == "/meta.json":
                return self.send_body(meta_bytes, MIME[".json"], head_only)
            p = self.resolve()
            if p is None or not p.is_file():
                return self.send_error(404)
            self.send_body(p, MIME.get(p.suffix.lower(), mimetypes.guess_type(str(p))[0] or "application/octet-stream"), head_only)

        def do_GET(self):
            self.serve(False)

        def do_HEAD(self):
            self.serve(True)

        def do_POST(self):
            # Only with --allow-shots: saves a canvas PNG under a fixed name pattern, for scripted previews.
            name = self.path.split("?", 1)[0]
            ok = allow_shots and re.fullmatch(r"/shot/[a-z0-9_]{1,40}\.png", name) and self.headers.get("Host", "").startswith("127.0.0.1")
            n = int(self.headers.get("Content-Length", "0") or 0)
            if not ok or n <= 0 or n > 20 << 20:
                return self.send_error(403)
            data = self.rfile.read(n)
            if data[:8] != b"\x89PNG\r\n\x1a\n":
                return self.send_error(415)
            shots_dir.mkdir(parents=True, exist_ok=True)
            (shots_dir / name.rsplit("/", 1)[1]).write_bytes(data)
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    return Handler


class ExclusiveServer(ThreadingHTTPServer):
    # HTTPServer sets SO_REUSEADDR, which on Windows lets a second viewer silently share a busy port.
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def parse_up(text):
    try:
        vec = [float(x) for x in text.split(",")]
    except ValueError:
        vec = []
    if len(vec) != 3:
        raise argparse.ArgumentTypeError("--up needs three comma-separated numbers, e.g. --up=0,1,0")
    return vec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, help="GLB to show; omit to use the in-page file picker only")
    ap.add_argument("--meta", type=Path, help="viewer metadata JSON (default: <model>.viewer.json if present)")
    ap.add_argument("--up", type=parse_up, help="gravity-up of the GLB as x,y,z (use --up=-0.2,... for negatives)")
    ap.add_argument("--title")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--allow-shots", action="store_true", help="accept POST /shot/<name>.png from the page")
    ap.add_argument("--shots-dir", type=Path, help="where --allow-shots writes PNGs (default viewer/previews)")
    a = ap.parse_args(argv)
    if a.model and not a.model.is_file():
        ap.error(f"model not found: {a.model}")
    meta = load_meta(a.model, a.meta, a.up, a.title)
    try:
        server = ExclusiveServer(("127.0.0.1", a.port), make_handler(a.model, meta, a.allow_shots, a.shots_dir))
    except OSError as e:
        ap.error(f"port {a.port} is unavailable ({e.strerror or e}); pick another with --port")
    print(f"Viewer: http://127.0.0.1:{server.server_address[1]}/  model: {a.model.name if a.model else '(file picker)'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
