import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "viewer"
sys.path.insert(0, str(VIEWER))
import serve  # noqa: E402


class ViewerServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name) / "scan.glb"
        self.model.write_bytes(b"glTF" + b"\0" * 16)

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, meta):
        server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(self.model, meta))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def get(self, url):
        try:
            with urllib.request.urlopen(url) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""

    def test_sidecar_then_cli_override(self):
        self.model.with_suffix(".viewer.json").write_text(json.dumps({"up_world": [0, 0, 1], "scope": "in-sample", "secret_path": "x"}))
        meta = serve.load_meta(self.model)
        self.assertEqual(meta["up_world"], [0, 0, 1])
        self.assertEqual(meta["title"], "scan.glb")
        self.assertNotIn("secret_path", meta)
        self.assertEqual(serve.load_meta(self.model, up=[0, 1, 0], title="T")["up_world"], [0, 1, 0])
        with self.assertRaises(ValueError):
            serve.load_meta(self.model, up=[0, 0, 0])

    def test_serves_only_page_vendor_model_and_meta(self):
        base = self.start(serve.load_meta(self.model))
        self.assertEqual(self.get(base + "/model.glb"), (200, self.model.read_bytes()))
        status, body = self.get(base + "/meta.json")
        self.assertEqual((status, json.loads(body)["title"]), (200, "scan.glb"))
        self.assertEqual(self.get(base + "/")[0], 200)
        self.assertEqual(self.get(base + "/vendor/three.LICENSE.txt")[0], 200)
        for path in ("/serve.py", "/vendor/../serve.py", "/vendor/%2e%2e/serve.py", "/scan.glb"):
            self.assertEqual(self.get(base + path)[0], 404, path)

    def test_without_model_page_uses_file_picker(self):
        meta = serve.load_meta(None)
        self.assertFalse(meta["has_model"])
        server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(None, meta))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.assertEqual(self.get(f"http://127.0.0.1:{server.server_address[1]}/model.glb")[0], 404)

    def test_shots_disabled_by_default(self):
        base = self.start(serve.load_meta(self.model))
        req = urllib.request.Request(base + "/shot/a.png", data=b"\x89PNG\r\n\x1a\n", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 403)

    def test_refuses_port_already_in_use(self):
        busy = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(self.model, serve.load_meta(self.model)))
        self.addCleanup(busy.server_close)
        with mock.patch.object(serve.ExclusiveServer, "serve_forever", side_effect=AssertionError("bound a busy port")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                serve.main(["--model", str(self.model), "--port", str(busy.server_address[1])])


class ShareGlbTest(unittest.TestCase):
    def test_decimation_slivers_are_dropped_but_closed_bodies_kept(self):
        import numpy as np
        sys.path.insert(0, str(VIEWER.parent / "scripts"))
        import share_glb
        tetra = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
        second = tetra + 4
        sliver = np.array([[8, 9, 10], [8, 10, 11]])
        faces, removed = share_glb.drop_slivers(np.concatenate([tetra, second, sliver]))
        self.assertEqual(removed, 2)
        self.assertEqual(len(faces), 8)
        self.assertFalse(np.isin(faces, [8, 9, 10, 11]).any())

if __name__ == "__main__":
    unittest.main()
