"""Photo colour of fid_provenance: empty most-frontal slots must never be averaged in as black."""
import json
import unittest

from test_fid_fixtures import make_manifest, run_script, scratch

COLOUR_SLOTS = r"""
import json
import numpy as np
import fid_provenance as fp
V = np.array([[0, 0, 0], [5, 0, 0], [10, 0, 0], [0.1, 0, 0], [20, 0, 0], [20.2, 0, 0]], float)
cos = np.full((6, 3), -1.0, np.float32)
col = np.zeros((6, 3, 3), np.uint8)
cos[0, 0], col[0, 0] = 0.9, (200, 100, 50)                         # one frame
cos[1, :2], col[1, :2] = (0.9, 0.8), [(200, 100, 50), (100, 50, 24)]  # two frames
cos[2], col[2] = (0.9, 0.8, 0.7), [(10, 20, 30), (30, 20, 10), (20, 90, 0)]
cos[4, 1], col[4, 1] = 0.9, (7, 8, 9)                              # one frame, filled in a later slot
cos[5, 0], col[5, 0] = 0.2, (1, 1, 1)                              # below FACING_MIN: not a sample
colour, have = fp.photo_colour(V, cos, col)
print(json.dumps({"colour": colour.tolist(), "have": have.tolist()}))
"""

SPHERE_ONE_FRAME = r"""
import json
import numpy as np
import trimesh
import fid_provenance as fp
from fid_common import Rig
rig = Rig()
mesh = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
frame = sorted(rig.E)[0]
r = fp.analyse(mesh, rig, [frame], fp.auto_depth_tol(rig, mesh, [frame]), log=lambda *a: None)
uv, _ = rig.project(np.asarray(mesh.vertices), frame)
img = rig.image(frame)
h, w = img.shape[:2]
seen = r["seen"]
px = img[np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1), np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)][:, ::-1]
print(json.dumps({"n": len(seen), "seen": int(seen.sum()), "count_max": int(r["count"].max()),
                  "black_seen": int((r["colour"][seen].max(1) == 0).sum()),
                  "black_unseen": int((r["colour"][~seen].max(1) == 0).sum()),
                  "seen_matches_photo": bool((r["colour"][seen] == px[seen]).all()),
                  "prior_only_unseen": bool((r["prov"][~seen] == 2).all())}))
"""


class PhotoColourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch("fid provenance ")
        cls.manifest = make_manifest(cls.tmp.name, "colour sphere", size=(320, 240), n_az=4, elevations=(20,))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_code(self, code):
        done = run_script(["-c", code], self.manifest)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_median_uses_only_filled_slots(self):
        out = self.run_code(COLOUR_SLOTS)
        colour, have = out["colour"], out["have"]
        self.assertEqual(have, [True, True, True, False, True, False])
        self.assertEqual(colour[0], [200, 100, 50])   # a single view keeps its colour (was median(a, 0, 0) = black)
        self.assertEqual(colour[1], [150, 75, 37])    # two views: their median, not min(a, b) against a black slot
        self.assertEqual(colour[2], [20, 20, 10])     # three views: unchanged per-channel median
        self.assertEqual(colour[4], [7, 8, 9])
        self.assertEqual(colour[3], [200, 100, 50])   # unseen copies the nearest seen vertex's fixed colour
        self.assertEqual(colour[5], [7, 8, 9])

    def test_vertices_seen_by_one_frame_keep_that_frames_colour(self):
        out = self.run_code(SPHERE_ONE_FRAME)
        self.assertGreater(out["seen"], 100)
        self.assertLess(out["seen"], out["n"])
        self.assertEqual(out["count_max"], 1)
        self.assertEqual(out["black_seen"], 0)
        self.assertEqual(out["black_unseen"], 0)
        self.assertTrue(out["seen_matches_photo"])
        self.assertTrue(out["prior_only_unseen"])


if __name__ == "__main__":
    unittest.main()
