import unittest

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

import orbit_generate_observers as o


class ObserverTests(unittest.TestCase):
    def test_splits_reject_buffered_registered_input_even_if_accepted_list_is_clean(self):
        split = {"fit_indices": list(range(73)), "validation_blocks": [[73, 78]], "validation_buffer_frames": 1,
                 "final_test_blocks": [[90, 92]], "final_test_buffer_frames": 4}
        frames = [{"encoded_index": i} for i in range(71)]
        o.check_indices(frames, split, list(range(72)))
        with self.assertRaisesRegex(ValueError, "non-training"):
            o.check_indices(frames, split, [*range(71), 72])

    def test_same_direction_prefers_complementary_surface_then_excludes_previous_panel(self):
        rows = [{"id": i, "direction_object_to_camera_sfm": [0, 0, 1], "elevation_deg": 15,
                 "sharpness_object": 10} for i in range(4)]
        visible = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]], bool)
        p, q = o.select_panels(rows, visible, (2, 2))
        self.assertEqual(p["source_ids"], [0, 2])
        self.assertEqual(q["source_ids"], [1, 3])
        self.assertEqual(p["steps"][1]["marginal_new_proxy_cells"], 2)

    def test_crop_homography_and_gl_projection_agree_off_axis(self):
        K = np.array([[780., 0, 540], [0, 772, 978], [0, 0, 1]])
        xy = np.array([[603, 400], [832, 440], [920, 660], [624, 713]])
        H, k2, turn = o.centered_camera(K, xy, 1.1, 1024)
        q = np.array([.88, -2.04, 4.])
        u = H @ K @ q
        gl = np.diag([1, -1, -1]) @ turn @ q
        calc = 512 + k2[0, 0] * np.array([gl[0], -gl[1]]) / -gl[2]
        np.testing.assert_allclose(calc, u[:2] / u[2], atol=1e-8)
        self.assertLess(float(np.max(np.abs(calc-512))), 512)

    def test_similarity_recovers_train_silhouettes_with_positive_scale(self):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        mesh.vertices *= [1, .6, .35]
        mesh.vertices[mesh.vertices[:, 0] > .55, 1] += .25
        M = np.eye(4)
        M[:3, :3] = 2.15 * Rotation.from_rotvec([.35, -.73, .13]).as_matrix()
        M[:3, 3] = [1.5, 2.3, 3.1]
        surface = o.moved(mesh.vertices, M)
        rows = []
        for i in range(8):
            position = M[:3, 3] + 8*o.unit([np.sin(i*.8), .5+.17*np.cos(i), np.cos(i*.8)])
            z = o.unit(M[:3, 3] - position)
            x = o.unit(np.cross(z, [0, 1, 0]))
            R = np.stack((x, np.cross(z, x), z))
            P = np.array([[110, 0, 40], [0, 110, 40], [0, 0, 1]]) @ np.column_stack((R, -R@position))
            row = {"id": i, "P": P, "gt": np.zeros((80, 80), "uint8")}
            row["gt"] = o.silhouette(surface, mesh.faces, row)
            rows.append(row)
        fit, _ = o.fit_similarity(mesh, surface, np.array([0., 1, 0]), rows)
        v = o.moved(mesh.vertices, fit)
        score = np.mean([o.mask_metrics(o.silhouette(v, mesh.faces, row), row["gt"], 1)[0] for row in rows])
        self.assertGreater(score, .90)
        self.assertGreater(np.linalg.det(fit[:3, :3]), 0)
        self.assertAlmostEqual(np.cbrt(np.linalg.det(fit[:3, :3])), 2.15, delta=.15)

    def test_mv_main_pose_is_canonical_without_changing_projections(self):
        rng = np.random.default_rng(42)
        poses = []
        for i in range(3):
            m = np.eye(4)
            m[:3, :3] = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
            m[:3, 3] = rng.normal(size=3) * .2 + [1, -3, .7]
            poses.append(m)
        p = {"inputs": [{"normalized_gl_camera_to_world": a.tolist()} for a in poses],
             "camera": {"basis_columns_sfm": np.eye(3).tolist(), "origin_sfm": [0, 0, 0], "scale_sfm": 1.}}
        points = rng.normal(size=(24, 3)) * .2
        o.rebase_main_view(p, points)
        c = p["camera"]
        world = (points-c["origin_sfm"]) @ np.asarray(c["basis_columns_sfm"]) / c["scale_sfm"]
        np.testing.assert_allclose(np.abs(world).max(), .47)
        for old, inp in zip(poses, p["inputs"]):
            new = np.array(inp["normalized_gl_camera_to_world"])
            a, b = o.moved(points, np.linalg.inv(old)), o.moved(world, np.linalg.inv(new))
            np.testing.assert_allclose(a[:, :2]/a[:, 2:], b[:, :2]/b[:, 2:], atol=1e-8)
        main = np.array(p["inputs"][0]["normalized_gl_camera_to_world"])
        np.testing.assert_allclose(main[[0, 2], 3], 0, atol=1e-9)
        self.assertLess(main[1, 3], 0)
        np.testing.assert_allclose(main[:3, :3], [[1, 0, 0], [0, 0, -1], [0, 1, 0]], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
