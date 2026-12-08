import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import orbit_mask_observer as m


class MaskObserverTests(unittest.TestCase):
    def test_chunks_reset_at_every_fold_and_spent_boundary(self):
        folds = {"spent_indices":[5], "spent_or_buffer_indices":[4,5,6], "folds":[
            {"fold":0, "train":[0,1,7,8,9], "validation":[3], "buffer":[2]},
            {"fold":1, "train":[2,3,7,8,9], "validation":[0,1], "buffer":[]}]}
        legacy = {"final_test_blocks":[[5,5]],"final_test_buffer_frames":1,
                  "validation_blocks":[[8,8]],"validation_buffer_frames":0}
        roles, chunks, _ = m.roles_and_chunks(10,folds,legacy,3)
        self.assertEqual(chunks,[[0,1],[2,2],[3,3],[4,4],[5,5],[6,6],[7,7],[8,8],[9,9]])
        self.assertEqual(roles[4], ("spent_buffer", ()))
        folds["folds"][0]["train"].append(5)
        with self.assertRaises(ValueError):
            m.roles_and_chunks(10,folds,legacy,3)

    def test_missing_frame_does_not_acquire_neighbors_mask(self):
        data = {"frames":[{"sha256":"a","index":i} for i in range(3)]}
        args = SimpleNamespace(capture_json=Path("capture.json"), stage_dir=Path("."))
        raw = np.zeros((60,60,3),np.uint8)
        raw[22:44,20:43] = [10,180,220]
        fallback_mask = np.zeros((60,60),np.uint8)
        fallback_mask[22:44,20:43] = 255
        sampler = iter(enumerate([fallback_mask]*3))
        def fake():
            yield from sampler
        def source(p, r):
            if r["index"]==1:
                raise FileNotFoundError("missing")
            return raw
        with patch.object(m,"photo",side_effect=source), patch.object(m,"propagate",return_value=fake()), \
                patch.object(m,"fallback",return_value=fallback_mask), patch.object(m,"png",return_value="hash"):
            obs = list(m.chunk_rows(args,data,(0,2),[("unspent",("train",))]*3,
                                    [0],{},object(),None))
        self.assertEqual(obs[1]["status"],"missing")
        self.assertIsNone(obs[1]["mask"])
        self.assertIsNone(obs[1]["dependency_range_inclusive"])
        self.assertEqual(obs[2]["dependency_range_inclusive"],[2,2])
        self.assertEqual(obs[2]["method"],"color_grabcut_fallback")
        self.assertEqual(obs[2]["agreement_status"],"not_sampled")

    def test_empty_inference_is_not_a_valid_observation(self):
        with self.assertRaises(ValueError):
            m.assess(np.zeros((40,60,3),np.uint8),np.zeros((40,60),np.uint8))
        with self.assertRaises(ValueError):
            m.fallback(np.zeros((40,60,3),np.uint8))

    def test_forward_dependency_starts_at_chunk_not_start_of_movie(self):
        image = np.zeros((60,60,3),np.uint8)
        image[20:40,18:38] = [10,180,220]
        mask = np.zeros((60,60),np.uint8)
        mask[20:40,18:38] = 255
        data = {"frames":[{"sha256":"a","index":i} for i in range(5)]}
        args = SimpleNamespace(capture_json=Path("capture.json"), stage_dir=Path("."))
        with patch.object(m,"photo",return_value=image), \
                patch.object(m,"propagate",return_value=((k,mask) for k in range(2))), \
                patch.object(m,"png",return_value="hash"):
            obs = list(m.chunk_rows(args,data,(3,4),[("unspent",("validation",))]*5,
                                    [2],{},object(),None))
        self.assertEqual([r["dependency_range_inclusive"] for r in obs],[[3,3],[3,4]])
        self.assertEqual(obs[1]["eval_folds"],[2])
        self.assertEqual(obs[1]["train_folds"],[])
        self.assertEqual(obs[1]["method"],"sam2.1_tiny")


if __name__ == "__main__":
    unittest.main()
