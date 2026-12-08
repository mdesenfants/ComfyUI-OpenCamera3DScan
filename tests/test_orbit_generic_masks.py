import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import orbit_generic_masks as g


class GenericForegroundTests(unittest.TestCase):
    def test_competing_and_truncated_components_never_become_single_object(self):
        p = np.zeros((120,100),np.float32)
        p[40:62,18:38] = .95
        p[42:64,60:82] = .98
        self.assertIn("competing_salient_components",g.choose_component(p)[2])
        self.assertIsNone(g.choose_component(p)[0])
        p[:]=0
        p[40:72,:25]=.98
        self.assertIn("border_or_truncation",g.choose_component(p)[2])

    def test_local_hand_veto_and_temporal_identity_jump(self):
        p = np.zeros((120,100),np.float32)
        p[40:72,32:65]=.96
        mask,desc,reasons=g.choose_component(p)
        self.assertFalse(reasons)
        self.assertTrue(g.hand_contact(mask,[([23,44,12,16],.91)]))
        self.assertFalse(g.hand_contact(mask,[([1,1,9,10],.94)]))
        moved={**desc,"center":[.88,.5]}
        self.assertFalse(g.temporal(desc,moved)["consistent"])
        self.assertTrue(g.temporal(desc,desc)["consistent"])

    def test_capture_input_dirs_are_refused(self):
        cap=Path("test_input")/"capture.json"
        with self.assertRaises(ValueError):
            g.safe_stage(cap.parent,cap)
        with self.assertRaises(ValueError):
            g.safe_stage(cap.parent/"frames",cap)
        g.safe_stage(Path("test_output")/"masks",cap)


if __name__=="__main__":
    unittest.main()
