import unittest

import cv2
import numpy as np

import consensus_pose_base as pose
import consensus_pose_inputs as ci


class Fixture:
    K=pose.wk(1200.,540.,960.)
    D=np.array([-.04,0.,0.,0.])

    def __init__(self):
        rng=np.random.default_rng(42)
        self.xyz=rng.uniform([-1.,-1.6,3.8],[1.,1.6,6.],(150,3))

    def points(self,ids):
        return self.xyz[np.asarray(ids,dtype=int)]

    def gyro_error(self,w,a,i):
        return None


class RegistrationTests(unittest.TestCase):
    def test_withheld_points_can_veto_an_otherwise_exact_pnp(self):
        scene=Fixture()
        rv=np.array([.02,-.04,.01]);tv=np.array([.09,-.02,.16])
        xy=cv2.projectPoints(scene.xyz,rv,tv,scene.K,scene.D)[0][:,0]
        ids=np.arange(len(xy));obs=np.column_stack([ids,xy,np.full(len(ids),4),np.ones(len(ids))])
        row,evidence=pose.solve(scene,6,[obs])
        self.assertTrue(row["registered"])
        np.testing.assert_allclose(np.array(row["extrinsic"])[:3,3],tv,atol=1e-5)
        held=evidence[evidence[:,-1]==3,0].astype(int)
        obs[held,1:3]+=40.
        bad,_=pose.solve(scene,6,[obs])
        self.assertEqual(bad["reason"],"withheld_reprojection_failed")
        self.assertIsNone(bad["extrinsic"])

    def test_duplicate_anchor_votes_do_not_manufacture_landmarks(self):
        scene=Fixture()
        xy=cv2.projectPoints(scene.xyz[:5],np.zeros(3),np.zeros(3),scene.K,scene.D)[0][:,0]
        groups=[np.column_stack([np.arange(5),xy,np.full(5,a),np.ones(5)]) for a in range(10)]
        row,_=pose.solve(scene,11,groups)
        self.assertFalse(row["registered"])
        self.assertEqual(row["support"]["unique_points"],5)

    def test_spent_blocks_and_angular_revisits_are_not_training_data(self):
        # A near-zero heading must also buffer the last sector across the circular seam.
        yaw=np.full(ci.N,355.);yaw[[0,4,300]]=0
        spent,excluded,folds=ci.split_sets(yaw)
        self.assertIn(4,folds[0]["validation"])
        self.assertIn(300,folds[0]["validation"])
        self.assertIn(4,folds[-1]["buffer"])
        for f in folds:
            self.assertFalse(set(np.flatnonzero(excluded))&set(f["train"]+f["validation"]))
        self.assertTrue(spent[80] and excluded[72] and not spent[72])


if __name__=="__main__":
    unittest.main()
