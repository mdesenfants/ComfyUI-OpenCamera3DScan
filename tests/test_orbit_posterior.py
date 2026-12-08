"""Fast split, camera, label and fixture tests; --make-smoke generates a CPU-rasterized AD test target."""

import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import orbit_posterior as op


def fixture(out):
    out.mkdir(parents=True,exist_ok=True)
    m=trimesh.creation.icosphere(subdivisions=2,radius=.75)
    m.apply_scale([1.2,.83,.94])
    m.apply_translation([.12,-.08,3.2])
    v=np.asarray(m.vertices)
    m.vertex_attributes["_UNCERTAINTY"]=np.linspace(.002,.06,len(v),dtype="f")[:,None]
    m.vertex_attributes["_PROVENANCE"]=(np.arange(len(v))%3).astype("f")[:,None]
    m.visual.vertex_colors=np.tile([140,93,30,255],(len(v),1)).astype("B")
    (out/"prior.glb").write_bytes(m.export(file_type="glb"))
    rows=[]
    for i,angle in enumerate([-.12,0,.12,.24]):
        k=np.array([[84.,0,39.7],[0,93.,37.1],[0,0,1]])
        e=np.eye(4); e[:3,:3]=cv2.Rodrigues(np.array([.01,angle,.035]))[0]
        e[:3,3]=[-.05*i,.02*i,0]
        # Target is slightly different from the prior; independent CPU triangle coverage, no Mitsuba call.
        q=(v+[.022,-.012,0])@e[:3,:3].T+e[:3,3]
        uv=q[:,:2]/q[:,2:]*k[[0,1],[0,1]]+k[:2,2]
        mask=np.zeros((80,92),"B"); rgb=np.zeros((80,92,3),"B")
        for j in np.argsort(-q[m.faces,2].mean(1)):
            poly=np.rint(uv[m.faces[j]]*256).astype("i")
            l=max(0.,m.face_normals[j]@np.array([.55,-.4,-.7]))
            cv2.fillConvexPoly(mask,poly,255,shift=8)
            cv2.fillConvexPoly(rgb,poly,(int(48+30*l),int(120+60*l),int(146+85*l)),shift=8)
        cv2.imwrite(str(out/f"rgb{i}.png"),rgb); cv2.imwrite(str(out/f"mask{i}.png"),mask)
        rows.append(dict(encoded_index=i,image=f"rgb{i}.png",mask=f"mask{i}.png",extrinsic=e.tolist(),
                         intrinsic=k.tolist(),gyro_rate_rad_s=.15*i))
    (out/"dataset.json").write_text(json.dumps({"role":"fit-only","frames":rows[:3],
                    "K_convention":"OpenCV integer pixel centers"}),encoding="utf-8")
    (out/"heldout.json").write_text(json.dumps({"role":"validation","frames":rows[3:],
                    "K_convention":"OpenCV integer pixel centers"}),encoding="utf-8")
    return out


def verify_smoke(out):
    """CPU-side checks of the actual differentiated run (not a mocked integrator)."""
    d=json.loads((out/"posterior.json").read_bytes())
    assert d["fit_frames"]==3 and d["seed_count"]>=2 and d["projection_max_error_px"]<.01
    assert d["mean_final_fit_evaluation"]["iou"]["mean"]>.85
    assert d["shape_rms_spread_world"]["mean"]>0
    assert all(e["shape_nonzero_steps"]==3 and e["shape_grad_l2_max"]>0 for m in d["members"] for e in m["epochs"])
    m,c=op.read_mesh(out/"posterior.glb")
    prior,_=op.read_mesh(Path(d["mesh_prior"]))
    assert m.is_watertight and m.visual.material.roughnessFactor<1
    for k in ("_UNCERTAINTY","_PROVENANCE"):
        np.testing.assert_array_equal(m.vertex_attributes[k], prior.vertex_attributes[k])
    assert np.max(np.abs(m.vertices-prior.vertices))>1e-6
    assert np.any(m.vertex_attributes["_FIT_VIEWS"]>0)
    if (out.parent/"posterior-smoke-heldout"/"heldout.json").exists():
        s=json.loads((out.parent/"posterior-smoke-heldout"/"heldout.json").read_bytes())
        assert s["settings_sha256"]==d["settings_sha256"] and s["optimized_heldout_parameters"]==0
        assert [x["encoded_index"] for x in s["frames"]]==[3]


class ContractTest(unittest.TestCase):
    def test_spent_guard(self):
        self.assertTrue(op._holdout({"role":"validation-frozen"}))
        self.assertTrue(op._holdout({"spent_or_buffer":True}))
        self.assertFalse(op._holdout({"role":"fit-only","spent":False}))

    def test_scoped_split_and_corner_intrinsics(self):
        frame={"encoded_index":1,"image":"x","mask":"m","intrinsic":[[39,0,20],[0,38,19],[0,0,1]],
               "extrinsic":np.eye(4).tolist(),"gyro_rate_rad_s":0.}
        dataset=Mock()
        dataset.parent=Path(".")
        raw={"K_convention":"COLMAP corner-origin","frames":[frame,{**frame,"encoded_index":2,"split":"test"}]}
        dataset.read_bytes.return_value=json.dumps(raw).encode()
        rows,excluded,scope,_=op.load_frames(dataset,"a"*64)
        self.assertEqual((len(rows),excluded,scope),(1,[2],"train_only"))
        np.testing.assert_equal(rows[0]["k"][:2,2],[19.5,18.5])
        raw.update(fit_scope="final_descriptive_all",frozen_settings_sha256="b"*64)
        dataset.read_bytes.return_value=json.dumps(raw).encode()
        with self.assertRaisesRegex(ValueError,"frozen_settings"):
            op.load_frames(dataset,"a"*64)
        self.assertEqual(len(op.load_frames(dataset,"b"*64)[0]),2)

    def test_pbr_vertex_color_survives_scene_read(self):
        mesh=trimesh.creation.icosphere(subdivisions=1)
        mesh.visual=trimesh.visual.texture.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[255,255,255,255]))
        mesh.visual.vertex_attributes["color"]=np.tile([15,80,219,255],(len(mesh.vertices),1)).astype("B")
        for key in ["_PROVENANCE","_UNCERTAINTY"]:
            mesh.vertex_attributes[key]=np.zeros((len(mesh.vertices),1),"f")
        with patch.object(trimesh,"load_scene",return_value=mesh.scene()):
            _,color=op.read_mesh(Path("test.glb"))
        np.testing.assert_allclose(color[0],[15/255,80/255,219/255])

    def test_focal_angles_and_color_bounds(self):
        mask=np.zeros((22,20),"f");mask[4:14,3:9]=1
        pred=np.roll(mask,2,axis=1)
        k=np.array([[100,0,10],[0,100,11],[0,0,1]])
        xy,f=op.correct_camera(mask,pred,k,np.zeros(2),1.,0.)
        self.assertLess(xy[1],0)
        self.assertEqual(xy[0],0)
        self.assertEqual(f,1)
        img=np.ones((22,20,3),"f")*.4
        g=op.gains(np.zeros(4),img,img*[2,.2,1],mask)
        self.assertAlmostEqual(g[1:].sum(),0)
        self.assertLessEqual(np.abs(g[1:]).max(),.16)

    def test_pilot_and_distinct_production_schedules(self):
        a=argparse.Namespace(epochs=3,seeds=[17,41],base_resolution=48,resolution=224,base_spp=1,spp=8)
        self.assertEqual(op.schedule(a),[(48,1),(136,4),(224,8)])
        a.seeds=[17,17]
        with self.assertRaises(ValueError):
            op.schedule(a)


if __name__=="__main__":
    if sys.argv[1:2]==["--make-smoke"]:
        fixture(Path(sys.argv[2]))
    elif sys.argv[1:2]==["--verify-smoke"]:
        verify_smoke(Path(sys.argv[2]))
    else:
        unittest.main()
