import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import orbit_batch as batch
import orbit_production as prod
from orbit_bill import bill_bbox_xyxy


class ProductionTests(unittest.TestCase):
    def test_generic_glb_grid_crossings_do_not_collapse_at_float32(self):
        from orbit_generic_field import posterior_surface
        x,y,z=np.mgrid[-4:5,-4:5,-4:5]
        sdf=9.+1e-6-(x*x+y*y+z*z)
        origin=np.full(3,300.)
        mesh,changed=posterior_surface(sdf,origin,1.)
        self.assertTrue(changed and mesh.is_watertight and mesh.is_winding_consistent)
        self.assertGreater(mesh.area_faces.min(),0.)
        self.assertFalse(posterior_surface(sdf+.5,origin,1.)[1])

    def test_bill_proxy_is_half_open_and_missing_is_not_imputed(self):
        image=np.zeros((20,30,3),"B"); mask=np.ones((20,30),"B")*255
        image[4:10,8:15]=[0,90,240]
        self.assertEqual(bill_bbox_xyxy(image,mask),[8,4,15,10])
        mask[4:10,8:15]=0
        self.assertIsNone(bill_bbox_xyxy(image,mask))

    def test_all_descriptive_rows_and_labels_bound_before_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); freeze=p/"settings.json"; freeze.write_bytes(b"frozen")
            def doc(name,value):
                path=p/name;batch.write_json(path,value);return path
            pose=[dict(encoded_index=i,registered=i!=2,spent=i==1,spent_or_buffer=i==1,extrinsic=[[i]]) for i in range(3)]
            src=doc("poses.json",dict(frames=pose))
            masks=doc("masks.json",dict(spec=dict(capture_sha256="capture"),rows=[
                dict(encoded_index=i,status=s) for i,s in enumerate(("ok","uncertain","ok"))]))
            data=dict(capture_sha256="capture",role="all accepted; not validation",mask_policy="ok_or_uncertain",
                      frames=[{**a,"mask_status":s} for a,s in zip(pose,("ok","uncertain"))])
            with patch.object(prod,"APPROVED_SETTINGS",batch.digest(freeze)):
                def bind():
                    prod.bind_descriptive(doc("dense.json",data),freeze,src,masks,p/"bound")
                bind()
                bound=json.loads((p/"bound"/"dataset.json").read_bytes())
                self.assertEqual(bound["fit_scope"],"final_descriptive_all")
                self.assertEqual(bound["frozen_settings_sha256"],batch.digest(freeze))
                data["frames"][1]["spent"]=False
                with self.assertRaisesRegex(ValueError,"spent label"):bind()
                data["frames"].pop()
                with self.assertRaisesRegex(ValueError,"joint usable"):bind()
                freeze.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"approved"):bind()

    def test_stage_rejects_modified_cached_worker_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);worker=p/"worker.py"
            worker.write_text("import sys,pathlib\n(pathlib.Path(sys.argv[-1])/'product').write_text('ok')\n")
            stage=batch.Stage("example",worker,(),(),("product",),"CPU")
            with patch.object(batch,"gpu_mib",return_value=200):
                result=batch.run_stage(p,stage,Path(sys.executable),11000,{})
                self.assertTrue(batch.run_stage(p,stage,Path(sys.executable),11000,{})["cache_hit"])
                (Path(result["directory"])/"product").write_text("other")
                with self.assertRaisesRegex(ValueError,"hash mismatch"):
                    batch.run_stage(p,stage,Path(sys.executable),11000,{})

    def test_completed_fit_cannot_be_relabelled_in_metric_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); data=p/"original.json"; mesh=p/"posterior.glb"; mesh.write_bytes(b"mesh")
            dev=p/"settings.json";batch.write_json(dev,{});seal=batch.digest(dev)
            raw=dict(fit_scope="train_only",uncertainty_units="sfm_world_units",metric_scale=None,frames=[])
            batch.write_json(data,raw)
            batch.write_json(p/"posterior.json",dict(inputs_key="bound",fit_scope="train_only",
                             settings_sha256=seal,glb_sha256=batch.digest(mesh)))
            batch.write_json(p/"fit_inputs.json",dict(key="bound",dataset=str(data),mesh=str(mesh),
                             dataset_sha256=batch.digest(data),mesh_sha256=batch.digest(mesh)))
            other=p/"candidate.json"
            batch.write_json(other,{**raw,"uncertainty_units":"metres"})
            with patch.object(prod,"APPROVED_SETTINGS",seal):
                self.assertFalse(prod.reusable_fit(p,other,mesh,"train_only"))


if __name__=="__main__":
    unittest.main()
