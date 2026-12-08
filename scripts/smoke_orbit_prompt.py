"""Exercise an installed node via an isolated loopback Comfy instance, then stop only that instance."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import uuid


def main():
    p=argparse.ArgumentParser()
    for k in ("comfy","workspace","capture","stage-dir"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--target",choices=("ingest","consensus","overnight"),required=True)
    a=p.parse_args()
    out=a.stage_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    user=out/"user";user.mkdir(exist_ok=True)
    with socket.socket() as test:
        test.bind(("127.0.0.1",0));port=test.getsockname()[1]
    root=f"http://127.0.0.1:{port}"
    cmd=[sys.executable,str(a.comfy/"main.py"),"--listen","127.0.0.1","--port",str(port),"--cpu",
         "--disable-auto-launch","--disable-all-custom-nodes","--whitelist-custom-nodes","ComfyUI_OpenCamera3DScan",
         "--output-directory",str(out/"output"),"--user-directory",str(user)]
    with (out/"server.log").open("a") as log:
        proc=subprocess.Popen(cmd,cwd=a.comfy,stdout=log,stderr=subprocess.STDOUT,
                              env={**os.environ,"OPENCAMERA3D_WORKSPACE":str(a.workspace.resolve())})
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f"Comfy exited {proc.returncode}; see {out/'server.log'}")
                try:
                    with urllib.request.urlopen(root+"/object_info/FullSuiteOrbitScan",timeout=3) as r:
                        if "FullSuiteOrbitScan" not in json.load(r):
                            raise ValueError("Isolated installed node not available")
                    break
                except (ConnectionError,urllib.error.URLError):time.sleep(1)
            else:raise TimeoutError("Dedicated Comfy did not start")
            workflow=json.loads((a.workspace/"workflows"/"orbit_full_suite_overnight_api.json").read_bytes())
            workflow["1"]["inputs"].update(capture_path=str(a.capture.resolve()),stop_after=a.target)
            req=urllib.request.Request(root+"/prompt",json.dumps({"prompt":workflow,"client_id":str(uuid.uuid4())}).encode(),
                                       {"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=10) as r: pid=json.load(r)["prompt_id"]
            deadline=time.monotonic()+12*3600
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError("Dedicated Comfy exited during prompt")
                with urllib.request.urlopen(root+"/history/"+pid,timeout=10) as r:
                    result=json.load(r).get(pid)
                if result and result["status"]["completed"]:
                    (out/"history.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
                    print(pid,result["status"]["status_str"],result["outputs"],flush=True)
                    if result["status"]["status_str"]!="success":raise RuntimeError("Comfy prompt failed")
                    break
                if result and result["status"]["status_str"]=="error":
                    raise RuntimeError(str(result["status"]["messages"])[-3000:])
                time.sleep(2)
            else:raise TimeoutError("Dedicated Comfy prompt exceeded 12 hours")
        finally:
            if proc.poll() is None:proc.terminate()
            proc.wait(timeout=30)


if __name__=="__main__":
    main()
