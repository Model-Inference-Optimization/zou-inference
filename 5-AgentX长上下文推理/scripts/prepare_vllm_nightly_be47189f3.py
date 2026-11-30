#!/usr/bin/env python3
"""Prepare a pinned official nightly inside task3; never initializes GPUs."""
from pathlib import Path
import urllib.request, hashlib, json, os, sys, subprocess, zipfile, email, datetime
root=Path("/home/zoujiarui/aiinfra/task3")
name="vllm-nightly-be47189f3"
commit="be47189f37f6162991366ff6b91539f6e9d1f432"
url="https://wheels.vllm.ai/"+commit+"/vllm-0.34.0rc1.dev302%2Bgbe47189f3-cp38-abi3-manylinux_2_28_x86_64.whl"
venvs=root/"runtime/venvs"
dest=venvs/name
wheel_dir=root/"runtime/wheels"/name
wheel_dir.mkdir(parents=True,exist_ok=True)
wheel=wheel_dir/"vllm-0.34.0rc1.dev302+gbe47189f3-cp38-abi3-manylinux_2_28_x86_64.whl"
if not wheel.exists():
    partial=wheel.with_suffix(".whl.part")
    digest=hashlib.sha256()
    print("Downloading official pinned nightly",url,flush=True)
    with urllib.request.urlopen(url,timeout=120) as response,partial.open("wb") as output:
        while True:
            chunk=response.read(8*1024*1024)
            if not chunk: break
            output.write(chunk); digest.update(chunk)
    partial.rename(wheel)
else:
    digest=hashlib.sha256(wheel.read_bytes())
with zipfile.ZipFile(wheel) as archive:
    metadata_name=next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
    metadata=archive.read(metadata_name)
    parsed=email.message_from_bytes(metadata)
expected="0.34.0rc1.dev302+gbe47189f3"
assert parsed["Version"]==expected,(parsed["Version"],expected)
record={"requested_version":expected,"commit":commit,"source":"official wheels.vllm.ai pinned commit","url":url,
 "wheel":str(wheel),"wheel_sha256":digest.hexdigest(),"wheel_bytes":wheel.stat().st_size,
 "requires_dist":parsed.get_all("Requires-Dist",[]),"prepared_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "environment":str(dest),"shared_environment_modified":False,"gpu_initialized":False}
(venvs/(name+"-wheel-metadata.json")).write_text(json.dumps(record,indent=2)+"\n")
print("Relevant dependencies", [x for x in record["requires_dist"] if any(t in x.lower() for t in ["torch","flashinfer","b12x","tilelang","triton"])],flush=True)
env=os.environ.copy()
env.pop("PYTHONPATH",None)
env.update({"UV_CACHE_DIR":str(root/"runtime/uv-cache"),"UV_LINK_MODE":"hardlink","UV_PYTHON_DOWNLOADS":"never","PYTHONNOUSERSITE":"1"})
uv="/home/zoujiarui/.local/bin/uv"
if not dest.exists():
    subprocess.run([uv,"venv",str(dest),"--python","/usr/bin/python3","--no-project"],env=env,check=True)
subprocess.run([uv,"pip","install","--python",str(dest/"bin/python"),"--index-url","https://pypi.org/simple",str(wheel)+"[b12x]"],env=env,check=True)
subprocess.run([uv,"pip","check","--python",str(dest/"bin/python")],env=env,check=True)
with (venvs/(name+"-requirements.lock.txt")).open("w") as f:
    subprocess.run([uv,"pip","freeze","--python",str(dest/"bin/python")],env=env,stdout=f,check=True)
probe="import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.executable,'sys_path':sys.path,'versions':{x:m.version(x) for x in ['vllm','torch','flashinfer-python','b12x','triton']}}))"
data=json.loads(subprocess.check_output([str(dest/"bin/python"),"-c",probe],env=env,text=True))
assert not any("/aiinfra/.venv/" in p for p in data["sys_path"]),data["sys_path"]
data.update(record);data["dependency_check"]="passed";data["gpu_runtime_verified"]=False
(venvs/(name+"-readiness.json")).write_text(json.dumps(data,indent=2)+"\n")
print("READY",dest/"bin/vllm",json.dumps(data["versions"]),flush=True)
