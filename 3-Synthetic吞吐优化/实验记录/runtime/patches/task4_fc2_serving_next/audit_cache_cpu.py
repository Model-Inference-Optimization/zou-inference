"""Read saved activation and exact cache provenance; never imports device libraries."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2]
RUN="candidate-next-operators-20261121T092213Z-66d32168d14c"
activation=TASK4/"results"/RUN/"next-operator-activation.json"
cache=TASK4/"runtime/cache/xdg/b12x/compile"
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def expand(value):
 if isinstance(value,str):
  try:return expand(json.loads(value))
  except (ValueError,TypeError):return value
 if isinstance(value,list):return[expand(v)for v in value]
 if isinstance(value,dict):return{k:expand(v)for k,v in value.items()}
 return value
entries=[]
for prefix in ["9f/9face649","22/229832b9","cf/cf19bc7c","3e/3e3f0227"]:
 matches=list(cache.glob(prefix+"*.json"));assert len(matches)==1
 path=matches[0];record=json.loads(path.read_text());spec=expand(record["compile_spec_json"])
 launches=record["launch_metadata"];symbols=list(launches["launch_dynamic_smem_bytes"])
 entries.append(dict(path=str(path),sha256=sha(path),target_identity=record["target_identity"],compile_spec=spec,
  has_fc2_candidate=any("task4_fc2_metadatacandidate"in name for name in symbols),
  has_fc2_parent=any("b12xmoe_sharedkernelsw4a8_phase2"in name for name in symbols),
  has_fc1_candidate=any("task4_fc1_schedule"in name for name in symbols),launch_metadata=launches,
  FC2_compile_closure_key="task4.fc2.metadata.frontend"in record["compile_spec_json"]))
for row in entries[:2]:assert row["has_fc2_parent"]and row["has_fc1_candidate"]and not row["FC2_compile_closure_key"]
for row in entries[2:]:assert row["has_fc2_candidate"]and row["FC2_compile_closure_key"]
stats=json.loads(activation.read_text())["dp0_rpc"]
result=dict(status="saved_source_and_cache_evidence_verified",GPU_used=False,activation_path=str(activation),activation_sha256=sha(activation),saved_fc2_stats=stats["fc2"]["stats"],saved_fc1_stats=stats["fc1"]["stats"],cache_entries=entries,
 conclusion="Both excluded aliases have actual external phase2 parent symbols in saved native H4096/I2048/E64 compile manifests. The old module guard is a false negative for these reviewed supported contexts.",
 limits="Cache records are shared across ranks and generations; they do not count current DP0 calls.20/22 fallback includes inert phase2 objects for nonsplit frontends; do not call all20 missed executions or infer runtime sourceM workload mix. No runtime timing gain is established.")
(ROOT/"cache-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(dict(status=result["status"],cache_examples=len(entries),saved_fc2_stats=result["saved_fc2_stats"],GPU_used=False),indent=2))
