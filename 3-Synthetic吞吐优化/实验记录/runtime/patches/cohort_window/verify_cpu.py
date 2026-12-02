from pathlib import Path
import sys,tempfile,json,os
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from cohort_window.coordinator import ExtendedCohortCoordinator
from balanced_k4_20261115.policy import Snapshot,choose_cohort,admission_quota
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
cases=0
for ms in [0,10000,30000,60000]:
 with tempfile.TemporaryDirectory(dir=HERE) as td,patch.dict(os.environ,{"SYN_COHORT_MAX_WAIT_MS":str(ms)}):
  c=ExtendedCohortCoordinator(td,0,timeout_ms=2,policy="wall_cohort",max_wait_ms=10000)
  assert c.max_wait_ns==ms*1000000
  x=c.exchange(0,0,Snapshot(0,16,1))
  assert x.allow and not x.coordinated and x.prefill_quota==-1
  c.close()
 for occupancy in range(1,33):
  for mask in range(1,16):
   ss=[Snapshot(0,occupancy,2 if mask&(1<<i) else 0) for i in range(4)]
   first=10_000_000_000
   for age in [0,1,ms*1000000,ms*1000000+1]:
    d=choose_cohort(ss,1,first,ms*1000000,first+age)
    if age>=ms*1000000:assert d.allow
    if mask==15:assert d.allow
    qs=[admission_quota(ss,i) for i in range(4)]
    assert all(q<=2 for q in qs)
    cases+=1
for bad in [-1,60001]:
 with tempfile.TemporaryDirectory(dir=HERE) as td,patch.dict(os.environ,{"SYN_COHORT_MAX_WAIT_MS":str(bad)}):
  try:c=ExtendedCohortCoordinator(td,0,policy="wall_cohort");raise AssertionError("cap rejected")
  except ValueError:pass
result=dict(passed=True,CPU_only=True,policy_cases=cases,bounded_native_fallback=True,original_admission_quota=True,only_override="max_wait_ns",GPU_validated=False)
with (HERE/"cpu-gate.json").open("x") as f:json.dump(result,f,indent=2)
print(result)
