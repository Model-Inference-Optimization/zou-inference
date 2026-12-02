from pathlib import Path
import os,json
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
R=Path(__file__).resolve().parents[3]
if __name__=='__main__':
 from vllm.distributed.device_communicators.all_reduce_utils import can_actually_p2p
 pairs=[(i,j) for i in range(4) for j in range(4) if i!=j]
 flags=can_actually_p2p([x[0] for x in pairs],[x[1] for x in pairs])
 row={'visible':'0,1,2,3','actual_IPC_transfer_checks':dict(zip([f'{i}->{j}' for i,j in pairs],flags)),'passed':all(flags)}
 with (R/'results/ipc-peer-gate-001/summary.json').open('x') as f:json.dump(row,f,indent=2)
 print(json.dumps(row),flush=True)
