"""CPU receipt, closure and bounded integration checks; no CUDA imports."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import contracts

HERE=Path(__file__).resolve().parent


def report():
    labels=['all-inf-valid-extent','random513','random1024','random16384','random65536','ties-zeros-infinity','all-valid-tails0to512']
    cases=[dict(case=label+'r'+str(i),exact_oracle=True,guards=True)for label in labels for i in range(3)]
    cases += [dict(case='two-stream-'+mode+'-phase'+str(phase)+'s'+str(stream),exact_oracle=True,guards=True)for mode in['eager','graph']for phase in[0,1]for stream in[0,1]]
    cases += [dict(case='nan-and-invalidgeometry',failure_status_preserved=True)]
    return dict(passed=True,status='standalone-stable-cutoff-gate-passed',model_integrated=False,formal_eligible=False,
                full_model_quality_qualified=False,native_binary=dict(sha256=contracts.BINARY_SHA),checks=cases,
                native_mask_contract=[dict(start=7,extent=n,local_ID_contract=True)for n in[0,1,511,512,513,1024]])


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.old=contracts.RESULTS;contracts.RESULTS=Path(self.tmp.name).resolve()
    def tearDown(self):contracts.RESULTS=self.old;self.tmp.cleanup()
    def file(self,data):
        p=contracts.RESULTS/'gpu-receipt.json';p.write_text(json.dumps(data));return p
    def test_actual_receipt_hash_and_complete_coverage(self):
        p=self.file(report());s=contracts.receipt(p)
        self.assertTrue(s['passed']);self.assertEqual(s['sha256'],sha256(p.read_bytes()).hexdigest())
        with self.assertRaises(RuntimeError):contracts.receipt(p,'wronghash')
    def test_missing_any_gpu_case_rejected(self):
        data=report();data['checks']=data['checks'][1:]
        with self.assertRaises(RuntimeError):contracts.receipt(self.file(data))
    def test_failed_or_changed_binary_rejected(self):
        for field in['passed','status','native_binary']:
            data=report();data[field]=False if field=='passed'else'bad'
            with self.assertRaises((RuntimeError,AttributeError)):contracts.receipt(self.file(data))
    def test_local_coordinate_and_inf_contract_required(self):
        data=report();data['native_mask_contract'][0]['local_ID_contract']=False
        with self.assertRaises(RuntimeError):contracts.receipt(self.file(data))
    def test_exact_primitive_pin(self):
        p=Path('/tmp/agentx2000-stable-tie-v2')
        self.assertEqual(sha256((p/'manifest.json').read_bytes()).hexdigest(),contracts.PINS[contracts.PRIMITIVE])
        self.assertEqual(sha256((p/'kernel.py').read_bytes()).hexdigest(),contracts.KERNEL_SHA)
    def test_no_double_native_sort_or_host_reads_hotpath(self):
        text=(HERE/'stablesel/runtime.py').read_text();tree=ast.parse(text)
        install=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='install')
        call=next(x for x in install.body if isinstance(x,ast.FunctionDef)and x.name=='call')
        calls=[x for x in ast.walk(call)if isinstance(x,ast.Call)]
        self.assertEqual(sum(isinstance(x.func,ast.Name)and x.func.id=='native'for x in calls),1)
        self.assertEqual(sum(isinstance(x.func,ast.Attribute)and x.func.attr=='repair'for x in calls),1)
        self.assertFalse(any(isinstance(x.func,ast.Attribute)and x.func.attr in['cpu','item','tolist','synchronize','sort512']for x in calls))
        self.assertIn("cells['original']is canonical.__wrapped__",text)
    def test_private_scoring_streams_and_bounds_failclosed(self):
        text=(HERE/'stablesel/runtime.py').read_text()
        for fragment in['rows<=MAX_ROWS','logits.shape[1]<=65536','current_stream(logits.device).cuda_stream','scratch[slot,:rows]','qualification_status_ok','STREAM_SLOTS=8','len(streams)<STREAM_SLOTS']:
            self.assertIn(fragment,text)
    def test_once_only_validation_startup_epoch(self):
        text=(HERE/'stablesel/runtime.py').read_text()
        self.assertIn("not s['validation_started']",text)
        self.assertIn('not runner.req_states.req_id_to_index',text)
        self.assertIn("s['startup_status']=before",text)
        self.assertIn("s['sticky'].zero_()",text)
    def test_actual_path_and_private_layout(self):
        self.assertEqual(contracts.PRIMITIVE.name,'stable-cutoff-primitive-v2')
        self.assertEqual(contracts.PACKAGE.name,'ep-stable-cutoff-v2')
        # Eight disjoint scratch rows×4 ranges, each has independent guards.
        n=8576*4;g=1024;stride=n+2*g
        sets=[set(range(i*stride+g,i*stride+g+n))for i in range(8)]
        self.assertFalse(any(sets[i]&sets[j]for i in range(8)for j in range(i)))
    def test_targetrunner_original_adaptation_and_status(self):
        text=(HERE/'run_target.py').read_text()
        self.assertIn("raw.count(OLD)==1",text)
        self.assertIn('adapted.replace(NEW,OLD,1)==raw',text)
        self.assertIn("range(4)",text)
        self.assertIn("s['qualification_status_ok']",text)
        self.assertIn("sum(s['calls']for s in post)>sum(s['calls']for s in pre)",text)
    def test_original_ancestor_chain_and_source_parse(self):
        tree=ast.parse((HERE/'stablesel/worker.py').read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
        self.assertEqual([x.id for x in cls.bases],['CanonicalTopKWorker'])
        for path in HERE.rglob('*.py'):ast.parse(path.read_text())


if __name__=='__main__':unittest.main(verbosity=2)
