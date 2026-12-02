import ast,hashlib,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
import generate,gate

HERE=Path(__file__).resolve().parent


class AdmissionCPU(unittest.TestCase):
    def test_generated_candidate_exact_single_grid_change(self):
        value=generate.generate();ast.parse(value)
        self.assertEqual(value,(HERE/'candidate.py').read_text())
        self.assertEqual(value.count('cutlass.min(max_active_clusters, Int32(160))'),1)
        self.assertEqual(value.count('max_active_clusters'),6)
        self.assertEqual(value.count('cooperative=True'),1)

    def test_materialized_phase_launches_unchanged(self):
        text=(HERE/'native-dynamic.txt').read_text();tree=ast.parse(text)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='MoEDynamicKernelBackend')
        call=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='__call__')
        source='\n'.join(text.splitlines()[call.lineno-1:call.end_lineno])
        marker='if cutlass.const_expr(self.external_materialized_fc1):'
        self.assertEqual(source[source.index(marker):].strip(),generate.generate()[generate.generate().index(marker):].strip())

    def test_requires_observed_counts_and_exact_evidence(self):
        with tempfile.TemporaryDirectory()as directory:
            evidence=Path(directory)/'actual.json';evidence.write_text('{"counts":true}\n')
            value=dict(counts_a=[3727,3730,3730,3730],counts_b=[3730,3727,3730,3730],evidence=dict(path=str(evidence),sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),actual_observed=True))
            self.assertEqual(gate.validate_counts(value),value)
            value['evidence']['actual_observed']=False
            with self.assertRaises(ValueError):gate.validate_counts(value)

    def test_bad_or_small_or_4rank_counts_rejected(self):
        with self.assertRaises(ValueError):gate.validate_counts(dict(counts_a=[1,2,3,4],counts_b=[1,2,3,4],evidence={}))
        with self.assertRaises(ValueError):gate.validate_counts(dict(counts_a=[3727],counts_b=[3727],evidence={}))

    def test_timeline_requires_real_kernel_not_event_brackets(self):
        with tempfile.TemporaryDirectory()as directory:
            p=Path(directory)/'trace.json'
            events=[dict(ph='X',cat='user_annotation',name='admission-B-experts',ts=10,dur=20),
                dict(ph='X',cat='cuda_driver',name='cuLaunchKernelEx',ts=12,dur=2,args={'correlation':5}),
                dict(ph='X',cat='kernel',name='MoEDynamicKernelSilu::kernel',ts=100,dur=20,args={'correlation':5,'grid':[1,1,160]}),
                dict(ph='X',cat='kernel',name='ncclDevKernel_Reduce_Sum_bf16_RING_LL',ts=95,dur=40,args={'correlation':1})]
            p.write_text(json.dumps({'traceEvents':events}));result=gate.trace_overlap(p)
            self.assertEqual(result['actual_frontend_reduce_overlap_us'],20)
            self.assertTrue(result['B_frontend_starts_before_A_reduce_end'])
            events.pop(2);p.write_text(json.dumps({'traceEvents':events}))
            with self.assertRaises(RuntimeError):gate.trace_overlap(p)

    def test_trace_named_grids_and_both_materialized_phases_required(self):
        with tempfile.TemporaryDirectory()as directory:
            p=Path(directory)/'trace.json'
            events=[dict(ph='X',cat='user_annotation',name='admission-B-experts',ts=10,dur=20)]
            for correlation,name,grid in((5,'MoEDynamicKernelSilu::kernel',[1,1,160]),(6,'W4A8MaterializedPhase1Kernel::kernel',[1,1,376]),(7,'W4A8MaterializedPhase2Kernel::kernel',[1,1,376])):
                events.append(dict(ph='X',cat='cuda_driver',name='cuLaunchKernelEx',ts=12,dur=2,args={'correlation':correlation}))
                events.append(dict(ph='X',cat='kernel',name=name,ts=100,dur=20,args={'correlation':correlation,'grid':grid}))
            events.append(dict(ph='X',cat='kernel',name='ncclDevKernel_Reduce_Sum_bf16_RING_LL',ts=95,dur=40,args={'correlation':1}))
            p.write_text(json.dumps({'traceEvents':events}));gate.trace_overlap(p,160)
            with self.assertRaisesRegex(RuntimeError,'frontend grid'):gate.trace_overlap(p,188)
            events[-2]['args']['grid']=[1,1,320]
            p.write_text(json.dumps({'traceEvents':events}))
            with self.assertRaisesRegex(RuntimeError,'fc2'):gate.trace_overlap(p,160)

    def test_inherited_recipe_rejected_and_exact_nccl_required(self):
        value=dict(NCCL_PROTO='Simple',NCCL_MIN_NCHANNELS='16',NCCL_MAX_NCHANNELS='16')
        gate.validate_environment(value)
        with self.assertRaisesRegex(RuntimeError,'B12X'):gate.validate_environment(dict(value,B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS='160'))
        with self.assertRaisesRegex(RuntimeError,'Simple/16'):gate.validate_environment(dict(value,NCCL_PROTO='LL'))

    def test_all_python_sources_parse_no_gpu_import(self):
        for p in HERE.glob('*.py'):ast.parse(p.read_text())
        for name in('torch','vllm','cuda','cutlass','triton'):self.assertNotIn(name,sys.modules)

    def test_factory_candidate_key_and_scope(self):
        text=(HERE/'factory.py').read_text()
        self.assertIn("'task4.frontend_admission.cap160'",text)
        self.assertIn("_DYNAMIC_KERNEL_CACHE={}",text)
        self.assertIn('route.zero_()',text)
        self.assertIn('(64,4096,2048,6,\'w4a8_mx\',True,128)',text)


if __name__=='__main__':unittest.main()
