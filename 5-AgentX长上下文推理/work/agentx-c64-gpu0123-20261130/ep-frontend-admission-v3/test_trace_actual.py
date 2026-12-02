"""CPU replay of compact read-only actual V2 four-rank serial profiles."""
from __future__ import annotations
from copy import deepcopy
import json,tempfile,unittest
from pathlib import Path
import gate
HERE=Path(__file__).resolve().parent


class ActualTraceCPU(unittest.TestCase):
    def actual(self):return json.loads((HERE/'actual-trace-compact/serial188-four-rank.json').read_text())
    def parse(self,data,grid=188):
        with tempfile.TemporaryDirectory()as tmp:
            path=Path(tmp)/'trace.json';path.write_text(json.dumps(data));return gate.trace_overlap(path,grid)
    def test_actual_all_four_cpu_gpu_same_name_annotations(self):
        for report in self.actual():
            annotations=[e for e in report['traceEvents']if e.get('name')=='admission-B-experts']
            self.assertEqual({e['cat']for e in annotations},{'user_annotation','gpu_user_annotation'})
            result=self.parse(report)
            self.assertEqual(result['CPU_annotation']['category'],'user_annotation')
            self.assertEqual(result['frontend_grid'],[1,1,188])
            self.assertEqual(result['materialized_phase_grids'],dict(fc1=[[1,1,376]],fc2=[[1,1,376]]))
            self.assertEqual(result['actual_frontend_reduce_overlap_us'],0)
    def test_actual_cpu_annotations_converted_to_nested_begin_end(self):
        report=self.actual()[0];converted=[]
        for event in report['traceEvents']:
            if event.get('cat')=='user_annotation':
                begin=dict(event,ph='B');begin.pop('dur');end=dict(ph='E',pid=event['pid'],tid=event['tid'],ts=event['ts']+event['dur'])
                converted.extend([begin,end])
            else:converted.append(event)
        report['traceEvents']=sorted(converted,key=lambda e:e['ts']);result=self.parse(report)
        self.assertEqual(result['CPU_annotation']['phase'],'B/E')
        self.assertEqual(result['actual_frontend_reduce_overlap_us'],0)
    def test_gpu_only_annotation_cannot_define_launch_owner(self):
        report=self.actual()[0];report['traceEvents']=[e for e in report['traceEvents']if not(e.get('cat')=='user_annotation'and e.get('name')=='admission-B-experts')]
        with self.assertRaisesRegex(RuntimeError,'CPU submission'):self.parse(report)
    def test_missing_or_other_thread_launch_correlation_rejected(self):
        for mode in('missing','other_thread'):
            report=deepcopy(self.actual()[0]);b=next(e for e in report['traceEvents']if e.get('cat')=='user_annotation'and e.get('name')=='admission-B-experts')
            for event in report['traceEvents']:
                if event.get('cat')in('cuda_runtime','cuda_driver')and b['ts']<=event['ts']<b['ts']+b['dur']:
                    if mode=='missing':event['args'].pop('correlation',None)
                    else:event['tid']+=1
            with self.assertRaisesRegex(RuntimeError,'actual B frontend'):self.parse(report)
    def test_unclosed_or_mismatched_begin_end_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'Unclosed'):gate.trace_spans([dict(ph='B',cat='user_annotation',name='admission-B-experts',ts=1,pid=1,tid=1)])
        with self.assertRaisesRegex(RuntimeError,'Mismatched'):gate.trace_spans([dict(ph='B',cat='user_annotation',name='admission-B-experts',ts=1,pid=1,tid=1),dict(ph='E',name='another',ts=2,pid=1,tid=1)])


if __name__=='__main__':unittest.main()
