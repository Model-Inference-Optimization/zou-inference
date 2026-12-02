from collections import Counter
import random
import unittest
from canonical.install import wrap


class Output:
    def __init__(self, data):self.data=data;self.shape=(len(data),512)


def cpu_sort(out):
    for row in out.data:
        row[:]=sorted(row,key=lambda x:2147483647 if x==-1 else x)


class Tests(unittest.TestCase):
    def test_original_once_same_buffer_input_unchanged(self):
        logits=object();starts=object();ends=object();out=Output([[0]*512]);calls=[];ret=object()
        def native(*args):
            calls.append(args);args[3].data[0][:]=list(reversed(range(512)));return ret
        call=wrap(native,cpu_sort)
        self.assertIs(call(logits,starts,ends,out,1,1024,1,512),ret)
        self.assertEqual(len(calls),1)
        self.assertIs(calls[0][3],out)
        self.assertIs(calls[0][0],logits)
        self.assertEqual(out.data[0],list(range(512)))
    def test_membership_tail_padding_duplicates(self):
        rng=random.Random(42)
        for valid in [0,1,127,511,512]:
            row=[rng.randrange(0,16384)for _ in range(valid)]+[-1]*(512-valid)
            rng.shuffle(row);before=Counter(row);out=Output([row]);cpu_sort(out)
            self.assertEqual(Counter(out.data[0]),before)
            self.assertEqual(out.data[0][:valid],sorted(x for x in row if x!=-1))
            self.assertEqual(out.data[0][valid:],[-1]*(512-valid))
    def test_repeat_permutation_canonical_equal(self):
        base=list(range(512));rng=random.Random(1);results=[]
        for _ in range(12):
            row=base[:];rng.shuffle(row);out=Output([row]);cpu_sort(out);results.append(out.data[0])
        self.assertTrue(all(x==base for x in results))
    def test_zero_rows_original_still_once(self):
        out=Output([]);calls=[]
        wrap(lambda *a:calls.append(a),cpu_sort)(None,None,None,out,0,0,0,512)
        self.assertEqual(len(calls),1)
    def test_wrong_topk_rejected_before_original(self):
        calls=[]
        with self.assertRaises(RuntimeError):wrap(lambda *a:calls.append(a),cpu_sort)(None,None,None,Output([[0]*512]),1,1,1,256)
        self.assertFalse(calls)
    def test_kernel_source_load_sort_store_only(self):
        from pathlib import Path
        text=(Path(__file__).parent/'canonical/kernel.py').read_text()
        self.assertIn('tl.sort(keys, descending=False)',text)
        self.assertIn('ids == -1',text)
        self.assertNotIn('torch.empty',text)
        self.assertNotIn('torch.sort',text)


if __name__=='__main__':unittest.main()
