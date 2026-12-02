import ast
from pathlib import Path
import math,random,unittest
from semantic import oracle,repair


class Tests(unittest.TestCase):
    def test_ambiguous500plus500(self):
        scores=[2.]*500+[1.]*500+[0.]*15384
        for offset in range(12):
            native=list(range(500))+list(range(500+offset,512+offset))
            native+=[]
            self.assertEqual(repair(scores,native),list(range(512)))
    def test_all_tails0to512(self):
        for n in range(513):
            scores=[float(i%7)for i in range(n)]+[-math.inf]*(1024-n)
            native=list(reversed(range(n)))+[-1]*(512-n)
            self.assertEqual(repair(scores,native,0,n),oracle(scores,0,n))
    def test_random_and_nonzero_starts(self):
        r=random.Random(731)
        for width in[513,1024,16384,65536]:
            scores=[r.random()for _ in range(width)]
            for start in[0,1,7]:
                ids=sorted(range(start,width),key=lambda i:scores[i],reverse=True)[:512]
                ids=[i-start for i in ids];r.shuffle(ids);ids+=[-1]*(512-len(ids))
                self.assertEqual(repair(scores,ids,start,width),oracle(scores,start,width))
    def test_equal_zeros_positive_infinity(self):
        for value in[0.,1.,math.inf,-math.inf]:
            scores=[value]*1024
            native=list(range(512,1024))
            self.assertEqual(repair(scores,native),list(range(512)))
    def test_nan_policy_and_geometry(self):
        with self.assertRaises(ValueError):repair([math.nan]*513,list(range(512)))
        with self.assertRaises(ValueError):oracle([0.]*513,-1)
        scores=[math.nan]+[1.]*512
        self.assertEqual(repair(scores,list(range(512)),1),oracle(scores,1))
    def test_local_coordinate_contract(self):
        scores=[999.]*7+list(map(float,range(513)))
        native=list(range(1,513))
        self.assertEqual(repair(scores,native,7),list(range(1,513)))
        self.assertEqual(oracle(scores,7),list(range(1,513)))
    def test_inf_inside_extent_retained_short(self):
        scores=[-math.inf]*1024
        self.assertEqual(repair(scores,list(range(4))+[-1]*508,3,7),list(range(4))+[-1]*508)
        with self.assertRaises(ValueError):repair([1.]*1024,[0]*512)
    def test_invalid_cutoff_fails(self):
        scores=list(map(float,range(1024)))
        with self.assertRaises(ValueError):repair(scores,list(range(512)))
        with self.assertRaises(ValueError):repair(scores,[-1]*512)
    def test_no_model_integration_no_alloc_kernel(self):
        p=Path(__file__).parent
        for file in p.glob('*.py'):ast.parse(file.read_text())
        s=(p/'kernel.py').read_text()
        self.assertNotIn('torch.empty',s)
        self.assertNotIn('atomic_',s)
        self.assertIn('tl.cumsum',s)
        self.assertIn('tl.debug_barrier()',s)
        self.assertEqual(s.count('ops.top_k_per_row_prefill('),1)


if __name__=='__main__':unittest.main(verbosity=2)
