"""Exact CPU UE8M0 K32 -> E4M3 K16 weight-scale conversion.

No activation quantization, model mutation, torch import, or CUDA call here.
NVFP4 global weight scales are MULTIPLIERS; B12X later forms runtime alpha
weight_global_multiplier / activation_global_reciprocal.
"""
from dataclasses import dataclass
from fractions import Fraction
import hashlib,json,math,struct
from pathlib import Path

FP4=(0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.)


def e4m3_fraction(code):
    if not 0<=code<128 or code==127:raise ValueError('positive finite E4M3 only')
    exp,mant=divmod(code,8)
    return Fraction(mant,8)*Fraction(2)**-6 if exp==0 else Fraction(8+mant,8)*Fraction(2)**(exp-7)

E4M3_POWERS={int(math.log2(float(e4m3_fraction(c)))):c for c in range(1,127)
               if e4m3_fraction(c).numerator&(e4m3_fraction(c).numerator-1)==0
               and e4m3_fraction(c).denominator&(e4m3_fraction(c).denominator-1)==0}
assert sorted(E4M3_POWERS)==list(range(-9,9))


@dataclass(frozen=True)
class Conversion:
    shift:int
    multiplier:float
    table:bytes
    minimum:int
    maximum:int


def conversion_for(values):
    exponents=sorted({int(x)-127 for x in values})
    if not exponents or exponents[-1]==128:raise ValueError('Empty/NaN UE8M0 scale domain')
    # e-b must fit exact positive E4M3 powers2[-9,+8]. Choose b=0 when legal,
    # otherwise nearest legal shift; global remains an exact finite FP32 power.
    lo=exponents[-1]-8;hi=exponents[0]+9
    if lo>hi:raise ValueError('UE8M0 exponent spread exceeds exact E4M3 range17: '+str(exponents))
    b=max(lo,min(0,hi))
    if not -126<=b<=127:raise ValueError('Global multiplier not normal FP32')
    table=bytearray(256)
    for e in exponents:table[e+127]=E4M3_POWERS[e-b]
    for e in exponents:
        for v in FP4:
            assert Fraction(v)*Fraction(2)**e==Fraction(v)*e4m3_fraction(table[e+127])*Fraction(2)**b
    return Conversion(b,math.ldexp(1.,b),bytes(table),exponents[0],exponents[-1])


def convert_scale_bytes(raw,conversion):
    """Repeat each sourceK32 scale twice; packed FP4 values never enter here."""
    if any(x==255 or not conversion.minimum<=x-127<=conversion.maximum for x in set(raw)):
        raise ValueError('Unadmitted scale byte')
    mapped=raw.translate(conversion.table)
    out=bytearray(len(mapped)*2);out[0::2]=mapped;out[1::2]=mapped
    return bytes(out)


class Checkpoint:
    """Bounded read-only safetensors reader; source handles always rb."""
    def __init__(self,root):
        self.root=Path(root);self.index=json.loads((self.root/'model.safetensors.index.json').read_text())['weight_map'];self.headers={}
    def spec(self,key):
        name=self.index[key]
        if name not in self.headers:
            with (self.root/name).open('rb') as f:
                n=struct.unpack('<Q',f.read(8))[0]
                if not 0<n<64*1024**2:raise ValueError('Unbounded safetensors header')
                self.headers[name]=(8+n,json.loads(f.read(n)))
        start,header=self.headers[name]
        return name,start,header[key]
    def raw(self,key):
        name,start,spec=self.spec(key);lo,hi=spec['data_offsets']
        with (self.root/name).open('rb') as f:f.seek(start+lo);raw=f.read(hi-lo)
        if len(raw)!=hi-lo:raise ValueError('Truncated tensor')
        return raw,spec
    def scales(self,layer,experts):
        report=[]
        for expert in experts:
            tensors={}
            for matrix in ('w1','w2','w3'):
                key=f'layers.{layer}.ffn.experts.{expert}.{matrix}.scale'
                raw,spec=self.raw(key)
                if spec['dtype']!='F8_E8M0':raise ValueError('Expected official E8M0 weights')
                tensors[matrix]=(raw,spec)
            # FC1 gate+up share ONE native per-expert global multiplier.
            fc1=conversion_for(set(tensors['w1'][0])|set(tensors['w3'][0]));fc2=conversion_for(set(tensors['w2'][0]))
            report.append(dict(expert=expert,fc1=dict(shift=fc1.shift,multiplier=fc1.multiplier,minimum=fc1.minimum,maximum=fc1.maximum),
                               fc2=dict(shift=fc2.shift,multiplier=fc2.multiplier,minimum=fc2.minimum,maximum=fc2.maximum),
                               scale_sha256={m:hashlib.sha256(tensors[m][0]).hexdigest() for m in tensors},
                               scale_shapes={m:tensors[m][1]['shape'] for m in tensors}))
        return report
