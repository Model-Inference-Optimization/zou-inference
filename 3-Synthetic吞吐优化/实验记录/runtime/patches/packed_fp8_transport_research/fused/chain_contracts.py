"""Shared CPU/GPU gate checks. No device selection and no automatic work."""
from __future__ import annotations
import math

TOLERANCE={"relative_l2":0.002,"cosine":0.999998,"relative_max":0.02}
def sizes_matrix(text):
    result=[tuple(int(x) for x in part.split(",")) for part in text.split(";")]
    if any(len(x)!=4 or min(x)<0 or sum(x)==0 for x in result):
        raise ValueError("Need nonnegative four-rank sizes with nonzero global rows")
    return result

def bit_exact(torch,left,right):
    if left.dtype!=right.dtype or left.shape!=right.shape:
        raise AssertionError("dtype/shape differs")
    if not torch.equal(left.view(torch.uint8),right.view(torch.uint8)):
        raise AssertionError("packet field differs at the byte level")

def numerical(torch,reference,actual):
    if reference.shape!=actual.shape or reference.dtype!=actual.dtype:
        raise AssertionError("MoE/RS output dtype or shape differs")
    if reference.numel()==0:
        return {"empty":True,"finite":True,"relative_l2":0.,"cosine":1.,"relative_max":0.}
    a,b=reference.float(),actual.float()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise AssertionError("Nonfinite baseline/candidate output")
    diff=(a-b).abs()
    max_ref=float(a.abs().max());max_error=float(diff.max())
    norm=float(a.norm())
    if norm==0:
        if bool(torch.count_nonzero(b)):
            raise AssertionError("Zero reference became nonzero")
        return {"empty":False,"finite":True,"relative_l2":0.,"cosine":1.,"relative_max":0.,"max_abs":0.}
    rel=float(diff.norm())/norm
    cosine=float(torch.nn.functional.cosine_similarity(a.reshape(1,-1),b.reshape(1,-1),dim=1,eps=1e-30))
    relative_max=max_error/max(max_ref,1e-30)
    if rel>TOLERANCE["relative_l2"] or cosine<TOLERANCE["cosine"] or relative_max>TOLERANCE["relative_max"]:
        raise AssertionError({"relative_l2":rel,"cosine":cosine,"relative_max":relative_max,"limits":TOLERANCE})
    return {"empty":False,"finite":True,"relative_l2":rel,"cosine":cosine,"relative_max":relative_max,"max_abs":max_error}

def validate_complete(records,expected):
    if len(records)!=4:
        raise ValueError("Expected every rank")
    for rank,rows in enumerate(records):
        if len(rows)!=expected or any(row["rank"]!=rank or not row["passed"] for row in rows):
            raise ValueError("Incomplete rank evidence")
    return True
