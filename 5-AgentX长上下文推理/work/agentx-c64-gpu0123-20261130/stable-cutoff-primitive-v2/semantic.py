"""CPU semantic oracle: descending score, lowest logical ID for score ties."""
import math


def oracle(scores, lo=0, hi=None):
    hi=len(scores)if hi is None else hi
    if not 0<=lo<=hi<=len(scores):raise ValueError('Invalid row extent')
    if any(math.isnan(x)for x in scores[lo:hi]):raise ValueError('NaN in valid logits')
    valid=list(range(lo,hi))
    selected=sorted(valid,key=lambda i:(-scores[i],i))[:512]
    return sorted(i-lo for i in selected)+[-1]*(512-len(selected))


def repair(scores,native,lo=0,hi=None):
    hi=len(scores)if hi is None else hi
    if not 0<=lo<=hi<=len(scores)or any(math.isnan(x)for x in scores[lo:hi]):raise ValueError('Invalid/NaN row')
    if len(native)!=512:raise ValueError('Exact512slots')
    valid=list(range(lo,hi))
    got=[i for i in native if 0<=i<hi-lo]
    if len(got)!=min(512,len(valid))or len(set(got))!=len(got):raise ValueError('Missing/duplicate original selected slots')
    cutoff=min((scores[lo+i]for i in got),default=math.inf)if len(valid)>=512 else -math.inf
    above=[i for i in valid if scores[i]>cutoff];tie=[i for i in valid if scores[i]==cutoff]
    need=min(512,len(valid))-len(above)
    if need<0 or len(tie)<need:raise ValueError('Invalid original cutoff')
    result=sorted(i-lo for i in above+tie[:need])
    return result+[-1]*(512-len(result))
