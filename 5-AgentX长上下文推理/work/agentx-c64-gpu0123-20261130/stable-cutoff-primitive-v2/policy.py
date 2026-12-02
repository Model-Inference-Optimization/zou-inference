"""CPU semantics/oracle helpers; no tensor/runtime imports."""
import math

K=512
MAX_EXTENT=65536


def check_geometry(rows,width,stride0,stride1,max_extent):
    if (type(rows)is not int or rows<0 or type(width)is not int or width<=0
            or stride1!=1 or stride0<width or type(max_extent)is not int
            or not 1<=max_extent<=MAX_EXTENT):
        raise ValueError('Bounded contiguous-row logits and explicit extent required')
    return 1<<(max_extent-1).bit_length()


def classify(scores,native):
    if not 1<=len(scores)<=MAX_EXTENT or len(native)!=K:
        raise ValueError('Bounded nonempty score row and512 native IDs required')
    if any(math.isnan(x)or x==math.inf for x in scores):
        raise ValueError('NaN/+inf score rejected; -inf remains a valid tied score')
    valid=[i for i in native if i>=0]
    if (any(type(i)is not int or i < -1 for i in native)or len(valid)!=len(set(valid))
            or any(i>=len(scores)for i in valid)or len(valid)!=min(K,len(scores))):
        raise ValueError('Native selected IDs/padding invalid')
    cutoff=min(scores[i]for i in valid)
    higher=[i for i,x in enumerate(scores)if x>cutoff]
    ties=[i for i,x in enumerate(scores)if x==cutoff]
    if not set(higher)<=set(valid)or len(higher)>len(valid)or len(ties)<len(valid)-len(higher):
        raise ValueError('Native selection does not contain every score strictly above cutoff')
    chosen=sorted(higher+ties[:len(valid)-len(higher)])
    return dict(cutoff=cutoff,higher=higher,ties=ties,chosen=chosen+[-1]*(K-len(chosen)),
                native_valid=valid,ambiguous=len(ties)>len(valid)-len(higher))
