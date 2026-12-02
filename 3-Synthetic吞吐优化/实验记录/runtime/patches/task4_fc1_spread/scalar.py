"""Pure-Python bit-exact E2M1 packed-nibble to padded-byte references."""
MASK32=(1<<32)-1
MASK64=(1<<64)-1

def direct(packed):
    packed &= MASK32
    out=[sum((((packed>>(4*(4*h+j)))&15)<<2)<<(8*j) for j in range(4)) for h in range(2)]
    return tuple(out)

def prmt(a,b,ctl):
    source=(a&MASK32)|((b&MASK32)<<32)
    out=0
    for j in range(4):
        sel=(ctl>>(4*j))&15
        byte=(source>>(8*(sel&7)))&255
        if sel&8:byte=255 if byte&128 else 0
        out|=byte<<(8*j)
    return out

def reference6(x):
    s=(x<<2)&MASK32;t=(x&MASK32)>>2
    return prmt(s,t,0x5140)&0x3c3c3c3c,prmt(s,t,0x7362)&0x3c3c3c3c

def mask_before6(x):
    s=((x&0x0f0f0f0f)<<2)&MASK32;t=(x&0xf0f0f0f0)>>2
    return prmt(s,t,0x5140),prmt(s,t,0x7362)

def bfi16(x):
    def half(h):
        v=(x>>(16*h))&15
        for j in range(1,4):v|=((x>>(16*h+4*j))&15)<<(8*j)
        return v<<2
    return half(0),half(1)

def shift64(x):
    z=x&MASK32
    z=((z|(z<<16))&0x0000ffff0000ffff)
    z=((z|(z<<8))&0x00ff00ff00ff00ff)
    z=((z|(z<<4))&0x0f0f0f0f0f0f0f0f)<<2
    return z&MASK32,z>>32

CANDIDATES={"reference6":reference6,"mask_before6":mask_before6,"bfi16":bfi16,"shift64":shift64}
