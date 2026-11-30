"""Two byte-copy kernels for packed activation transport. No quantization."""
from __future__ import annotations
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _pack(Q,S,W,I,P,
          HQ:tl.constexpr,HS:tl.constexpr,HW:tl.constexpr,HI:tl.constexpr,
          OS:tl.constexpr,OW:tl.constexpr,OI:tl.constexpr,ROW:tl.constexpr,
          BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    q=tl.load(Q+row*HQ+col,mask=col<HQ,other=0)
    s=tl.load(S+row*HS+(col-OS),mask=(col>=OS)&(col<OS+HS),other=0)
    w=tl.load(W+row*HW+(col-OW),mask=(col>=OW)&(col<OW+HW),other=0)
    i=tl.load(I+row*HI+(col-OI),mask=(col>=OI)&(col<OI+HI),other=0)
    value=q|s|w|i
    tl.store(P+row*ROW+col,value,mask=col<ROW)

@tr.jit
def _unpack(P,Q,S,W,I,
            HQ:tl.constexpr,HS:tl.constexpr,HW:tl.constexpr,HI:tl.constexpr,
            OS:tl.constexpr,OW:tl.constexpr,OI:tl.constexpr,ROW:tl.constexpr,
            BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    value=tl.load(P+row*ROW+col,mask=col<ROW,other=0)
    tl.store(Q+row*HQ+col,value,mask=col<HQ)
    tl.store(S+row*HS+(col-OS),value,mask=(col>=OS)&(col<OS+HS))
    tl.store(W+row*HW+(col-OW),value,mask=(col>=OW)&(col<OW+HW))
    tl.store(I+row*HI+(col-OI),value,mask=(col>=OI)&(col<OI+HI))

def _kwargs(layout):
    return dict(HQ=layout.widths[0],HS=layout.widths[1],HW=layout.widths[2],HI=layout.widths[3],
                OS=layout.offsets[1],OW=layout.offsets[2],OI=layout.offsets[3],ROW=layout.row_bytes,
                BLOCK=256,num_warps=4)

class TritonCodec:
    def pack(self,fields,layout):
        q,scale,weights,ids=fields
        packet=torch.empty((q.shape[0],layout.row_bytes),dtype=torch.uint8,device=q.device)
        if q.shape[0]:
            _pack[(q.shape[0],tr.cdiv(layout.row_bytes,256))](
                q,scale,weights.view(torch.uint8),ids.view(torch.uint8),packet,**_kwargs(layout))
        return packet

    def unpack(self,packet,layout,templates):
        outputs=tuple(torch.empty((packet.shape[0],x.shape[1]),dtype=x.dtype,device=x.device)
                      for x in templates)
        if packet.shape[0]:
            _unpack[(packet.shape[0],tr.cdiv(layout.row_bytes,256))](
                packet,*(x.view(torch.uint8) for x in outputs),**_kwargs(layout))
        return outputs
