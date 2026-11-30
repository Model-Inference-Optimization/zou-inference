"""Explicit zero-copy packet layout, shared by producer and CUDA consumer."""
from __future__ import annotations
from dataclasses import dataclass

def align16(n): return (n+15)//16*16

@dataclass(frozen=True)
class PacketLayout:
    hidden: int
    topk: int
    id_bytes: int
    scale_offset: int
    weight_offset: int
    id_offset: int
    row_bytes: int
    @classmethod
    def make(cls,hidden,topk,id_bytes):
        if type(hidden) is not int or hidden<32 or hidden%32 or type(topk) is not int or topk<1 or id_bytes not in (4,8):
            raise ValueError("Require K32 hidden size, positive topk, and int32/int64 IDs")
        scale=align16(hidden);weight=align16(scale+hidden//32)
        ids=align16(weight+topk*4)
        return cls(hidden,topk,id_bytes,scale,weight,ids,align16(ids+topk*id_bytes))
    def views(self,packet):
        import torch
        if packet.ndim!=2 or packet.dtype!=torch.uint8 or not packet.is_contiguous() or packet.shape[1]!=self.row_bytes:
            raise ValueError("Packet must be contiguous uint8[M,row_bytes]")
        q=packet[:,:self.hidden]
        s=packet[:,self.scale_offset:self.scale_offset+self.hidden//32]
        w=packet[:,self.weight_offset:self.weight_offset+self.topk*4].view(torch.float32)
        dtype=torch.int32 if self.id_bytes==4 else torch.int64
        ids=packet[:,self.id_offset:self.id_offset+self.topk*self.id_bytes].view(dtype)
        return q,s,w,ids

def validate_views(q,s,w,ids,*,require_cuda=True):
    import torch
    if any(x.ndim!=2 for x in (q,s,w,ids)):
        raise ValueError("Packet fields must be rank 2")
    if q.dtype!=torch.uint8 or s.dtype!=torch.uint8 or w.dtype!=torch.float32 or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError("Packet field dtype mismatch")
    if require_cuda and q.device.type!="cuda":
        raise ValueError("CUDA packet required")
    layout=PacketLayout.make(q.shape[1],w.shape[1],ids.element_size())
    rows=q.shape[0]
    for field,width,offset,size in ((q,layout.hidden,0,1),(s,layout.hidden//32,layout.scale_offset,1),
                                   (w,layout.topk,layout.weight_offset,4),(ids,layout.topk,layout.id_offset,layout.id_bytes)):
        if field.shape!=(rows,width) or field.device!=q.device or field.stride()!=(layout.row_bytes//size,1):
            raise ValueError("Consumer field shape/row stride does not match packet")
        if rows and (field.data_ptr()!=q.data_ptr()+offset or field.untyped_storage().data_ptr()!=q.untyped_storage().data_ptr()):
            raise ValueError("All four fields must alias the same gathered packet")
    return layout
