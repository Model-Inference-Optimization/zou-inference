"""Reuse the eager DSpark aux concat input through its full consumer scope."""
from __future__ import annotations
from functools import wraps
import hashlib,inspect
import torch
from workspace_reuse_20261114.pool import ScratchPool
_OVERLAY=None

class AuxContextReuse:
    def __init__(self,*,min_rows=256,max_cached_bytes=512*1024**2):
        self.min_rows=int(min_rows)
        self.pool=ScratchPool(max_cached_bytes=int(max_cached_bytes),max_slots_per_key=2)
        self.counts=dict(calls=0,pooled=0,original=0,capture_compile_bypass=0,capacity_fallback=0,cat_bytes_reused=0)
        self.installed=False;self.original_sha256=None
    def wrap(self,native,eligible):
        overlay=self
        @wraps(native)
        def store(self,num_tokens,last_hidden_states,aux_hidden_states,num_graph_tokens=0):
            overlay.counts['calls']+=1
            if not eligible(self) or not aux_hidden_states:
                overlay.counts['original']+=1
                return native(self,num_tokens,last_hidden_states,aux_hidden_states,num_graph_tokens)
            first=aux_hidden_states[0];device=first.device
            if torch.compiler.is_compiling() or (device.type=='cuda' and torch.cuda.is_current_stream_capturing()):
                overlay.counts['capture_compile_bypass']+=1
                return native(self,num_tokens,last_hidden_states,aux_hidden_states,num_graph_tokens)
            start=min(num_tokens,num_graph_tokens) if num_graph_tokens and self._aux_staging is not None else 0
            rows=num_tokens-start
            if (rows<overlay.min_rows or rows>self.max_num_tokens or first.ndim!=2 or
                any(h.ndim!=2 or h.shape[0]<num_tokens or h.device!=device or h.dtype!=first.dtype for h in aux_hidden_states)):
                overlay.counts['original']+=1
                return native(self,num_tokens,last_hidden_states,aux_hidden_states,num_graph_tokens)
            width=sum(int(h.shape[1]) for h in aux_hidden_states)
            stream=torch.cuda.current_stream(device) if device.type=='cuda' else None
            key=('dspark-eager-aux',id(self),int(stream.cuda_stream) if stream is not None else 'cpu')
            lease=overlay.pool.acquire(key,(rows,width),first.dtype,device,capacity_shape=(int(self.max_num_tokens),width),producer_stream=stream)
            if lease is None:
                overlay.counts['capacity_fallback']+=1
                return native(self,num_tokens,last_hidden_states,aux_hidden_states,num_graph_tokens)
            try:
                # Keep the graph-owned prefix staging address and content unchanged.
                if start:torch.cat([h[:start] for h in aux_hidden_states],dim=-1,out=self._aux_staging[:start])
                torch.cat([h[start:num_tokens] for h in aux_hidden_states],dim=-1,out=lease.tensor)
                hidden=self.model.combine_hidden_states(lease.tensor)
                self.hidden_states[start:num_tokens].copy_(hidden)
                overlay.counts['pooled']+=1
                overlay.counts['cat_bytes_reused']+=rows*width*first.dtype.itemsize
            finally:
                lease.release(torch.cuda.current_stream(device) if device.type=='cuda' else None)
        return store
    def status(self):
        return dict(installed=self.installed,counters=dict(self.counts),pool=self.pool.status(),min_rows=self.min_rows,original_sha256=self.original_sha256,graph_policy='original graph staging and captured path')

def install(*,min_rows=256,max_cached_bytes=512*1024**2):
    global _OVERLAY
    if _OVERLAY is not None:return _OVERLAY.status()
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    original=DFlashSpeculator._store_hidden_states;source=inspect.getsource(original)
    if not all(s in source for s in ('self._aux_staging','torch.cat','combine_hidden_states')):raise RuntimeError('Unqualified native context store; rebase this isolated overlay')
    candidate=AuxContextReuse(min_rows=min_rows,max_cached_bytes=max_cached_bytes)
    candidate.original_sha256=hashlib.sha256(source.encode()).hexdigest()
    def eligible(speculator):
        config=getattr(getattr(speculator,'draft_model_config',None),'hf_config',None)
        return getattr(speculator,'_speculator_name',None)=='DSpark' and getattr(config,'model_type',None)=='deepseek_v4'
    DFlashSpeculator._store_hidden_states=candidate.wrap(original,eligible)
    candidate.installed=True;_OVERLAY=candidate
    return candidate.status()

def status():return _OVERLAY.status() if _OVERLAY else {'installed':False}
