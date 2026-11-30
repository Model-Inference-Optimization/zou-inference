"""Generate an isolated copy; no installed package or service modification."""
from pathlib import Path
import ast, hashlib, json
R=Path(__file__).resolve().parent
SOURCE=R.parents[1]/"venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x/moe/_shared/kernels/w4a8_phase1.py"
def main():
    source=SOURCE.read_text()
    s=source.replace("class W4A8MaterializedPhase1Kernel:",
        "from .register_quant import store_register_block\n\nclass W4A8MaterializedPhase1Kernel:")
    anchor='        self.fast_math = bool(fast_math)'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+"""
        self.task3_register_epilogue = bool(
            source_tile_m in (16,64,128) and not n64_repacked and not n64_tail
            and trellis_bits is None and not trellis_intermediate_hadamard
            and not trellis_direct_lut and not deterministic_output
            and activation == "silu"
        )
""")
    start=s.index('        epilogue_base = smem_base',s.index('    def _run_task('))
    stop=s.index('    @cute.kernel',start)
    original=s[start:stop]
    direct="""        if cutlass.const_expr(self.task3_register_epilogue):
            physical_row_base = (Int64(source_m_tile) * Int64(self.source_tile_m)
                + Int64(m_half * self.tile_m))
            for blk in cutlass.range_constexpr(self.tile_m // 16):
                rq = cute.make_rmem_tensor((2, 8), cutlass.Float32)
                rq.fill(0.0)
                for half in cutlass.range_constexpr(2):
                    row = Int32(blk * 16 + half * 8) + q
                    for nt in cutlass.range_constexpr(4):
                        gf = gate_acc[blk][nt]
                        uf = up_acc[blk][nt]
                        for j in cutlass.range_constexpr(2):
                            if row < valid_rows:
                                value = self._activated_value(gf[half * 2 + j],
                                    uf[half * 2 + j], alpha_value)
                                rq[half, nt * 2 + j] = value.to(cutlass.BFloat16).to(cutlass.Float32)
                store_register_block(rq, intermediate_u32, tid, Int32(blk),
                    valid_rows, physical_row_base, rows_capacity,
                    intermediate_tiles, output_tile)
            # The pre-epilogue cp.async drain and CTA sync remain above.
            # No shared epilogue storage is read or written on this branch.
            # The next iteration only stages shared memory; current writes
            # target disjoint global rows/output tiles owned by this CTA.
        else:
"""
    s=s[:start]+direct+''.join('    '+line if line.strip() else line for line in original.splitlines(True))+s[stop:]
    ast.parse(s)
    (R/'phase1_register.py').write_text(s)
    (R/'reference_phase1.py').write_text(source)
    generated={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in
        ('phase1_register.py','reference_phase1.py','register_quant.py')}
    report={'candidate':'materialized_fc1_regquant_20261115',
        'source':str(SOURCE),'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'generated_sha256':generated,'status':'CPU_candidate_GPU_pending',
        'source_tile_m':[16,64,128],'target_hidden':4096,'target_intermediate':2048,
        'changes':['Materialized FC1 register-local K32 quantization and direct global MXFP8 stores',
            'BF16 rounding, UE8M0 scale and E4M3 conversion unchanged',
            'Original dot-product, cp.async mainloop, routing, weights and FC2 unchanged',
            'Unsupported specializations retain original epilogue'],
        'formal_throughput_claim':None}
    (R/'generation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
