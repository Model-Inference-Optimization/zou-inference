"""Generated frontend-only cooperative grid cap160. No import-time install.

The native CUDA kernel and all materialized phase launches remain unchanged.
This class only changes its inherited launch wrapper's frontend grid argument.
"""
from b12x.moe._shared.kernels import dynamic as _native_dynamic
for _key,_value in vars(_native_dynamic).items():
    if not (_key.startswith('__') and _key.endswith('__')):
        globals()[_key]=_value
from b12x.moe._shared.kernels.silu import MoEDynamicKernelSilu as _OriginalSilu

class FrontendCap160Silu(_OriginalSilu):
    @cute.jit
    def __call__(
        self,
        a_input: cute.Tensor,  # [num_tokens, K] bf16
        topk_ids: cute.Tensor,  # [num_tokens * topk] int32
        topk_weights: cute.Tensor,  # [num_tokens * topk] float32
        packed_a: cute.Tensor,  # [rows_padded, K, 1] fp4x2 view for compute
        sfa_ptr: cute.Pointer,
        packed_a_storage: cute.Tensor,  # flat uint8 backing packed_a
        scale_storage: cute.Tensor,  # flat uint8 backing sfa_ptr
        intermediate_u32: cute.Tensor,  # materialized MXFP8 payload + scales
        barrier_count: cute.Tensor,  # [1] int32 (host-zeroed)
        barrier_epoch: cute.Tensor,  # [1] int32 (host-zeroed)
        pair_head: cute.Tensor,  # [1] int32
        producers_done_count: cute.Tensor,  # [1] int32
        all_work_published: cute.Tensor,  # [1] int32
        task_head: cute.Tensor,  # [1] int32
        task_tail: cute.Tensor,  # [1] int32
        task_ready: cute.Tensor,  # [max_tasks] int32
        task_expert: cute.Tensor,  # [max_tasks] int32
        task_m_tile: cute.Tensor,  # [max_tasks] int32
        task_slice_begin: cute.Tensor,  # [max_tasks] int32
        task_slice_count: cute.Tensor,  # [max_tasks] int32
        task_valid_rows: cute.Tensor,  # [max_tasks] int32
        tile_write_count: cute.Tensor,  # [E * max_m_tiles] int32
        b_w13: cute.Tensor,  # [w1_n, K, E] — gated packs [up, gate], relu2 is single FC1
        sfb_w13_ptr: cute.Pointer,  # scale factors for FC1 weights
        b_down: cute.Tensor,  # [K, I_tp, E]
        sfb_down_ptr: cute.Pointer,
        row_counts: cute.Tensor,  # expert row histogram [E]
        expert_write_rows: cute.Tensor,  # route/pack write cursors [E]
        expert_tile_base: cute.Tensor,  # compact physical-tile prefix [E + 1]
        input_global_scale: cute.Tensor,  # [E] per-expert FC1 input scale
        alpha: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        scatter_output: cute.Tensor,  # [num_tokens, K]
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
        *,
        b_w13_gate: cute.Tensor | None = None,
        sfb_w13_gate_ptr: cute.Pointer | None = None,
        # w4a8 recipe operands (placeholders under the nvfp4 recipe): plain
        # (unswizzled) UE8M0 K/32 weight scale grids and, for w4a8_nvfp4, the
        # per-K/16 E4M3 residual grids from the NVFP4 scale decomposition.
        sfb_w13_mx: cute.Tensor | None = None,  # [w1_n, K//32, E] uint8
        sfb_down_mx: cute.Tensor | None = None,  # [K, I_tp//32, E] uint8
        w13_residual: cute.Tensor | None = None,  # [w1_n, K//16, E] uint8
        down_residual: cute.Tensor | None = None,  # [K, I_tp//16, E] uint8
        w13_rp: cute.Tensor | None = None,  # flat repacked u32 B
        w13_sfb_rp: cute.Tensor | None = None,  # flat repacked u32 SFB
        down_rp: cute.Tensor | None = None,  # flat repacked u32 B
        down_sfb_rp: cute.Tensor | None = None,  # flat repacked u32 SFB
        trellis_lut: cute.Tensor | None = None,  # 4 KiB lut_e4m3 value table (u8)
        trellis_rotations: cute.Tensor | None = None,  # [E*3I] fp16
    ):
        self.a_dtype = packed_a.element_type
        self.b_dtype = b_w13.element_type
        if cutlass.const_expr(self.is_w6a8):
            # w6a8_mx contract: packed_a is the MXFP8-E4M3 byte-container
            # activation view [rows_padded, K, 1]; b_w13/b_down are the
            # 3:4-packed FP6 code bytes viewed as Float8E4M3FN with K extent
            # 3K/4 (expanded to one-code-per-byte containers in smem).
            assert self.a_dtype == cutlass.Float8E4M3FN, (
                "w6a8_mx requires packed_a as a Float8E4M3FN byte-container view"
            )
            assert self.b_dtype == cutlass.Float8E4M3FN, (
                "w6a8_mx requires b_w13/b_down as Float8E4M3FN views of the "
                "3:4-packed FP6 bytes"
            )
        self.sf_dtype = sfa_ptr.dtype
        self.a_layout = utils.LayoutEnum.from_tensor(packed_a)
        self.b_layout = utils.LayoutEnum.from_tensor(b_w13)
        if cutlass.const_expr(self.separate_w13_halves):
            assert b_w13_gate is not None and sfb_w13_gate_ptr is not None, (
                "separate FC1 halves require gate weight and scale operands"
            )
        if cutlass.const_expr(b_w13_gate is None):
            b_w13_gate = b_w13
        if cutlass.const_expr(sfb_w13_gate_ptr is None):
            sfb_w13_gate_ptr = sfb_w13_ptr
        # Dynamic never materializes the intermediate C tensor. Preserve the
        # original row-major epilogue layout without carrying a dead memref.
        self.c_layout = utils.LayoutEnum.ROW_MAJOR

        self._setup_attributes()

        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
            packed_a.shape, self.sf_vec_size
        )
        sfa_tensor = cute.make_tensor(sfa_ptr, sfa_layout)

        # Single SF tensor for FC1 weights. Gated activation packs [up, gate]
        # along the N dimension; relu2 uses a single FC1 pass.
        # With packed FP6 B the gmem K extent is 3K/4 bytes, but scale-factor
        # geometry follows the LOGICAL K (one UE8M0 per 32 codes).
        if cutlass.const_expr(self.is_w6a8):
            b_w13_sf_shape = (
                cute.size(b_w13.shape[0]),
                cute.size(b_w13.shape[1]) * 4 // 3,
                cute.size(b_w13.shape[2]),
            )
        else:
            b_w13_sf_shape = b_w13.shape
        sfb_w13_layout = blockscaled_utils.tile_atom_to_shape_SF(
            b_w13_sf_shape, self.sf_vec_size
        )
        sfb_w13_tensor = cute.make_tensor(sfb_w13_ptr, sfb_w13_layout)
        if cutlass.const_expr(self.separate_w13_halves):
            sfb_w13_gate_layout = blockscaled_utils.tile_atom_to_shape_SF(
                b_w13_gate.shape, self.sf_vec_size
            )
            sfb_w13_gate_tensor = cute.make_tensor(
                sfb_w13_gate_ptr,
                sfb_w13_gate_layout,
            )
        else:
            sfb_w13_gate_tensor = sfb_w13_tensor
        # TMA descriptors
        tma_a, gA = self._dense_cls._make_tma_atoms_and_tensors(
            packed_a,
            self.a_smem_layout_staged,
            self.sa_tile_shape_mk,
            1,
        )
        tma_sfa, gSFA = self._dense_cls._make_tma_atoms_and_tensors(
            sfa_tensor,
            self.sfa_smem_layout_staged,
            self.sfa_tile_shape_mk,
            1,
            internal_type=cutlass.Int16,
        )
        # Single TMA descriptor over FC1 weights. Gated activation packs
        # [up, gate] across N; relu2 uses a single FC1 slice.
        if cutlass.const_expr(self.is_w6a8):
            # TMA loads the packed tile (tile_n, 3*tile_k/4 bytes) into the
            # plain staging layout; the swizzled sB is filled in-kernel.
            tma_b_w13, gB_w13 = self._dense_cls._make_tma_atoms_and_tensors(
                b_w13,
                self.b_packed_smem_layout_staged,
                (self.tile_shape_mnk[1], self.tile_shape_mnk[2] * 3 // 4),
                1,
            )
        else:
            tma_b_w13, gB_w13 = self._dense_cls._make_tma_atoms_and_tensors(
                b_w13,
                self.b_smem_layout_staged,
                (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
                1,
            )
        tma_sfb_w13, gSFB_w13 = self._dense_cls._make_tma_atoms_and_tensors(
            sfb_w13_tensor,
            self.sfb_smem_layout_staged,
            self.sfb_tile_shape_nk,
            1,
            internal_type=cutlass.Int16,
        )
        if cutlass.const_expr(self.separate_w13_halves):
            tma_b_w13_gate, gB_w13_gate = (
                self._dense_cls._make_tma_atoms_and_tensors(
                    b_w13_gate,
                    self.b_smem_layout_staged,
                    (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
                    1,
                )
            )
            tma_sfb_w13_gate, gSFB_w13_gate = (
                self._dense_cls._make_tma_atoms_and_tensors(
                    sfb_w13_gate_tensor,
                    self.sfb_smem_layout_staged,
                    self.sfb_tile_shape_nk,
                    1,
                    internal_type=cutlass.Int16,
                )
            )
        else:
            tma_b_w13_gate, gB_w13_gate = tma_b_w13, gB_w13
            tma_sfb_w13_gate, gSFB_w13_gate = tma_sfb_w13, gSFB_w13
        # B_down TMA
        if cutlass.const_expr(self.is_w6a8):
            b_down_sf_shape = (
                cute.size(b_down.shape[0]),
                cute.size(b_down.shape[1]) * 4 // 3,
                cute.size(b_down.shape[2]),
            )
        else:
            b_down_sf_shape = b_down.shape
        sfb_down_layout = blockscaled_utils.tile_atom_to_shape_SF(
            b_down_sf_shape, self.sf_vec_size
        )
        sfb_down_tensor = cute.make_tensor(sfb_down_ptr, sfb_down_layout)
        if cutlass.const_expr(self.is_w6a8):
            tma_b_down, gB_down = self._dense_cls._make_tma_atoms_and_tensors(
                b_down,
                self.b_packed_smem_layout_staged,
                (self.tile_shape_mnk[1], self.tile_shape_mnk[2] * 3 // 4),
                1,
            )
        else:
            tma_b_down, gB_down = self._dense_cls._make_tma_atoms_and_tensors(
                b_down,
                self.b_smem_layout_staged,
                (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
                1,
            )
        tma_sfb_down, gSFB_down = self._dense_cls._make_tma_atoms_and_tensors(
            sfb_down_tensor,
            self.sfb_smem_layout_staged,
            self.sfb_tile_shape_nk,
            1,
            internal_type=cutlass.Int16,
        )

        if cutlass.const_expr(self.separate_w13_halves):
            n_int = Int32(b_w13.shape[0])
            gate_tile_cnt = (
                n_int + Int32(self.tile_shape_mnk[1]) - Int32(1)
            ) // Int32(self.tile_shape_mnk[1])
        elif cutlass.const_expr(self.swap_ab):
            # Non-128-aligned n: the scheduler's slice count must CEIL so the
            # partial last intermediate slice is issued. The plain floor below
            # (b_w13.shape[0] // tile_n // 2) drops it -- e.g. n=352 -> 704//128
            # //2 = 2, but the kernel's internal tile count ceils to 3, so the
            # last 96-col slice is never computed (it silently contributes 0).
            n_int = Int32(b_w13.shape[0])
            if self.is_gated:
                n_int = n_int // Int32(2)
            gate_tile_cnt = (n_int + Int32(self.tile_shape_mnk[1]) - Int32(1)) // Int32(
                self.tile_shape_mnk[1]
            )
        else:
            # Same ceil as the swap_ab branch: gate_tile_cnt is also the w2
            # rp K-tile stride, so a floored count misaddresses every tile
            # past nt=0 on non-128-aligned shards (e.g. 352).
            n_int = Int32(b_w13.shape[0])
            if self.is_gated:
                n_int = n_int // Int32(2)
            gate_tile_cnt = (n_int + Int32(self.tile_shape_mnk[1]) - Int32(1)) // Int32(
                self.tile_shape_mnk[1]
            )
        launch_params = DynamicLaunchParams(row_counts, gate_tile_cnt)
        if cutlass.const_expr(self.is_w4a8):
            assert sfb_w13_mx is not None and sfb_down_mx is not None, (
                "w4a8 recipes require sfb_w13_mx and sfb_down_mx"
            )
            assert not self.w4a8_residual or (
                w13_residual is not None and down_residual is not None
            ), "w4a8_nvfp4 requires w13_residual and down_residual"
            assert self.ab_stage * self.sa_tile_shape_mk[0] * self.sa_tile_shape_mk[
                1
            ] // 2 >= (self.tile_shape_mnk[0] * self.tile_shape_mnk[2]), (
                "w4a8 needs ab_stage >= 2 to repurpose the sA staging region"
            )
        if cutlass.const_expr(sfb_w13_mx is None):
            sfb_w13_mx = row_counts  # unused placeholder under nvfp4
        if cutlass.const_expr(sfb_down_mx is None):
            sfb_down_mx = row_counts
        if cutlass.const_expr(w13_residual is None):
            w13_residual = sfb_w13_mx
        if cutlass.const_expr(down_residual is None):
            down_residual = sfb_down_mx
        if cutlass.const_expr(w13_rp is None):
            w13_rp = row_counts
        if cutlass.const_expr(w13_sfb_rp is None):
            w13_sfb_rp = row_counts
        if cutlass.const_expr(down_rp is None):
            down_rp = row_counts
        if cutlass.const_expr(down_sfb_rp is None):
            down_sfb_rp = row_counts
        if cutlass.const_expr(trellis_lut is None):
            trellis_lut = row_counts
        if cutlass.const_expr(trellis_rotations is None):
            trellis_rotations = row_counts
        if cutlass.const_expr(self.w4a8_trellis):
            assert (
                w13_rp is not None
                and down_rp is not None
                and trellis_lut is not None
            ), (
                "w4a8_trellis requires the flat trellis payload tensors "
                "(via w13_rp/down_rp) and the lut_e4m3 value table"
            )
        elif cutlass.const_expr(self.w4a8_repacked):
            assert (
                w13_rp is not None
                and w13_sfb_rp is not None
                and down_rp is not None
                and down_sfb_rp is not None
            ), "repacked w4a8_mx requires all four prepared weight tensors"
        # Raw u32 views over the packed-FP4 weight bytes for the w4a8 direct
        # global-load path (the TMA-derived gB tensors are coordinate tensors
        # and not byte-addressable).
        b_w13_u32 = cute.recast_tensor(b_w13, cutlass.Uint32)
        b_down_u32 = cute.recast_tensor(b_down, cutlass.Uint32)
        grid = (*self.cluster_shape_mn, cutlass.min(max_active_clusters, Int32(160)))
        self.kernel(
            a_input,
            topk_ids,
            topk_weights,
            packed_a_storage,
            scale_storage,
            intermediate_u32,
            barrier_count,
            barrier_epoch,
            pair_head,
            producers_done_count,
            all_work_published,
            task_head,
            task_tail,
            task_ready,
            task_expert,
            task_m_tile,
            task_slice_begin,
            task_slice_count,
            task_valid_rows,
            tile_write_count,
            tma_a,
            gA,
            tma_sfa,
            gSFA,
            tma_b_w13,
            gB_w13,
            tma_sfb_w13,
            gSFB_w13,
            tma_b_w13_gate,
            gB_w13_gate,
            tma_sfb_w13_gate,
            gSFB_w13_gate,
            tma_b_down,
            gB_down,
            tma_sfb_down,
            gSFB_down,
            self.tiled_mma,
            self.mma_atom,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
            # Packed FP6 B staging layout (placeholder when not w6a8_mx; only
            # traced under the const_expr is_w6a8 branches).
            self.b_packed_smem_layout_staged
            if self.is_w6a8
            else self.sfa_smem_layout_staged,
            # swap_ab FC1 objects (placeholders when off; only used under the
            # const_expr swap branch). cute requires region-local values, so the
            # fc1 tiled_mma + SF layouts are passed as params, not via self.
            self.fc1_tiled_mma if self.swap_ab else self.tiled_mma,
            self.fc1_sfa_smem_layout_staged
            if self.swap_ab
            else self.sfa_smem_layout_staged,
            self.fc1_sfb_smem_layout_staged
            if self.swap_ab
            else self.sfb_smem_layout_staged,
            launch_params,
            expert_write_rows,
            expert_tile_base,
            input_global_scale,
            alpha,
            down_alpha,
            global_scale,
            scatter_output,
            token_map,
            token_weights,
            sfb_w13_mx,
            sfb_down_mx,
            w13_residual,
            down_residual,
            b_w13_u32,
            b_down_u32,
            w13_rp,
            w13_sfb_rp,
            down_rp,
            down_sfb_rp,
            trellis_lut,
            trellis_rotations,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            # The phase boundaries below use a software grid barrier.  A
            # regular launch can admit only part of the grid while auxiliary
            # stream work occupies the remaining SMs, leaving resident CTAs
            # spinning and the unscheduled CTAs unable to arrive.  Cooperative
            # launch makes the all-CTA residency contract explicit.
            cooperative=True,
            stream=stream,
        )
        # External split-materialized launch (same @cute.jit call, same
        # stream as the cooperative front-end above, so CUDA-graph capture
        # covers every kernel with no host reads and no replay-time
        # allocations).  Per-recipe operand contracts:
        #   * W4A8 split consumes the repacked weight planes and folds the
        #     self-ranged calibrated scales on the device side.
        #   * NVFP4 split consumes the ORIGINAL swizzled tensors: w13 payload
        #     [E][2n][K/2 bytes] (b_w13_u32 flat, expert-major) with its
        #     compact F8_128x4 sfb plane, down payload [E][K][n/2 bytes]
        #     (b_down_u32) with its compact sfb plane.  alpha[e] is the FC1
        #     weight dequant, global_scale[e] the intermediate-requant (a2)
        #     scale (the a1 scale is already carried by the published SFA
        #     plane), down_alpha[e] the FC2 weight dequant.  Every pool-scaled
        #     row/byte offset is computed inside the phase kernels in Int64.
        if cutlass.const_expr(self.external_materialized_fc1):
            if cutlass.const_expr(self.nvfp4_split_materialized):
                self.materialized_phase1_kernel(
                    packed_a_storage,
                    scale_storage,
                    b_w13_u32,
                    sfb_w13_tensor,
                    intermediate_u32,
                    token_map,
                    task_expert,
                    task_valid_rows,
                    expert_tile_base,
                    alpha,
                    global_scale,
                    Int32(a_input.shape[1]) // Int32(128),
                    gate_tile_cnt,
                    Int32(b_w13.shape[0]) // Int32(128),
                    max_active_clusters,
                    stream,
                )
            else:
                self.materialized_phase1_kernel(
                    packed_a_storage,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    intermediate_u32,
                    token_map,
                    token_weights,
                    task_expert,
                    task_valid_rows,
                    expert_tile_base,
                    alpha,
                    input_global_scale,
                    trellis_lut,
                    trellis_rotations,
                    Int32(a_input.shape[1]) // Int32(128),
                    gate_tile_cnt,
                    Int32(b_w13.shape[0]) // Int32(256),
                    max_active_clusters,
                    stream,
                )
        if cutlass.const_expr(self.external_materialized_fc2):
            if cutlass.const_expr(self.nvfp4_split_materialized):
                self.materialized_phase2_kernel(
                    intermediate_u32,
                    b_down_u32,
                    sfb_down_tensor,
                    scatter_output,
                    token_map,
                    token_weights,
                    task_expert,
                    task_valid_rows,
                    expert_tile_base,
                    down_alpha,
                    gate_tile_cnt,
                    Int32(b_down.shape[0]) // Int32(128),
                    max_active_clusters,
                    stream,
                )
            else:
                self.materialized_phase2_kernel(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    scatter_output,
                    token_map,
                    token_weights,
                    task_expert,
                    task_valid_rows,
                    expert_tile_base,
                    down_alpha,
                    global_scale,
                    trellis_lut,
                    gate_tile_cnt,
                    Int32(b_down.shape[0]) // Int32(256),
                    max_active_clusters,
                    Int32(0),
                    stream,
                )
