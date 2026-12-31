# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T
from tilelang.layout import make_ppu_swizzled_layout
from tilelang.ppu.intrinsics.layout.mma_layout import ppu_ldmatrix_32x8_to_shared_16x16_layout
from tilelang.ppu.intrinsics.macro.mma_macro_generator import PPUTensorCoreIntrinEmitter

WARP_SIZE = 32
MMA_M = 16
MMA_N = 16
MMA_K = 16
LOG2E = 1.442695
HALF_TILE = MMA_M // 2
SHFL_FULL_MASK = 0xFFFFFFFF
PERM_LO_MASK = 0x5410
PERM_HI_MASK = 0x7632


# Each lane holds 4 element pairs (slots j=0..7) of a 16x16 tile: (0,1)/(2,3)/(4,5)/(6,7) are
# top-left / bottom-left (row+8) / top-right (col+8) / bottom-right (row+8,col+8).
# Map (tile block index, lane, slot j) -> logical matrix row/col index (including tile base offset).
# For h/S fragments axes are (DK, DV); for transposed u/o/v fragments axes are (DV, token), so _frag_col gives token index.
def _frag_row(m_tile, lane, j):
    return m_tile * MMA_M + lane // 4 + HALF_TILE * ((j % 4) // 2)


def _frag_col(n_tile, lane, j):
    return n_tile * MMA_N + 2 * (lane % 4) + j % 2 + HALF_TILE * (j // 4)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_fused_chunk_gdr_fwd_thread256(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    is_cp,
    state_v_first,
    block_DV=128,
    enable_aiu=False,
):
    assert enable_aiu, "PPU fwd intrinsic path requires AIU copy (arch >= ppu0015)"
    assert qkva_dtype in (torch.float16, torch.bfloat16), "intrinsic path requires fp16/bf16"
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    assert block_DV == 128, '256-register-chain fwd requires block_DV=128'
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK) if state_v_first else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (batch_size, H, DV, DK) if state_v_first else (batch_size, H, DK, DV)
    ht_shape = (
        (raw_batch_size, H, DV, DK) if state_v_first else (raw_batch_size, H, DK, DV)
    )

    dtype = "float16" if qkva_dtype == torch.float16 else "bfloat16"
    # S state is DK x DV (128 x 128): split DK across row_warps warps along M (8 x 16 = 128 rows),
    # with no split along N (block_col_warps=1). Gives 8 warps = 256 threads per CTA.
    row_warps = block_DV // MMA_M
    # Warp column count for P = Q @ K^T only. P is block_S x block_S (64 x 64), so 4 row-warps
    # cover its 64 rows and p_col_warps=2 column-warps use the remaining warp slots (4 x 2 = 8 warps).
    p_col_warps = block_DV // block_S
    # Shared emitter kwargs for the 8x1 S-state chain (u/o/v/op/state/vload, unpacked via **chain).
    # Keeping block_col_warps=1 lets S fragments pass C->A in registers on the same lanes without shared.
    chain = dict(
        a_dtype=dtype,
        b_dtype=dtype,
        accum_dtype="float32",
        block_row_warps=row_warps,
        block_col_warps=1,
        warp_row_tiles=MMA_M,
    )
    # P uses a 4 x p_col_warps warp grid (4 x 2 = 8 warps, same CTA threads as the 8 x 1 chain grid).
    emitter_p = PPUTensorCoreIntrinEmitter(
        a_dtype=dtype,
        b_dtype=dtype,
        accum_dtype="float32",
        a_transposed=False,
        b_transposed=True,
        block_row_warps=4,
        block_col_warps=p_col_warps,
        warp_row_tiles=MMA_M,
        warp_col_tiles=block_S // p_col_warps,
        chunk=DK,
    )
    emitter_u = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=True,
        warp_col_tiles=block_S,
        chunk=DK,
        **chain,
    )
    emitter_o = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=True,
        warp_col_tiles=block_S,
        chunk=DK,
        **chain,
    )
    emitter_v = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=True,
        warp_col_tiles=block_S,
        chunk=block_S,
        **chain,
    )
    emitter_op = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=True,
        warp_col_tiles=block_S,
        chunk=block_S,
        **chain,
    )
    emitter_state = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=False,
        warp_col_tiles=DK,
        chunk=block_S,
        **chain,
    )
    emitter_vload = PPUTensorCoreIntrinEmitter(
        a_transposed=True,
        b_transposed=True,
        warp_col_tiles=block_S,
        chunk=block_S,
        **chain,
    )

    @T.prim_func
    def tilelang_fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
        raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        with T.Kernel(
            T.ceildiv(DV, block_DV) * batch_size * H, threads=WARP_SIZE * row_warps
        ) as bbhv:
            tid = T.get_thread_binding()
            lane = tid % WARP_SIZE
            warp = tid // WARP_SIZE
            bbh = bbhv // T.ceildiv(DV, block_DV)
            bv = bbhv % T.ceildiv(DV, block_DV)
            bb = bbh // H
            bh = bbh % H
            bhg = bh // (H // Hg)
            DV_start = bv * block_DV
            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = (
                raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            )
            need_store_final_state = store_final_state & (
                raw_seq_end_idx == seq_end_idx
            )

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            batch_token_base = T.alloc_var("int32")
            seq_end_row = T.alloc_var("int32")
            batch_token_base = batch_idx * num_tokens
            seq_end_row = batch_token_base + seq_end_idx
            # Prefix bounds make AIU pad at the sequence end, not the tensor end.
            q_view = T.Tensor(
                (seq_end_row, Hg * DK),
                dtype,
                data=q.data,
            )
            k_view = T.Tensor(
                (seq_end_row, Hg * DK),
                dtype,
                data=k.data,
            )
            v_view = T.Tensor(
                (seq_end_row, H * DV),
                dtype,
                data=v.data,
            )
            a_view = T.Tensor(
                (seq_end_row, H * block_S),
                dtype,
                data=a.data,
            )
            b_view = T.Tensor(
                (seq_end_row, H),
                b_dtype,
                data=b.data,
            )
            g_view = T.Tensor(
                (seq_end_row, H),
                g_dtype,
                data=g.data,
            )
            q_shared = T.alloc_shared((2 * block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2 * block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((2 * block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2 * block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2 * block_S,), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2 * block_S,), dtype=accum_dtype, scope="shared")
            p_shared = T.alloc_shared((block_S, block_S), qkva_dtype)
            g_exp_shared = T.alloc_shared((block_S,), accum_dtype)
            g_rev_exp_shared = T.alloc_shared((block_S,), accum_dtype)

            g_fragment = T.alloc_fragment((block_S, block_S), accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), accum_dtype)
            # c_regs: registers per lane per m16n16 C atom (= 8); pack_words: uint32 words per atom
            # after packing pairs of bf16 values (8 floats -> 4 uint32 words).
            c_regs = emitter_state.local_size_out
            pack_words = c_regs // 2

            # State S fragment: warp_cols atoms along N per warp -> 8 * 8 = 64 floats/lane.
            h_fragment = T.alloc_local((emitter_state.warp_cols * c_regs,), accum_dtype)
            # Chunk fragments U/O/V: warp_cols = 4 atoms along N per warp -> 4 * 8 = 32 floats/lane.
            u_fragment = T.alloc_local((emitter_u.warp_cols * c_regs,), accum_dtype)
            o_fragment = T.alloc_local((emitter_u.warp_cols * c_regs,), accum_dtype)
            v_fragment = T.alloc_local((emitter_u.warp_cols * c_regs,), accum_dtype)

            # Main-chain MMA A/B operand register slots (bf16 elements; 8 elements per m16n16 atom).
            chain_a_regs = T.alloc_local((emitter_u.local_size_a,), qkva_dtype)
            # chain_b_regs sized for its widest user (emitter_state: DK/16 = 8 atoms); u/o/v/op reuse it.
            chain_b_regs = T.alloc_local((emitter_state.warp_cols * emitter_state.local_size_b,), qkva_dtype)
            p_lhs_regs = T.alloc_local((emitter_p.local_size_a,), qkva_dtype)
            p_rhs_regs = T.alloc_local((emitter_p.warp_cols * emitter_p.local_size_b,), qkva_dtype)
            vin = T.alloc_local((emitter_vload.local_size_a,), qkva_dtype)
            # Q in-place swap holds 4 bf16 elements (uint2) per slot.
            q_upper = T.alloc_local((4,), qkva_dtype)
            q_lower = T.alloc_local((4,), qkva_dtype)
            g_last_local = T.alloc_local((1,), accum_dtype)
            # Buffers for packing 2 bf16 values per uint32 word before T.stg32 stores.
            words = T.alloc_local((emitter_o.warp_cols * pack_words,), "uint32")
            repacked = T.alloc_local((pack_words,), "uint32")
            T.annotate_layout(
                {
                    q_shared: make_ppu_swizzled_layout(q_shared, k_major=True),
                    k_shared: make_ppu_swizzled_layout(k_shared, k_major=True),
                    v_shared: make_ppu_swizzled_layout(v_shared, k_major=False),
                    a_shared: make_ppu_swizzled_layout(a_shared, k_major=True),
                    p_shared: make_ppu_swizzled_layout(p_shared, k_major=True),
                    g_fragment: emitter_p.make_mma_store_layout(g_fragment),
                    a_fragment: emitter_p.make_mma_store_layout(a_fragment),
                    p_fragment: emitter_p.make_mma_store_layout(p_fragment),
                }
            )
            T.use_swizzle(10)
            if use_initial_state:
                for ki in T.unroll(DK // MMA_K):
                    for j in T.vectorized(c_regs):
                        row = _frag_row(warp, lane, j)
                        col = _frag_col(ki, lane, j)
                        if state_v_first:
                            h_fragment[ki * c_regs + j] = h0[bb, bh, DV_start + row, col]
                        else:
                            h_fragment[ki * c_regs + j] = h0[bb, bh, col, DV_start + row]
            else:
                T.clear(h_fragment)
            if num_iters > 0:
                copy_left_row = batch_token_base + seq_start_idx
                T.copy(
                    q_view[
                        copy_left_row : copy_left_row + block_S,
                        bhg * DK : (bhg + 1) * DK,
                    ],
                    q_shared[:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    k_view[
                        copy_left_row : copy_left_row + block_S,
                        bhg * DK : (bhg + 1) * DK,
                    ],
                    k_shared[:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    v_view[
                        copy_left_row : copy_left_row + block_S,
                        bh * DV + DV_start : bh * DV + DV_start + block_DV,
                    ],
                    v_shared[:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    a_view[
                        copy_left_row : copy_left_row + block_S,
                        bh * block_S : (bh + 1) * block_S,
                    ],
                    a_shared[:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    b_view[copy_left_row : copy_left_row + block_S, bh : bh + 1],
                    b_shared[:block_S],
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    g_view[copy_left_row : copy_left_row + block_S, bh : bh + 1],
                    g_shared[:block_S],
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.ptx_commit_group()
            for i_s in T.serial(num_iters):
                left = seq_start_idx + i_s * block_S
                roff = (i_s % 2) * block_S
                noff = (1 - i_s % 2) * block_S
                if store_h:
                    for ki in T.unroll(DK // MMA_K):
                        for j in T.vectorized(c_regs):
                            row = _frag_row(warp, lane, j)
                            col = _frag_col(ki, lane, j)
                            if state_v_first:
                                h[
                                    batch_idx,
                                    chunk_start_idx + i_s,
                                    bh,
                                    DV_start + row,
                                    col,
                                ] = T.cast(h_fragment[ki * c_regs + j], dtype)
                            else:
                                h[
                                    batch_idx,
                                    chunk_start_idx + i_s,
                                    bh,
                                    col,
                                    DV_start + row,
                                ] = T.cast(h_fragment[ki * c_regs + j], dtype)
                T.ptx_wait_group(0)
                for j_s in T.Parallel(block_S):
                    if left + j_s >= seq_end_idx:
                        g_shared[roff + j_s] = g[batch_idx, seq_end_idx - 1, bh]
                    g_exp_shared[j_s] = T.exp2(g_shared[roff + j_s] * LOG2E)
                T.sync_threads()
                g_last_local[0] = g_exp_shared[block_S - 1]
                if i_s + 1 < num_iters:
                    copy_left_row = batch_token_base + left + block_S
                    T.copy(
                        q_view[
                            copy_left_row : copy_left_row + block_S,
                            bhg * DK : (bhg + 1) * DK,
                        ],
                        q_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        k_view[
                            copy_left_row : copy_left_row + block_S,
                            bhg * DK : (bhg + 1) * DK,
                        ],
                        k_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        v_view[
                            copy_left_row : copy_left_row + block_S,
                            bh * DV + DV_start : bh * DV + DV_start + block_DV,
                        ],
                        v_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        a_view[
                            copy_left_row : copy_left_row + block_S,
                            bh * block_S : (bh + 1) * block_S,
                        ],
                        a_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        b_view[copy_left_row : copy_left_row + block_S, bh : bh + 1],
                        b_shared[noff : noff + block_S],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        g_view[copy_left_row : copy_left_row + block_S, bh : bh + 1],
                        g_shared[noff : noff + block_S],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.ptx_commit_group()
                for j_s, j_t in T.Parallel(block_S, block_S):
                    g_fragment[j_s, j_t] = g_shared[roff + j_s] - g_shared[roff + j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if j_s >= j_t:
                        g_fragment[j_s, j_t] = T.exp2(g_fragment[j_s, j_t] * LOG2E)
                    else:
                        g_fragment[j_s, j_t] = 0
                T.clear(p_fragment)
                for ki in T.serial(DK // MMA_K):
                    emitter_p.ldmatrix_a(p_lhs_regs, q_shared[roff : roff + block_S, :], ki)
                    emitter_p.ldmatrix_b(p_rhs_regs, k_shared[roff : roff + block_S, :], ki)
                    emitter_p.mma(p_lhs_regs, p_rhs_regs, p_fragment, ki)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] = a_shared[roff + j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= g_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= b_shared[roff + j_t]
                # Wait for all warps to finish reading raw A and Q before overwriting a_shared with Ag and swapping Q in place.
                T.sync_threads()
                # 16x16 swizzle tile: exchange 8-row/col half-tiles on Ag write-back.
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_shared[roff + j_s // MMA_M * MMA_M + j_s % HALF_TILE + j_t % MMA_M // HALF_TILE * HALF_TILE, j_t // MMA_M * MMA_M + j_t % HALF_TILE + j_s % MMA_M // HALF_TILE * HALF_TILE] = a_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_shared[j_s // MMA_M * MMA_M + j_s % HALF_TILE + j_t % MMA_M // HALF_TILE * HALF_TILE, j_t // MMA_M * MMA_M + j_t % HALF_TILE + j_s % MMA_M // HALF_TILE * HALF_TILE] = T.cast(p_fragment[j_s, j_t], dtype)
                # In-place Q half-block swap (8-row halves, 4-elem vectors) after P finishes reading Q.
                for x, y in T.Parallel(block_S // 2, DK // 8):
                    qr = roff + x // 8 * 16 + x % 8
                    qc = y // 2 * 16 + y % 2 * 4
                    for j in T.vectorized(4):
                        q_upper[j] = q_shared[qr, qc + 8 + j]
                        q_lower[j] = q_shared[qr + 8, qc + j]
                    for j in T.vectorized(4):
                        q_shared[qr, qc + 8 + j] = q_lower[j]
                        q_shared[qr + 8, qc + j] = q_upper[j]
                for j_s in T.Parallel(block_S):
                    g_rev_exp_shared[j_s] = T.if_then_else(
                        left + j_s < seq_end_idx,
                        T.exp2((g_shared[roff + block_S - 1] - g_shared[roff + j_s]) * LOG2E),
                        0.0,
                    )
                T.sync_threads()
                T.clear(u_fragment)
                T.clear(o_fragment)
                for ki in T.unroll(DK // MMA_K):
                    for j in T.vectorized(c_regs):
                        chain_a_regs[j] = h_fragment[ki * c_regs + j]
                    for kn in T.serial(block_S // MMA_K):
                        b_row, b_col = ppu_ldmatrix_32x8_to_shared_16x16_layout(lane, 0)
                        T.ptx_ldmatrix(T.bool(False), 4,
                            T.access_ptr(k_shared[roff + kn * MMA_K + b_row, ki * MMA_K + b_col], "r", extent=8),
                            T.access_ptr(chain_b_regs[kn * emitter_state.local_size_b], "w", extent=8))
                    emitter_u.mma(chain_a_regs, chain_b_regs, u_fragment, ki)
                    for nt in T.serial(block_S // MMA_N):
                        b_row, b_col = ppu_ldmatrix_32x8_to_shared_16x16_layout(lane, 0)
                        T.tix_ldmatrix_swzl(T.bool(False), 4,
                            T.access_ptr(q_shared[roff + nt * MMA_K + b_row, ki * MMA_K + b_col], "r", extent=8),
                            T.access_ptr(chain_b_regs[nt * emitter_state.local_size_b], "w", extent=8), 0, T.bool(False))
                    emitter_o.mma(chain_a_regs, chain_b_regs, o_fragment, ki)
                for ki in T.unroll(block_S // MMA_N):
                    emitter_vload.ldmatrix_a(vin, v_shared[roff : roff + block_S, :], ki)
                    for j in T.vectorized(c_regs):
                        col = _frag_col(ki, lane, j)
                        u_fragment[ki * c_regs + j] *= -g_exp_shared[col]
                    for j in T.vectorized(c_regs):
                        u_fragment[ki * c_regs + j] += vin[j]
                    for j in T.vectorized(c_regs):
                        col = _frag_col(ki, lane, j)
                        o_fragment[ki * c_regs + j] *= scale * g_exp_shared[col]
                T.clear(v_fragment)
                for ki in T.unroll(block_S // MMA_N):
                    for j in T.vectorized(c_regs):
                        chain_a_regs[j] = u_fragment[ki * c_regs + j]
                    for nt in T.serial(block_S // MMA_N):
                        b_row, b_col = ppu_ldmatrix_32x8_to_shared_16x16_layout(lane, 0)
                        T.tix_ldmatrix_swzl(T.bool(False), 4,
                            T.access_ptr(a_shared[roff + nt * MMA_K + b_row, ki * MMA_K + b_col], "r", extent=8),
                            T.access_ptr(chain_b_regs[nt * emitter_state.local_size_b], "w", extent=8), 0, T.bool(False))
                    emitter_v.mma(chain_a_regs, chain_b_regs, v_fragment, ki)
                for j in T.vectorized(emitter_state.warp_cols * c_regs):
                    h_fragment[j] *= g_last_local[0]
                for ki in T.unroll(block_S // MMA_N):
                    for j in T.vectorized(c_regs):
                        chain_a_regs[j] = v_fragment[ki * c_regs + j]
                    for nt in T.serial(block_S // MMA_N):
                        b_row, b_col = ppu_ldmatrix_32x8_to_shared_16x16_layout(lane, 0)
                        T.tix_ldmatrix_swzl(T.bool(False), 4,
                            T.access_ptr(p_shared[nt * MMA_K + b_row, ki * MMA_K + b_col], "r", extent=8),
                            T.access_ptr(chain_b_regs[nt * emitter_state.local_size_b], "w", extent=8), 0, T.bool(False))
                    emitter_op.mma(chain_a_regs, chain_b_regs, o_fragment, ki)
                if store_o:
                    src0 = (lane % 4) * 8 + lane // 8
                    src1 = src0 | 4
                    selector = T.if_then_else(
                        (lane & 4) != 0, T.uint32(PERM_HI_MASK), T.uint32(PERM_LO_MASK)
                    )
                    # o_fragment holds transposed O (row=DV, col=token); global o wants [token, DV]. Transpose in registers.
                    # Step 1: pack 2 adjacent tokens (slots 2j, 2j+1) of one DV channel into one uint32 (lo/hi 16-bit halves).
                    for j in T.unroll(emitter_o.warp_cols * pack_words):
                        words[j] = T.cast(
                            T.reinterpret(T.cast(o_fragment[2 * j], dtype), "uint16"),
                            "uint32",
                        ) | (
                            T.cast(
                                T.reinterpret(T.cast(o_fragment[2 * j + 1], dtype), "uint16"),
                                "uint32",
                            )
                            << 16
                        )
                    for ki in T.unroll(block_S // MMA_N):
                        # Step 2: fetch words from two lanes with adjacent DV (src0, src1) and use byte_perm to pick one token.
                        # Result repacked[j] = uint32 packing (o[token, DV], o[token, DV+1]) for the row/col written below.
                        for j in T.unroll(pack_words):
                            lo = T.call_pure_extern(
                                "uint32",
                                "__shfl_sync",
                                T.uint32(SHFL_FULL_MASK),
                                words[ki * pack_words + j],
                                src0,
                            )
                            hi = T.call_pure_extern(
                                "uint32",
                                "__shfl_sync",
                                T.uint32(SHFL_FULL_MASK),
                                words[ki * pack_words + j],
                                src1,
                            )
                            repacked[j] = T.call_pure_extern(
                                "uint32", "__byte_perm", lo, hi, selector
                            )
                        # Step 3: predicated 32-bit global store writes both bf16 values at (row=token, col=DV) and col+1.
                        for rg in T.unroll(2):
                            for cg in T.unroll(2):
                                row = ki * 16 + lane // 4 + rg * 8
                                col = warp * 16 + (lane % 4) * 2 + cg * 8
                                T.stg32(
                                    o[batch_idx, left + row, bh, DV_start + col],
                                    repacked[rg * 2 + cg],
                                    pred=(left + row < seq_end_idx),
                                )
                for ki in T.unroll(block_S // MMA_N):
                    for j in T.vectorized(c_regs):
                        col = _frag_col(ki, lane, j)
                        chain_a_regs[j] = v_fragment[ki * c_regs + j] * g_rev_exp_shared[col]
                    emitter_state.ldmatrix_b(chain_b_regs, k_shared[roff : roff + block_S, :], ki)
                    emitter_state.mma(chain_a_regs, chain_b_regs, h_fragment, ki)
            # Store final S
            if need_store_final_state:
                for ki in T.unroll(DK // MMA_K):
                    for j in T.vectorized(c_regs):
                        row = _frag_row(warp, lane, j)
                        col = _frag_col(ki, lane, j)
                        if state_v_first:
                            # Identity shuffle keeps ht store scalar and avoids degrading main-loop register scheduling.
                            v_ht = T.call_pure_extern("float32", "__shfl_sync", T.uint32(SHFL_FULL_MASK), h_fragment[ki * c_regs + j], lane)
                            ht[raw_batch_idx, bh, DV_start + row, col] = v_ht
                        else:
                            ht[raw_batch_idx, bh, col, DV_start + row] = h_fragment[ki * c_regs + j]
            # Clear the full padding tail, not just the last chunk's remaining rows.
            if store_o:
                if bb == batch_size - 1:
                    for i_p in T.serial(T.ceildiv(num_tokens - seq_end_idx, block_S)):
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if seq_end_idx + i_p * block_S + j_s < num_tokens:
                                o[
                                    batch_idx,
                                    seq_end_idx + i_p * block_S + j_s,
                                    bh,
                                    DV_start + j_v,
                                ] = 0

    return tilelang_fused_chunk_gdr_fwd_kernel.with_attr(
        "tilelang_pass_configs", {"tl.disable_aiu_lower": False}
    )
