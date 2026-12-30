// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --triton-nvidia-gpu-membar --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm="ptx-version=88" -reconcile-unrealized-casts | FileCheck %s

// 1. Non-permutation generic_linear XOR swizzle -> Generalized Ship (0 SMEM, 0 barrier).
#src_swiz = #ttg.generic_linear<{register=[[32], [64]], lane=[[1], [2], [4], [8], [16]], warp=[[192], [256]], block=[]}>
#dst_swiz = #ttg.generic_linear<{register=[[32], [16]], lane=[[1], [2], [4], [8], [64]], warp=[[192], [256]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: ttg.shared = 0 : i32
  // CHECK-LABEL: @convert_layout_generic_linear_ship
  tt.func private @convert_layout_generic_linear_ship(%arg0: tensor<512xf32, #src_swiz>) -> tensor<512xf32, #dst_swiz> {
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.select
    // CHECK: nvvm.shfl.sync bfly
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<512xf32, #src_swiz> -> tensor<512xf32, #dst_swiz>
    tt.return %0 : tensor<512xf32, #dst_swiz>
  }
}

// -----

// 2. TRUE non-permutation Rank-2 Block-ULU (`warp=[[192],[256]]` violates permutation
// while swapping 2 register bits with 2 lane bits -> rank(Q)=2, BlockULUCorner1,
// kPre=2, kPost=2, 0 SMEM, 0 barrier).
#src_nonperm = #ttg.generic_linear<{register=[[1], [2]], lane=[[4], [8], [16], [32], [64]], warp=[[192], [256]], block=[]}>
#dst_nonperm = #ttg.generic_linear<{register=[[4], [8]], lane=[[1], [2], [16], [32], [64]], warp=[[192], [256]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: ttg.shared = 0 : i32
  // CHECK-LABEL: @convert_layout_nonperm_rank2_block_ulu
  tt.func private @convert_layout_nonperm_rank2_block_ulu(%arg0: tensor<512xf32, #src_nonperm>) -> tensor<512xf32, #dst_nonperm> {
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.select {{.*}}, f32
    // CHECK: nvvm.shfl.sync
    // CHECK: llvm.select {{.*}}, f32
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 {force_warp_shuffle} : tensor<512xf32, #src_nonperm> -> tensor<512xf32, #dst_nonperm>
    tt.return %0 : tensor<512xf32, #dst_nonperm>
  }
}

// -----

// 3. DirectPull (Q = 0, expanded broadcast, f16x2 packed via ker(C))
// -> 0 SMEM, 0 barrier, ZERO f16/vector data selects.
#dp_src = #ttg.linear<{register=[[0, 1], [0, 2]], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp=[[32, 0], [64, 0], [0, 0]], block=[]}>
#dp_dst = #ttg.linear<{register=[[0, 1], [0, 2], [4, 0], [8, 0]], lane=[[0, 0], [0, 0], [0, 0], [1, 0], [2, 0]], warp=[[32, 0], [64, 0], [16, 0]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK: ttg.shared = 0 : i32
  // CHECK-LABEL: @convert_layout_direct_pull_broadcast_expanded
  tt.func private @convert_layout_direct_pull_broadcast_expanded(%arg0: tensor<128x4xf16, #dp_src>) -> tensor<128x4xf16, #dp_dst> {
    // CHECK-NOT: nvvm.bar
    // CHECK-NOT: llvm.select {{.*}}, f16
    // CHECK-NOT: llvm.select {{.*}}, vector
    // CHECK-COUNT-8: nvvm.shfl.sync idx
    // CHECK-NOT: llvm.select {{.*}}, f16
    // CHECK-NOT: llvm.select {{.*}}, vector
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<128x4xf16, #dp_src> -> tensor<128x4xf16, #dp_dst>
    tt.return %0 : tensor<128x4xf16, #dp_dst>
  }
}

// -----

// 4. Dedicated nonzero-Q0 affine kernel solve -> DirectPull (K_reg * Z_Q = Q0):
// src has nontrivial kernel (reg0 ^ lane0 = 0), so invertAndComposeLocal yields
// Q0[0,0] = 1 != 0. Affine kernel correction eliminates Q0 -> Q = 0 DirectPull
// with 0 SMEM, 0 barrier, and ZERO f32 data selects.
#aff_src = #ttg.generic_linear<{register=[[1], [2]], lane=[[1], [4], [8], [16], [32]], warp=[], block=[]}>
#aff_dst = #ttg.linear<{register=[[2], [4]], lane=[[1], [8], [16], [32], [0]], warp=[], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK: ttg.shared = 0 : i32
  // CHECK-LABEL: @convert_layout_direct_pull_affine_kernel_solve
  tt.func private @convert_layout_direct_pull_affine_kernel_solve(%arg0: tensor<64xf32, #aff_src>) -> tensor<64xf32, #aff_dst> {
    // CHECK-NOT: nvvm.bar
    // CHECK-NOT: llvm.select {{.*}}, f32
    // CHECK-COUNT-4: nvvm.shfl.sync idx
    // CHECK-NOT: llvm.select {{.*}}, f32
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<64xf32, #aff_src> -> tensor<64xf32, #aff_dst>
    tt.return %0 : tensor<64xf32, #aff_dst>
  }
}

// -----

// 5. Sub-byte (i1) & 64-bit pointer (!tt.ptr<f32>) generalized XOR swizzle lowering.
#src_swiz_t = #ttg.generic_linear<{register=[[32], [64]], lane=[[1], [2], [4], [8], [16]], warp=[[192], [256]], block=[]}>
#dst_swiz_t = #ttg.generic_linear<{register=[[32], [16]], lane=[[1], [2], [4], [8], [64]], warp=[[192], [256]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: ttg.shared = 0 : i32
  // CHECK-LABEL: @convert_layout_generic_linear_i1_and_ptr
  tt.func private @convert_layout_generic_linear_i1_and_ptr(
      %arg0: tensor<512xi1, #src_swiz_t>,
      %arg1: tensor<512x!tt.ptr<f32>, #src_swiz_t>)
      -> (tensor<512xi1, #dst_swiz_t>, tensor<512x!tt.ptr<f32>, #dst_swiz_t>) {
    // CHECK-NOT: nvvm.bar
    // CHECK: nvvm.shfl.sync bfly
    // CHECK: llvm.ptrtoint
    // CHECK: nvvm.shfl.sync bfly
    // CHECK: llvm.inttoptr
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<512xi1, #src_swiz_t> -> tensor<512xi1, #dst_swiz_t>
    %1 = ttg.convert_layout %arg1 : tensor<512x!tt.ptr<f32>, #src_swiz_t> -> tensor<512x!tt.ptr<f32>, #dst_swiz_t>
    tt.return %0, %1 : tensor<512xi1, #dst_swiz_t>, tensor<512x!tt.ptr<f32>, #dst_swiz_t>
  }
}

// -----

// 6. Hybrid cost model negative test: heavy multi-swap high-register layout stays on SMEM.
#heavy_src = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#heavy_dst = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-NOT: ttg.shared = 0 : i32
  // CHECK-LABEL: @convert_layout_heavy_multiswap_stays_smem
  tt.func private @convert_layout_heavy_multiswap_stays_smem(%arg0: tensor<8x32xf32, #heavy_src>) -> tensor<8x32xf32, #heavy_dst> {
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<8x32xf32, #heavy_src> -> tensor<8x32xf32, #heavy_dst>
    tt.return %0 : tensor<8x32xf32, #heavy_dst>
  }
}
