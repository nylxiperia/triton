// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --convert-triton-gpu-to-llvm="ptx-version=88" -verify-diagnostics

// Unsupported force_warp_shuffle (rT = 13 > kMaxRegBits = 12 on a warp-local
// non-permutation layout) must emit a clean diagnostic in both debug and
// release builds rather than asserting or silently falling back to SMEM.
#src_small = #ttg.generic_linear<{
  register=[[64]],
  lane=[[1], [2], [4], [8], [16]],
  warp=[[48]],
  block=[]
}>
#dst_too_many_regs = #ttg.generic_linear<{
  register=[[1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [64]],
  lane=[[64], [2], [4], [8], [16]],
  warp=[[48]],
  block=[]
}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  tt.func private @convert_layout_force_warp_shuffle_unsupported(
      %arg0: tensor<128xi1, #src_small>) -> tensor<128xi1, #dst_too_many_regs> {
    // expected-error @below {{force_warp_shuffle requires a supported warp-local shuffle decomposition}}
    // expected-error @below {{failed to legalize operation 'ttg.convert_layout'}}
    %0 = ttg.convert_layout %arg0 {force_warp_shuffle} : tensor<128xi1, #src_small> -> tensor<128xi1, #dst_too_many_regs>
    tt.return %0 : tensor<128xi1, #dst_too_many_regs>
  }
}
