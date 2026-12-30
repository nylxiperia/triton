// RUN: triton-opt %s -split-input-file --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx950' --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 --convert-builtin-func-to-llvm | FileCheck %s

// Non-permutation wave64 OneSidedPreSelect layout (48 = 16 ^ 32):
// Must NOT enter AMD's permutation-only ConvertLayoutOpPermlaneSwap (which would
// invoke permlane16.swap directly on raw (%r0, %r1) without pre-select and
// silently drop one component of 48). Instead, it must lower via generalized
// OneSidedPreSelect (2 f32 selects + 1 XOR-16 shuffle) with 0 LDS and 0 barriers.
#src_amd = #ttg.generic_linear<{register=[[16]], lane=[[1], [2], [4], [8], [32], [64]], warp=[], block=[]}>
#dst_amd = #ttg.generic_linear<{register=[[32]], lane=[[1], [2], [4], [8], [48], [64]], warp=[], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: ttg.shared = 0 : i32
  // CHECK-LABEL: @convert_layout_amd_nonperm_no_permlane_miscompile
  tt.func private @convert_layout_amd_nonperm_no_permlane_miscompile(%arg0: tensor<128xf32, #src_amd>) -> tensor<128xf32, #dst_amd> {
    // CHECK-NOT: rocdl.s.barrier
    // CHECK: %[[R0:.*]] = llvm.select {{.*}}, f32
    // CHECK: %[[R1:.*]] = llvm.select {{.*}}, f32
    // CHECK: %[[B1:.*]] = llvm.bitcast %[[R1]] : f32 to i32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.permlane16.swap"(%[[B1]], %[[B1]],
    // CHECK-NOT: rocdl.s.barrier
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<128xf32, #src_amd> -> tensor<128xf32, #dst_amd>
    tt.return %0 : tensor<128xf32, #dst_amd>
  }
}
