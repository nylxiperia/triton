//===- WarpLayoutPlan.h - Generalized GF(2) Warp-Local Layout Plan -*- C++
//-*-===//
//
// Generalized O((r + l)^3) GF(2) warp-local linear layout conversion planner:
//   1. DirectPull (Q = 0) via exact affine kernel solve K_reg * Z_Q = Q_0
//   2. One-Sided Pre-Select when rowspace(Q) <= rowspace(S)
//   3. Exact Pareto-optimal fixed-width Block-ULU (Theorem B, both corners) +
//      Generalized Ship + ker(C) sub-32-bit packing
//   4. Universal Singular Lift for arbitrary non-square/broadcast/singular maps
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_ANALYSIS_WARPLAYOUTPLAN_H
#define TRITON_ANALYSIS_WARPLAYOUTPLAN_H

#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::triton::gpu {

// Explicit-dimension GF(2) binary matrix (rows x cols, cols <= 64).
struct GF2Mat {
  int rows = 0;
  int cols = 0;
  std::vector<uint64_t> r;

  GF2Mat() = default;
  GF2Mat(int m, int n);

  static GF2Mat identity(int n);
  int get(int i, int j) const;
  void set(int i, int j, int v);
  void flip(int i, int j);
  bool isZero() const;
  bool isIdentity() const;
  uint64_t matVec(uint64_t x) const;
  GF2Mat transpose() const;
  GF2Mat submatrix(int r0, int c0, int m, int n) const;

  static GF2Mat add(const GF2Mat &A, const GF2Mat &B);
  static GF2Mat mul(const GF2Mat &A, const GF2Mat &B);
  static GF2Mat hstack(const GF2Mat &A, const GF2Mat &B);
  static GF2Mat vstack(const GF2Mat &A, const GF2Mat &B);
};

// Decompose B (m x n) into rank(B) rank-1 outer products (u_k, v_k) such that
// B = XOR_k (u_k * v_k^T).
std::vector<std::pair<uint64_t, uint64_t>> gf2Rank1Decomp(const GF2Mat &B);

enum class WarpPlanKind {
  DirectPull,
  OneSidedPreSelect,
  BlockULUCorner1,
  BlockULUCorner2,
  UniversalSingularLift,
};

struct GeneralizedWarpPlan {
  WarpPlanKind kind = WarpPlanKind::DirectPull;
  int rS = 0;
  int rT = 0;
  int rM = 0;
  int l = 0;
  int wWarp = 0;  // warp coordinate bits
  int wBlock = 0; // CTA/block coordinate bits

  // Stage 1 (pre-select on source lane):
  //   mid_in[l][rm] = in[l][A_pre * rm ^ B_pre * l ^ B_outer * (warp, block)]
  GF2Mat A_pre;   // rS x rM
  GF2Mat B_pre;   // rS x l
  GF2Mat B_outer; // rS x (wWarp + wBlock)

  // Stage 2 (1-round warp shuffle):
  //   mid_out[l'][rm] = mid_in[C_shfl * rm ^ D_shfl * l' ^ W_lane * (warp,
  //   block)][rm]
  GF2Mat C_shfl; // l x rM
  GF2Mat D_shfl; // l x l
  GF2Mat W_lane; // l x (wWarp + wBlock)

  // Stage 3 (post-select on target lane):
  //   out[l'][r'] = mid_out[l'][A_post * r' ^ B_post * l']
  GF2Mat A_post; // rM x rT
  GF2Mat B_post; // rM x l

  // Packing & Generalized Ship metadata:
  int nPack = 0;
  bool useGeneralizedShip = false;
  int shipRegBit = -1;
  uint64_t shipLaneMask = 0;
  uint64_t shipPredMask = 0;

  int kPre = 0;
  int kPost = 0;
  int kOuter = 0;
  bool isXorShuffle = false;
  uint64_t estShflCount = 0;
  uint64_t estSelpCount = 0;
};

// Legacy permutation fast-path predicate shared between Utility.cpp and
// ConvertLayoutOpToLLVM.cpp so existing permutation lowering is unchanged.
bool canUseLegacyPermWarpShuffle(const triton::LinearLayout &srcLayout,
                                 const triton::LinearLayout &dstLayout,
                                 bool forceWarpShuffle);

// Attempt to construct a generalized 1-round warp-local conversion plan for
// `srcLayout -> dstLayout` (both already stripped of zero register bases).
// Returns std::nullopt if the conversion is not warp-local or if the hybrid
// cost model prefers shared memory (unless `forceWarpShuffle` is true).
std::optional<GeneralizedWarpPlan>
getGeneralizedWarpConversionPlan(const triton::LinearLayout &srcLayout,
                                 const triton::LinearLayout &dstLayout,
                                 int bitwidth, bool forceWarpShuffle);

} // namespace mlir::triton::gpu

#endif // TRITON_ANALYSIS_WARPLAYOUTPLAN_H
