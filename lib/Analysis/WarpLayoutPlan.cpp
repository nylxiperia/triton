//===- WarpLayoutPlan.cpp - Generalized GF(2) Warp-Local Layout Plan ------===//
//
// Implements the O((r + l)^3) GF(2) Warp-Local Linear Layout Conversion
// planner:
//   - DirectPull (Q = 0) via exact affine kernel solve K_reg * Z_Q = Q_0
//   - One-Sided Pre-Select when rowspace(Q) <= rowspace(S)
//   - Exact Pareto-optimal fixed-width Block-ULU (both corners) + Generalized
//   Ship
//   - ker(C) sub-32-bit packing & Universal Singular Lift
//
//===----------------------------------------------------------------------===//

#include "triton/Analysis/WarpLayoutPlan.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <tuple>

namespace mlir::triton::gpu {

//===----------------------------------------------------------------------===//
// GF(2) Matrix Primitives (zero-dimension safe, strictly O((r+l)^3))
//===----------------------------------------------------------------------===//

GF2Mat::GF2Mat(int m, int n) : rows(m), cols(n), r(m, 0ULL) {
  assert(m >= 0 && n >= 0 && n <= 64);
}

GF2Mat GF2Mat::identity(int n) {
  GF2Mat M(n, n);
  for (int i = 0; i < n; ++i)
    M.r[i] = 1ULL << i;
  return M;
}

int GF2Mat::get(int i, int j) const {
  return static_cast<int>((r[i] >> j) & 1ULL);
}

void GF2Mat::set(int i, int j, int v) {
  if (v & 1)
    r[i] |= (1ULL << j);
  else
    r[i] &= ~(1ULL << j);
}

void GF2Mat::flip(int i, int j) { r[i] ^= (1ULL << j); }

bool GF2Mat::isZero() const {
  for (uint64_t row : r)
    if (row != 0ULL)
      return false;
  return true;
}

bool GF2Mat::isIdentity() const {
  if (rows != cols)
    return false;
  for (int i = 0; i < rows; ++i)
    if (r[i] != (1ULL << i))
      return false;
  return true;
}

uint64_t GF2Mat::matVec(uint64_t x) const {
  if (rows > 64)
    llvm::report_fatal_error("GF2Mat::matVec requires rows <= 64");
  uint64_t out = 0;
  for (int i = 0; i < rows; ++i)
    if (std::popcount(r[i] & x) & 1)
      out |= (1ULL << i);
  return out;
}

GF2Mat GF2Mat::transpose() const {
  if (rows > 64)
    llvm::report_fatal_error("GF2Mat::transpose requires rows <= 64");
  GF2Mat T(cols, rows);
  for (int i = 0; i < rows; ++i) {
    uint64_t mask = r[i];
    while (mask) {
      int j = std::countr_zero(mask);
      T.r[j] |= (1ULL << i);
      mask &= mask - 1;
    }
  }
  return T;
}

GF2Mat GF2Mat::submatrix(int r0, int c0, int m, int n) const {
  GF2Mat S(m, n);
  if (m == 0 || n == 0)
    return S;
  assert(r0 >= 0 && c0 >= 0 && r0 + m <= rows && c0 + n <= cols && c0 < 64);
  uint64_t colMask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
  for (int i = 0; i < m; ++i)
    S.r[i] = (r[r0 + i] >> c0) & colMask;
  return S;
}

GF2Mat GF2Mat::add(const GF2Mat &A, const GF2Mat &B) {
  assert(A.rows == B.rows && A.cols == B.cols);
  GF2Mat C(A.rows, A.cols);
  for (int i = 0; i < A.rows; ++i)
    C.r[i] = A.r[i] ^ B.r[i];
  return C;
}

GF2Mat GF2Mat::mul(const GF2Mat &A, const GF2Mat &B) {
  assert(A.cols == B.rows);
  GF2Mat C(A.rows, B.cols);
  if (A.rows == 0 || A.cols == 0 || B.cols == 0)
    return C;
  for (int i = 0; i < A.rows; ++i) {
    uint64_t acc = 0;
    uint64_t rowA = A.r[i];
    while (rowA) {
      int t = std::countr_zero(rowA);
      acc ^= B.r[t];
      rowA &= rowA - 1;
    }
    C.r[i] = acc;
  }
  return C;
}

GF2Mat GF2Mat::hstack(const GF2Mat &A, const GF2Mat &B) {
  assert(A.rows == B.rows && A.cols + B.cols <= 64);
  if (B.cols == 0)
    return A;
  if (A.cols == 0)
    return B;
  GF2Mat C(A.rows, A.cols + B.cols);
  for (int i = 0; i < A.rows; ++i)
    C.r[i] = A.r[i] | (B.r[i] << A.cols);
  return C;
}

GF2Mat GF2Mat::vstack(const GF2Mat &A, const GF2Mat &B) {
  assert(A.cols == B.cols);
  GF2Mat C(A.rows + B.rows, A.cols);
  for (int i = 0; i < A.rows; ++i)
    C.r[i] = A.r[i];
  for (int i = 0; i < B.rows; ++i)
    C.r[A.rows + i] = B.r[i];
  return C;
}

namespace {

struct WideRow {
  uint64_t lo = 0;
  uint64_t hi = 0;
  int get(int c) const {
    return (c < 64) ? static_cast<int>((lo >> c) & 1ULL)
                    : static_cast<int>((hi >> (c - 64)) & 1ULL);
  }
  void set(int c) {
    if (c < 64)
      lo |= (1ULL << c);
    else
      hi |= (1ULL << (c - 64));
  }
  void xorWith(const WideRow &o) {
    lo ^= o.lo;
    hi ^= o.hi;
  }
};

std::pair<std::vector<WideRow>, std::vector<int>>
gf2RrefWide(std::vector<WideRow> mat, int ncols) {
  int m = static_cast<int>(mat.size());
  std::vector<int> pivs;
  int row = 0;
  for (int c = 0; c < ncols && row < m; ++c) {
    int piv = -1;
    for (int i = row; i < m; ++i) {
      if (mat[i].get(c)) {
        piv = i;
        break;
      }
    }
    if (piv < 0)
      continue;
    std::swap(mat[row], mat[piv]);
    const WideRow &pr = mat[row];
    for (int i = 0; i < m; ++i)
      if (i != row && mat[i].get(c))
        mat[i].xorWith(pr);
    pivs.push_back(c);
    ++row;
  }
  mat.resize(row);
  return {std::move(mat), std::move(pivs)};
}

std::pair<std::vector<uint64_t>, std::vector<int>>
gf2Rref(std::vector<uint64_t> mat, int ncols) {
  assert(ncols <= 64);
  int m = static_cast<int>(mat.size());
  std::vector<int> pivs;
  int row = 0;
  for (int c = 0; c < ncols && row < m; ++c) {
    int piv = -1;
    for (int i = row; i < m; ++i) {
      if ((mat[i] >> c) & 1ULL) {
        piv = i;
        break;
      }
    }
    if (piv < 0)
      continue;
    std::swap(mat[row], mat[piv]);
    uint64_t pr = mat[row];
    for (int i = 0; i < m; ++i)
      if (i != row && ((mat[i] >> c) & 1ULL))
        mat[i] ^= pr;
    pivs.push_back(c);
    ++row;
  }
  mat.resize(row);
  return {std::move(mat), std::move(pivs)};
}

int gf2Rank(const GF2Mat &A) {
  if (A.rows == 0 || A.cols == 0)
    return 0;
  auto [_, pivs] = gf2Rref(A.r, A.cols);
  return static_cast<int>(pivs.size());
}

std::optional<GF2Mat> gf2Inv(const GF2Mat &A) {
  assert(A.rows == A.cols && A.cols <= 64);
  int n = A.rows;
  if (n == 0)
    return GF2Mat(0, 0);
  std::vector<WideRow> aug(n);
  for (int i = 0; i < n; ++i) {
    aug[i].lo = A.r[i];
    aug[i].set(n + i);
  }
  auto [rr, pivs] = gf2RrefWide(std::move(aug), 2 * n);
  if (static_cast<int>(pivs.size()) < n)
    return std::nullopt;
  for (int i = 0; i < n; ++i)
    if (pivs[i] != i)
      return std::nullopt;
  GF2Mat inv(n, n);
  for (int i = 0; i < n; ++i) {
    uint64_t rowMask = 0;
    for (int j = 0; j < n; ++j)
      if (rr[i].get(n + j))
        rowMask |= (1ULL << j);
    inv.r[i] = rowMask;
  }
  return inv;
}

std::pair<std::optional<GF2Mat>, std::vector<uint64_t>>
gf2SolveRight(const GF2Mat &S, const GF2Mat &T) {
  assert(S.rows == T.rows && S.cols <= 64 && T.cols <= 64 &&
         S.cols + T.cols <= 128);
  int d = S.rows, nS = S.cols, nT = T.cols;
  if (d == 0) {
    std::vector<uint64_t> ker(nS);
    for (int c = 0; c < nS; ++c)
      ker[c] = 1ULL << c;
    return {GF2Mat(nS, nT), std::move(ker)};
  }
  std::vector<WideRow> aug(d);
  for (int i = 0; i < d; ++i) {
    aug[i].lo = S.r[i];
    for (int j = 0; j < nT; ++j)
      if ((T.r[i] >> j) & 1ULL)
        aug[i].set(nS + j);
  }
  auto [rr, pivs] = gf2RrefWide(std::move(aug), nS + nT);
  for (int p : pivs)
    if (p >= nS)
      return {std::nullopt, {}};

  uint64_t pivMask = 0;
  for (int p : pivs)
    pivMask |= (1ULL << p);

  GF2Mat M0(nS, nT);
  for (size_t ri = 0; ri < pivs.size(); ++ri) {
    uint64_t rowVal = 0;
    for (int j = 0; j < nT; ++j)
      if (rr[ri].get(nS + j))
        rowVal |= (1ULL << j);
    M0.r[pivs[ri]] = rowVal;
  }

  std::vector<uint64_t> ker;
  for (int fc = 0; fc < nS; ++fc) {
    if ((pivMask >> fc) & 1ULL)
      continue;
    uint64_t v = 1ULL << fc;
    for (size_t ri = 0; ri < pivs.size(); ++ri)
      if (rr[ri].get(fc))
        v |= (1ULL << pivs[ri]);
    ker.push_back(v);
  }
  return {std::move(M0), std::move(ker)};
}

std::optional<GF2Mat> gf2RowspaceSolve(const GF2Mat &A, const GF2Mat &B) {
  assert(A.cols == B.cols);
  if (B.rows == 0)
    return GF2Mat(0, A.rows);
  if (B.cols == 0)
    return GF2Mat(B.rows, A.rows);
  auto [XT, _] = gf2SolveRight(A.transpose(), B.transpose());
  if (!XT.has_value())
    return std::nullopt;
  return XT->transpose();
}

struct RankNormalForm {
  GF2Mat F1;
  GF2Mat F2;
  int rank = 0;
};

RankNormalForm gf2RankNormalForm(const GF2Mat &A) {
  int m = A.rows, n = A.cols;
  GF2Mat F1 = GF2Mat::identity(m);
  GF2Mat F2 = GF2Mat::identity(n);
  if (m == 0 || n == 0)
    return {std::move(F1), std::move(F2), 0};
  GF2Mat M = A;
  int r = 0;
  for (int k = 0; k < std::min(m, n); ++k) {
    int pi = -1, pj = -1;
    for (int i = r; i < m && pi < 0; ++i) {
      uint64_t rem = M.r[i] >> r;
      if (rem) {
        pi = i;
        pj = r + std::countr_zero(rem);
      }
    }
    if (pi < 0)
      break;
    if (pi != r) {
      std::swap(M.r[r], M.r[pi]);
      std::swap(F1.r[r], F1.r[pi]);
    }
    if (pj != r) {
      for (int i = 0; i < m; ++i) {
        int b1 = M.get(i, r), b2 = M.get(i, pj);
        if (b1 != b2) {
          M.flip(i, r);
          M.flip(i, pj);
        }
      }
      for (int i = 0; i < n; ++i) {
        int b1 = F2.get(i, r), b2 = F2.get(i, pj);
        if (b1 != b2) {
          F2.flip(i, r);
          F2.flip(i, pj);
        }
      }
    }
    for (int i = 0; i < m; ++i) {
      if (i != r && M.get(i, r)) {
        M.r[i] ^= M.r[r];
        F1.r[i] ^= F1.r[r];
      }
    }
    for (int j = 0; j < n; ++j) {
      if (j != r && M.get(r, j)) {
        for (int i = 0; i < m; ++i)
          if (M.get(i, r))
            M.flip(i, j);
        for (int i = 0; i < n; ++i)
          if (F2.get(i, r))
            F2.flip(i, j);
      }
    }
    ++r;
  }
  return {std::move(F1), std::move(F2), r};
}

// Insertion-order incremental GF(2) echelon basis preserving exact pivot
// orthogonality: for every j > i, bit piv_i of vec_j is 0.
struct IncrementalBasis {
  std::vector<std::pair<int, uint64_t>> order;
  uint64_t pivMask = 0;

  uint64_t reduce(uint64_t v) const {
    for (const auto &[p, b] : order)
      if ((v >> p) & 1ULL)
        v ^= b;
    return v;
  }

  std::optional<std::pair<int, uint64_t>> insertReduced(uint64_t rem) {
    if (rem == 0ULL)
      return std::nullopt;
    int p = std::countr_zero(rem);
    assert(((pivMask >> p) & 1ULL) == 0ULL &&
           "Duplicate pivot in IncrementalBasis!");
    order.emplace_back(p, rem);
    pivMask |= (1ULL << p);
    return std::make_pair(p, rem);
  }

  std::optional<std::pair<int, uint64_t>> add(uint64_t v) {
    return insertReduced(reduce(v));
  }
};

std::vector<uint64_t> independentSubset(const std::vector<uint64_t> &vecs) {
  IncrementalBasis eb;
  std::vector<uint64_t> out;
  for (uint64_t v : vecs)
    if (eb.add(v).has_value())
      out.push_back(v);
  return out;
}

GF2Mat gf2ColReduce(const GF2Mat &QL, const GF2Mat &QR, const GF2Mat &A) {
  int r = QL.rows, rS = QL.cols, s = A.cols;
  GF2Mat W1(s, rS);
  if (r == 0 || rS == 0 || s == 0)
    return W1;
  GF2Mat QRA = GF2Mat::add(QR, A);
  GF2Mat Mspan = GF2Mat::hstack(QRA, A);
  auto [_, pivs] = gf2Rref(Mspan.r, 2 * s);

  std::vector<uint64_t> basisCols;
  basisCols.reserve(r);
  for (int c : pivs) {
    uint64_t col = 0;
    for (int i = 0; i < r; ++i)
      if (Mspan.get(i, c))
        col |= (1ULL << i);
    basisCols.push_back(col);
  }
  auto [__, rowPivs] = gf2Rref(basisCols, r);
  uint64_t rowPivMask = 0;
  for (int rp : rowPivs)
    rowPivMask |= (1ULL << rp);
  for (int i = 0; i < r; ++i)
    if (!((rowPivMask >> i) & 1ULL))
      basisCols.push_back(1ULL << i);

  GF2Mat Bfull(r, r);
  for (int j = 0; j < r; ++j)
    for (int i = 0; i < r; ++i)
      if ((basisCols[j] >> i) & 1ULL)
        Bfull.r[i] |= (1ULL << j);
  auto Binv = gf2Inv(Bfull);
  assert(Binv.has_value());
  GF2Mat coords = GF2Mat::mul(*Binv, QL);

  for (size_t k = 0; k < pivs.size(); ++k) {
    int c = pivs[k];
    if (c >= s)
      W1.r[c - s] ^= coords.r[k];
  }
  return W1;
}

GF2Mat constructOptimalBCorner1(const GF2Mat &M, int r, int l) {
  assert(M.rows == r + l && M.cols == r + l);
  if (r == 0 || l == 0)
    return GF2Mat(r, l);

  GF2Mat P = M.submatrix(0, 0, r, r);
  GF2Mat Q = M.submatrix(0, r, r, l);
  GF2Mat R = M.submatrix(r, 0, l, r);
  GF2Mat S = M.submatrix(r, r, l, l);

  RankNormalForm rnf = gf2RankNormalForm(S);
  int rS = rnf.rank;
  int s = l - rS;
  if (s == 0)
    return GF2Mat(r, l);

  GF2Mat Qt = GF2Mat::mul(Q, rnf.F2);
  GF2Mat Rt = GF2Mat::mul(rnf.F1, R);
  GF2Mat R2 = Rt.submatrix(rS, 0, s, r);
  GF2Mat QL = Qt.submatrix(0, 0, r, rS);
  GF2Mat QR = Qt.submatrix(0, rS, r, s);

  GF2Mat PQt = GF2Mat::hstack(P, Qt);
  auto [__, kerPQt] = gf2SolveRight(PQt, GF2Mat(r, 0));
  uint64_t rMask = (r == 64) ? ~0ULL : ((1ULL << r) - 1ULL);
  std::vector<uint64_t> vRaw;
  vRaw.reserve(kerPQt.size());
  for (uint64_t kv : kerPQt)
    vRaw.push_back(kv & rMask);
  std::vector<uint64_t> vMasks = independentSubset(vRaw);

  GF2Mat PQR = GF2Mat::hstack(P, QR);
  auto [___, kerPQR] = gf2SolveRight(PQR, GF2Mat(r, 0));
  uint64_t sMask = (s == 64) ? ~0ULL : ((1ULL << s) - 1ULL);
  std::vector<uint64_t> tRaw;
  tRaw.reserve(kerPQR.size());
  for (uint64_t kv : kerPQR)
    tRaw.push_back((kv >> r) & sMask);
  std::vector<uint64_t> t1Masks = independentSubset(tRaw);
  int k1 = static_cast<int>(t1Masks.size());
  auto [____, tPivs] = gf2Rref(t1Masks, s);
  uint64_t tPivMask = 0;
  for (int tp : tPivs)
    tPivMask |= (1ULL << tp);
  std::vector<uint64_t> tColMasks = t1Masks;
  for (int j = 0; j < s; ++j)
    if (!((tPivMask >> j) & 1ULL))
      tColMasks.push_back(1ULL << j);
  GF2Mat Tmat(s, s);
  for (int j = 0; j < s; ++j)
    for (int i = 0; i < s; ++i)
      if ((tColMasks[j] >> i) & 1ULL)
        Tmat.r[i] |= (1ULL << j);
  auto Tinv = gf2Inv(Tmat);
  assert(Tinv.has_value());
  GF2Mat QRal = GF2Mat::mul(QR, Tmat);

  GF2Mat QRalK1 = QRal.submatrix(0, 0, r, k1);
  auto [YpartOpt, kerP] = gf2SolveRight(P, QRalK1);
  assert(YpartOpt.has_value());
  std::vector<uint64_t> yPartMasks(k1, 0ULL);
  for (int j = 0; j < k1; ++j)
    for (int i = 0; i < r; ++i)
      if (YpartOpt->get(i, j))
        yPartMasks[j] |= (1ULL << i);

  IncrementalBasis E_R2;
  std::vector<uint64_t> r2KerRem(kerP.size());
  for (size_t t = 0; t < kerP.size(); ++t)
    r2KerRem[t] = R2.matVec(kerP[t]);

  std::vector<uint64_t> yColMasks(s, 0ULL);
  std::vector<int> unmatchedK1;
  for (int j = 0; j < k1; ++j) {
    uint64_t yp = yPartMasks[j];
    uint64_t rem = E_R2.reduce(R2.matVec(yp));
    if (rem != 0ULL) {
      yColMasks[j] = yp;
      auto [piv, vec] = *E_R2.insertReduced(rem);
      for (uint64_t &kr : r2KerRem)
        if ((kr >> piv) & 1ULL)
          kr ^= vec;
    } else {
      int pickedT = -1;
      for (size_t t = 0; t < r2KerRem.size(); ++t) {
        if (r2KerRem[t] != 0ULL) {
          pickedT = static_cast<int>(t);
          break;
        }
      }
      if (pickedT >= 0) {
        yColMasks[j] = yp ^ kerP[pickedT];
        auto [piv, vec] = *E_R2.insertReduced(r2KerRem[pickedT]);
        for (uint64_t &kr : r2KerRem)
          if ((kr >> piv) & 1ULL)
            kr ^= vec;
      } else {
        unmatchedK1.push_back(j);
      }
    }
  }

  std::vector<int> remSlots;
  remSlots.reserve(s - k1 + unmatchedK1.size());
  for (int j = k1; j < s; ++j)
    remSlots.push_back(j);
  for (int j : unmatchedK1)
    remSlots.push_back(j);

  if (!remSlots.empty()) {
    IncrementalBasis E_Q;
    for (int j = 0; j < s; ++j) {
      uint64_t qcol = 0;
      for (int i = 0; i < r; ++i)
        if (QRal.get(i, j))
          qcol |= (1ULL << i);
      E_Q.add(qcol);
    }
    int dimV = static_cast<int>(vMasks.size());
    std::vector<uint64_t> r2vRem(dimV), pvRem(dimV);
    for (int idx = 0; idx < dimV; ++idx) {
      r2vRem[idx] = E_R2.reduce(R2.matVec(vMasks[idx]));
      pvRem[idx] = E_Q.reduce(P.matVec(vMasks[idx]));
    }
    for (int slot : remSlots) {
      int iBoth = -1, iR2 = -1, iQ = -1;
      for (int idx = 0; idx < dimV; ++idx) {
        if (r2vRem[idx] && pvRem[idx]) {
          iBoth = idx;
          break;
        }
        if (r2vRem[idx] && iR2 < 0)
          iR2 = idx;
        if (pvRem[idx] && iQ < 0)
          iQ = idx;
      }
      uint64_t vPick = 0, newR2 = 0, newQ = 0;
      if (iBoth >= 0) {
        vPick = vMasks[iBoth];
        newR2 = r2vRem[iBoth];
        newQ = pvRem[iBoth];
      } else if (iR2 >= 0 && iQ >= 0) {
        vPick = vMasks[iR2] ^ vMasks[iQ];
        newR2 = r2vRem[iR2];
        newQ = pvRem[iQ];
      } else {
        assert(iR2 >= 0);
        vPick = vMasks[iR2];
        newR2 = r2vRem[iR2];
        newQ = 0;
      }
      yColMasks[slot] = vPick;
      auto [pivR2, vecR2] = *E_R2.insertReduced(newR2);
      for (int idx = 0; idx < dimV; ++idx)
        if ((r2vRem[idx] >> pivR2) & 1ULL)
          r2vRem[idx] ^= vecR2;
      if (newQ != 0ULL) {
        auto [pivQ, vecQ] = *E_Q.insertReduced(newQ);
        for (int idx = 0; idx < dimV; ++idx)
          if ((pvRem[idx] >> pivQ) & 1ULL)
            pvRem[idx] ^= vecQ;
      }
    }
  }

  GF2Mat Yal(r, s);
  for (int j = 0; j < s; ++j)
    for (int i = 0; i < r; ++i)
      if ((yColMasks[j] >> i) & 1ULL)
        Yal.r[i] |= (1ULL << j);
  GF2Mat Aal = GF2Mat::mul(P, Yal);
  GF2Mat W1al = gf2ColReduce(QL, QRal, Aal);
  GF2Mat Wal = GF2Mat::hstack(W1al, GF2Mat::identity(s));
  GF2Mat Btal = GF2Mat::mul(Yal, Wal);
  GF2Mat BtLeft = Btal.submatrix(0, 0, r, rS);
  GF2Mat BtRight = GF2Mat::mul(Btal.submatrix(0, rS, r, s), *Tinv);
  GF2Mat Bt = GF2Mat::hstack(BtLeft, BtRight);
  auto F2inv = gf2Inv(rnf.F2);
  assert(F2inv.has_value());
  return GF2Mat::mul(Bt, *F2inv);
}

void optimizePackingAndShip(GeneralizedWarpPlan &plan, int bitwidth) {
  int rM = plan.rM;
  int maxPack = 0;
  if (bitwidth > 0 && bitwidth < 32) {
    int ratio = std::clamp(32 / bitwidth, 1, 4);
    maxPack = std::countr_zero(static_cast<unsigned>(ratio));
  }

  if (plan.rS == rM && plan.rT == rM && plan.kPre == 1 && plan.kPost == 1 &&
      plan.kOuter == 0 && plan.W_lane.isZero() && plan.isXorShuffle &&
      plan.A_post.isIdentity() && gf2Rank(plan.C_shfl) == 1) {
    auto preF = gf2Rank1Decomp(plan.B_pre);
    auto postF = gf2Rank1Decomp(plan.B_post);
    auto cF = gf2Rank1Decomp(plan.C_shfl);
    auto ApreInv = gf2Inv(plan.A_pre);
    if (preF.size() == 1 && postF.size() == 1 && cF.size() == 1 &&
        ApreInv.has_value()) {
      auto [uPre, vPre] = preF[0];
      auto [uPost, vPost] = postF[0];
      auto [cLane, cReg] = cF[0];
      uint64_t uPreInMid = ApreInv->matVec(uPre);
      if (uPreInMid == uPost && vPre == vPost &&
          (std::popcount(cReg & uPost) & 1) == 1) {
        GF2Mat cRegRow(1, rM);
        cRegRow.r[0] = cReg;
        auto [_, kerC] = gf2SolveRight(cRegRow, GF2Mat(1, 0));
        if (static_cast<int>(kerC.size()) == rM - 1) {
          GF2Mat H(rM, rM);
          for (int j = 0; j < rM - 1; ++j)
            for (int i = 0; i < rM; ++i)
              if ((kerC[j] >> i) & 1ULL)
                H.r[i] |= (1ULL << j);
          for (int i = 0; i < rM; ++i)
            if ((uPost >> i) & 1ULL)
              H.r[i] |= (1ULL << (rM - 1));
          auto Hinv = gf2Inv(H);
          if (Hinv.has_value()) {
            plan.A_pre = GF2Mat::mul(plan.A_pre, H);
            plan.C_shfl = GF2Mat::mul(plan.C_shfl, H);
            plan.A_post = GF2Mat::mul(*Hinv, plan.A_post);
            plan.B_post = GF2Mat::mul(*Hinv, plan.B_post);
            plan.nPack = std::min(maxPack, rM - 1);
            plan.useGeneralizedShip = true;
            plan.shipRegBit = rM - 1;
            plan.shipLaneMask = cLane;
            plan.shipPredMask = vPost;
            uint64_t packedRegs = 1ULL << (rM - plan.nPack);
            plan.estShflCount = packedRegs / 2;
            plan.estSelpCount = (3 * packedRegs) / 2;
            return;
          }
        }
      }
    }
  }

  if (maxPack > 0 && rM > 0) {
    auto [_, kerC] = gf2SolveRight(plan.C_shfl, GF2Mat(plan.l, 0));
    int p = std::min(maxPack, static_cast<int>(kerC.size()));
    if (p > 0) {
      std::vector<uint64_t> hCols(kerC.begin(), kerC.begin() + p);
      auto [__, pivs] = gf2Rref(hCols, rM);
      uint64_t pivMask = 0;
      for (int pv : pivs)
        pivMask |= (1ULL << pv);
      for (int i = 0; i < rM; ++i)
        if (!((pivMask >> i) & 1ULL))
          hCols.push_back(1ULL << i);
      GF2Mat H(rM, rM);
      for (int j = 0; j < rM; ++j)
        for (int i = 0; i < rM; ++i)
          if ((hCols[j] >> i) & 1ULL)
            H.r[i] |= (1ULL << j);
      auto Hinv = gf2Inv(H);
      if (Hinv.has_value()) {
        plan.A_pre = GF2Mat::mul(plan.A_pre, H);
        plan.C_shfl = GF2Mat::mul(plan.C_shfl, H);
        plan.A_post = GF2Mat::mul(*Hinv, plan.A_post);
        plan.B_post = GF2Mat::mul(*Hinv, plan.B_post);
        plan.nPack = p;
      }
    }
  }

  auto satMul = [](uint64_t a, uint64_t b) -> uint64_t {
    if (a == 0 || b == 0)
      return 0;
    return (a > UINT64_MAX / b) ? UINT64_MAX : (a * b);
  };
  auto satAdd = [](uint64_t a, uint64_t b) -> uint64_t {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
  };

  int packedBits = rM - plan.nPack;
  if (packedBits < 63 && plan.rS < 63 && rM < 63) {
    uint64_t packedRegs = 1ULL << packedBits;
    if (plan.isXorShuffle && plan.W_lane.isZero()) {
      int rkC = gf2Rank(plan.C_shfl);
      plan.estShflCount = packedRegs - (1ULL << (packedBits - rkC));
    } else {
      plan.estShflCount = packedRegs;
    }
    uint64_t preTerm =
        satMul(static_cast<uint64_t>(plan.kPre + plan.kOuter), 1ULL << plan.rS);
    uint64_t postTerm = satMul(static_cast<uint64_t>(plan.kPost), 1ULL << rM);
    plan.estSelpCount = satAdd(preTerm, postTerm);
  } else {
    plan.estShflCount = UINT64_MAX;
    plan.estSelpCount = UINT64_MAX;
  }
}

GeneralizedWarpPlan buildBlockULUFromB(const GF2Mat &M, int r, int l, int wWarp,
                                       int wBlock, const GF2Mat &W_reg,
                                       const GF2Mat &W_lane,
                                       const GF2Mat &B_post, WarpPlanKind kind,
                                       int bitwidth) {
  GF2Mat P = M.submatrix(0, 0, r, r);
  GF2Mat Q = M.submatrix(0, r, r, l);
  GF2Mat R = M.submatrix(r, 0, l, r);
  GF2Mat S = M.submatrix(r, r, l, l);

  GF2Mat D = GF2Mat::add(S, GF2Mat::mul(R, B_post));
  auto Dinv = gf2Inv(D);
  assert(Dinv.has_value());
  GF2Mat PQ = GF2Mat::add(GF2Mat::mul(P, B_post), Q);
  GF2Mat B_pre = GF2Mat::mul(PQ, *Dinv);
  GF2Mat A_pre = GF2Mat::add(P, GF2Mat::mul(B_pre, R));
  GF2Mat B_outer = GF2Mat::add(W_reg, GF2Mat::mul(B_pre, W_lane));

  GeneralizedWarpPlan plan;
  plan.kind = kind;
  plan.rS = r;
  plan.rT = r;
  plan.rM = r;
  plan.l = l;
  plan.wWarp = wWarp;
  plan.wBlock = wBlock;
  plan.A_pre = std::move(A_pre);
  plan.B_pre = std::move(B_pre);
  plan.B_outer = std::move(B_outer);
  plan.C_shfl = std::move(R);
  plan.D_shfl = std::move(D);
  plan.W_lane = W_lane;
  plan.A_post = GF2Mat::identity(r);
  plan.B_post = B_post;
  plan.kPre = gf2Rank(plan.B_pre);
  plan.kPost = gf2Rank(plan.B_post);
  plan.kOuter = gf2Rank(plan.B_outer);
  plan.isXorShuffle = plan.D_shfl.isIdentity();
  optimizePackingAndShip(plan, bitwidth);
  return plan;
}

bool shouldPreferGeneralizedWarpOverSMEM(const GeneralizedWarpPlan &plan,
                                         bool forceWarpShuffle) {
  if (forceWarpShuffle)
    return plan.rM <= 12 && plan.rS <= 12 && plan.rT <= 12;
  if (plan.rM > 10 || plan.rS > 10 || plan.rT > 10)
    return false;
  int totalSelpStages = plan.kPre + plan.kPost + plan.kOuter;
  uint64_t packedRegs = 1ULL << (plan.rM - plan.nPack);
  if (plan.kind == WarpPlanKind::DirectPull) {
    // High-fanout scalar register broadcast (rT > rS without sub-32-bit
    // packing) is faster via vectorized LDS.128 in shared memory than many
    // scalar shfls.
    if (plan.rT > plan.rS && plan.nPack == 0)
      return false;
    return plan.kOuter <= 2 && plan.estShflCount <= 16;
  }
  if (plan.useGeneralizedShip)
    return packedRegs <= 32;
  if (plan.kind == WarpPlanKind::OneSidedPreSelect)
    return totalSelpStages <= 2 && packedRegs <= 32;
  if (plan.kind == WarpPlanKind::BlockULUCorner1 ||
      plan.kind == WarpPlanKind::BlockULUCorner2)
    return totalSelpStages <= 2 && packedRegs <= 32;
  return (plan.rM - plan.rT) <= 1 && totalSelpStages <= 2 && packedRegs <= 16;
}

} // namespace

std::vector<std::pair<uint64_t, uint64_t>> gf2Rank1Decomp(const GF2Mat &B) {
  if (B.rows > 64)
    llvm::report_fatal_error("gf2Rank1Decomp requires B.rows <= 64");
  std::vector<std::pair<uint64_t, uint64_t>> factors;
  if (B.rows == 0 || B.cols == 0)
    return factors;
  auto [rr, pivs] = gf2Rref(B.r, B.cols);
  factors.reserve(pivs.size());
  for (size_t k = 0; k < pivs.size(); ++k) {
    int pcol = pivs[k];
    uint64_t vMask = rr[k];
    uint64_t uMask = 0;
    for (int i = 0; i < B.rows; ++i)
      if ((B.r[i] >> pcol) & 1ULL)
        uMask |= (1ULL << i);
    factors.emplace_back(uMask, vMask);
  }
  return factors;
}

std::optional<GeneralizedWarpPlan>
getGeneralizedWarpConversionPlan(const triton::LinearLayout &srcLayout,
                                 const triton::LinearLayout &dstLayout,
                                 int bitwidth, bool forceWarpShuffle) {
  if (srcLayout.getNumInDims() == 0)
    return std::nullopt;
  auto *ctx = srcLayout.getInDimNames().begin()->getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kBlock = StringAttr::get(ctx, "block");

  if (!srcLayout.hasInDim(kReg) || !srcLayout.hasInDim(kLane) ||
      !dstLayout.hasInDim(kReg) || !dstLayout.hasInDim(kLane))
    return std::nullopt;
  if (!srcLayout.hasInDim(kWarp) || !srcLayout.hasInDim(kBlock) ||
      !dstLayout.hasInDim(kWarp) || !dstLayout.hasInDim(kBlock))
    return std::nullopt;

  int rS = srcLayout.getInDimSizeLog2(kReg);
  int rT = dstLayout.getInDimSizeLog2(kReg);
  int lSrc = srcLayout.getInDimSizeLog2(kLane);
  int lDst = dstLayout.getInDimSizeLog2(kLane);
  if (lSrc != lDst)
    return std::nullopt;
  int l = lSrc;
  int wWarp = srcLayout.getInDimSizeLog2(kWarp);
  int wBlock = srcLayout.getInDimSizeLog2(kBlock);
  if (wWarp != dstLayout.getInDimSizeLog2(kWarp) ||
      wBlock != dstLayout.getInDimSizeLog2(kBlock))
    return std::nullopt;
  int wOuter = wWarp + wBlock;

  // Hoist strict dimension caps to planner entry (guards uint32_t basis shifts
  // and 2^r register counts against UB or overflow).
  constexpr int kMaxRegBits = 12;
  constexpr int kMaxLaneBits = 16;
  if (rS > kMaxRegBits || rT > kMaxRegBits || l > kMaxLaneBits || rS + l > 32 ||
      rT + l > 32 || wOuter > 32)
    return std::nullopt;

  // Compute warp-local pull map: dst (reg, lane, warp, block) -> src (reg,
  // lane, warp, block)
  auto conversion =
      invertAndComposeLocal(srcLayout, dstLayout, {kWarp, kBlock});
  if (!conversion.isIdentityOnOutDim(kWarp) ||
      !conversion.isIdentityOnOutDim(kBlock))
    return std::nullopt;

  int regOutIdx = conversion.getOutDimIndex(kReg);
  int laneOutIdx = conversion.getOutDimIndex(kLane);

  GF2Mat M0(rS + l, rT + l);
  GF2Mat W_reg(rS, wOuter);
  GF2Mat W_lane(l, wOuter);

  const auto &cvtBases = conversion.getBases();
  auto fillCols = [&](StringAttr inDim, int colOffset, bool isOuter) {
    const auto &bases = cvtBases.find(inDim)->second;
    for (int j = 0; j < static_cast<int>(bases.size()); ++j) {
      uint32_t regBits = static_cast<uint32_t>(bases[j][regOutIdx]);
      uint32_t laneBits = static_cast<uint32_t>(bases[j][laneOutIdx]);
      if (!isOuter) {
        for (int i = 0; i < rS; ++i)
          if ((regBits >> i) & 1u)
            M0.set(i, colOffset + j, 1);
        for (int i = 0; i < l; ++i)
          if ((laneBits >> i) & 1u)
            M0.set(rS + i, colOffset + j, 1);
      } else {
        for (int i = 0; i < rS; ++i)
          if ((regBits >> i) & 1u)
            W_reg.set(i, colOffset + j, 1);
        for (int i = 0; i < l; ++i)
          if ((laneBits >> i) & 1u)
            W_lane.set(i, colOffset + j, 1);
      }
    }
  };
  fillCols(kReg, 0, /*isOuter=*/false);
  fillCols(kLane, rT, /*isOuter=*/false);
  fillCols(kWarp, 0, /*isOuter=*/true);
  fillCols(kBlock, wWarp, /*isOuter=*/true);

  // Extract ker(srcLayout |_{reg, lane}) without flattenOuts() overflow:
  // collect only non-zero output-bit rows across all outDims.
  std::vector<uint64_t> srcRows;
  const auto &srcBases = srcLayout.getBases();
  const auto &srcRegBases = srcBases.find(kReg)->second;
  const auto &srcLaneBases = srcBases.find(kLane)->second;
  for (auto [dIdx, outName] : llvm::enumerate(srcLayout.getOutDimNames())) {
    int outBits = srcLayout.getOutDimSizeLog2(outName);
    for (int b = 0; b < outBits; ++b) {
      uint64_t rowMask = 0;
      for (int j = 0; j < rS; ++j)
        if ((static_cast<uint32_t>(srcRegBases[j][dIdx]) >> b) & 1u)
          rowMask |= (1ULL << j);
      for (int j = 0; j < l; ++j)
        if ((static_cast<uint32_t>(srcLaneBases[j][dIdx]) >> b) & 1u)
          rowMask |= (1ULL << (rS + j));
      if (rowMask != 0ULL)
        srcRows.push_back(rowMask);
    }
  }
  GF2Mat S_wl(static_cast<int>(srcRows.size()), rS + l);
  S_wl.r = std::move(srcRows);
  auto [_, srcRegLaneKer] = gf2SolveRight(S_wl, GF2Mat(S_wl.rows, 0));

  // Step 1: Try DirectPull (Q = 0) via affine kernel solve K_reg * Z_Q = Q0
  GF2Mat Mcand = M0;
  GF2Mat Q0 = M0.submatrix(0, rT, rS, l);
  if (!Q0.isZero() && !srcRegLaneKer.empty()) {
    int nKer = static_cast<int>(srcRegLaneKer.size());
    GF2Mat Kreg(rS, nKer);
    GF2Mat Kfull(rS + l, nKer);
    for (int c = 0; c < nKer; ++c) {
      uint64_t kv = srcRegLaneKer[c];
      for (int i = 0; i < rS; ++i)
        if ((kv >> i) & 1ULL)
          Kreg.r[i] |= (1ULL << c);
      for (int i = 0; i < rS + l; ++i)
        if ((kv >> i) & 1ULL)
          Kfull.r[i] |= (1ULL << c);
    }
    auto [ZQ, __] = gf2SolveRight(Kreg, Q0);
    if (ZQ.has_value()) {
      GF2Mat KZ = GF2Mat::mul(Kfull, *ZQ);
      for (int i = 0; i < rS + l; ++i)
        Mcand.r[i] ^= (KZ.r[i] << rT);
    }
  }

  GF2Mat P = Mcand.submatrix(0, 0, rS, rT);
  GF2Mat Q = Mcand.submatrix(0, rT, rS, l);
  GF2Mat R = Mcand.submatrix(rS, 0, l, rT);
  GF2Mat Sl = Mcand.submatrix(rS, rT, l, l);

  GeneralizedWarpPlan plan;
  if (Q.isZero()) {
    plan.kind = WarpPlanKind::DirectPull;
    plan.rS = rS;
    plan.rT = rT;
    plan.rM = rT;
    plan.l = l;
    plan.wWarp = wWarp;
    plan.wBlock = wBlock;
    plan.A_pre = P;
    plan.B_pre = GF2Mat(rS, l);
    plan.B_outer = W_reg;
    plan.C_shfl = R;
    plan.D_shfl = Sl;
    plan.W_lane = W_lane;
    plan.A_post = GF2Mat::identity(rT);
    plan.B_post = GF2Mat(rT, l);
    plan.kPre = 0;
    plan.kPost = 0;
    plan.kOuter = gf2Rank(W_reg);
    plan.isXorShuffle = Sl.isIdentity();
    optimizePackingAndShip(plan, bitwidth);
  } else if (auto Bpre = gf2RowspaceSolve(Sl, Q); Bpre.has_value()) {
    plan.kind = WarpPlanKind::OneSidedPreSelect;
    plan.rS = rS;
    plan.rT = rT;
    plan.rM = rT;
    plan.l = l;
    plan.wWarp = wWarp;
    plan.wBlock = wBlock;
    plan.A_pre = GF2Mat::add(P, GF2Mat::mul(*Bpre, R));
    plan.B_pre = *Bpre;
    plan.B_outer = GF2Mat::add(W_reg, GF2Mat::mul(*Bpre, W_lane));
    plan.C_shfl = R;
    plan.D_shfl = Sl;
    plan.W_lane = W_lane;
    plan.A_post = GF2Mat::identity(rT);
    plan.B_post = GF2Mat(rT, l);
    plan.kPre = gf2Rank(plan.B_pre);
    plan.kPost = 0;
    plan.kOuter = gf2Rank(plan.B_outer);
    plan.isXorShuffle = Sl.isIdentity();
    optimizePackingAndShip(plan, bitwidth);
  } else if (rS == rT && gf2Inv(Mcand).has_value()) {
    auto Minv = *gf2Inv(Mcand);
    GF2Mat B1 = constructOptimalBCorner1(Mcand, rS, l);
    GeneralizedWarpPlan c1 =
        buildBlockULUFromB(Mcand, rS, l, wWarp, wBlock, W_reg, W_lane, B1,
                           WarpPlanKind::BlockULUCorner1, bitwidth);
    GF2Mat B2Inv = constructOptimalBCorner1(Minv, rS, l);
    GeneralizedWarpPlan p2Inv =
        buildBlockULUFromB(Minv, rS, l, 0, 0, GF2Mat(rS, 0), GF2Mat(l, 0),
                           B2Inv, WarpPlanKind::BlockULUCorner1, bitwidth);
    GeneralizedWarpPlan c2 = buildBlockULUFromB(
        Mcand, rS, l, wWarp, wBlock, W_reg, W_lane, p2Inv.B_pre,
        WarpPlanKind::BlockULUCorner2, bitwidth);
    auto score = [](const GeneralizedWarpPlan &pl) {
      return std::make_tuple(pl.useGeneralizedShip ? 0 : 1, pl.estSelpCount,
                             pl.estShflCount, pl.isXorShuffle ? 0 : 1);
    };
    plan = (score(c1) <= score(c2)) ? std::move(c1) : std::move(c2);
  } else {
    // Universal Singular Lift on rM = rT + q2 intermediate registers
    auto [slRref, slPivs] = gf2Rref(Sl.r, l);
    int nSlPiv = static_cast<int>(slPivs.size());
    GF2Mat slRrefMat(nSlPiv, l);
    slRrefMat.r = slRref;
    auto Esl = gf2RowspaceSolve(Sl, slRrefMat);
    assert(Esl.has_value());

    GF2Mat Qrem(rS, l);
    GF2Mat coeffRref(rS, nSlPiv);
    for (int i = 0; i < rS; ++i) {
      uint64_t rowMask = Q.r[i];
      for (int k = 0; k < nSlPiv; ++k) {
        if ((rowMask >> slPivs[k]) & 1ULL) {
          rowMask ^= slRref[k];
          coeffRref.r[i] |= (1ULL << k);
        }
      }
      Qrem.r[i] = rowMask;
    }
    GF2Mat BpreGen =
        (nSlPiv > 0) ? GF2Mat::mul(coeffRref, *Esl) : GF2Mat(rS, l);
    auto [vqRref, vqPivs] = gf2Rref(Qrem.r, l);
    int q2 = static_cast<int>(vqPivs.size());
    if (rT + q2 > 12)
      return std::nullopt;
    GF2Mat Vq(q2, l);
    Vq.r = vqRref;
    GF2Mat Uq(rS, q2);
    for (int i = 0; i < rS; ++i)
      for (int k = 0; k < q2; ++k)
        if (Qrem.get(i, vqPivs[k]))
          Uq.r[i] |= (1ULL << k);

    int rM = rT + q2;
    GF2Mat Padj = GF2Mat::add(P, GF2Mat::mul(BpreGen, R));
    plan.kind = WarpPlanKind::UniversalSingularLift;
    plan.rS = rS;
    plan.rT = rT;
    plan.rM = rM;
    plan.l = l;
    plan.wWarp = wWarp;
    plan.wBlock = wBlock;
    plan.A_pre = GF2Mat::hstack(Padj, Uq);
    plan.B_pre = BpreGen;
    plan.B_outer = GF2Mat::add(W_reg, GF2Mat::mul(BpreGen, W_lane));
    plan.C_shfl = GF2Mat::hstack(R, GF2Mat(l, q2));
    plan.D_shfl = Sl;
    plan.W_lane = W_lane;
    plan.A_post = GF2Mat::vstack(GF2Mat::identity(rT), GF2Mat(q2, rT));
    plan.B_post = GF2Mat::vstack(GF2Mat(rT, l), Vq);
    plan.kPre = gf2Rank(plan.B_pre);
    plan.kPost = q2;
    plan.kOuter = gf2Rank(plan.B_outer);
    plan.isXorShuffle = Sl.isIdentity();
    optimizePackingAndShip(plan, bitwidth);
  }

  if (!shouldPreferGeneralizedWarpOverSMEM(plan, forceWarpShuffle))
    return std::nullopt;
  return plan;
}

} // namespace mlir::triton::gpu
