#include "meshlet_knn.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace fcd {

namespace {

static constexpr uint32_t MS_MAX_FACES_PER_MESHLET = 32u;
static constexpr uint32_t MS_MAX_VERTS_PER_MESHLET = 32u;
static constexpr uint32_t MS_MAX_CLUSTER_VERTS     = 32u;
static constexpr float    MS_CLUSTER_DIAG_MULT     = 14.0f;
static constexpr float    MS_VIRT_THRESH_MULT      = 2.0f;
static constexpr float    MS_VIRT_SPACE_MULT       = 2.0f;
static constexpr uint32_t MS_VT_SG_PER_TG          = 4u;
static constexpr uint32_t MS_REUSE_VT_TG_SIZE      = 128u;
static constexpr uint32_t MS_EE_TG_SIZE            = 128u;
static constexpr uint32_t MS_CAND_CAP              = 64u;
static constexpr uint32_t MS_DISC_STRIDE           = 6u;

static constexpr uint32_t MS_INVALID_ID            = 0xFFFFFFFFu;
static constexpr uint32_t MS_LOCAL_BIT             = 0x80000000u;
static constexpr uint32_t MS_ID_MASK               = 0x7FFFFFFFu;
static constexpr float    MS_CREASE_R2             = 0.0024f * 0.0024f;
static constexpr float    MS_CFL_CUM_SCALE_SQ      = 1.25f * 1.25f;
static constexpr float    MS_CFL_STEP_SCALE_SQ     = 0.55f * 0.55f;
static constexpr float    MS_EE_REVGATE_SCALE_SQ   = 0.58f * 0.58f;

struct MeshletParams {
    uint32_t vertexCount;
    uint32_t totalQueryCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t meshletCount;
    uint32_t queryClusterCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    float    queryRadiusSq;
    uint32_t flagSlot;
};

struct alignas(16) MeshletTriBox4 {
    __half2 minX[2], minY[2], minZ[2];
    __half2 maxX[2], maxY[2], maxZ[2];
};
static_assert(sizeof(MeshletTriBox4) == 48, "MeshletTriBox4 must be 48 bytes");

struct alignas(16) MeshletBox32 {
    __half minX[32], minY[32], minZ[32];
    __half maxX[32], maxY[32], maxZ[32];
};
static_assert(sizeof(MeshletBox32) == 384, "MeshletBox32 must be 384 bytes");

struct alignas(16) MeshletDirectNeighbors {
    uint4 first, second;
};
static_assert(sizeof(MeshletDirectNeighbors) == 32, "MeshletDirectNeighbors must be 32 bytes");

struct MeshletVertLocalMask {
    uint32_t m0 = MS_INVALID_ID, m1 = MS_INVALID_ID;
    uint32_t inc0 = 0u, ring0 = 0u;
    uint32_t inc1 = 0u, ring1 = 0u;
};
static_assert(sizeof(MeshletVertLocalMask) == 24, "MeshletVertLocalMask must be 24 bytes");

struct Top4 {
    uint32_t b0, b1, b2, b3;
    float d0, d1, d2, d3;
    float worst;
};

__device__ __forceinline__ Top4 msInitTop4(float r2) {
    return { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, r2, r2, r2, r2, r2 };
}

__device__ __forceinline__ uint32_t msLane4(uint4 v, uint32_t k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

__device__ __forceinline__ bool msTop4Contains(const Top4& t, uint32_t rawId) {
    return rawId == (t.b0 & MS_ID_MASK) || rawId == (t.b1 & MS_ID_MASK) ||
           rawId == (t.b2 & MS_ID_MASK) || rawId == (t.b3 & MS_ID_MASK);
}

__device__ __forceinline__ void msTop4Insert(Top4& t, uint32_t packedId, float d2) {
    if (t.d0 >= t.d1 && t.d0 >= t.d2 && t.d0 >= t.d3)      { t.b0 = packedId; t.d0 = d2; }
    else if (t.d1 >= t.d2 && t.d1 >= t.d3)                 { t.b1 = packedId; t.d1 = d2; }
    else if (t.d2 >= t.d3)                                 { t.b2 = packedId; t.d2 = d2; }
    else                                                   { t.b3 = packedId; t.d3 = d2; }
    t.worst = fmaxf(fmaxf(t.d0, t.d1), fmaxf(t.d2, t.d3));
}

__device__ __forceinline__ void msTop4PromoteBest(Top4& t) {
    if (t.b1 != MS_INVALID_ID && t.d1 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b1; t.d0 = t.d1; t.b1 = tb; t.d1 = td; }
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b2; t.d0 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b3; t.d0 = t.d3; t.b3 = tb; t.d3 = td; }
}

__device__ __forceinline__ void msTop4PromoteTop2(Top4& t) {
    msTop4PromoteBest(t);
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d1) { uint32_t tb = t.b1; float td = t.d1; t.b1 = t.b2; t.d1 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d1) { uint32_t tb = t.b1; float td = t.d1; t.b1 = t.b3; t.d1 = t.d3; t.b3 = tb; t.d3 = td; }
}

__device__ __forceinline__ void msPromoteDiverseSlot0(Top4& t, float r2) {
    msTop4PromoteBest(t);
    if (t.b0 != MS_INVALID_ID && (t.b0 & MS_LOCAL_BIT) != 0u) {
        uint32_t bestNl = 0u;
        float bestD = r2;
        if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) == 0u && t.d1 < bestD) { bestNl = 1u; bestD = t.d1; }
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 1u)      { uint32_t tb = t.b0; t.b0 = t.b1; t.b1 = tb; float td = t.d0; t.d0 = t.d1; t.d1 = td; }
        else if (bestNl == 2u) { uint32_t tb = t.b0; t.b0 = t.b2; t.b2 = tb; float td = t.d0; t.d0 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint32_t tb = t.b0; t.b0 = t.b3; t.b3 = tb; float td = t.d0; t.d0 = t.d3; t.d3 = td; }
    }
}

__device__ __forceinline__ void msEmitWarpPairs(
    uint32_t cnt, uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1,
    uint32_t a2, uint32_t b2, uint32_t a3, uint32_t b3,
    uint32_t maxPairs, uint32_t* __restrict__ counter, uint32_t* __restrict__ outA, uint32_t* __restrict__ outB
) {
    if (!__any_sync(0xFFFFFFFFu, cnt != 0u)) return;
    uint32_t dst = 0u;
    warpReserveSlots(cnt, counter, dst);
    if (cnt > 0u && dst < maxPairs)      { outA[dst]      = a0; outB[dst]      = b0; }
    if (cnt > 1u && dst + 1u < maxPairs) { outA[dst + 1u] = a1; outB[dst + 1u] = b1; }
    if (cnt > 2u && dst + 2u < maxPairs) { outA[dst + 2u] = a2; outB[dst + 2u] = b2; }
    if (cnt > 3u && dst + 3u < maxPairs) { outA[dst + 3u] = a3; outB[dst + 3u] = b3; }
}

__device__ __forceinline__ float msWarpMinFloat(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float msWarpMaxFloat(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float msWarpMaxNonNeg(float v) {
#if __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(v)));
#else
    return msWarpMaxFloat(v);
#endif
}

__device__ __forceinline__ __half2 msHalf2FromU32(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ void msTriBoxDistSq4(
    const MeshletTriBox4* __restrict__ tbPtr,
    __half2 lx, __half2 hx, __half2 ly, __half2 hy, __half2 lz, __half2 hz,
    __half2& out01, __half2& out23
) {
    const uint4* raw = reinterpret_cast<const uint4*>(tbPtr);
    const uint4 w0 = __ldg(raw), w1 = __ldg(raw + 1), w2 = __ldg(raw + 2);
    const __half2 z2 = __float2half2_rn(0.0f);
    auto pairDist = [&](uint32_t minX, uint32_t minY, uint32_t minZ, uint32_t maxX, uint32_t maxY, uint32_t maxZ) {
        const __half2 gx = __hmax2(__hmax2(__hsub2(msHalf2FromU32(minX), hx), __hsub2(lx, msHalf2FromU32(maxX))), z2);
        const __half2 gy = __hmax2(__hmax2(__hsub2(msHalf2FromU32(minY), hy), __hsub2(ly, msHalf2FromU32(maxY))), z2);
        const __half2 gz = __hmax2(__hmax2(__hsub2(msHalf2FromU32(minZ), hz), __hsub2(lz, msHalf2FromU32(maxZ))), z2);
        return __hfma2(gx, gx, __hfma2(gy, gy, __hmul2(gz, gz)));
    };
    out01 = pairDist(w0.x, w0.z, w1.x, w1.z, w2.x, w2.z);
    out23 = pairDist(w0.y, w0.w, w1.y, w1.w, w2.y, w2.w);
}

__device__ __forceinline__ uint32_t msMask4(__half2 d01, __half2 d23, __half2 thresh2) {
    const __half2 c01 = __hle2(d01, thresh2), c23 = __hle2(d23, thresh2);
    const uint32_t m01 = *reinterpret_cast<const uint32_t*>(&c01);
    const uint32_t m23 = *reinterpret_cast<const uint32_t*>(&c23);
    return ((m01 & 0x00000400u) >> 10u) | ((m01 & 0x04000000u) >> 25u)
         | ((m23 & 0x00000400u) >> 8u)  | ((m23 & 0x04000000u) >> 23u);
}

__device__ __forceinline__ float3 msWarpMinFloat3(float3 v) {
    return make_float3(msWarpMinFloat(v.x), msWarpMinFloat(v.y), msWarpMinFloat(v.z));
}

__device__ __forceinline__ float3 msWarpMaxFloat3(float3 v) {
    return make_float3(msWarpMaxFloat(v.x), msWarpMaxFloat(v.y), msWarpMaxFloat(v.z));
}

__device__ __forceinline__ __half msShflHalf(__half v, int srcLane) {
    const unsigned short u = __shfl_sync(0xFFFFFFFFu, __half_as_ushort(v), srcLane);
    return __ushort_as_half(u);
}

__device__ __forceinline__ void msStoreBox32(MeshletBox32* __restrict__ boxes, uint32_t idx, float3 lo, float3 hi) {
    const uint32_t blk = idx >> 5u, sl = idx & 31u;
    boxes[blk].minX[sl] = __float2half_rd(lo.x);
    boxes[blk].minY[sl] = __float2half_rd(lo.y);
    boxes[blk].minZ[sl] = __float2half_rd(lo.z);
    boxes[blk].maxX[sl] = __float2half_ru(hi.x);
    boxes[blk].maxY[sl] = __float2half_ru(hi.y);
    boxes[blk].maxZ[sl] = __float2half_ru(hi.z);
}

__device__ __forceinline__ bool msAnyEq4(uint4 v, uint32_t t) {
    return v.x == t || v.y == t || v.z == t || v.w == t;
}

__device__ __forceinline__ MeshletDirectNeighbors msLoadAdj8(const MeshletDirectNeighbors* __restrict__ arr, uint32_t idx) {
    const uint4* p = reinterpret_cast<const uint4*>(arr + idx);
    return { __ldg(p), __ldg(p + 1) };
}

__device__ __forceinline__ bool msIsDirectNeighbor(uint32_t target, const MeshletDirectNeighbors& ring) {
    return msAnyEq4(ring.first, target) || msAnyEq4(ring.second, target);
}

__device__ __forceinline__ bool msIsLocalFace(
    bool isVirt, uint32_t ra, uint32_t rb, uint32_t rc,
    const MeshletDirectNeighbors& adj0, uint32_t u1,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8
) {
    if (!isVirt) {
        return msIsDirectNeighbor(ra, adj0) || msIsDirectNeighbor(rb, adj0) || msIsDirectNeighbor(rc, adj0);
    }
    const MeshletDirectNeighbors adj1 = msLoadAdj8(reordVertAdj8, u1);
    const uint32_t cnt = (uint32_t)(msIsDirectNeighbor(ra, adj0) || msIsDirectNeighbor(ra, adj1))
                       + (uint32_t)(msIsDirectNeighbor(rb, adj0) || msIsDirectNeighbor(rb, adj1))
                       + (uint32_t)(msIsDirectNeighbor(rc, adj0) || msIsDirectNeighbor(rc, adj1));
    return cnt >= 2u;
}

__device__ __forceinline__ float3 msGatherQueryPos(
    uint32_t rv, uint32_t vertexCount, const float* __restrict__ pos,
    const uint32_t* __restrict__ reordToOrigV, const uint4* __restrict__ virtSampleInfo
) {
    if (rv < vertexCount) {
        const uint32_t ov = __ldg(reordToOrigV + rv);
        return (ov < vertexCount) ? readV3(pos, ov) : make_float3(0.0f, 0.0f, 0.0f);
    }
    const uint4 vs = __ldg(virtSampleInfo + (rv - vertexCount));
    const uint32_t ov0 = (vs.x < vertexCount) ? __ldg(reordToOrigV + vs.x) : 0u;
    const uint32_t ov1 = (vs.y < vertexCount) ? __ldg(reordToOrigV + vs.y) : 0u;
    const float3 p0 = (ov0 < vertexCount) ? readV3(pos, ov0) : make_float3(0.0f, 0.0f, 0.0f);
    const float3 p1 = (ov1 < vertexCount) ? readV3(pos, ov1) : make_float3(0.0f, 0.0f, 0.0f);
    const float t = __uint_as_float(vs.z);
    return f3_fma(f3_sub(p1, p0), t, p0);
}

template<bool BRANCHLESS = true>
__device__ __forceinline__ float msTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float r2) {
    const float3 ap = f3_sub(p, a), ab = f3_sub(b, a), ac = f3_sub(c, a);
    const float3 n = f3_cross(ab, ac);
    const float nn = f3_dot(n, n);
    if (nn <= 0.0f) {
        float collapsedD2;
        if (fcd_collapsed_tri_dist_sq(a, b, c, p, collapsedD2)) return collapsedD2;
    }
    const float dPlane = f3_dot(ap, n);
    if (dPlane * dPlane > r2 * nn) return 1.0e20f;

    if constexpr (!BRANCHLESS) {
        const float d1 = f3_dot(ab, ap), d2 = f3_dot(ac, ap);
        if (d1 <= 0.0f && d2 <= 0.0f) return f3_dot(ap, ap);
        const float3 bp = f3_sub(p, b);
        const float d3 = f3_dot(ab, bp), d4 = f3_dot(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) return f3_dot(bp, bp);
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
            const float denom = d1 - d3;
            const float3 diff = f3_sub(ap, f3_mul(ab, (denom != 0.0f) ? (d1 / denom) : 0.0f));
            return f3_dot(diff, diff);
        }
        const float3 cp = f3_sub(p, c);
        const float d5 = f3_dot(ab, cp), d6 = f3_dot(ac, cp);
        if (d6 >= 0.0f && d5 <= d6) return f3_dot(cp, cp);
        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
            const float denom = d2 - d6;
            const float3 diff = f3_sub(ap, f3_mul(ac, (denom != 0.0f) ? (d2 / denom) : 0.0f));
            return f3_dot(diff, diff);
        }
        const float va = d3 * d6 - d5 * d4;
        if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
            const float denom = (d4 - d3) + (d5 - d6);
            const float3 diff = f3_sub(bp, f3_mul(f3_sub(c, b), (denom != 0.0f) ? ((d4 - d3) / denom) : 0.0f));
            return f3_dot(diff, diff);
        }
        return (nn > 0.0f) ? ((dPlane * dPlane) / nn) : f3_dot(ap, ap);
    } else {
        const float3 bp = f3_sub(p, b), cp = f3_sub(p, c);
        const float d1 = f3_dot(ab, ap), d2 = f3_dot(ac, ap);
        const float d3 = f3_dot(ab, bp), d4 = f3_dot(ac, bp);
        const float d5 = f3_dot(ab, cp), d6 = f3_dot(ac, cp);
        const float vc = d1 * d4 - d3 * d2;
        const float vb = d5 * d2 - d1 * d6;
        const float va = d3 * d6 - d5 * d4;
        const float e43 = d4 - d3, e56 = d5 - d6;

        const bool rA  = (d1 <= 0.0f) & (d2 <= 0.0f);
        const bool rB  = (d3 >= 0.0f) & (d4 <= d3);
        const bool rAB = (vc <= 0.0f) & (d1 >= 0.0f) & (d3 <= 0.0f);
        const bool rC  = (d6 >= 0.0f) & (d5 <= d6);
        const bool rAC = (vb <= 0.0f) & (d2 >= 0.0f) & (d6 <= 0.0f);
        const bool rBC = (va <= 0.0f) & (e43 >= 0.0f) & (e56 >= 0.0f);
        float3 orig = bp;
        float3 dir  = f3_sub(c, b);
        float num   = e43;
        float den   = e43 + e56;
        if (rAC) { orig = ap; dir = ac; num = d2; den = d2 - d6; }
        if (rC)  { orig = cp; num = 0.0f; den = 1.0f; }
        if (rAB) { orig = ap; dir = ab; num = d1; den = d1 - d3; }
        if (rB)  { orig = bp; num = 0.0f; den = 1.0f; }
        if (rA)  { orig = ap; num = 0.0f; den = 1.0f; }

        const float t = (den != 0.0f) ? (num / den) : 0.0f;
        const float3 diff = f3_fma(dir, -t, orig);
        const float bndD2 = f3_dot(diff, diff);
        const float intD2 = (nn > 0.0f) ? ((dPlane * dPlane) / nn) : bndD2;
        return (rA | rB | rC | rAB | rAC | rBC) ? bndD2 : intD2;
    }
}

__device__ __forceinline__ float msEdgeEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA, float3 p2, float3 d2
) {
    const float3 r = f3_sub(p1, p2);
    const float e = f3_dot(d2, d2);
    const float invE = (e > 1.0e-12f) ? (1.0f / e) : 0.0f;
    const float f = f3_dot(d2, r), c = f3_dot(d1, r), b = f3_dot(d1, d2);
    const float3 n = f3_cross(d1, d2);
    const float nd = f3_dot(n, n);
    float s = (nd > 1.0e-12f * a * e) ? __saturatef(f3_dot(f3_cross(d2, r), n) / nd) : 0.0f;
    const float tRaw = fmaf(b, s, f) * invE;
    const float t = __saturatef(tRaw);
    s = (tRaw <= 0.0f) ? __saturatef(-c * invA) : ((tRaw >= 1.0f) ? __saturatef((b - c) * invA) : s);
    const float3 diff = f3_fma(d2, -t, f3_fma(d1, s, r));
    return f3_dot(diff, diff);
}

// ============================================================================
// Kernel 1: Gather reordered + virtual positions & evaluate CFL trigger
// ============================================================================
__global__ void ms_gather_pos_cfl_kernel(
    MeshletParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ reordToOrigV,
    float4* __restrict__ pos4Out,
    const float4* __restrict__ prevPos4,
    uint32_t* __restrict__ doDiscFlag,
    uint32_t* __restrict__ pairCounts,
    const uint4* __restrict__ virtSampleInfo
) {
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;
    const uint32_t curStep = doDiscFlag[5];

    if (tgId == 0u && lid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
        doDiscFlag[u.flagSlot ^ 1u] = 0u;
        doDiscFlag[2u + (u.flagSlot ^ 1u)] = 0u;
        if (curStep == 0u) {
            atomicExch(&doDiscFlag[u.flagSlot], 1u);
            doDiscFlag[2u + u.flagSlot] = 0u;
            doDiscFlag[4] = 0u;
        } else {
            const uint32_t s = doDiscFlag[4] + 1u;
            doDiscFlag[4] = s;
            if (s >= MS_DISC_STRIDE) atomicExch(&doDiscFlag[u.flagSlot], 1u);
        }
    }

    const uint32_t rv = tgId * 256u + lid;
    bool fast = false;
    if (rv < u.totalQueryCount) {
        const float3 p = msGatherQueryPos(rv, u.vertexCount, pos, reordToOrigV, virtSampleInfo);
        if (curStep != 0u && rv < u.vertexCount) {
            const float4 prevStep = pos4Out[rv];
            const float4 prevDisc = __ldg(prevPos4 + rv);
            const float3 dpStep = make_float3(p.x - prevStep.x, p.y - prevStep.y, p.z - prevStep.z);
            const float3 dpCum  = make_float3(p.x - prevDisc.x, p.y - prevDisc.y, p.z - prevDisc.z);
            // A non-finite position, in this frame or stored from an earlier one, also counts as fast.
            // The test reads exponent bits of loaded values, as fast math may treat computed ones as finite.
            fast = (f3_dot(dpStep, dpStep) > u.queryRadiusSq * MS_CFL_STEP_SCALE_SQ) ||
                   (f3_dot(dpCum, dpCum)   > u.queryRadiusSq * MS_CFL_CUM_SCALE_SQ) ||
                   f3_non_finite(p) || f3_non_finite(make_float3(prevStep.x, prevStep.y, prevStep.z)) ||
                   f3_non_finite(make_float3(prevDisc.x, prevDisc.y, prevDisc.z));
        }
        pos4Out[rv] = make_float4(p.x, p.y, p.z, 0.0f);
    }
    if (__any_sync(0xFFFFFFFFu, fast) && lane == 0u) {
        atomicExch(&doDiscFlag[u.flagSlot], 1u);
    }
}

// ============================================================================
// Kernel 2: Build TriBox4 + MeshletBox32 + SuperBox32 (discovery steps only)
// ============================================================================
__global__ void ms_build_boxes_kernel(
    MeshletParams u,
    const uint32_t* __restrict__ meshletReordVerts,
    const float4* __restrict__ pos4,
    MeshletBox32* __restrict__ superBoxes,
    const uint32_t* __restrict__ meshletFaceCount,
    const uint32_t* __restrict__ meshletFacesLocal,
    MeshletTriBox4* __restrict__ triBoxesOut,
    MeshletBox32* __restrict__ meshletBoxes32,
    const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t blk = blockIdx.x;
    if (blk >= ((u.meshletCount + 31u) >> 5u)) return;

    const uint32_t lid = threadIdx.x;
    const uint32_t sgId = lid >> 5u;
    const uint32_t lane = lid & 31u;

    __shared__ float sVx[8][32], sVy[8][32], sVz[8][32];
    __shared__ float3 sLo[8], sHi[8];
    float3 sgLo = make_float3(10000.0f, 10000.0f, 10000.0f);
    float3 sgHi = make_float3(-10000.0f, -10000.0f, -10000.0f);

    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            const uint32_t rv = __ldg(meshletReordVerts + m * 32u + lane);
            const float4 p4 = (rv < u.vertexCount) ? __ldg(pos4 + rv) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float3 p = make_float3(p4.x, p4.y, p4.z);
            sVx[sgId][lane] = p.x; sVy[sgId][lane] = p.y; sVz[sgId][lane] = p.z;
            const float3 lo = msWarpMinFloat3(p);
            const float3 hi = msWarpMaxFloat3(p);
            __syncwarp();

            const uint32_t fCnt = __ldg(meshletFaceCount + m);
            __half tLoX = __float2half_rd(10000.0f), tLoY = __float2half_rd(10000.0f), tLoZ = __float2half_rd(10000.0f);
            __half tHiX = __float2half_ru(-10000.0f), tHiY = __float2half_ru(-10000.0f), tHiZ = __float2half_ru(-10000.0f);
            if (lane < fCnt) {
                const uint32_t fp = __ldg(meshletFacesLocal + m * 32u + lane);
                const uint32_t ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                const float3 a = make_float3(sVx[sgId][ia], sVy[sgId][ia], sVz[sgId][ia]);
                const float3 b = make_float3(sVx[sgId][ib], sVy[sgId][ib], sVz[sgId][ib]);
                const float3 c = make_float3(sVx[sgId][ic], sVy[sgId][ic], sVz[sgId][ic]);
                const float3 fLo = f3_min(a, f3_min(b, c));
                const float3 fHi = f3_max(a, f3_max(b, c));
                tLoX = __float2half_rd(fLo.x); tLoY = __float2half_rd(fLo.y); tLoZ = __float2half_rd(fLo.z);
                tHiX = __float2half_ru(fHi.x); tHiY = __float2half_ru(fHi.y); tHiZ = __float2half_ru(fHi.z);
            }
            const int baseL = static_cast<int>(lane & ~3u);
            MeshletTriBox4 tb;
            tb.minX[0] = __halves2half2(tLoX, msShflHalf(tLoX, baseL + 1));
            tb.minX[1] = __halves2half2(msShflHalf(tLoX, baseL + 2), msShflHalf(tLoX, baseL + 3));
            tb.minY[0] = __halves2half2(tLoY, msShflHalf(tLoY, baseL + 1));
            tb.minY[1] = __halves2half2(msShflHalf(tLoY, baseL + 2), msShflHalf(tLoY, baseL + 3));
            tb.minZ[0] = __halves2half2(tLoZ, msShflHalf(tLoZ, baseL + 1));
            tb.minZ[1] = __halves2half2(msShflHalf(tLoZ, baseL + 2), msShflHalf(tLoZ, baseL + 3));
            tb.maxX[0] = __halves2half2(tHiX, msShflHalf(tHiX, baseL + 1));
            tb.maxX[1] = __halves2half2(msShflHalf(tHiX, baseL + 2), msShflHalf(tHiX, baseL + 3));
            tb.maxY[0] = __halves2half2(tHiY, msShflHalf(tHiY, baseL + 1));
            tb.maxY[1] = __halves2half2(msShflHalf(tHiY, baseL + 2), msShflHalf(tHiY, baseL + 3));
            tb.maxZ[0] = __halves2half2(tHiZ, msShflHalf(tHiZ, baseL + 1));
            tb.maxZ[1] = __halves2half2(msShflHalf(tHiZ, baseL + 2), msShflHalf(tHiZ, baseL + 3));
            if ((lane & 3u) == 0u) triBoxesOut[m * 8u + (lane >> 2u)] = tb;
            if (lane == 0u) {
                msStoreBox32(meshletBoxes32, m, lo, hi);
                sgLo = f3_min(sgLo, lo);
                sgHi = f3_max(sgHi, hi);
            }
        }
    }
    if (lane == 0u) { sLo[sgId] = sgLo; sHi[sgId] = sgHi; }
    __syncthreads();

    if (lid == 0u) {
        float3 outLo = sLo[0], outHi = sHi[0];
        for (uint32_t i = 1u; i < 8u; ++i) {
            outLo = f3_min(outLo, sLo[i]);
            outHi = f3_max(outHi, sHi[i]);
        }
        msStoreBox32(superBoxes, blk, outLo, outHi);
    }
}

// ============================================================================
// VT Discovery & Reuse Helpers
// ============================================================================
template<bool BRANCHLESS_TRI = true>
__device__ __forceinline__ void msTestVtFace(
    bool isVirt, bool reuse, uint32_t u0, uint32_t u1, float3 myP,
    bool& adjLoaded, MeshletDirectNeighbors& myAdj0,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    uint32_t slot, uint32_t maxSlot, uint32_t faceCount,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    Top4& top
) {
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    const uint4 fv = __ldg(meshletFaceReordVerts + slot);
    if (fv.w >= faceCount) return;
    const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
    if (u0 == ra || u0 == rb || u0 == rc) return;
    if (isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
    const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
    const float3 pa = make_float3(pa4.x, pa4.y, pa4.z);
    const float3 pb = make_float3(pb4.x, pb4.y, pb4.z);
    const float3 pc = make_float3(pc4.x, pc4.y, pc4.z);
    if (reuse) {
        const float3 fLo = f3_min(pa, f3_min(pb, pc));
        const float3 fHi = f3_max(pa, f3_max(pb, pc));
        const float3 gap = f3_max(f3_max(f3_sub(myP, fHi), f3_sub(fLo, myP)), make_float3(0.0f, 0.0f, 0.0f));
        if (f3_dot(gap, gap) >= top.worst) return;
    }
    const float td2 = msTriDistSqBounded<BRANCHLESS_TRI>(pa, pb, pc, myP, top.worst);
    if (td2 < top.worst) {
        bool isLoc = false;
        if (reuse || td2 >= MS_CREASE_R2) {
            if (!adjLoaded) { myAdj0 = msLoadAdj8(reordVertAdj8, u0); adjLoaded = true; }
            isLoc = msIsLocalFace(isVirt, ra, rb, rc, myAdj0, u1, reordVertAdj8);
            if (isLoc && td2 >= MS_CREASE_R2) return;
        }
        msTop4Insert(top, reuse ? (slot | (isLoc ? MS_LOCAL_BIT : 0u)) : slot, td2);
    }
}

__device__ __forceinline__ __half msHalfPointBoxDistSq(
    __half bLoX, __half bLoY, __half bLoZ, __half bHiX, __half bHiY, __half bHiZ,
    __half qLoX, __half qLoY, __half qLoZ, __half qHiX, __half qHiY, __half qHiZ
) {
    const __half z = __float2half_rn(0.0f);
    const __half gx = __hmax(__hmax(__hsub(bLoX, qHiX), __hsub(qLoX, bHiX)), z);
    const __half gy = __hmax(__hmax(__hsub(bLoY, qHiY), __hsub(qLoY, bHiY)), z);
    const __half gz = __hmax(__hmax(__hsub(bLoZ, qHiZ), __hsub(qLoZ, bHiZ)), z);
    return __hfma(gx, gx, __hfma(gy, gy, __hmul(gz, gz)));
}

__device__ __forceinline__ void msTestMeshletVt(
    uint32_t m,
    __half mLoX, __half mLoY, __half mLoZ, __half mHiX, __half mHiY, __half mHiZ,
    bool active, bool isVirt, uint32_t myU0, uint32_t myU1, float3 myP,
    __half myLoX, __half myLoY, __half myLoZ, __half myHiX, __half myHiY, __half myHiZ,
    const MeshletVertLocalMask& myLoc, __half creaseH,
    const MeshletTriBox4* __restrict__ triBoxes,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    Top4& top, __half& worstD2H
) {
    const bool laneHit = active && (top.worst > 0.0f) && __hle(
        msHalfPointBoxDistSq(mLoX, mLoY, mLoZ, mHiX, mHiY, mHiZ, myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ),
        worstD2H
    );
    if (!__any_sync(0xFFFFFFFFu, laneHit)) return;

    const uint32_t tbBase = m * 8u, fBaseSlot = m * 32u;
    uint32_t passMask = 0u;
    const bool allLocCovered = (myLoc.m0 == MS_INVALID_ID) || ((myLoc.m0 & MS_LOCAL_BIT) != 0u);
    const uint32_t locM0 = (myLoc.m0 != MS_INVALID_ID) ? (myLoc.m0 & MS_ID_MASK) : MS_INVALID_ID;
    const bool isLoc0 = (m == locM0), isLoc1 = (m == myLoc.m1);
    const bool anyLoc = __any_sync(0xFFFFFFFFu, laneHit && (isLoc0 || isLoc1));
    if (laneHit) {
        const __half2 loX2 = __half2half2(myLoX), loY2 = __half2half2(myLoY), loZ2 = __half2half2(myLoZ);
        const __half2 hiX2 = __half2half2(myHiX), hiY2 = __half2half2(myHiY), hiZ2 = __half2half2(myHiZ);
        const __half2 worst2 = __half2half2(worstD2H), crease2 = __half2half2(creaseH);
        uint32_t creaseMask = 0u;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            __half2 d01, d23;
            msTriBoxDistSq4(triBoxes + (tbBase + g), loX2, hiX2, loY2, hiY2, loZ2, hiZ2, d01, d23);
            const uint32_t shift = g << 2u;
            passMask |= (msMask4(d01, d23, worst2) << shift);
            if (anyLoc) creaseMask |= (msMask4(d01, d23, crease2) << shift);
        }
        if (anyLoc) {
            if (isLoc0)      { passMask &= ~myLoc.inc0; passMask &= ~(myLoc.ring0 & ~creaseMask); }
            else if (isLoc1) { passMask &= ~myLoc.inc1; passMask &= ~(myLoc.ring1 & ~creaseMask); }
        }
        if ((top.b0 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b0 & 31u));
        if ((top.b1 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b1 & 31u));
        if ((top.b2 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b2 & 31u));
        if ((top.b3 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b3 & 31u));
    }
    if (!__any_sync(0xFFFFFFFFu, passMask != 0u)) return;

    const bool maybeLocal = isLoc0 || isLoc1 || !allLocCovered;
    while (passMask != 0u && top.worst > 0.0f) {
        const uint32_t fi = static_cast<uint32_t>(__ffs(static_cast<int>(passMask)) - 1);
        passMask &= (passMask - 1u);
        const uint32_t slot = fBaseSlot + fi;
        const uint4 fv = __ldg(meshletFaceReordVerts + slot);
        const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
        if (maybeLocal) {
            if (myU0 == ra || myU0 == rb || myU0 == rc) continue;
            if (isVirt && (myU1 == ra || myU1 == rb || myU1 == rc)) continue;
        }
        const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
        const float td2 = msTriDistSqBounded(
            make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
            make_float3(pc4.x, pc4.y, pc4.z), myP, top.worst
        );
        if (td2 < top.worst) {
            if (maybeLocal && td2 >= MS_CREASE_R2 && msIsLocalFace(isVirt, ra, rb, rc, msLoadAdj8(reordVertAdj8, myU0), myU1, reordVertAdj8)) continue;
            msTop4Insert(top, slot, td2);
            worstD2H = __float2half_ru(top.worst * 1.005f + 1.0e-6f);
        }
    }
}

__device__ __forceinline__ void msFlushCandList(
    const uint32_t* sCand, uint32_t head, uint32_t tail,
    bool active, bool isVirt, uint32_t myU0, uint32_t myU1, float3 myP,
    __half myLoX, __half myLoY, __half myLoZ, __half myHiX, __half myHiY, __half myHiZ,
    const MeshletVertLocalMask& myLoc, __half creaseH,
    const MeshletBox32* __restrict__ meshletBoxes32,
    const MeshletTriBox4* __restrict__ triBoxes,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    Top4& top, __half& worstD2H
) {
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t lo = (pass == 0u) ? 0u : tail;
        const uint32_t hi = (pass == 0u) ? head : MS_CAND_CAP;
        for (uint32_t i = lo; i < hi; ++i) {
            const uint32_t m = sCand[i], blk = m >> 5u, sl = m & 31u;
            const MeshletBox32* mb = meshletBoxes32 + blk;
            msTestMeshletVt(
                m,
                __ldg(&mb->minX[sl]), __ldg(&mb->minY[sl]), __ldg(&mb->minZ[sl]),
                __ldg(&mb->maxX[sl]), __ldg(&mb->maxY[sl]), __ldg(&mb->maxZ[sl]),
                active, isVirt, myU0, myU1, myP, myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ,
                myLoc, creaseH, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H
            );
        }
    }
}

__device__ __forceinline__ void msTagLocalSlot(
    uint32_t& b, float d, uint32_t maxSlot, bool isVirt, uint32_t myU1,
    const MeshletDirectNeighbors& adj0,
    const uint4* __restrict__ meshletFaceReordVerts,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8
) {
    if (b < maxSlot && d < MS_CREASE_R2) {
        const uint4 fv = __ldg(meshletFaceReordVerts + b);
        if (msIsLocalFace(isVirt, fv.x, fv.y, fv.z, adj0, myU1, reordVertAdj8)) b |= MS_LOCAL_BIT;
    }
}

__device__ __forceinline__ void msEmitVtTop4(
    bool doEmit, uint32_t origV, uint32_t maxSlot, uint32_t faceCount, uint32_t maxVtPairs,
    const Top4& top, const uint4* __restrict__ meshletFaceReordVerts,
    uint32_t* __restrict__ pairCounts, uint32_t* __restrict__ vtPairV, uint32_t* __restrict__ vtPairF
) {
    uint32_t e0 = MS_INVALID_ID, e1 = MS_INVALID_ID, e2 = MS_INVALID_ID, e3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        const uint32_t ids[4] = {
            (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
        };
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t f = (ids[k] < maxSlot) ? __ldg(meshletFaceReordVerts + ids[k]).w : MS_INVALID_ID;
            if (f < faceCount) {
                if (cnt == 0u) e0 = f; else if (cnt == 1u) e1 = f; else if (cnt == 2u) e2 = f; else e3 = f;
                ++cnt;
            }
        }
    }
    msEmitWarpPairs(cnt, origV, e0, origV, e1, origV, e2, origV, e3, maxVtPairs, pairCounts + 0, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 3: Cooperative SuperBox32 + MeshletBox32 + TriBox4 Discovery VT
// ============================================================================
__global__ void ms_query_vt_kernel(
    MeshletParams u,
    const float4* __restrict__ pos4,
    const uint2* __restrict__ clusterSpan,
    const uint32_t* __restrict__ reordToOrigV,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    const uint4* __restrict__ vtTop4In,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    const MeshletTriBox4* __restrict__ triBoxes,
    const uint4* __restrict__ meshletFaceReordVerts,
    const MeshletVertLocalMask* __restrict__ vertLocalMask,
    const MeshletBox32* __restrict__ meshletBoxes32,
    const MeshletBox32* __restrict__ superBoxes,
    uint4* __restrict__ vtTop4Out,
    float4* __restrict__ prevPos4,
    const uint4* __restrict__ faceAdj4,
    uint32_t* __restrict__ doDiscFlag,
    const uint4* __restrict__ virtSampleInfo
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t sgId = lid >> 5u;
    const uint32_t lane = lid & 31u;

    if (tgId == 0u && lid == 0u) {
        doDiscFlag[4] = 0u;
        doDiscFlag[5] = doDiscFlag[5] + 1u;
    }
    const uint32_t q = tgId * MS_VT_SG_PER_TG + sgId;
    if (q >= u.queryClusterCount) return;

    __shared__ uint32_t sWork[MS_VT_SG_PER_TG][MS_CAND_CAP];

    const uint2 span = __ldg(clusterSpan + q);
    const uint32_t vStart = span.x, vCnt = min(span.y, 32u);
    const bool active = (lane < vCnt) && (vStart + lane < u.totalQueryCount);
    const uint32_t myRv = active ? (vStart + lane) : min(vStart, u.totalQueryCount - 1u);
    const bool isVirt = (myRv >= u.vertexCount);
    uint32_t myU0 = myRv, myU1 = myRv;
    if (isVirt) {
        const uint4 vs = __ldg(virtSampleInfo + (myRv - u.vertexCount));
        myU0 = min(vs.x, u.vertexCount - 1u);
        myU1 = min(vs.y, u.vertexCount - 1u);
    }

    const float4 myP4 = __ldg(pos4 + myRv);
    const float3 myP = make_float3(myP4.x, myP4.y, myP4.z);
    if (active && !isVirt) prevPos4[myRv] = make_float4(myP.x, myP.y, myP.z, 0.0f);

    const __half myLoX = __float2half_rd(myP.x), myLoY = __float2half_rd(myP.y), myLoZ = __float2half_rd(myP.z);
    const __half myHiX = __float2half_ru(myP.x), myHiY = __float2half_ru(myP.y), myHiZ = __float2half_ru(myP.z);
    const MeshletVertLocalMask myLoc = vertLocalMask[myRv];
    const float3 qLo = msWarpMinFloat3(myP), qHi = msWarpMaxFloat3(myP);
    const __half qLoX = __float2half_rd(qLo.x), qLoY = __float2half_rd(qLo.y), qLoZ = __float2half_rd(qLo.z);
    const __half qHiX = __float2half_ru(qHi.x), qHiY = __float2half_ru(qHi.y), qHiZ = __float2half_ru(qHi.z);

    const float r2 = u.queryRadiusSq;
    const uint32_t maxSlot = u.meshletCount * 32u;
    Top4 top = msInitTop4(r2);

    uint32_t prevX = MS_INVALID_ID;
    {
        bool adjLoaded = false;
        MeshletDirectNeighbors myAdj0;
        if (active) {
            const uint4 prev = __ldg(vtTop4In + myRv);
            prevX = prev.x & MS_ID_MASK;
            if (prevX < maxSlot) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(prev, k) & MS_ID_MASK, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
        }
        const uint32_t nbr1 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 1);
        const uint32_t nbr4 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 4);
        if (active && top.worst > 0.25f * r2) {
            msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr1, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
            msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr4, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        }
        if (active) {
            msTop4PromoteTop2(top);
            const uint32_t s0 = top.b0, s1 = top.b1;
            if (s0 < maxSlot) {
                const uint4 fa = __ldg(faceAdj4 + s0);
                for (uint32_t k = 0u; k < 3u; ++k) {
                    msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(fa, k), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
            if (s1 < maxSlot) {
                const uint4 fa = __ldg(faceAdj4 + s1);
                for (uint32_t k = 0u; k < 3u; ++k) {
                    msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(fa, k), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
        }
    }

    __half worstD2H = __float2half_ru(top.worst * 1.005f + 1.0e-6f);
    const __half creaseH = __float2half_ru(MS_CREASE_R2 * 1.005f + 1.0e-6f);

    uint32_t head = 0u, tail = MS_CAND_CAP;
    __half sgMaxWorstH = __float2half_ru(msWarpMaxNonNeg(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
    const uint32_t laneMaskLt = (1u << lane) - 1u;

    const uint32_t numBlk = (u.meshletCount + 31u) >> 5u;
    const uint32_t numSuperBlk = (numBlk + 31u) >> 5u;
    for (uint32_t sb = 0u; sb < numSuperBlk; ++sb) {
        const uint32_t s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < numBlk) {
            const MeshletBox32* sbPtr = superBoxes + sb;
            const __half d2 = msHalfPointBoxDistSq(
                __ldg(&sbPtr->minX[lane]), __ldg(&sbPtr->minY[lane]), __ldg(&sbPtr->minZ[lane]),
                __ldg(&sbPtr->maxX[lane]), __ldg(&sbPtr->maxY[lane]), __ldg(&sbPtr->maxZ[lane]),
                qLoX, qLoY, qLoZ, qHiX, qHiY, qHiZ
            );
            sHit = __hle(d2, sgMaxWorstH);
        }
        uint32_t sMask = __ballot_sync(0xFFFFFFFFu, sHit);
        while (sMask != 0u) {
            const uint32_t blk = (sb << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(sMask)) - 1);
            sMask &= (sMask - 1u);
            const uint32_t m = (blk << 5u) + lane;
            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                const MeshletBox32* mb = meshletBoxes32 + blk;
                const __half cd2 = msHalfPointBoxDistSq(
                    __ldg(&mb->minX[lane]), __ldg(&mb->minY[lane]), __ldg(&mb->minZ[lane]),
                    __ldg(&mb->maxX[lane]), __ldg(&mb->maxY[lane]), __ldg(&mb->maxZ[lane]),
                    qLoX, qLoY, qLoZ, qHiX, qHiY, qHiZ
                );
                const __half zeroH = __float2half_rn(0.0f);
                hitZero = __heq(cd2, zeroH);
                hitFar  = __hgt(cd2, zeroH) && __hle(cd2, sgMaxWorstH);
            }
            const uint32_t zMask = __ballot_sync(0xFFFFFFFFu, hitZero);
            const uint32_t fMask = __ballot_sync(0xFFFFFFFFu, hitFar);
            const uint32_t nZ = static_cast<uint32_t>(__popc(zMask));
            const uint32_t nF = static_cast<uint32_t>(__popc(fMask));
            if (nZ + nF > 0u) {
                if (head + nZ + (MS_CAND_CAP - tail) + nF > MS_CAND_CAP) {
                    __syncwarp();
                    msFlushCandList(
                        sWork[sgId], head, tail, active, isVirt, myU0, myU1, myP,
                        myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ, myLoc, creaseH,
                        meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H
                    );
                    __syncwarp();
                    head = 0u; tail = MS_CAND_CAP;
                    sgMaxWorstH = __float2half_ru(msWarpMaxNonNeg(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
                }
                if (nZ > 0u) {
                    if (hitZero) sWork[sgId][head + static_cast<uint32_t>(__popc(zMask & laneMaskLt))] = m;
                    head += nZ;
                }
                if (nF > 0u) {
                    if (hitFar) sWork[sgId][tail - 1u - static_cast<uint32_t>(__popc(fMask & laneMaskLt))] = m;
                    tail -= nF;
                }
            }
        }
    }
    if (head > 0u || tail < MS_CAND_CAP) {
        __syncwarp();
        msFlushCandList(
            sWork[sgId], head, tail, active, isVirt, myU0, myU1, myP,
            myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ, myLoc, creaseH,
            meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H
        );
    }

    uint32_t origV = 0u;
    if (active) {
        if (top.d0 < MS_CREASE_R2 || top.d1 < MS_CREASE_R2 || top.d2 < MS_CREASE_R2 || top.d3 < MS_CREASE_R2) {
            const MeshletDirectNeighbors adj0 = msLoadAdj8(reordVertAdj8, myU0);
            msTagLocalSlot(top.b0, top.d0, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b1, top.d1, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b2, top.d2, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b3, top.d3, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv] = make_uint4(top.b0, top.b1, top.b2, top.b3);
        if (!isVirt) origV = __ldg(reordToOrigV + myRv);
    }

    msEmitVtTop4(active && !isVirt, origV, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 4: Local-Propagation Reuse VT (clean CFL steps only)
// ============================================================================
__device__ __forceinline__ void msReverifyOwnFace(
    uint32_t packedSlot, uint32_t u0, uint32_t u1, bool isVirt, float3 myP,
    uint32_t maxSlot, uint32_t faceCount,
    const uint4* __restrict__ meshletFaceReordVerts, const float4* __restrict__ pos4,
    Top4& top
) {
    if (packedSlot == MS_INVALID_ID) return;
    const uint32_t slot = packedSlot & MS_ID_MASK;
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    const float thresh = ((packedSlot & MS_LOCAL_BIT) != 0u) ? fminf(top.worst, MS_CREASE_R2) : top.worst;
    const uint4 fv = __ldg(meshletFaceReordVerts + slot);
    if (fv.w >= faceCount) return;
    const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
    if (u0 == ra || u0 == rb || u0 == rc) return;
    if (isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
    const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
    const float td2 = msTriDistSqBounded(
        make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
        make_float3(pc4.x, pc4.y, pc4.z), myP, thresh
    );
    if (td2 < thresh) msTop4Insert(top, packedSlot, td2);
}

__global__ void ms_reuse_vt_kernel(
    MeshletParams u,
    const float4* __restrict__ pos4,
    const uint32_t* __restrict__ reordToOrigV,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    const uint4* __restrict__ vtTop4In,
    uint4* __restrict__ vtTop4Out,
    const uint4* __restrict__ meshletFaceReordVerts,
    const uint4* __restrict__ faceAdj4,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    uint32_t* __restrict__ doDiscFlag,
    const uint4* __restrict__ virtSampleInfo
) {
    if (doDiscFlag[u.flagSlot] != 0u) return;

    const uint32_t rv = blockIdx.x * blockDim.x + threadIdx.x;
    if (rv == 0u) doDiscFlag[5] = doDiscFlag[5] + 1u;
    const uint32_t maxSlot = u.meshletCount * 32u;
    const bool active = (rv < u.totalQueryCount);
    const bool isVirt = (rv >= u.vertexCount);
    const uint4 own = active ? __ldg(vtTop4In + rv) : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    const uint32_t own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t simdN1 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 1);
    const uint32_t simdN2 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 2);
    const uint32_t simdN4 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 4);

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint32_t origV = 0u;

    if (active) {
        uint32_t u0 = rv, u1 = rv, wingSv = MS_INVALID_ID, startK = 0u;
        MeshletDirectNeighbors myAdj;
        bool adjLoaded = false;
        bool hasSeed = (own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN4 < maxSlot);
        if (!isVirt) {
            myAdj = msLoadAdj8(reordVertAdj8, rv);
            adjLoaded = true;
            if (!hasSeed) {
                for (uint32_t tk = 0u; tk < 6u; ++tk) {
                    const uint32_t nb = (tk < 4u) ? msLane4(myAdj.first, tk) : ((tk == 4u) ? myAdj.second.x : myAdj.second.y);
                    if (nb >= u.vertexCount) break;
                    if ((__ldg(vtTop4In + nb).x & MS_ID_MASK) < maxSlot) { hasSeed = true; startK = 2u + tk; break; }
                }
            }
        } else {
            const uint4 vs = __ldg(virtSampleInfo + (rv - u.vertexCount));
            u0 = min(vs.x, u.vertexCount - 1u);
            u1 = min(vs.y, u.vertexCount - 1u);
            wingSv = vs.w;
            if (!hasSeed) {
                hasSeed = (simdN2 < maxSlot) ||
                          ((__ldg(vtTop4In + u0).x & MS_ID_MASK) < maxSlot) ||
                          ((__ldg(vtTop4In + u1).x & MS_ID_MASK) < maxSlot) ||
                          (wingSv < u.totalQueryCount && (__ldg(vtTop4In + wingSv).x & MS_ID_MASK) < maxSlot);
            }
        }

        if (!hasSeed) {
            vtTop4Out[rv] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
        } else {
            const float4 myP4 = __ldg(pos4 + rv);
            const float3 myP = make_float3(myP4.x, myP4.y, myP4.z);

            if (own0Id < maxSlot) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    msReverifyOwnFace(msLane4(own, k), u0, u1, isVirt, myP, maxSlot, u.faceCount,
                                      meshletFaceReordVerts, pos4, top);
                }
            }

            uint32_t lastNs = MS_INVALID_ID, lastNs2 = MS_INVALID_ID;
            for (uint32_t k = startK; k < 8u && top.worst > 0.0f; ++k) {
                uint32_t ns = MS_INVALID_ID;
                if (!isVirt) {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN4;
                    else {
                        const uint32_t tk = k - 2u;
                        const uint32_t nb = (tk < 4u) ? msLane4(myAdj.first, tk) : ((tk == 4u) ? myAdj.second.x : myAdj.second.y);
                        if (nb >= u.vertexCount) break;
                        ns = __ldg(vtTop4In + nb).x & MS_ID_MASK;
                    }
                } else {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN2;
                    else if (k == 2u) ns = simdN4;
                    else if (k == 3u) ns = __ldg(vtTop4In + u0).x & MS_ID_MASK;
                    else if (k == 4u) ns = __ldg(vtTop4In + u0).y & MS_ID_MASK;
                    else if (k == 5u) ns = __ldg(vtTop4In + u1).x & MS_ID_MASK;
                    else if (k == 6u) ns = __ldg(vtTop4In + u1).y & MS_ID_MASK;
                    else ns = (wingSv < u.totalQueryCount) ? (__ldg(vtTop4In + wingSv).x & MS_ID_MASK) : MS_INVALID_ID;
                }
                if (ns < maxSlot && ns != lastNs && ns != lastNs2) {
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 ns, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    lastNs2 = lastNs;
                    lastNs = ns;
                }
            }

            msTop4PromoteBest(top);
            const uint4 surv = make_uint4(
                (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
            );
            for (uint32_t j = 0u; j < 4u && top.worst > 0.0f; ++j) {
                const uint32_t s = msLane4(surv, j);
                if (s >= maxSlot) continue;
                const uint4 fa = __ldg(faceAdj4 + s);
                const uint32_t mLim = (j == 0u) ? 4u : 3u;
                for (uint32_t m = 0u; m < mLim; ++m) {
                    const uint32_t nf = msLane4(fa, m);
                    if (nf >= maxSlot) break;
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 nf, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }

            msPromoteDiverseSlot0(top, u.queryRadiusSq);
            vtTop4Out[rv] = make_uint4(top.b0, top.b1, top.b2, top.b3);
            if (!isVirt) { origV = __ldg(reordToOrigV + rv); doEmit = true; }
        }
    }

    msEmitVtTop4(doEmit, origV, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// EE Discovery & Reuse Helpers
// ============================================================================
struct QueryEdge {
    uint32_t re, origE, u0, u1;
    float3 p0, d1, loP, hiP;
    float aLenSq, invA;
};

__device__ __forceinline__ QueryEdge msLoadQueryEdge(
    uint32_t re, uint32_t origE, uint32_t u0, uint32_t u1, const float4* __restrict__ pos4
) {
    const float4 p04 = __ldg(pos4 + u0), p14 = __ldg(pos4 + u1);
    const float3 p0 = make_float3(p04.x, p04.y, p04.z);
    const float3 p1 = make_float3(p14.x, p14.y, p14.z);
    const float3 d1 = f3_sub(p1, p0);
    const float aLenSq = f3_dot(d1, d1);
    return { re, origE, u0, u1, p0, d1, f3_min(p0, p1), f3_max(p0, p1), aLenSq, (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f };
}

__device__ __forceinline__ uint4 msConsumeRev(uint32_t readRev, uint32_t re, uint4* __restrict__ eeRevIn, bool& hasRev) {
    if (readRev == 0u) {
        hasRev = false;
        return make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    }
    const uint4 rev = eeRevIn[re];
    hasRev = (rev.x != MS_INVALID_ID) || (rev.y != MS_INVALID_ID) || (rev.z != MS_INVALID_ID) || (rev.w != MS_INVALID_ID);
    if (hasRev) eeRevIn[re] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    return rev;
}

__device__ __forceinline__ bool msHasVirtSeed(
    uint32_t vCnt, uint32_t vBase, uint32_t totalQueryCount, uint32_t maxSlot, const uint4* __restrict__ vtTop4Slot
) {
    const uint32_t lim = min(vCnt, 32u);
    for (uint32_t vi = 0u; vi < lim; ++vi) {
        const uint32_t sv = vBase + vi;
        if (sv < totalQueryCount && (__ldg(vtTop4Slot + sv).x & MS_ID_MASK) < maxSlot) return true;
    }
    return false;
}

__device__ __forceinline__ void msReverifyOwnEdges(
    uint4 own, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const uint4* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4, Top4& top
) {
    if (own.x == MS_INVALID_ID) return;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t packed = msLane4(own, k);
        if (packed == MS_INVALID_ID) continue;
        const uint32_t oe = packed & MS_ID_MASK;
        if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) continue;
        const float thresh = ((packed & MS_LOCAL_BIT) != 0u) ? fminf(top.worst, MS_CREASE_R2) : top.worst;
        const uint4 oInfo = __ldg(reordEdgeInfo + oe);
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        const float4 q04 = __ldg(pos4 + oInfo.x), q14 = __ldg(pos4 + oInfo.y);
        const float3 q0 = make_float3(q04.x, q04.y, q04.z);
        const float3 q1 = make_float3(q14.x, q14.y, q14.z);
        const float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, f3_sub(q1, q0));
        if (dist2 < thresh) msTop4Insert(top, packed, dist2);
    }
}

__device__ __forceinline__ void msTestEeCand(
    const QueryEdge& qe, uint32_t oe, uint32_t edgeCount, uint32_t vertexCount,
    float revGateSq, uint32_t revSlot, bool doRevScatter,
    const uint4* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8, uint32_t* __restrict__ eeRevOut,
    Top4& top
) {
    if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) return;
    if (!doRevScatter && top.worst == 0.0f) return;
    const uint4 oInfo = __ldg(reordEdgeInfo + oe);
    const bool isHi = (oInfo.z > qe.origE);
    if (!isHi && !doRevScatter) return;
    const uint32_t v0 = oInfo.x, v1 = oInfo.y;
    if (qe.u0 == v0 || qe.u0 == v1 || qe.u1 == v0 || qe.u1 == v1) return;

    const float4 q04 = __ldg(pos4 + v0), q14 = __ldg(pos4 + v1);
    const float3 q0 = make_float3(q04.x, q04.y, q04.z);
    const float3 q1 = make_float3(q14.x, q14.y, q14.z);
    const float3 gap = f3_max(f3_max(f3_sub(qe.loP, f3_max(q0, q1)), f3_sub(f3_min(q0, q1), qe.hiP)), make_float3(0.0f, 0.0f, 0.0f));
    const float gap2 = f3_dot(gap, gap);
    if (!isHi) {
        if (gap2 < revGateSq && eeRevOut) {
            atomicExch(eeRevOut + oe * 4u + (revSlot & 3u), qe.re);
        }
        return;
    }
    if (gap2 >= top.worst) return;

    const float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, f3_sub(q1, q0));
    if (dist2 >= top.worst) return;

    const MeshletDirectNeighbors a0 = msLoadAdj8(reordVertAdj8, qe.u0);
    bool isLoc = msIsDirectNeighbor(v0, a0) || msIsDirectNeighbor(v1, a0);
    if (!isLoc) {
        const MeshletDirectNeighbors a1 = msLoadAdj8(reordVertAdj8, qe.u1);
        isLoc = msIsDirectNeighbor(v0, a1) || msIsDirectNeighbor(v1, a1);
    }
    if (isLoc && dist2 >= MS_CREASE_R2) return;
    msTop4Insert(top, oe | (isLoc ? MS_LOCAL_BIT : 0u), dist2);
}

__device__ __forceinline__ void msTestEeQuad(
    uint4 q, uint32_t count, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    float revGateSq, uint32_t revSlot, bool doRevScatter,
    const uint4* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8, uint32_t* __restrict__ eeRevOut,
    Top4& top
) {
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (k < count) {
            msTestEeCand(qe, msLane4(q, k), edgeCount, vertexCount, revGateSq, revSlot + k, doRevScatter,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
    }
}

__device__ __forceinline__ void msTestEeCreaseQuad(
    uint4 q, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const uint4* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4, Top4& top
) {
    float thresh = fminf(top.worst, MS_CREASE_R2);
    if (thresh <= 0.0f) return;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t oe = msLane4(q, k);
        if (oe >= edgeCount) break;
        if (msTop4Contains(top, oe)) continue;
        const uint4 oInfo = __ldg(reordEdgeInfo + oe);
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        const float4 q04 = __ldg(pos4 + oInfo.x), q14 = __ldg(pos4 + oInfo.y);
        const float3 q0 = make_float3(q04.x, q04.y, q04.z);
        const float3 q1 = make_float3(q14.x, q14.y, q14.z);
        const float3 gap = f3_max(f3_max(f3_sub(qe.loP, f3_max(q0, q1)), f3_sub(f3_min(q0, q1), qe.hiP)), make_float3(0.0f, 0.0f, 0.0f));
        if (f3_dot(gap, gap) >= thresh) continue;
        const float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, f3_sub(q1, q0));
        if (dist2 < thresh) {
            msTop4Insert(top, oe | MS_LOCAL_BIT, dist2);
            thresh = fminf(top.worst, MS_CREASE_R2);
        }
    }
}

template<uint32_t COUNT, bool USE_EXTRA>
__device__ __forceinline__ void msPullEdgeNeighbors(
    uint32_t re, uint32_t stepIdx, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const uint4* __restrict__ reordEdgeAdj4, const uint4* __restrict__ reordEdgeAdjExtra4,
    const uint4* __restrict__ eeTop4In, const uint4* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8, Top4& top
) {
    const uint32_t secSlot = 1u + (stepIdx % 3u);
    const uint4 a0 = __ldg(reordEdgeAdj4 + re);
    const uint4 a1 = (USE_EXTRA && ((stepIdx & 1u) != 0u || COUNT > 4u))
        ? __ldg(reordEdgeAdjExtra4 + re)
        : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    const uint32_t rot = ((stepIdx >> 1u) & 1u) << 1u;
    uint32_t lastCand = MS_INVALID_ID;
    #pragma unroll
    for (uint32_t k = 0u; k < COUNT; ++k) {
        if (top.worst == 0.0f) break;
        uint32_t ne;
        if constexpr (!USE_EXTRA) {
            ne = msLane4(a0, k);
        } else if constexpr (COUNT == 4u) {
            if ((stepIdx & 1u) == 0u) {
                ne = msLane4(a0, k);
            } else if (k < 2u) {
                ne = msLane4(a0, rot + k);
            } else {
                const uint32_t cand = msLane4(a1, (rot + (k - 2u)) & 3u);
                ne = (cand < edgeCount) ? cand : msLane4(a0, (rot ^ 2u) + (k - 2u));
            }
        } else {
            ne = (k < 4u) ? msLane4(a0, k) : msLane4(a1, (((stepIdx & 1u) << 1u) + (k - 4u)) & 3u);
        }
        if (ne >= edgeCount) continue;
        const uint4 nOwn = __ldg(eeTop4In + ne);
        if (nOwn.x == MS_INVALID_ID) continue;
        const uint32_t c0 = nOwn.x & MS_ID_MASK;
        if (c0 != lastCand) {
            msTestEeCand(qe, c0, edgeCount, vertexCount, 0.0f, 0u, false,
                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
            lastCand = c0;
        }
        uint32_t rawSec = msLane4(nOwn, secSlot);
        if (rawSec == MS_INVALID_ID) rawSec = nOwn.y;
        if (rawSec != MS_INVALID_ID) {
            const uint32_t c1 = rawSec & MS_ID_MASK;
            if (c1 != lastCand) {
                msTestEeCand(qe, c1, edgeCount, vertexCount, 0.0f, 0u, false,
                             reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                lastCand = c1;
            }
        }
    }
}

__device__ __forceinline__ void msExpandEdgeWings(
    uint32_t wingLim, uint32_t stepIdx, float revGateSq, uint32_t revSlot, bool expandSec, bool scatP0, bool scatAll,
    const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const uint4* __restrict__ reordEdgeAdj4, const uint4* __restrict__ reordEdgeAdjExtra4,
    const uint4* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ eeRevOut, Top4& top
) {
    const uint4 pids = make_uint4(
        (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
    );
    if (wingLim == 2u) {
        const uint32_t rot = 1u + (stepIdx % 3u);
        const uint32_t p0 = pids.x;
        uint32_t p1 = msLane4(pids, rot);
        if (p1 >= edgeCount) p1 = pids.y;
        if (p0 < edgeCount) {
            msTestEeQuad(__ldg(reordEdgeAdj4 + p0), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot, scatP0,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            if (expandSec) {
                const uint4 s0 = __ldg(reordEdgeAdjExtra4 + p0);
                const uint32_t off = (stepIdx & 1u) << 1u;
                msTestEeCand(qe, msLane4(s0, off), edgeCount, vertexCount, revGateSq, revSlot + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                msTestEeCand(qe, msLane4(s0, off + 1u), edgeCount, vertexCount, revGateSq, revSlot + 3u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
        if (p1 < edgeCount && p1 != p0) {
            msTestEeQuad(__ldg(reordEdgeAdj4 + p1), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + 1u, scatAll,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        return;
    }
    for (uint32_t pi = 0u; pi < wingLim; ++pi) {
        const uint32_t pid = msLane4(pids, pi);
        if (pid < edgeCount) {
            msTestEeQuad(__ldg(reordEdgeAdj4 + pid), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi, scatAll,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            if (expandSec) {
                msTestEeQuad(__ldg(reordEdgeAdjExtra4 + pid), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
    }
}

__device__ __forceinline__ void msEmitEeTop4(
    bool doEmit, uint32_t origE, uint32_t maxEePairs, const Top4& top,
    const uint4* __restrict__ reordEdgeInfo, uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0, uint32_t* __restrict__ eePair1
) {
    uint32_t eB0 = MS_INVALID_ID, eB1 = MS_INVALID_ID, eB2 = MS_INVALID_ID, eB3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        const uint32_t ids[4] = { top.b0, top.b1, top.b2, top.b3 };
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (ids[k] != MS_INVALID_ID) {
                const uint32_t o = __ldg(reordEdgeInfo + (ids[k] & MS_ID_MASK)).z;
                if (o > origE) {
                    if (cnt == 0u) eB0 = o; else if (cnt == 1u) eB1 = o; else if (cnt == 2u) eB2 = o; else eB3 = o;
                    ++cnt;
                }
            }
        }
    }
    msEmitWarpPairs(cnt, origE, eB0, origE, eB1, origE, eB2, origE, eB3, maxEePairs, pairCounts + 1, eePair0, eePair1);
}

// ============================================================================
// Kernel 5: Discovery EE (runs on discovery & CFL-triggered steps)
// ============================================================================
template<bool HIGH_RECALL>
__global__ void ms_query_ee_kernel(
    MeshletParams u,
    const float4* __restrict__ pos4,
    const uint4* __restrict__ reordEdgeInfo,
    const uint4* __restrict__ vtTop4Slot,
    const uint4* __restrict__ meshletFaceReordEdges4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint4* __restrict__ eeTop4In,
    uint4* __restrict__ eeTop4Out,
    uint4* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut,
    const uint4* __restrict__ reordEdgeAdj4,
    const uint4* __restrict__ reordEdgeAdjExtra4,
    uint32_t* __restrict__ doDiscFlag,
    const uint4* __restrict__ reordEdgeHop4,
    const uint4* __restrict__ reordEdgeCrease4
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t re = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t readRev = 1u;
    if constexpr (!HIGH_RECALL) {
        if (re == 0u) doDiscFlag[2u + (u.flagSlot ^ 1u)] = 1u;
        readRev = doDiscFlag[2u + u.flagSlot];
    }
    const uint32_t curStep = doDiscFlag[5] - 1u;

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint32_t origE = 0u;

    if (re < u.edgeCount) {
        const uint4 eInfo = __ldg(reordEdgeInfo + re);
        const uint32_t u0 = eInfo.x, u1 = eInfo.y, vCnt = eInfo.w & 0xFFu;
        origE = eInfo.z;
        const uint32_t vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            const uint32_t maxSlot = u.meshletCount * 32u;
            const uint4 rawVt0 = __ldg(vtTop4Slot + u0), rawVt1 = __ldg(vtTop4Slot + u1);
            const uint4 vt0 = make_uint4(rawVt0.x & MS_ID_MASK, rawVt0.y & MS_ID_MASK, rawVt0.z & MS_ID_MASK, rawVt0.w & MS_ID_MASK);
            const uint4 vt1 = make_uint4(rawVt1.x & MS_ID_MASK, rawVt1.y & MS_ID_MASK, rawVt1.z & MS_ID_MASK, rawVt1.w & MS_ID_MASK);
            const uint4 own = __ldg(eeTop4In + re);
            bool hasRev = false;
            const uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);
            const bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);

            if (vt0.x >= maxSlot && vt1.x >= maxSlot && own.x == MS_INVALID_ID && !hasRev && !hasVirt) {
                eeTop4Out[re] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            } else {
                const QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                const float r2 = u.queryRadiusSq;
                const float revGateSq = HIGH_RECALL ? r2 : (r2 * MS_EE_REVGATE_SCALE_SQ);
                const uint32_t revSlot = ((re * 2654435761u) + curStep) & 3u;

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                if constexpr (HIGH_RECALL) {
                    msPullEdgeNeighbors<6u, true>(re, curStep, qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, top);
                }

                const uint32_t totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
                uint32_t prevF = MS_INVALID_ID;
                for (uint32_t qi = 0u; qi < totalQ; ++qi) {
                    uint4 vts = (qi == 0u) ? vt0 : ((qi == 1u) ? vt1 : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
                    if (qi >= 2u) {
                        const uint32_t sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        const uint4 rvs = __ldg(vtTop4Slot + sv);
                        vts = make_uint4(rvs.x & MS_ID_MASK, rvs.y & MS_ID_MASK, rvs.z & MS_ID_MASK, rvs.w & MS_ID_MASK);
                    }
                    #pragma unroll
                    for (uint32_t fj = 0u; fj < 4u; ++fj) {
                        const uint32_t fSlot = msLane4(vts, fj);
                        if (fSlot >= maxSlot) continue;
                        if (qi == 1u && msAnyEq4(vt0, fSlot)) continue;
                        if (qi >= 2u && (fSlot == prevF || fSlot == vt0.x || fSlot == vt1.x)) continue;
                        prevF = fSlot;
                        const bool doScat = (fj <= 1u);
                        const uint4 fe4 = __ldg(meshletFaceReordEdges4 + fSlot);
                        if (fe4.w <= origE && !doScat) continue;
                        const uint32_t rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe4, 3u, qe, u.edgeCount, u.vertexCount, revGateSq, rs, doScat, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                    }
                }

                if constexpr (HIGH_RECALL) {
                    const uint4 crease4 = __ldg(reordEdgeCrease4 + re);
                    if (crease4.x < u.edgeCount) {
                        msTestEeCreaseQuad(crease4, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                    }
                }

                if (top.worst == r2) {
                    const uint4 hop4 = __ldg(reordEdgeHop4 + re);
                    if (hop4.x < u.edgeCount) {
                        msTestEeQuad(hop4, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    }
                }

                msTop4PromoteTop2(top);
                const uint32_t wingLim = (vCnt > 0u) ? 4u : 2u;
                msExpandEdgeWings(wingLim, curStep, revGateSq, revSlot, HIGH_RECALL, HIGH_RECALL, HIGH_RECALL,
                                  qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                  reordEdgeInfo, pos4, reordVertAdj8, HIGH_RECALL ? eeRevOut : nullptr, top);
                msTop4PromoteBest(top);
                eeTop4Out[re] = make_uint4(top.b0, top.b1, top.b2, top.b3);
                doEmit = true;
            }
        } else {
            eeTop4Out[re] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
        }
    }

    msEmitEeTop4(doEmit, origE, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Kernel 6: Amortized Reuse EE (clean CFL steps only)
// ============================================================================
template<bool HIGH_RECALL>
__global__ void ms_reuse_ee_kernel(
    MeshletParams u,
    const float4* __restrict__ pos4,
    const uint4* __restrict__ reordEdgeInfo,
    const uint4* __restrict__ vtTop4Slot,
    const uint4* __restrict__ meshletFaceReordEdges4,
    const MeshletDirectNeighbors* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint4* __restrict__ eeTop4In,
    uint4* __restrict__ eeTop4Out,
    uint4* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut,
    const uint4* __restrict__ reordEdgeAdj4,
    const uint4* __restrict__ reordEdgeAdjExtra4,
    const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] != 0u) return;
    const uint32_t readRev = HIGH_RECALL ? 1u : doDiscFlag[2u + u.flagSlot];
    const uint32_t curStep = doDiscFlag[5] - 1u;

    const uint32_t re = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (re < u.edgeCount);
    const uint4 own = active ? __ldg(eeTop4In + re) : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    const uint32_t own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t simdN1 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 1);

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint32_t origE = 0u;

    if (active) {
        const uint4 eInfo = __ldg(reordEdgeInfo + re);
        const uint32_t u0 = eInfo.x, u1 = eInfo.y, vCnt = eInfo.w & 0xFFu;
        origE = eInfo.z;
        const uint32_t vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            bool hasRev = false;
            const uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);
            const uint32_t maxSlot = u.meshletCount * 32u;
            uint4 rawVt0 = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            uint4 rawVt1 = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            uint32_t vt0x, vt1x;
            if constexpr (!HIGH_RECALL) {
                rawVt0 = __ldg(vtTop4Slot + u0);
                rawVt1 = __ldg(vtTop4Slot + u1);
                vt0x = rawVt0.x & MS_ID_MASK;
                vt1x = rawVt1.x & MS_ID_MASK;
            } else {
                vt0x = __ldg(vtTop4Slot + u0).x & MS_ID_MASK;
                vt1x = __ldg(vtTop4Slot + u1).x & MS_ID_MASK;
            }
            const uint4 fe0 = (vt0x < maxSlot) ? __ldg(meshletFaceReordEdges4 + vt0x) : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            const uint4 fe1 = (vt1x < maxSlot && vt1x != vt0x) ? __ldg(meshletFaceReordEdges4 + vt1x) : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            const bool fe0Ok = (fe0.w > origE), fe1Ok = (fe1.w > origE);
            const bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);

            bool skip = own.x == MS_INVALID_ID && !hasRev && simdN1 >= u.edgeCount && !fe0Ok && !fe1Ok && !hasVirt;
            if (skip && (vt0x < maxSlot || vt1x < maxSlot)) {
                const uint32_t vt0y = (vt0x < maxSlot) ? ((HIGH_RECALL ? __ldg(vtTop4Slot + u0).y : rawVt0.y) & MS_ID_MASK) : MS_INVALID_ID;
                const uint32_t vt1y = (vt1x < maxSlot) ? ((HIGH_RECALL ? __ldg(vtTop4Slot + u1).y : rawVt1.y) & MS_ID_MASK) : MS_INVALID_ID;
                skip = (vt0y >= maxSlot || __ldg(meshletFaceReordEdges4 + vt0y).w <= origE)
                    && (vt1y >= maxSlot || __ldg(meshletFaceReordEdges4 + vt1y).w <= origE);
            }
            if (skip) {
                if constexpr (HIGH_RECALL) {
                    if (vt0x < maxSlot || vt1x < maxSlot) {
                        const QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                        const uint32_t revSlot = ((re * 2654435761u) + curStep) & 3u;
                        if (vt0x < maxSlot) msTestEeQuad(fe0, 3u, qe, u.edgeCount, u.vertexCount, u.queryRadiusSq, revSlot, true, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                        if (vt1x < maxSlot && vt1x != vt0x) msTestEeQuad(fe1, 3u, qe, u.edgeCount, u.vertexCount, u.queryRadiusSq, revSlot + 1u, true, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                    }
                }
                eeTop4Out[re] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            } else {
                const QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                const float r2 = u.queryRadiusSq;
                const uint32_t revSlot = ((re * 2654435761u) + curStep) & 3u;
                const bool evenStep = ((curStep & 1u) == 0u);

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);

                const uint32_t totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
                uint32_t prevF = MS_INVALID_ID;
                for (uint32_t qi = 0u; qi < totalQ; ++qi) {
                    uint4 raw;
                    if (qi == 0u)      raw = HIGH_RECALL ? __ldg(vtTop4Slot + u0) : rawVt0;
                    else if (qi == 1u) raw = HIGH_RECALL ? __ldg(vtTop4Slot + u1) : rawVt1;
                    else {
                        const uint32_t sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        raw = __ldg(vtTop4Slot + sv);
                    }
                    constexpr uint32_t MAX_FJ = HIGH_RECALL ? 3u : 2u;
                    const uint32_t fLim = (HIGH_RECALL && qi < 2u) ? 3u : 2u;
                    #pragma unroll
                    for (uint32_t fj = 0u; fj < MAX_FJ; ++fj) {
                        if constexpr (HIGH_RECALL) { if (fj >= fLim) break; }
                        const uint32_t fSlot = ((fj == 0u) ? raw.x : ((fj == 1u) ? raw.y : (evenStep ? raw.z : raw.w))) & MS_ID_MASK;
                        if (fSlot >= maxSlot) continue;
                        if (fSlot == prevF || (qi >= 1u && fSlot == vt0x) || (qi >= 2u && fSlot == vt1x)) continue;
                        prevF = fSlot;
                        const bool doScat = HIGH_RECALL && ((fj == 0u) || (fj == 1u && evenStep));
                        uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : __ldg(meshletFaceReordEdges4 + fSlot));
                        if (fe.w <= origE && !doScat) continue;
                        if (qi == 1u && fj == 0u && fe0Ok) {
                            if (fe.x == fe0.x || fe.x == fe0.y || fe.x == fe0.z) fe.x = MS_INVALID_ID;
                            if (fe.y == fe0.x || fe.y == fe0.y || fe.y == fe0.z) fe.y = MS_INVALID_ID;
                            if (fe.z == fe0.x || fe.z == fe0.y || fe.z == fe0.z) fe.z = MS_INVALID_ID;
                        }
                        const uint32_t rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, HIGH_RECALL ? r2 : 0.0f, rs, doScat,
                                     reordEdgeInfo, pos4, reordVertAdj8, HIGH_RECALL ? eeRevOut : nullptr, top);
                    }
                }

                if constexpr (!HIGH_RECALL) {
                    // Fast mode: also test the 3rd/4th cached VT faces of the two edge endpoints (Reuse4).
                    // Separate pass keeps the shared face loop unchanged; virtual samples stay at 2 faces.
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint4 rq = ((k < 2u) ? rawVt0 : rawVt1);
                        const uint32_t fSlot = ((k & 1u) ? rq.w : rq.z) & MS_ID_MASK;
                        if (fSlot >= maxSlot || fSlot == vt0x || fSlot == vt1x) continue;
                        if (k >= 2u && (fSlot == (rawVt0.z & MS_ID_MASK) || fSlot == (rawVt0.w & MS_ID_MASK))) continue;
                        const uint4 fe = __ldg(meshletFaceReordEdges4 + fSlot);
                        if (fe.w <= origE) continue;
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, 0.0f, revSlot + ((k + 2u) & 3u), false,
                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    }
                }

                msPullEdgeNeighbors<4u, HIGH_RECALL>(re, curStep, qe, u.edgeCount, u.vertexCount,
                                    reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, top);

                msTop4PromoteTop2(top);
                if (simdN1 < u.edgeCount && (vCnt > 0u || top.worst == r2 || top.d0 < 0.72f * r2)) {
                    msTestEeCand(qe, simdN1, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }
                if (HIGH_RECALL ? (top.b0 != MS_INVALID_ID) : (vCnt > 0u || top.d0 < 0.72f * r2)) {
                    msExpandEdgeWings((vCnt > 0u) ? 4u : 2u, curStep, HIGH_RECALL ? r2 : 0.0f, revSlot,
                                      false, HIGH_RECALL && evenStep, false,
                                      qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                      reordEdgeInfo, pos4, reordVertAdj8, HIGH_RECALL ? eeRevOut : nullptr, top);
                }

                msTop4PromoteBest(top);
                eeTop4Out[re] = make_uint4(top.b0, top.b1, top.b2, top.b3);
                doEmit = true;
            }
        } else {
            eeTop4Out[re] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
        }
    }

    msEmitEeTop4(doEmit, origE, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Host helpers
// ============================================================================
template <typename T>
static T* msAllocDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16u, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

template <typename T>
static T* msAllocZeroDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16u, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemset(ptr, 0, bytes) != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

template <typename T>
static T* msUploadDevice(const std::vector<T>& data) {
    T* ptr = msAllocDevice<T>(data.size());
    if (!ptr) return nullptr;
    if (!data.empty()) {
        if (cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            return nullptr;
        }
    }
    return ptr;
}

static int bvh8LevelsFor(uint32_t count) {
    uint32_t cur = std::max<uint32_t>(1u, (count + 7u) / 8u);
    int lvl = 0;
    while (true) {
        ++lvl;
        if (cur == 1u || lvl >= 8) return lvl;
        cur = (cur + 7u) / 8u;
    }
}

static void pushUnique4(uint4& out, int& cnt, uint32_t val) {
    if (cnt >= 4) return;
    if (cnt > 0 && out.x == val) return;
    if (cnt > 1 && out.y == val) return;
    if (cnt > 2 && out.z == val) return;
    switch (cnt) {
        case 0: out.x = val; break;
        case 1: out.y = val; break;
        case 2: out.z = val; break;
        default: out.w = val; break;
    }
    ++cnt;
}

static inline float vec3DistSq(const Vec3f& a, const Vec3f& b) {
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

template <typename PosFn, typename CompFn>
static void appendClusters(
    std::vector<uint2>& spans,
    uint32_t baseOffset,
    uint32_t n,
    float maxDiag,
    PosFn&& posAt,
    CompFn&& compAt
) {
    uint32_t off = 0u;
    const float maxDiagSq = maxDiag * maxDiag;
    while (off < n) {
        const uint32_t comp0 = compAt(off);
        uint32_t cnt = 0u;
        Vec3f cLo{ std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max() };
        Vec3f cHi{ -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max() };
        while (off + cnt < n && cnt < MS_MAX_CLUSTER_VERTS) {
            if (compAt(off + cnt) != comp0) break;
            const Vec3f p = posAt(off + cnt);
            const Vec3f nLo{ std::min(cLo.x, p.x), std::min(cLo.y, p.y), std::min(cLo.z, p.z) };
            const Vec3f nHi{ std::max(cHi.x, p.x), std::max(cHi.y, p.y), std::max(cHi.z, p.z) };
            if (maxDiag > 0.0f && cnt >= 4u && vec3DistSq(nHi, nLo) > maxDiagSq) break;
            cLo = nLo; cHi = nHi;
            ++cnt;
        }
        spans.push_back(make_uint2(baseOffset + off, cnt));
        off += cnt;
    }
}

static inline uint32_t popcount32(uint32_t x) {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
}

static inline uint32_t ctz32(uint32_t x) {
    uint32_t n = 0u;
    while ((x & 1u) == 0u) { x >>= 1u; ++n; }
    return n;
}

static MeshletVertLocalMask packTop2Mask(const std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>>& mMap) {
    std::vector<uint32_t> keys;
    keys.reserve(mMap.size());
    for (const auto& kv : mMap) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    MeshletVertLocalMask res{};
    uint32_t c0 = 0u, c1 = 0u;
    for (uint32_t m : keys) {
        const auto& pr = mMap.at(m);
        const uint32_t inc = pr.first;
        const uint32_t ring = pr.second & ~inc;
        const uint32_t cnt = popcount32(inc | ring);
        if (cnt > c0) {
            res.m1 = res.m0; c1 = c0; res.inc1 = res.inc0; res.ring1 = res.ring0;
            res.m0 = m; c0 = cnt; res.inc0 = inc; res.ring0 = ring;
        } else if (cnt > c1) {
            res.m1 = m; c1 = cnt; res.inc1 = inc; res.ring1 = ring;
        }
    }
    if (mMap.size() <= 2u && res.m0 != MS_INVALID_ID) {
        res.m0 |= MS_LOCAL_BIT;
    }
    return res;
}

} // namespace

struct MeshletParityGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t nGather = nullptr;
    const float* lastPos = nullptr;
    uint32_t* lastVtV = nullptr;
    uint32_t* lastVtF = nullptr;
    uint32_t* lastEe0 = nullptr;
    uint32_t* lastEe1 = nullptr;
    uint32_t* lastCounters = nullptr;
    float lastRadiusSq = 0.0f;
    uint32_t lastMaxVt = 0u;
    uint32_t lastMaxEe = 0u;
};

struct MeshletKnnCuda::Impl {
    MeshletParams params{};
    uint32_t parity = 0u;
    uint32_t stepIdx = 0u;
    cudaStream_t auxStream = nullptr;
    cudaEvent_t evFork = nullptr;
    cudaEvent_t evJoin = nullptr;
    MeshletParityGraph graphs[2]{};
    size_t totalQueryCount = 0u;
    size_t edgeCount = 0u;

    uint32_t* d_reordToOrigV = nullptr;
    uint32_t* d_meshletReordVerts = nullptr;
    uint32_t* d_meshletFaceCount = nullptr;
    uint32_t* d_meshletFacesLocal = nullptr;
    uint4*    d_meshletFaceReordVerts = nullptr;
    uint4*    d_meshletFaceReordEdges = nullptr;
    uint2*    d_clusterSpan = nullptr;
    MeshletDirectNeighbors* d_reordVertAdj8 = nullptr;
    uint4*    d_faceAdj4 = nullptr;
    uint4*    d_reordEdgeInfo = nullptr;
    uint4*    d_reordEdgeAdj4 = nullptr;
    uint4*    d_reordEdgeAdjExtra4 = nullptr;
    uint4*    d_reordEdgeHop4 = nullptr;
    uint4*    d_reordEdgeCrease4 = nullptr;
    MeshletVertLocalMask* d_vertLocalMask = nullptr;
    uint4*    d_virtSampleInfo = nullptr;

    float4*   d_pos4 = nullptr;
    float4*   d_prevPos4 = nullptr;
    MeshletTriBox4* d_triBoxes = nullptr;
    MeshletBox32*   d_meshletBoxes32 = nullptr;
    MeshletBox32*   d_superBoxes = nullptr;
    uint32_t* d_doDiscFlag = nullptr;
    uint4*    d_vtTop4SlotA = nullptr;
    uint4*    d_vtTop4SlotB = nullptr;
    uint4*    d_eeTop4A = nullptr;
    uint4*    d_eeTop4B = nullptr;
    uint4*    d_eeRevA = nullptr;
    uint4*    d_eeRevB = nullptr;

    ~Impl() {
        for (int i = 0; i < 2; ++i) {
            if (graphs[i].exec)  cudaGraphExecDestroy(graphs[i].exec);
            if (graphs[i].graph) cudaGraphDestroy(graphs[i].graph);
        }
        if (evFork)    cudaEventDestroy(evFork);
        if (evJoin)    cudaEventDestroy(evJoin);
        if (auxStream) cudaStreamDestroy(auxStream);
        cudaFree(d_reordToOrigV);
        cudaFree(d_meshletReordVerts);
        cudaFree(d_meshletFaceCount);
        cudaFree(d_meshletFacesLocal);
        cudaFree(d_meshletFaceReordVerts);
        cudaFree(d_meshletFaceReordEdges);
        cudaFree(d_clusterSpan);
        cudaFree(d_reordVertAdj8);
        cudaFree(d_faceAdj4);
        cudaFree(d_reordEdgeInfo);
        cudaFree(d_reordEdgeAdj4);
        cudaFree(d_reordEdgeAdjExtra4);
        cudaFree(d_reordEdgeHop4);
        cudaFree(d_reordEdgeCrease4);
        cudaFree(d_vertLocalMask);
        cudaFree(d_virtSampleInfo);
        cudaFree(d_pos4);
        cudaFree(d_prevPos4);
        cudaFree(d_triBoxes);
        cudaFree(d_meshletBoxes32);
        cudaFree(d_superBoxes);
        cudaFree(d_doDiscFlag);
        cudaFree(d_vtTop4SlotA);
        cudaFree(d_vtTop4SlotB);
        cudaFree(d_eeTop4A);
        cudaFree(d_eeTop4B);
        cudaFree(d_eeRevA);
        cudaFree(d_eeRevB);
    }

    void launchDag(
        bool highRecall, uint32_t p, MeshletParams u, const float* d_pos,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1, uint32_t* d_counters,
        cudaStream_t stream
    ) {
        const uint4* vtIn     = (p == 0u) ? d_vtTop4SlotA : d_vtTop4SlotB;
        uint4*       vtOut    = (p == 0u) ? d_vtTop4SlotB : d_vtTop4SlotA;
        const uint4* eeIn     = (p == 0u) ? d_eeTop4A     : d_eeTop4B;
        uint4*       eeOut    = (p == 0u) ? d_eeTop4B     : d_eeTop4A;
        uint4*       eeRevIn  = (p == 0u) ? d_eeRevA      : d_eeRevB;
        uint32_t*    eeRevOut = reinterpret_cast<uint32_t*>((p == 0u) ? d_eeRevB : d_eeRevA);

        const uint32_t vTg       = std::max<uint32_t>(1u, (u.totalQueryCount + 255u) / 256u);
        const uint32_t leafTg    = std::max<uint32_t>(1u, (u.meshletCount + 31u) / 32u);
        const uint32_t vtTg      = std::max<uint32_t>(1u, (u.queryClusterCount + MS_VT_SG_PER_TG - 1u) / MS_VT_SG_PER_TG);
        const uint32_t reuseVtTg = std::max<uint32_t>(1u, (u.totalQueryCount + MS_REUSE_VT_TG_SIZE - 1u) / MS_REUSE_VT_TG_SIZE);
        const uint32_t eeTg      = std::max<uint32_t>(1u, (u.edgeCount + MS_EE_TG_SIZE - 1u) / MS_EE_TG_SIZE);

        ms_gather_pos_cfl_kernel<<<vTg, 256, 0, stream>>>(
            u, d_pos, d_reordToOrigV, d_pos4, d_prevPos4,
            d_doDiscFlag, d_counters, d_virtSampleInfo
        );
        cudaEventRecord(evFork, stream);
        cudaStreamWaitEvent(auxStream, evFork, 0);

        ms_build_boxes_kernel<<<leafTg, 256, 0, stream>>>(
            u, d_meshletReordVerts, d_pos4, d_superBoxes, d_meshletFaceCount,
            d_meshletFacesLocal, d_triBoxes, d_meshletBoxes32, d_doDiscFlag
        );
        ms_query_vt_kernel<<<vtTg, MS_VT_SG_PER_TG * 32u, 0, stream>>>(
            u, d_pos4, d_clusterSpan, d_reordToOrigV, d_reordVertAdj8, vtIn,
            d_counters, d_vtV, d_vtF, d_triBoxes, d_meshletFaceReordVerts, d_vertLocalMask,
            d_meshletBoxes32, d_superBoxes, vtOut, d_prevPos4, d_faceAdj4,
            d_doDiscFlag, d_virtSampleInfo
        );
        if (highRecall) {
            ms_query_ee_kernel<true><<<eeTg, MS_EE_TG_SIZE, 0, stream>>>(
                u, d_pos4, d_reordEdgeInfo, vtOut, d_meshletFaceReordEdges, d_reordVertAdj8,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdjExtra4, d_doDiscFlag,
                d_reordEdgeHop4, d_reordEdgeCrease4
            );
        } else {
            ms_query_ee_kernel<false><<<eeTg, MS_EE_TG_SIZE, 0, stream>>>(
                u, d_pos4, d_reordEdgeInfo, vtOut, d_meshletFaceReordEdges, d_reordVertAdj8,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdj4, d_doDiscFlag,
                d_reordEdgeHop4, d_reordEdgeHop4
            );
        }

        ms_reuse_vt_kernel<<<reuseVtTg, MS_REUSE_VT_TG_SIZE, 0, auxStream>>>(
            u, d_pos4, d_reordToOrigV, d_reordVertAdj8, vtIn, vtOut,
            d_meshletFaceReordVerts, d_faceAdj4, d_counters, d_vtV, d_vtF,
            d_doDiscFlag, d_virtSampleInfo
        );
        if (highRecall) {
            ms_reuse_ee_kernel<true><<<eeTg, MS_EE_TG_SIZE, 0, auxStream>>>(
                u, d_pos4, d_reordEdgeInfo, vtOut, d_meshletFaceReordEdges, d_reordVertAdj8,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdjExtra4, d_doDiscFlag
            );
        } else {
            ms_reuse_ee_kernel<false><<<eeTg, MS_EE_TG_SIZE, 0, auxStream>>>(
                u, d_pos4, d_reordEdgeInfo, vtOut, d_meshletFaceReordEdges, d_reordVertAdj8,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdj4, d_doDiscFlag
            );
        }
        cudaEventRecord(evJoin, auxStream);
        cudaStreamWaitEvent(stream, evJoin, 0);
    }

    cudaError_t ensureParityGraph(
        bool highRecall, uint32_t p, MeshletParams u, const float* d_pos,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1, uint32_t* d_counters
    ) {
        MeshletParityGraph& pg = graphs[p];
        const bool sameMeta = (pg.exec != nullptr &&
                               pg.lastVtV == d_vtV && pg.lastVtF == d_vtF &&
                               pg.lastEe0 == d_ee0 && pg.lastEe1 == d_ee1 &&
                               pg.lastCounters == d_counters &&
                               pg.lastRadiusSq == u.queryRadiusSq &&
                               pg.lastMaxVt == u.maxVtPairs && pg.lastMaxEe == u.maxEePairs);
        if (sameMeta && pg.lastPos == d_pos) return cudaSuccess;

        if (sameMeta && pg.nGather) {
            const uint32_t vTg = std::max<uint32_t>(1u, (u.totalQueryCount + 255u) / 256u);
            void* gArgs[] = {
                &u, &d_pos, &d_reordToOrigV, &d_pos4, &d_prevPos4,
                &d_doDiscFlag, &d_counters, &d_virtSampleInfo
            };
            cudaKernelNodeParams kp{};
            kp.func = reinterpret_cast<void*>(ms_gather_pos_cfl_kernel);
            kp.gridDim = dim3(vTg);
            kp.blockDim = dim3(256u);
            kp.kernelParams = gArgs;
            cudaError_t err = cudaGraphExecKernelNodeSetParams(pg.exec, pg.nGather, &kp);
            if (err != cudaSuccess) return err;
            pg.lastPos = d_pos;
            return cudaSuccess;
        }

        if (pg.exec)  { cudaGraphExecDestroy(pg.exec); pg.exec = nullptr; }
        if (pg.graph) { cudaGraphDestroy(pg.graph);    pg.graph = nullptr; }
        pg.nGather = nullptr;

        cudaStream_t capStream = nullptr;
        cudaError_t err = cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking);
        if (err != cudaSuccess) return err;
        err = cudaStreamBeginCapture(capStream, cudaStreamCaptureModeThreadLocal);
        if (err == cudaSuccess) {
            launchDag(highRecall, p, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, capStream);
            err = cudaStreamEndCapture(capStream, &pg.graph);
        }
        cudaStreamDestroy(capStream);
        if (err != cudaSuccess) return err;

        size_t numNodes = 0;
        if (cudaGraphGetNodes(pg.graph, nullptr, &numNodes) == cudaSuccess && numNodes > 0 && numNodes <= 16) {
            cudaGraphNode_t nodes[16];
            if (cudaGraphGetNodes(pg.graph, nodes, &numNodes) == cudaSuccess) {
                for (size_t i = 0; i < numNodes; ++i) {
                    cudaGraphNodeType type{};
                    cudaKernelNodeParams kp{};
                    if (cudaGraphNodeGetType(nodes[i], &type) == cudaSuccess && type == cudaGraphNodeTypeKernel &&
                        cudaGraphKernelNodeGetParams(nodes[i], &kp) == cudaSuccess &&
                        kp.func == reinterpret_cast<void*>(ms_gather_pos_cfl_kernel)) {
                        pg.nGather = nodes[i];
                        break;
                    }
                }
            }
        }
#if CUDART_VERSION >= 12000
        err = cudaGraphInstantiate(&pg.exec, pg.graph, 0);
#else
        err = cudaGraphInstantiate(&pg.exec, pg.graph, nullptr, nullptr, 0);
#endif
        if (err != cudaSuccess) {
            cudaGraphDestroy(pg.graph);
            pg.graph = nullptr;
            pg.nGather = nullptr;
            return err;
        }

        pg.lastPos = d_pos;
        pg.lastVtV = d_vtV;
        pg.lastVtF = d_vtF;
        pg.lastEe0 = d_ee0;
        pg.lastEe1 = d_ee1;
        pg.lastCounters = d_counters;
        pg.lastRadiusSq = u.queryRadiusSq;
        pg.lastMaxVt = u.maxVtPairs;
        pg.lastMaxEe = u.maxEePairs;
        return cudaSuccess;
    }
};

MeshletKnnCuda::MeshletKnnCuda(
    const CollisionMesh& mesh,
    float queryRadius,
    bool highRecall,
    cudaStream_t initStream
) : builtRadius(queryRadius), lastRadius(queryRadius), builtHighRecall(highRecall), impl(new Impl()) {
    const uint32_t v = mesh.vertexCount;
    const uint32_t f = mesh.faceCount;
    const uint32_t e = mesh.edgeCount;
    impl->edgeCount = e;
    const float maxClusterDiag = MS_CLUSTER_DIAG_MULT * queryRadius;

    // 1) Rest positions, face centroids/components, and incidence
    std::vector<Vec3f> restP(v);
    for (uint32_t i = 0; i < v; ++i) {
        restP[i] = { mesh.restPositions[i * 3u], mesh.restPositions[i * 3u + 1u], mesh.restPositions[i * 3u + 2u] };
    }
    std::vector<Vec3f> faceCent(f);
    std::vector<uint32_t> faceComp(f);
    std::vector<std::vector<uint32_t>> vertFaces(v);
    std::vector<std::vector<uint32_t>> edgeOrigFaces(e);
    for (uint32_t fi = 0; fi < f; ++fi) {
        const uint32_t a = mesh.faces[fi * 3u], b = mesh.faces[fi * 3u + 1u], c = mesh.faces[fi * 3u + 2u];
        faceCent[fi] = {
            (restP[a].x + restP[b].x + restP[c].x) * (1.0f / 3.0f),
            (restP[a].y + restP[b].y + restP[c].y) * (1.0f / 3.0f),
            (restP[a].z + restP[b].z + restP[c].z) * (1.0f / 3.0f)
        };
        faceComp[fi] = mesh.compIds[a];
        vertFaces[a].push_back(fi);
        if (b != a) vertFaces[b].push_back(fi);
        if (c != a && c != b) vertFaces[c].push_back(fi);
        for (uint32_t k = 0; k < 3u; ++k) {
            const uint32_t eid = mesh.faceEdges[fi * 3u + k];
            if (eid != MS_INVALID_ID && eid < e) edgeOrigFaces[eid].push_back(fi);
        }
    }
    std::vector<std::vector<uint32_t>> faceEdgeNbrs(f);
    for (const auto& fs : edgeOrigFaces) {
        if (fs.size() < 2u) continue;
        for (size_t i = 0; i < fs.size(); ++i) {
            for (size_t j = i + 1; j < fs.size(); ++j) {
                faceEdgeNbrs[fs[i]].push_back(fs[j]);
                faceEdgeNbrs[fs[j]].push_back(fs[i]);
            }
        }
    }

    // 2) Greedy component-aware meshlet growth (<= 32 faces, <= 32 vertices)
    const auto faceSeedOrder = CollisionMesh::buildBvh8Order(faceCent, faceComp, bvh8LevelsFor(f));
    struct RawMeshlet {
        std::vector<uint32_t> verts;
        std::vector<uint32_t> faces;
        std::vector<uint32_t> localFaces;
        Vec3f centroid;
        uint32_t comp;
    };
    std::vector<RawMeshlet> rawMeshlets;
    rawMeshlets.reserve((f + MS_MAX_FACES_PER_MESHLET - 1u) / MS_MAX_FACES_PER_MESHLET + 16u);
    std::vector<uint8_t> faceDone(f, 0u);
    std::vector<int32_t> vertStamp(v, -1);
    std::vector<uint8_t> vertLocal(v, 0u);
    std::vector<int32_t> candStamp(f, -1);
    std::vector<int> faceUnassignedDeg(f);
    for (uint32_t fi = 0; fi < f; ++fi) faceUnassignedDeg[fi] = static_cast<int>(faceEdgeNbrs[fi].size());
    std::vector<uint32_t> cands; cands.reserve(128);
    std::vector<uint32_t> nextSeeds; nextSeeds.reserve(64);

    const float invAvgEdge2 = 1.0f / std::max(mesh.avgEdgeLen * mesh.avgEdgeLen, 1e-8f);
    uint32_t seedCursor = 0u;
    int32_t meshletId = 0;

    auto addFace = [&](uint32_t fi, int32_t stamp, std::vector<uint32_t>& mVerts,
                       std::vector<uint32_t>& mFaces, std::vector<uint32_t>& mLocal, Vec3f& centSum) {
        faceDone[fi] = 1u;
        for (uint32_t nf : faceEdgeNbrs[fi]) faceUnassignedDeg[nf] -= 1;
        auto localVert = [&](uint32_t vi) -> uint32_t {
            if (vertStamp[vi] != stamp) {
                vertStamp[vi] = stamp;
                vertLocal[vi] = static_cast<uint8_t>(mVerts.size());
                mVerts.push_back(vi);
            }
            return static_cast<uint32_t>(vertLocal[vi]);
        };
        const uint32_t l0 = localVert(mesh.faces[fi * 3u]);
        const uint32_t l1 = localVert(mesh.faces[fi * 3u + 1u]);
        const uint32_t l2 = localVert(mesh.faces[fi * 3u + 2u]);
        mFaces.push_back(fi);
        mLocal.push_back(l0 | (l1 << 8u) | (l2 << 16u));
        centSum.x += faceCent[fi].x; centSum.y += faceCent[fi].y; centSum.z += faceCent[fi].z;
        for (uint32_t nf : faceEdgeNbrs[fi]) {
            if (!faceDone[nf] && candStamp[nf] != stamp) {
                candStamp[nf] = stamp;
                cands.push_back(nf);
            }
        }
    };

    auto pickBestCandidate = [&](uint32_t comp, int32_t stamp, size_t mVertCount, const Vec3f& curCent,
                                 float addW, float distW, float degW) -> int {
        int bestIdx = -1;
        float bestScore = std::numeric_limits<float>::max();
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const uint32_t cf = cands[ci];
            if (faceDone[cf] || faceComp[cf] != comp) continue;
            const uint32_t va = mesh.faces[cf * 3u], vb = mesh.faces[cf * 3u + 1u], vc = mesh.faces[cf * 3u + 2u];
            size_t added = 0u;
            if (vertStamp[va] != stamp) ++added;
            if (vertStamp[vb] != stamp && vb != va) ++added;
            if (vertStamp[vc] != stamp && vc != va && vc != vb) ++added;
            if (mVertCount + added > MS_MAX_VERTS_PER_MESHLET) continue;
            const float d2 = vec3DistSq(faceCent[cf], curCent) * invAvgEdge2;
            const float score = static_cast<float>(added) * addW + d2 * distW + static_cast<float>(faceUnassignedDeg[cf]) * degW;
            if (score < bestScore) { bestScore = score; bestIdx = static_cast<int>(ci); }
        }
        return bestIdx;
    };

    while (true) {
        int seed = -1, bestDeg = std::numeric_limits<int>::max(), bestSeedIdx = -1;
        for (size_t i = 0; i < nextSeeds.size(); ++i) {
            const uint32_t s = nextSeeds[i];
            if (!faceDone[s] && faceUnassignedDeg[s] < bestDeg) {
                bestDeg = faceUnassignedDeg[s];
                seed = static_cast<int>(s);
                bestSeedIdx = static_cast<int>(i);
            }
        }
        if (bestSeedIdx >= 0) {
            nextSeeds[bestSeedIdx] = nextSeeds.back();
            nextSeeds.pop_back();
        } else {
            while (seedCursor < f) {
                const uint32_t cand = faceSeedOrder[seedCursor++];
                if (!faceDone[cand]) { seed = static_cast<int>(cand); break; }
            }
        }
        if (seed < 0) break;

        const int32_t stamp = meshletId++;
        const uint32_t comp = faceComp[seed];
        RawMeshlet rm{};
        rm.verts.reserve(MS_MAX_VERTS_PER_MESHLET);
        rm.faces.reserve(MS_MAX_FACES_PER_MESHLET);
        rm.localFaces.reserve(MS_MAX_FACES_PER_MESHLET);
        Vec3f centSum{0.0f, 0.0f, 0.0f};
        cands.clear();

        addFace(static_cast<uint32_t>(seed), stamp, rm.verts, rm.faces, rm.localFaces, centSum);
        while (rm.faces.size() < MS_MAX_FACES_PER_MESHLET) {
            const float invN = 1.0f / static_cast<float>(rm.faces.size());
            const Vec3f curCent{ centSum.x * invN, centSum.y * invN, centSum.z * invN };
            int bestIdx = pickBestCandidate(comp, stamp, rm.verts.size(), curCent, 3.0f, 0.25f, 0.15f);
            if (bestIdx < 0) {
                for (uint32_t mv : rm.verts) {
                    for (uint32_t cf : vertFaces[mv]) {
                        if (!faceDone[cf] && candStamp[cf] != stamp && faceComp[cf] == comp) {
                            candStamp[cf] = stamp;
                            cands.push_back(cf);
                        }
                    }
                }
                bestIdx = pickBestCandidate(comp, stamp, rm.verts.size(), curCent, 1.5f, 0.35f, 0.0f);
            }
            if (bestIdx < 0) break;
            const uint32_t chosen = cands[bestIdx];
            cands[bestIdx] = cands.back();
            cands.pop_back();
            addFace(chosen, stamp, rm.verts, rm.faces, rm.localFaces, centSum);
        }
        nextSeeds.clear();
        for (uint32_t cf : cands) { if (!faceDone[cf]) nextSeeds.push_back(cf); }
        const float invN = 1.0f / static_cast<float>(rm.faces.size());
        rm.centroid = { centSum.x * invN, centSum.y * invN, centSum.z * invN };
        rm.comp = comp;
        rawMeshlets.push_back(std::move(rm));
    }

    const uint32_t mCount = static_cast<uint32_t>(rawMeshlets.size());
    std::vector<Vec3f> mCents(mCount);
    std::vector<uint32_t> mComps(mCount);
    for (uint32_t i = 0; i < mCount; ++i) { mCents[i] = rawMeshlets[i].centroid; mComps[i] = rawMeshlets[i].comp; }
    const auto mOrder = CollisionMesh::buildBvh8Order(mCents, mComps, bvh8LevelsFor(mCount));

    // 3) Reorder vertices per component into extent-capped clusters
    uint32_t maxComp = 0u;
    for (uint32_t ci : mesh.compIds) maxComp = std::max(maxComp, ci);
    std::vector<std::vector<uint32_t>> compVerts(maxComp + 1u);
    for (uint32_t vi = 0; vi < v; ++vi) compVerts[mesh.compIds[vi]].push_back(vi);

    std::vector<uint32_t> reordToOrigV; reordToOrigV.reserve(v);
    std::vector<uint32_t> origToReordV(v, MS_INVALID_ID);
    std::vector<uint2> clusterSpans;

    for (const auto& list : compVerts) {
        if (list.empty()) continue;
        const uint32_t n = static_cast<uint32_t>(list.size());
        std::vector<Vec3f> pts(n);
        std::vector<uint32_t> zComp(n, 0u);
        for (uint32_t i = 0; i < n; ++i) pts[i] = restP[list[i]];
        const auto localOrder = CollisionMesh::buildBvh8Order(pts, zComp, bvh8LevelsFor(n));
        const uint32_t baseStart = static_cast<uint32_t>(reordToOrigV.size());
        for (uint32_t idx : localOrder) {
            const uint32_t ov = list[idx];
            origToReordV[ov] = static_cast<uint32_t>(reordToOrigV.size());
            reordToOrigV.push_back(ov);
        }
        appendClusters(clusterSpans, baseStart, n, maxClusterDiag,
                       [&](uint32_t k) { return restP[reordToOrigV[baseStart + k]]; },
                       [](uint32_t) { return 0u; });
    }

    std::vector<MeshletDirectNeighbors> reordVertAdj8(std::max<uint32_t>(1u, v), {
        make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID),
        make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID)
    });
    for (uint32_t rv = 0; rv < v; ++rv) {
        const uint32_t ov = reordToOrigV[rv];
        uint32_t arr[8];
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t nb = mesh.vertAdj8[ov * 8u + k];
            arr[k] = (nb != MS_INVALID_ID) ? origToReordV[nb] : MS_INVALID_ID;
        }
        reordVertAdj8[rv].first  = make_uint4(arr[0], arr[1], arr[2], arr[3]);
        reordVertAdj8[rv].second = make_uint4(arr[4], arr[5], arr[6], arr[7]);
    }

    // 4) Reorder edges spatially + identify long edges (> 2r)
    std::vector<std::pair<uint64_t, uint32_t>> edgeSortKeys;
    edgeSortKeys.reserve(e);
    for (uint32_t oe = 0; oe < e; ++oe) {
        const uint32_t r0 = origToReordV[mesh.edges[oe * 2u]];
        const uint32_t r1 = origToReordV[mesh.edges[oe * 2u + 1u]];
        edgeSortKeys.push_back({ (static_cast<uint64_t>(std::min(r0, r1)) << 32) | static_cast<uint64_t>(std::max(r0, r1)), oe });
    }
    std::sort(edgeSortKeys.begin(), edgeSortKeys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<uint32_t> origToReordE(e, MS_INVALID_ID);
    std::vector<uint4> reordEdgeInfo(std::max<uint32_t>(1u, e), make_uint4(0u, 0u, 0u, 0u));
    const float vThreshLen = MS_VIRT_THRESH_MULT * queryRadius;
    const float vSpaceLen = MS_VIRT_SPACE_MULT * queryRadius;

    struct LongEdgeRec {
        uint32_t re, rv0, rv1, count, comp;
        Vec3f midpoint, p0, p1;
    };
    std::vector<LongEdgeRec> longRecs;
    for (uint32_t re = 0; re < e; ++re) {
        const uint32_t origE = edgeSortKeys[re].second;
        origToReordE[origE] = re;
        const uint32_t ov0 = mesh.edges[origE * 2u], ov1 = mesh.edges[origE * 2u + 1u];
        const uint32_t rv0 = origToReordV[ov0], rv1 = origToReordV[ov1];
        reordEdgeInfo[re] = make_uint4(rv0, rv1, origE, 0u);
        const Vec3f& p0 = restP[ov0];
        const Vec3f& p1 = restP[ov1];
        const float len = std::sqrt(vec3DistSq(p0, p1));
        if (len > vThreshLen) {
            const uint32_t k = std::min<uint32_t>(32u, std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(len / vSpaceLen)) - 1u));
            longRecs.push_back({ re, rv0, rv1, k, mesh.compIds[ov0],
                                 { (p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f, (p0.z + p1.z) * 0.5f }, p0, p1 });
        }
    }

    // 5) Reordered edge-wing adjacency (high-recall mode also fills cold SoA second 4-entry array)
    std::vector<uint4> reordEdgeAdj4(std::max<uint32_t>(1u, e), make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    std::vector<uint4> reordEdgeAdjExtra4;
    if (highRecall) reordEdgeAdjExtra4.assign(std::max<uint32_t>(1u, e), make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    for (uint32_t re = 0; re < e; ++re) {
        const uint32_t origE = reordEdgeInfo[re].z;
        uint32_t arr[8] = { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID,
                            MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID };
        int cnt = 0;
        const int cap = highRecall ? 8 : 4;
        auto pushUnique = [&](uint32_t val) {
            if (cnt >= cap || val == re) return;
            for (int j = 0; j < cnt; ++j) if (arr[j] == val) return;
            arr[cnt++] = val;
        };
        for (uint32_t origF : edgeOrigFaces[origE]) {
            for (uint32_t k = 0; k < 3u; ++k) {
                const uint32_t fe = mesh.faceEdges[origF * 3u + k];
                if (fe != MS_INVALID_ID && fe < e && fe != origE) pushUnique(origToReordE[fe]);
            }
        }
        if (cnt < cap) {
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t ne = mesh.edgeAdj8[origE * 8u + k];
                if (ne == MS_INVALID_ID || ne >= e) break;
                pushUnique(origToReordE[ne]);
                if (cnt >= cap) break;
            }
        }
        reordEdgeAdj4[re] = make_uint4(arr[0], arr[1], arr[2], arr[3]);
        if (highRecall) reordEdgeAdjExtra4[re] = make_uint4(arr[4], arr[5], arr[6], arr[7]);
    }

    // 6) Virtual interior query samples on long edges
    std::vector<uint4> virtSampleInfo;
    if (!longRecs.empty()) {
        std::vector<Vec3f> lCents(longRecs.size());
        std::vector<uint32_t> lComps(longRecs.size());
        for (size_t i = 0; i < longRecs.size(); ++i) { lCents[i] = longRecs[i].midpoint; lComps[i] = longRecs[i].comp; }
        const auto lOrder = CollisionMesh::buildBvh8Order(lCents, lComps, bvh8LevelsFor(static_cast<uint32_t>(longRecs.size())));
        std::vector<Vec3f> virtRestPos;
        std::vector<uint32_t> virtComp;
        std::vector<uint32_t> virtParentRe;

        for (uint32_t ordIdx : lOrder) {
            const auto& rec = longRecs[ordIdx];
            const uint32_t virtOff = static_cast<uint32_t>(virtSampleInfo.size());
            reordEdgeInfo[rec.re].w = (virtOff << 8u) | rec.count;
            for (uint32_t j = 1u; j <= rec.count; ++j) {
                const float t = static_cast<float>(j) / static_cast<float>(rec.count + 1u);
                uint32_t tBits = 0u;
                std::memcpy(&tBits, &t, sizeof(uint32_t));
                virtSampleInfo.push_back(make_uint4(rec.rv0, rec.rv1, tBits, MS_INVALID_ID));
                virtRestPos.push_back({
                    rec.p0.x + (rec.p1.x - rec.p0.x) * t,
                    rec.p0.y + (rec.p1.y - rec.p0.y) * t,
                    rec.p0.z + (rec.p1.z - rec.p0.z) * t
                });
                virtComp.push_back(rec.comp);
                virtParentRe.push_back(rec.re);
            }
        }
        for (size_t vi = 0; vi < virtSampleInfo.size(); ++vi) {
            const uint4 adj = reordEdgeAdj4[virtParentRe[vi]];
            const uint32_t adjArr[4] = { adj.x, adj.y, adj.z, adj.w };
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t we = adjArr[k];
                if (we == MS_INVALID_ID || we >= e) continue;
                const uint32_t wSpan = reordEdgeInfo[we].w, wCnt = wSpan & 0xFFu;
                if (wCnt > 0u) {
                    virtSampleInfo[vi].w = v + (wSpan >> 8u) + (wCnt >> 1u);
                    break;
                }
            }
        }
        appendClusters(clusterSpans, v, static_cast<uint32_t>(virtSampleInfo.size()), maxClusterDiag,
                       [&](uint32_t k) { return virtRestPos[k]; },
                       [&](uint32_t k) { return virtComp[k]; });
    }

    const uint32_t vVirt = static_cast<uint32_t>(virtSampleInfo.size());
    const uint32_t totalQ = v + vVirt;
    impl->totalQueryCount = totalQ;

    // 7) Pack meshlets at stride 32 + build edge-adjacent face slots
    const uint32_t slotCount = std::max<uint32_t>(1u, mCount) * 32u;
    std::vector<uint32_t> meshletReordVerts(slotCount, 0u);
    std::vector<uint32_t> meshletFaceCount(std::max<uint32_t>(1u, mCount), 0u);
    std::vector<uint32_t> meshletFacesLocal(slotCount, 0u);
    std::vector<uint4> meshletFaceReordVerts(slotCount, make_uint4(0u, 0u, 0u, MS_INVALID_ID));
    std::vector<uint4> meshletFaceReordEdges(slotCount, make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u));
    std::vector<uint32_t> origToSlot(f, MS_INVALID_ID);

    for (uint32_t m = 0; m < mCount; ++m) {
        const auto& rm = rawMeshlets[mOrder[m]];
        meshletFaceCount[m] = static_cast<uint32_t>(rm.faces.size());
        const uint32_t base = m * 32u;
        const uint32_t padRv = rm.verts.empty() ? 0u : origToReordV[rm.verts[0]];
        for (uint32_t i = 0; i < 32u; ++i) {
            meshletReordVerts[base + i] = (i < rm.verts.size()) ? origToReordV[rm.verts[i]] : padRv;
        }
        for (size_t fi = 0; fi < rm.faces.size(); ++fi) {
            const uint32_t slot = base + static_cast<uint32_t>(fi);
            const uint32_t origF = rm.faces[fi];
            const uint32_t packed = rm.localFaces[fi];
            origToSlot[origF] = slot;
            meshletFacesLocal[slot] = packed;
            meshletFaceReordVerts[slot] = make_uint4(
                origToReordV[rm.verts[packed & 31u]],
                origToReordV[rm.verts[(packed >> 8u) & 31u]],
                origToReordV[rm.verts[(packed >> 16u) & 31u]],
                origF
            );
            uint32_t feArr[3] = { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID };
            uint32_t maxOrig = 0u;
            for (uint32_t k = 0; k < 3u; ++k) {
                const uint32_t oe = mesh.faceEdges[origF * 3u + k];
                if (oe != MS_INVALID_ID && oe < e) {
                    feArr[k] = origToReordE[oe];
                    if (oe > maxOrig) maxOrig = oe;
                }
            }
            meshletFaceReordEdges[slot] = make_uint4(feArr[0], feArr[1], feArr[2], maxOrig);
        }
    }

    std::vector<uint4> faceAdj4(slotCount, make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    for (uint32_t m = 0; m < mCount; ++m) {
        for (uint32_t fi = 0; fi < meshletFaceCount[m]; ++fi) {
            const uint32_t slot = m * 32u + fi;
            const uint32_t origF = meshletFaceReordVerts[slot].w;
            uint4 out = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            int cnt = 0;
            for (uint32_t k = 0; k < 3u; ++k) {
                const uint32_t oe = mesh.faceEdges[origF * 3u + k];
                if (oe == MS_INVALID_ID || oe >= e) continue;
                for (uint32_t nf : edgeOrigFaces[oe]) {
                    if (nf == origF) continue;
                    const uint32_t nSlot = origToSlot[nf];
                    if (nSlot != MS_INVALID_ID) pushUnique4(out, cnt, nSlot);
                }
            }
            if (cnt < 4) {
                const int directCnt = cnt;
                const uint32_t dSlots[4] = { out.x, out.y, out.z, out.w };
                for (int d = 0; d < directCnt && cnt < 4; ++d) {
                    const uint32_t dOrigF = meshletFaceReordVerts[dSlots[d]].w;
                    for (uint32_t nf2 : faceEdgeNbrs[dOrigF]) {
                        if (nf2 == origF) continue;
                        const uint32_t nSlot = origToSlot[nf2];
                        if (nSlot != MS_INVALID_ID) {
                            pushUnique4(out, cnt, nSlot);
                            if (cnt >= 4) break;
                        }
                    }
                }
            }
            faceAdj4[slot] = out;
        }
    }

    // 8) Topological 2-ring non-1-ring edges (& 1-ring opposite-crease edges in high-recall mode)
    std::vector<std::vector<uint32_t>> origVertEdges(v);
    for (uint32_t oe = 0; oe < e; ++oe) {
        origVertEdges[mesh.edges[oe * 2u]].push_back(oe);
        origVertEdges[mesh.edges[oe * 2u + 1u]].push_back(oe);
    }
    std::vector<uint4> reordEdgeHop4(std::max<uint32_t>(1u, e), make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    std::vector<uint4> reordEdgeCrease4;
    if (highRecall) reordEdgeCrease4.assign(std::max<uint32_t>(1u, e), make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    std::vector<int32_t> vMark1(v, -1), vMark2(v, -1);
    std::vector<uint32_t> ring1, ring2;
    ring1.reserve(20); ring2.reserve(48);
    std::vector<std::pair<float, uint32_t>> creaseCands;
    creaseCands.reserve(12);

    for (uint32_t re = 0; re < e; ++re) {
        const uint32_t origE = reordEdgeInfo[re].z;
        const int32_t stamp = static_cast<int32_t>(re);
        const uint32_t a = mesh.edges[origE * 2u], b = mesh.edges[origE * 2u + 1u];
        ring1.clear(); ring2.clear();
        vMark1[a] = stamp; ring1.push_back(a);
        if (b != a) { vMark1[b] = stamp; ring1.push_back(b); }
        const uint32_t ends[2] = { a, b };
        for (uint32_t u : ends) {
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t nb = mesh.vertAdj8[u * 8u + k];
                if (nb == MS_INVALID_ID) break;
                if (vMark1[nb] != stamp) { vMark1[nb] = stamp; ring1.push_back(nb); }
            }
        }
        if (highRecall) {
            const Vec3f eMid{ (restP[a].x + restP[b].x) * 0.5f, (restP[a].y + restP[b].y) * 0.5f, (restP[a].z + restP[b].z) * 0.5f };
            creaseCands.clear();
            for (uint32_t r1v : ring1) {
                if (r1v == a || r1v == b) continue;
                for (uint32_t candOrigE : origVertEdges[r1v]) {
                    if (candOrigE <= origE) continue;
                    const uint32_t ea = mesh.edges[candOrigE * 2u], eb = mesh.edges[candOrigE * 2u + 1u];
                    if (ea == a || ea == b || eb == a || eb == b) continue;
                    if (vMark1[ea] == stamp && vMark1[eb] == stamp) {
                        const uint32_t reC = origToReordE[candOrigE];
                        bool seen = false;
                        for (const auto& item : creaseCands) if (item.second == reC) { seen = true; break; }
                        if (!seen) {
                            const Vec3f cMid{ (restP[ea].x + restP[eb].x) * 0.5f, (restP[ea].y + restP[eb].y) * 0.5f, (restP[ea].z + restP[eb].z) * 0.5f };
                            creaseCands.push_back({ vec3DistSq(cMid, eMid), reC });
                        }
                    }
                }
            }
            std::sort(creaseCands.begin(), creaseCands.end(), [](const auto& lhs, const auto& rhs) {
                return lhs.first != rhs.first ? lhs.first < rhs.first : lhs.second < rhs.second;
            });
            uint4 crease = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            int cCnt = 0;
            for (const auto& item : creaseCands) {
                pushUnique4(crease, cCnt, item.second);
                if (cCnt == 4) break;
            }
            reordEdgeCrease4[re] = crease;
        }
        for (uint32_t r1v : ring1) {
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t r2v = mesh.vertAdj8[r1v * 8u + k];
                if (r2v == MS_INVALID_ID) break;
                if (vMark1[r2v] != stamp && vMark2[r2v] != stamp) { vMark2[r2v] = stamp; ring2.push_back(r2v); }
            }
        }
        uint4 hop = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
        int hCnt = 0;
        auto scanRing2 = [&](bool bothInRing2) {
            for (uint32_t r2i : ring2) {
                for (uint32_t candOrigE : origVertEdges[r2i]) {
                    if (candOrigE <= origE) continue;
                    const uint32_t ea = mesh.edges[candOrigE * 2u], eb = mesh.edges[candOrigE * 2u + 1u];
                    if (bothInRing2 ? (vMark2[ea] != stamp || vMark2[eb] != stamp)
                                    : (vMark1[ea] == stamp || vMark1[eb] == stamp)) continue;
                    pushUnique4(hop, hCnt, origToReordE[candOrigE]);
                    if (hCnt == 4) return;
                }
            }
        };
        scanRing2(true);
        if (hCnt < 4) scanRing2(false);
        reordEdgeHop4[re] = hop;
    }

    // 9) Top-2 local meshlets per query point with exact incident & 1-ring masks
    std::vector<MeshletVertLocalMask> vertLocalMask(std::max<uint32_t>(1u, totalQ));
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> rvIncidentFaces(v);
    for (uint32_t m = 0; m < mCount; ++m) {
        for (uint32_t fi = 0; fi < meshletFaceCount[m]; ++fi) {
            const uint4 fv = meshletFaceReordVerts[m * 32u + fi];
            const uint32_t bit = 1u << fi;
            rvIncidentFaces[fv.x].push_back({ m, bit });
            if (fv.y != fv.x) rvIncidentFaces[fv.y].push_back({ m, bit });
            if (fv.z != fv.x && fv.z != fv.y) rvIncidentFaces[fv.z].push_back({ m, bit });
        }
    }
    for (uint32_t rv = 0; rv < v; ++rv) {
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> mMap;
        for (const auto& pr : rvIncidentFaces[rv]) mMap[pr.first].first |= pr.second;
        const uint32_t adjArr[8] = {
            reordVertAdj8[rv].first.x, reordVertAdj8[rv].first.y, reordVertAdj8[rv].first.z, reordVertAdj8[rv].first.w,
            reordVertAdj8[rv].second.x, reordVertAdj8[rv].second.y, reordVertAdj8[rv].second.z, reordVertAdj8[rv].second.w
        };
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t nb = adjArr[k];
            if (nb == MS_INVALID_ID || nb >= v) break;
            for (const auto& pr : rvIncidentFaces[nb]) mMap[pr.first].second |= pr.second;
        }
        vertLocalMask[rv] = packTop2Mask(mMap);
    }
    if (vVirt > 0u) {
        std::vector<int32_t> r1Mark(v, -1);
        std::vector<uint32_t> r1List; r1List.reserve(16);
        for (uint32_t vi = 0; vi < vVirt; ++vi) {
            const uint4 vs = virtSampleInfo[vi];
            const uint32_t u0 = vs.x, u1 = vs.y;
            const int32_t stamp = static_cast<int32_t>(vi);
            r1List.clear();
            const uint32_t ends[2] = { u0, u1 };
            for (uint32_t u : ends) {
                const uint32_t adjArr[8] = {
                    reordVertAdj8[u].first.x, reordVertAdj8[u].first.y, reordVertAdj8[u].first.z, reordVertAdj8[u].first.w,
                    reordVertAdj8[u].second.x, reordVertAdj8[u].second.y, reordVertAdj8[u].second.z, reordVertAdj8[u].second.w
                };
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t nb = adjArr[k];
                    if (nb == MS_INVALID_ID || nb >= v) break;
                    if (nb != u0 && nb != u1 && r1Mark[nb] != stamp) { r1Mark[nb] = stamp; r1List.push_back(nb); }
                }
            }
            std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> mMap;
            for (uint32_t u : ends) {
                for (const auto& pr : rvIncidentFaces[u]) mMap[pr.first].first |= pr.second;
            }
            for (uint32_t nbi : r1List) {
                for (const auto& pr : rvIncidentFaces[nbi]) {
                    const uint4 fv = meshletFaceReordVerts[pr.first * 32u + ctz32(pr.second)];
                    if (fv.x == u0 || fv.x == u1 || fv.y == u0 || fv.y == u1 || fv.z == u0 || fv.z == u1) continue;
                    const int c = (fv.x < v && r1Mark[fv.x] == stamp ? 1 : 0)
                                + (fv.y < v && r1Mark[fv.y] == stamp ? 1 : 0)
                                + (fv.z < v && r1Mark[fv.z] == stamp ? 1 : 0);
                    if (c >= 2) mMap[pr.first].second |= pr.second;
                }
            }
            vertLocalMask[v + vi] = packTop2Mask(mMap);
        }
    }

    // 10) Upload & allocate GPU buffers
    const uint32_t numBox32 = std::max<uint32_t>(1u, (mCount + 31u) / 32u);
    const uint32_t numSuper32 = std::max<uint32_t>(1u, (numBox32 + 31u) / 32u);
    impl->d_reordToOrigV          = msUploadDevice(reordToOrigV);
    impl->d_meshletReordVerts     = msUploadDevice(meshletReordVerts);
    impl->d_meshletFaceCount      = msUploadDevice(meshletFaceCount);
    impl->d_meshletFacesLocal     = msUploadDevice(meshletFacesLocal);
    impl->d_meshletFaceReordVerts = msUploadDevice(meshletFaceReordVerts);
    impl->d_meshletFaceReordEdges = msUploadDevice(meshletFaceReordEdges);
    impl->d_clusterSpan           = msUploadDevice(clusterSpans);
    impl->d_reordVertAdj8         = msUploadDevice(reordVertAdj8);
    impl->d_reordEdgeInfo         = msUploadDevice(reordEdgeInfo);
    impl->d_reordEdgeAdj4         = msUploadDevice(reordEdgeAdj4);
    impl->d_reordEdgeAdjExtra4    = highRecall ? msUploadDevice(reordEdgeAdjExtra4) : nullptr;
    impl->d_reordEdgeHop4         = msUploadDevice(reordEdgeHop4);
    impl->d_reordEdgeCrease4      = highRecall ? msUploadDevice(reordEdgeCrease4) : nullptr;
    impl->d_vertLocalMask         = msUploadDevice(vertLocalMask);
    impl->d_virtSampleInfo        = msUploadDevice(virtSampleInfo);
    impl->d_faceAdj4              = msUploadDevice(faceAdj4);

    impl->d_pos4           = msAllocZeroDevice<float4>(std::max<uint32_t>(1u, totalQ));
    impl->d_prevPos4       = msAllocZeroDevice<float4>(std::max<uint32_t>(1u, v));
    impl->d_triBoxes       = msAllocZeroDevice<MeshletTriBox4>(std::max<uint32_t>(1u, mCount) * 8u);
    impl->d_meshletBoxes32 = msAllocZeroDevice<MeshletBox32>(numBox32);
    impl->d_superBoxes     = msAllocZeroDevice<MeshletBox32>(numSuper32);
    impl->d_doDiscFlag     = msAllocZeroDevice<uint32_t>(8u);
    impl->d_vtTop4SlotA    = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, totalQ));
    impl->d_vtTop4SlotB    = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, totalQ));
    impl->d_eeTop4A        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    impl->d_eeTop4B        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    impl->d_eeRevA         = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    impl->d_eeRevB         = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));

    impl->params.vertexCount = v;
    impl->params.totalQueryCount = totalQ;
    impl->params.faceCount = f;
    impl->params.edgeCount = e;
    impl->params.meshletCount = mCount;
    impl->params.queryClusterCount = static_cast<uint32_t>(clusterSpans.size());

    valid = impl->d_reordToOrigV && impl->d_meshletReordVerts && impl->d_meshletFaceCount &&
            impl->d_meshletFacesLocal && impl->d_meshletFaceReordVerts && impl->d_meshletFaceReordEdges &&
            impl->d_clusterSpan && impl->d_reordVertAdj8 && impl->d_reordEdgeInfo &&
            impl->d_reordEdgeAdj4 && (!highRecall || impl->d_reordEdgeAdjExtra4) &&
            impl->d_reordEdgeHop4 && (!highRecall || impl->d_reordEdgeCrease4) &&
            impl->d_vertLocalMask && impl->d_virtSampleInfo && impl->d_faceAdj4 &&
            impl->d_pos4 && impl->d_prevPos4 &&
            impl->d_triBoxes && impl->d_meshletBoxes32 && impl->d_superBoxes && impl->d_doDiscFlag &&
            impl->d_vtTop4SlotA && impl->d_vtTop4SlotB && impl->d_eeTop4A && impl->d_eeTop4B &&
            impl->d_eeRevA && impl->d_eeRevB;

    if (valid) {
        valid = (cudaStreamCreateWithFlags(&impl->auxStream, cudaStreamNonBlocking) == cudaSuccess)
             && (cudaEventCreateWithFlags(&impl->evFork, cudaEventDisableTiming) == cudaSuccess)
             && (cudaEventCreateWithFlags(&impl->evJoin, cudaEventDisableTiming) == cudaSuccess);
    }

    if (valid) {
        valid = (reset(initStream) == cudaSuccess);
    }
}

MeshletKnnCuda::~MeshletKnnCuda() {
    delete impl;
}

uint32_t MeshletKnnCuda::stepIndex() const {
    return impl ? impl->stepIdx : 0u;
}

cudaError_t MeshletKnnCuda::reset(cudaStream_t stream) {
    if (!valid || !impl) return cudaErrorInvalidValue;
    const size_t vtBytes = std::max<size_t>(1u, impl->totalQueryCount) * sizeof(uint4);
    const size_t eeBytes = std::max<size_t>(1u, impl->edgeCount) * sizeof(uint4);
    cudaError_t err = cudaMemsetAsync(impl->d_vtTop4SlotA, 0xFF, vtBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_vtTop4SlotB, 0xFF, vtBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeTop4A, 0xFF, eeBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeTop4B, 0xFF, eeBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeRevA, 0xFF, eeBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeRevB, 0xFF, eeBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_doDiscFlag, 0, 8u * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    impl->parity = 0u;
    impl->stepIdx = 0u;
    return cudaSuccess;
}

cudaError_t MeshletKnnCuda::encodeDetect(
    const float* d_pos,
    float queryRadius,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    uint32_t* d_counters,
    uint32_t maxVtPairs,
    uint32_t maxEePairs,
    cudaStream_t stream
) {
    if (!valid) return cudaErrorInvalidValue;
    lastRadius = queryRadius;
    const uint32_t parity = impl->parity;
    impl->parity ^= 1u;
    ++impl->stepIdx;

    MeshletParams u = impl->params;
    u.queryRadiusSq = queryRadius * queryRadius;
    u.maxVtPairs = maxVtPairs;
    u.maxEePairs = maxEePairs;
    u.flagSlot = parity;

    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capStatus) == cudaSuccess && capStatus == cudaStreamCaptureStatusNone) {
        if (impl->ensureParityGraph(builtHighRecall, parity, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters) == cudaSuccess) {
            return cudaGraphLaunch(impl->graphs[parity].exec, stream);
        }
    }
    impl->launchDag(builtHighRecall, parity, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, stream);
    return cudaGetLastError();
}

} // namespace fcd
