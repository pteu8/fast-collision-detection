#include <metal_stdlib>
using namespace metal;

constant uint  MS_INVALID_ID          = 0xFFFFFFFFu;
constant uint  MS_LOCAL_BIT           = 0x80000000u;      // high bit tags 1-ring crease-gated entries
constant uint  MS_ID_MASK             = 0x7FFFFFFFu;
constant float MS_CREASE_R2           = 0.0024f * 0.0024f; // 2.4mm crease guard for 1-ring pairs
constant uint  MS_VT_SG_PER_TG        = 2u;                // 64 threads/TG in discovery VT
constant uint  MS_CAND_CAP            = 64u;               // per-SIMDgroup meshlet candidate queue in SRAM
constant uint  MS_DISC_STRIDE         = 6u;                // full discovery every 6th step (plus CFL triggers)
constant float MS_CFL_CUM_SCALE_SQ    = 1.25f * 1.25f;     // cumulative displacement trigger (in r^2)
constant float MS_CFL_STEP_SCALE_SQ   = 0.55f * 0.55f;     // per-step displacement trigger (in r^2)
constant float MS_EE_REVGATE_SCALE_SQ = 0.58f * 0.58f;     // reverse-scatter AABB gap gate (in r^2)
#ifndef MS_HIGH_RECALL
#define MS_HIGH_RECALL 0
#endif

struct MeshletParams {
    uint vertexCount;        // real vertices [0 .. vertexCount)
    uint totalQueryCount;    // real + virtual edge samples [0 .. totalQueryCount)
    uint faceCount;
    uint edgeCount;
    uint meshletCount;
    uint queryClusterCount;
    uint maxVtPairs;
    uint maxEePairs;
    float queryRadiusSq;
    uint flagSlot;
    uint stepIdx;
};

struct MeshletTriBox4 {
    half4 minX, minY, minZ;
    half4 maxX, maxY, maxZ;
}; // 48 bytes (4 triangles in 4-wide FP16 SoA)

struct MeshletBox32 {
    half minX[32], minY[32], minZ[32];
    half maxX[32], maxY[32], maxZ[32];
}; // 384 bytes (32 AABBs in FP16 SoA)

struct MeshletDirectNeighbors {
    uint4 first, second;
};

// Up to 2 local meshlets per query point with exact 32-bit incident & 1-ring face masks.
struct MeshletVertLocalMask {
    uint m0, m1;
    uint inc0, ring0;
    uint inc1, ring1;
};

static_assert(sizeof(MeshletTriBox4) == 48, "MeshletTriBox4 must be 48 bytes");
static_assert(sizeof(MeshletBox32) == 384, "MeshletBox32 must be 384 bytes");
static_assert(sizeof(MeshletVertLocalMask) == 24, "MeshletVertLocalMask must be 24 bytes");

struct Top4 {
    uint b0, b1, b2, b3;
    float d0, d1, d2, d3;
    float worst;
};

inline Top4 msInitTop4(float r2) {
    return { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, r2, r2, r2, r2, r2 };
}

inline uint msLane4(uint4 v, uint k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

inline bool msTop4Contains(thread const Top4& t, uint rawId) {
    return rawId == (t.b0 & MS_ID_MASK) || rawId == (t.b1 & MS_ID_MASK) ||
           rawId == (t.b2 & MS_ID_MASK) || rawId == (t.b3 & MS_ID_MASK);
}

inline void msTop4Insert(thread Top4& t, uint packedId, float d2) {
    if (t.d0 >= t.d1 && t.d0 >= t.d2 && t.d0 >= t.d3)      { t.b0 = packedId; t.d0 = d2; }
    else if (t.d1 >= t.d2 && t.d1 >= t.d3)                 { t.b1 = packedId; t.d1 = d2; }
    else if (t.d2 >= t.d3)                                 { t.b2 = packedId; t.d2 = d2; }
    else                                                   { t.b3 = packedId; t.d3 = d2; }
    t.worst = max(max(t.d0, t.d1), max(t.d2, t.d3));
}

inline void msTop4PromoteBest(thread Top4& t) {
    if (t.b1 != MS_INVALID_ID && t.d1 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b1; t.d0 = t.d1; t.b1 = tb; t.d1 = td; }
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b2; t.d0 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b3; t.d0 = t.d3; t.b3 = tb; t.d3 = td; }
}

inline void msTop4PromoteTop2(thread Top4& t) {
    msTop4PromoteBest(t);
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b2; t.d1 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b3; t.d1 = t.d3; t.b3 = tb; t.d3 = td; }
}

// Promote closest non-local entry into slot 0 (falling back to closest overall) so
// neighbor propagation carries non-local contacts across reuse steps.
inline void msPromoteDiverseSlot0(thread Top4& t, float r2) {
    msTop4PromoteBest(t);
    if (t.b0 != MS_INVALID_ID && (t.b0 & MS_LOCAL_BIT) != 0u) {
        uint bestNl = 0u;
        float bestD = r2;
        if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) == 0u && t.d1 < bestD) { bestNl = 1u; bestD = t.d1; }
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 1u)      { uint tb = t.b0; t.b0 = t.b1; t.b1 = tb; float td = t.d0; t.d0 = t.d1; t.d1 = td; }
        else if (bestNl == 2u) { uint tb = t.b0; t.b0 = t.b2; t.b2 = tb; float td = t.d0; t.d0 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint tb = t.b0; t.b0 = t.b3; t.b3 = tb; float td = t.d0; t.d0 = t.d3; t.d3 = td; }
    }
}

inline void msEmitSimdPairs(
    uint lane, uint cnt, uint a0, uint b0, uint a1, uint b1, uint a2, uint b2, uint a3, uint b3,
    uint maxPairs, device atomic_uint* counter, device uint* outA, device uint* outB
) {
    uint sgTotal = simd_sum(cnt);
    if (sgTotal == 0u) return;
    uint sgBase = 0u;
    if (lane == 0u) sgBase = atomic_fetch_add_explicit(counter, sgTotal, memory_order_relaxed);
    sgBase = simd_broadcast_first(sgBase);
    uint dst = sgBase + simd_prefix_exclusive_sum(cnt);
    if (cnt > 0u && dst < maxPairs)      { outA[dst]      = a0; outB[dst]      = b0; }
    if (cnt > 1u && dst + 1u < maxPairs) { outA[dst + 1u] = a1; outB[dst + 1u] = b1; }
    if (cnt > 2u && dst + 2u < maxPairs) { outA[dst + 2u] = a2; outB[dst + 2u] = b2; }
    if (cnt > 3u && dst + 3u < maxPairs) { outA[dst + 3u] = a3; outB[dst + 3u] = b3; }
}

inline float3 msReadV3(device const float* arr, uint idx) {
    uint o = idx * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline half3 msRoundDownHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v - max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) > v);
}

inline half3 msRoundUpHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v + max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) < v);
}

inline half4 msShuffle4(half v, ushort base) {
    return half4(v, simd_shuffle(v, base + 1), simd_shuffle(v, base + 2), simd_shuffle(v, base + 3));
}

inline void msStoreBox32(device MeshletBox32* boxes, uint idx, float3 lo, float3 hi) {
    uint blk = idx >> 5u, sl = idx & 31u;
    half3 loH = msRoundDownHalf3(lo), hiH = msRoundUpHalf3(hi);
    boxes[blk].minX[sl] = loH.x; boxes[blk].minY[sl] = loH.y; boxes[blk].minZ[sl] = loH.z;
    boxes[blk].maxX[sl] = hiH.x; boxes[blk].maxY[sl] = hiH.y; boxes[blk].maxZ[sl] = hiH.z;
}

inline bool msIsDirectNeighbor(uint target, thread const MeshletDirectNeighbors& ring) {
    return any(ring.first == target) || any(ring.second == target);
}

inline bool msIsLocalFace(
    bool isVirt, uint ra, uint rb, uint rc,
    MeshletDirectNeighbors adj0, uint u1,
    device const MeshletDirectNeighbors* reordVertAdj8
) {
    if (!isVirt) {
        return msIsDirectNeighbor(ra, adj0) || msIsDirectNeighbor(rb, adj0) || msIsDirectNeighbor(rc, adj0);
    }
    MeshletDirectNeighbors adj1 = reordVertAdj8[u1];
    uint cnt = uint(msIsDirectNeighbor(ra, adj0) || msIsDirectNeighbor(ra, adj1))
             + uint(msIsDirectNeighbor(rb, adj0) || msIsDirectNeighbor(rb, adj1))
             + uint(msIsDirectNeighbor(rc, adj0) || msIsDirectNeighbor(rc, adj1));
    return cnt >= 2u;
}

// True if any component is NaN or Inf. Apply it to loaded values: fast math may assume
// that computed values are finite.
inline bool msNonFinite3(float3 a) { return any((as_type<uint3>(a) & 0x7f800000u) == 0x7f800000u); }

inline float3 msGatherQueryPos(
    uint rv, uint vertexCount, device const float* pos,
    device const uint* reordToOrigV, device const uint4* virtSampleInfo
) {
    if (rv < vertexCount) {
        uint ov = reordToOrigV[rv];
        return (ov < vertexCount) ? msReadV3(pos, ov) : float3(0.0f);
    }
    uint4 vs = virtSampleInfo[rv - vertexCount];
    uint ov0 = (vs.x < vertexCount) ? reordToOrigV[vs.x] : 0u;
    uint ov1 = (vs.y < vertexCount) ? reordToOrigV[vs.y] : 0u;
    float3 p0 = (ov0 < vertexCount) ? msReadV3(pos, ov0) : float3(0.0f);
    float3 p1 = (ov1 < vertexCount) ? msReadV3(pos, ov1) : float3(0.0f);
    return mix(p0, p1, as_type<float>(vs.z));
}

// ============================================================================
// Geometry distance helpers (exact match to CPU oracle)
// ============================================================================
inline bool msCollapsedTriDistSq(float3 a, float3 b, float3 c, float3 p, thread float& distSq) {
    bool abCollapsed = all(a == b);
    if (!abCollapsed && !all(a == c) && !all(b == c)) return false;
    float3 edge = abCollapsed ? (c - a) : (b - a);
    float3 ap = p - a;
    float lenSq = dot(edge, edge);
    float t = lenSq > 0.0f ? saturate(dot(ap, edge) / lenSq) : 0.0f;
    float3 diff = ap - t * edge;
    distSq = dot(diff, diff);
    return true;
}

inline float msTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float r2) {
    float3 ap = p - a, ab = b - a, ac = c - a;
    float3 n = cross(ab, ac);
    float nn = dot(n, n);
    if (nn <= 0.0f) {
        float collapsedD2;
        if (msCollapsedTriDistSq(a, b, c, p, collapsedD2)) return collapsedD2;
    }
    float dPlane = dot(ap, n);
    if (dPlane * dPlane > r2 * nn) return 1.0e20f;

    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }
    if (nn > 0.0f) return dPlane * dPlane / nn;
    float denom = 1.0f / (va + vb + vc);
    float3 diff = ap - ab * (vb * denom) - ac * (vc * denom);
    return dot(diff, diff);
}

inline float msEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA, float3 p2, float3 d2) {
    float3 r = p1 - p2;
    float e = dot(d2, d2);
    float invE = (e > 1.0e-12f) ? (1.0f / e) : 0.0f;
    float f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2);
    float ae = a * e;
    float denom = fma(a, e, -b * b);
    float s;
    if (denom > 1.0e-3f * ae) {
        s = saturate(fma(b, f, -e * c) / denom);
    } else {
        float3 n = cross(d1, d2);
        float nd = dot(n, n);
        s = (nd > 1.0e-12f * ae) ? saturate(dot(cross(d2, r), n) / nd) : 0.0f;
    }
    float t = fma(b, s, f) * invE;
    if (t <= 0.0f)      { t = 0.0f; s = saturate(-c * invA); }
    else if (t >= 1.0f) { t = 1.0f; s = saturate((b - c) * invA); }
    float3 diff = fma(d1, s, r) - d2 * t;
    return dot(diff, diff);
}

// ============================================================================
// Kernel 1: Gather reordered + virtual positions & evaluate CFL trigger
// ============================================================================
kernel void ms_gather_pos_cfl(
    constant MeshletParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* reordToOrigV [[buffer(2)]],
    device float4* pos4Out [[buffer(3)]],
    device const float4* prevPos4 [[buffer(4)]],
    device atomic_uint* doDiscFlag [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device const uint4* virtSampleInfo [[buffer(7)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgId == 0u && lid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&doDiscFlag[u.flagSlot ^ 1u], 0u, memory_order_relaxed);
        atomic_store_explicit(&doDiscFlag[2u + (u.flagSlot ^ 1u)], 0u, memory_order_relaxed);
        if (u.stepIdx == 0u) {
            atomic_store_explicit(&doDiscFlag[u.flagSlot], 1u, memory_order_relaxed);
            atomic_store_explicit(&doDiscFlag[2u + u.flagSlot], 0u, memory_order_relaxed);
            atomic_store_explicit(&doDiscFlag[4], 0u, memory_order_relaxed);
        } else {
            uint s = atomic_load_explicit(&doDiscFlag[4], memory_order_relaxed) + 1u;
            atomic_store_explicit(&doDiscFlag[4], s, memory_order_relaxed);
            if (s >= MS_DISC_STRIDE) atomic_store_explicit(&doDiscFlag[u.flagSlot], 1u, memory_order_relaxed);
        }
    }

    uint rv = tgId * 256u + lid;
    bool fast = false;
    if (rv < u.totalQueryCount) {
        float3 p = msGatherQueryPos(rv, u.vertexCount, pos, reordToOrigV, virtSampleInfo);
        if (u.stepIdx != 0u && rv < u.vertexCount) {
            float3 prevStep = pos4Out[rv].xyz;
            float3 prevDisc = prevPos4[rv].xyz;
            float3 dpStep = p - prevStep;
            float3 dpCum  = p - prevDisc;
            // A non-finite position, in this frame or stored from an earlier one, also counts as fast.
            // The test reads exponent bits of loaded values, as fast math may treat computed ones as finite.
            fast = (dot(dpStep, dpStep) > u.queryRadiusSq * MS_CFL_STEP_SCALE_SQ) ||
                   (dot(dpCum, dpCum)   > u.queryRadiusSq * MS_CFL_CUM_SCALE_SQ) ||
                   msNonFinite3(p) || msNonFinite3(prevStep) || msNonFinite3(prevDisc);
        }
        pos4Out[rv] = float4(p, 0.0f);
    }
    if (simd_any(fast) && lane == 0u) {
        atomic_store_explicit(&doDiscFlag[u.flagSlot], 1u, memory_order_relaxed);
    }
}

// ============================================================================
// Kernel 2: Build TriBox4 + MeshletBox32 + SuperBox32 (discovery steps only)
// ============================================================================
kernel void ms_build_boxes(
    constant MeshletParams& u [[buffer(0)]],
    device const uint* meshletReordVerts [[buffer(1)]],
    device const float4* pos4 [[buffer(2)]],
    device MeshletBox32* superBoxes [[buffer(3)]],
    device const uint* meshletFaceCount [[buffer(4)]],
    device const uint* meshletFacesLocal [[buffer(5)]],
    device MeshletTriBox4* triBoxesOut [[buffer(6)]],
    device MeshletBox32* meshletBoxes32 [[buffer(7)]],
    device atomic_uint* doDiscFlag [[buffer(8)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
    if (blk >= ((u.meshletCount + 31u) >> 5u)) return;

    threadgroup packed_float3 sLo[8], sHi[8], sVert[8][32];
    float3 sgLo(10000.0f), sgHi(-10000.0f);

    for (uint it = 0u; it < 4u; it++) {
        uint m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            uint rv = meshletReordVerts[m * 32u + lane];
            float3 p = (rv < u.vertexCount) ? pos4[rv].xyz : float3(0.0f);
            sVert[sgId][lane] = p;
            float3 lo = simd_min(p), hi = simd_max(p);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint fCnt = meshletFaceCount[m];
            half3 tLo = half3(10000.0h), tHi = half3(-10000.0h);
            if (lane < fCnt) {
                uint fp = meshletFacesLocal[m * 32u + lane];
                float3 a = float3(sVert[sgId][fp & 31u]);
                float3 b = float3(sVert[sgId][(fp >> 8u) & 31u]);
                float3 c = float3(sVert[sgId][(fp >> 16u) & 31u]);
                tLo = msRoundDownHalf3(min(a, min(b, c)));
                tHi = msRoundUpHalf3(max(a, max(b, c)));
            }
            ushort baseL = ushort(lane & ~3u);
            MeshletTriBox4 tb = {
                msShuffle4(tLo.x, baseL), msShuffle4(tLo.y, baseL), msShuffle4(tLo.z, baseL),
                msShuffle4(tHi.x, baseL), msShuffle4(tHi.y, baseL), msShuffle4(tHi.z, baseL)
            };
            if ((lane & 3u) == 0u) triBoxesOut[m * 8u + (lane >> 2u)] = tb;
            if (lane == 0u) {
                msStoreBox32(meshletBoxes32, m, lo, hi);
                sgLo = min(sgLo, lo);
                sgHi = max(sgHi, hi);
            }
        }
    }
    if (lane == 0u) { sLo[sgId] = sgLo; sHi[sgId] = sgHi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float3 outLo = float3(sLo[0]), outHi = float3(sHi[0]);
        for (uint i = 1u; i < 8u; i++) {
            outLo = min(outLo, float3(sLo[i]));
            outHi = max(outHi, float3(sHi[i]));
        }
        msStoreBox32(superBoxes, blk, outLo, outHi);
    }
}

// ============================================================================
// VT Discovery & Reuse Helpers
// ============================================================================
inline void msTestVtFace(
    bool isVirt, bool reuse, uint u0, uint u1, float3 myP,
    thread bool& adjLoaded, thread MeshletDirectNeighbors& myAdj0,
    device const MeshletDirectNeighbors* reordVertAdj8,
    uint slot, uint maxSlot, uint faceCount,
    device const uint4* meshletFaceReordVerts,
    device const float4* pos4,
    thread Top4& top
) {
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    uint4 fv = meshletFaceReordVerts[slot];
    if (fv.w >= faceCount) return;
    uint ra = fv.x, rb = fv.y, rc = fv.z;
    if (u0 == ra || u0 == rb || u0 == rc) return;
    if (isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
    float3 pa = pos4[ra].xyz, pb = pos4[rb].xyz, pc = pos4[rc].xyz;
    if (reuse) {
        float3 gap = max(max(myP - max(pa, max(pb, pc)), min(pa, min(pb, pc)) - myP), float3(0.0f));
        if (dot(gap, gap) >= top.worst) return;
    }
    float td2 = msTriDistSqBounded(pa, pb, pc, myP, top.worst);
    if (td2 < top.worst) {
        bool isLoc = false;
        if (reuse || td2 >= MS_CREASE_R2) {
            if (!adjLoaded) { myAdj0 = reordVertAdj8[u0]; adjLoaded = true; }
            isLoc = msIsLocalFace(isVirt, ra, rb, rc, myAdj0, u1, reordVertAdj8);
            if (isLoc && td2 >= MS_CREASE_R2) return;
        }
        msTop4Insert(top, reuse ? (slot | (isLoc ? MS_LOCAL_BIT : 0u)) : slot, td2);
    }
}

inline half4 msTriBoxDistSq4(MeshletTriBox4 tb, half3 lo, half3 hi) {
    half4 gx = max(max(tb.minX - hi.x, lo.x - tb.maxX), half4(0.0h));
    half4 gy = max(max(tb.minY - hi.y, lo.y - tb.maxY), half4(0.0h));
    half4 gz = max(max(tb.minZ - hi.z, lo.z - tb.maxZ), half4(0.0h));
    return fma(gx, gx, fma(gy, gy, gz * gz));
}

inline uint msMask4(half4 d, half thresh) {
    return uint(d.x <= thresh) | (uint(d.y <= thresh) << 1u)
         | (uint(d.z <= thresh) << 2u) | (uint(d.w <= thresh) << 3u);
}

inline void msTestMeshletVt(
    uint m, half3 mLoH, half3 mHiH,
    bool active, bool isVirt, uint myU0, uint myU1, float3 myP, half3 myLoH, half3 myHiH,
    thread const MeshletVertLocalMask& myLoc, half creaseH,
    device const MeshletTriBox4* triBoxes,
    device const uint4* meshletFaceReordVerts,
    device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    thread Top4& top, thread half& worstD2H
) {
    half3 pg = max(max(mLoH - myHiH, myLoH - mHiH), half3(0.0h));
    bool laneHit = active && (top.worst > 0.0f) && (fma(pg.x, pg.x, fma(pg.y, pg.y, pg.z * pg.z)) <= worstD2H);
    if (!simd_any(laneHit)) return;

    uint tbBase = m * 8u, fBaseSlot = m * 32u, passMask = 0u;
    bool allLocCovered = (myLoc.m0 == MS_INVALID_ID) || ((myLoc.m0 & MS_LOCAL_BIT) != 0u);
    uint locM0 = (myLoc.m0 != MS_INVALID_ID) ? (myLoc.m0 & MS_ID_MASK) : MS_INVALID_ID;
    bool isLoc0 = (m == locM0), isLoc1 = (m == myLoc.m1);
    bool anyLoc = simd_any(laneHit && (isLoc0 || isLoc1));
    if (laneHit) {
        if (anyLoc) {
            uint creaseMask = 0u;
            // Full unroll keeps the TriBox4 mask register-resident.
            #pragma unroll
            for (uint g = 0u; g < 8u; g++) {
                half4 td2h = msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH);
                uint shift = g << 2u;
                passMask   |= (msMask4(td2h, worstD2H) << shift);
                creaseMask |= (msMask4(td2h, creaseH)  << shift);
            }
            if (isLoc0)      { passMask &= ~myLoc.inc0; passMask &= ~(myLoc.ring0 & ~creaseMask); }
            else if (isLoc1) { passMask &= ~myLoc.inc1; passMask &= ~(myLoc.ring1 & ~creaseMask); }
        } else {
            #pragma unroll
            for (uint g = 0u; g < 8u; g++) {
                half4 td2h = msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH);
                passMask |= (msMask4(td2h, worstD2H) << (g << 2u));
            }
        }
        if ((top.b0 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b0 & 31u));
        if ((top.b1 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b1 & 31u));
        if ((top.b2 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b2 & 31u));
        if ((top.b3 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b3 & 31u));
    }
    if (!simd_any(passMask != 0u)) return;

    bool maybeLocal = isLoc0 || isLoc1 || !allLocCovered;
    while (passMask != 0u && top.worst > 0.0f) {
        uint fi = ctz(passMask);
        passMask &= (passMask - 1u);
        uint slot = fBaseSlot + fi;
        uint4 fv = meshletFaceReordVerts[slot];
        uint ra = fv.x, rb = fv.y, rc = fv.z;
        if (maybeLocal) {
            if (myU0 == ra || myU0 == rb || myU0 == rc) continue;
            if (isVirt && (myU1 == ra || myU1 == rb || myU1 == rc)) continue;
        }
        float td2 = msTriDistSqBounded(pos4[ra].xyz, pos4[rb].xyz, pos4[rc].xyz, myP, top.worst);
        if (td2 < top.worst) {
            if (maybeLocal && td2 >= MS_CREASE_R2 && msIsLocalFace(isVirt, ra, rb, rc, reordVertAdj8[myU0], myU1, reordVertAdj8)) continue;
            msTop4Insert(top, slot, td2);
            worstD2H = half(top.worst * 1.005f + 1.0e-6f);
        }
    }
}

inline void msFlushCandList(
    threadgroup const uint* sCand, uint head, uint tail,
    bool active, bool isVirt, uint myU0, uint myU1, float3 myP, half3 myLoH, half3 myHiH,
    thread const MeshletVertLocalMask& myLoc, half creaseH,
    device const MeshletBox32* meshletBoxes32, device const MeshletTriBox4* triBoxes,
    device const uint4* meshletFaceReordVerts, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    thread Top4& top, thread half& worstD2H
) {
    for (uint pass = 0u; pass < 2u; pass++) {
        uint lo = (pass == 0u) ? 0u : tail;
        uint hi = (pass == 0u) ? head : MS_CAND_CAP;
        for (uint i = lo; i < hi; i++) {
            uint m = sCand[i], blk = m >> 5u, sl = m & 31u;
            half3 mLoH = half3(meshletBoxes32[blk].minX[sl], meshletBoxes32[blk].minY[sl], meshletBoxes32[blk].minZ[sl]);
            half3 mHiH = half3(meshletBoxes32[blk].maxX[sl], meshletBoxes32[blk].maxY[sl], meshletBoxes32[blk].maxZ[sl]);
            msTestMeshletVt(m, mLoH, mHiH, active, isVirt, myU0, myU1, myP, myLoH, myHiH, myLoc, creaseH,
                            triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
        }
    }
}

inline void msTagLocalSlot(
    thread uint& b, float d, uint maxSlot, bool isVirt, uint myU1,
    thread const MeshletDirectNeighbors& adj0,
    device const uint4* meshletFaceReordVerts,
    device const MeshletDirectNeighbors* reordVertAdj8
) {
    if (b < maxSlot && d < MS_CREASE_R2) {
        uint4 fv = meshletFaceReordVerts[b];
        if (msIsLocalFace(isVirt, fv.x, fv.y, fv.z, adj0, myU1, reordVertAdj8)) b |= MS_LOCAL_BIT;
    }
}

inline void msEmitVtTop4(
    bool doEmit, uint origV, uint lane, uint maxSlot, uint faceCount, uint maxVtPairs,
    thread const Top4& top, device const uint4* meshletFaceReordVerts,
    device atomic_uint* pairCounts, device uint* vtPairV, device uint* vtPairF
) {
    uint e0 = MS_INVALID_ID, e1 = MS_INVALID_ID, e2 = MS_INVALID_ID, e3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        uint ids[4] = {
            (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
        };
        for (uint k = 0u; k < 4u; k++) {
            uint f = (ids[k] < maxSlot) ? meshletFaceReordVerts[ids[k]].w : MS_INVALID_ID;
            if (f < faceCount) {
                if (cnt == 0u) e0 = f; else if (cnt == 1u) e1 = f; else if (cnt == 2u) e2 = f; else e3 = f;
                cnt++;
            }
        }
    }
    msEmitSimdPairs(lane, cnt, origV, e0, origV, e1, origV, e2, origV, e3,
                    maxVtPairs, &pairCounts[0], vtPairV, vtPairF);
}

// ============================================================================
// Kernel 3: Cooperative SuperBox32 + MeshletBox32 + TriBox4 Discovery VT
// ============================================================================
kernel void ms_query_vt(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint2* clusterSpan [[buffer(2)]],
    device const uint* reordToOrigV [[buffer(3)]],
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(4)]],
    device const uint4* vtTop4In [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* vtPairV [[buffer(7)]],
    device uint* vtPairF [[buffer(8)]],
    device const MeshletTriBox4* triBoxes [[buffer(9)]],
    device const uint4* meshletFaceReordVerts [[buffer(10)]],
    device const MeshletVertLocalMask* vertLocalMask [[buffer(11)]],
    device const MeshletBox32* meshletBoxes32 [[buffer(12)]],
    device const MeshletBox32* superBoxes [[buffer(13)]],
    device uint4* vtTop4Out [[buffer(14)]],
    device float4* prevPos4 [[buffer(15)]],
    device const uint4* faceAdj4 [[buffer(16)]],
    device atomic_uint* doDiscFlag [[buffer(17)]],
    device const uint4* virtSampleInfo [[buffer(18)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
    if (tgId == 0u && sgId == 0u && lane == 0u) {
        atomic_store_explicit(&doDiscFlag[4], 0u, memory_order_relaxed);
    }
    uint q = tgId * MS_VT_SG_PER_TG + sgId;
    if (q >= u.queryClusterCount) return;

    threadgroup uint sWork[MS_VT_SG_PER_TG][MS_CAND_CAP];

    uint2 span = clusterSpan[q];
    uint vStart = span.x, vCnt = min(span.y, 32u);
    bool active = (lane < vCnt) && (vStart + lane < u.totalQueryCount);
    uint myRv = active ? (vStart + lane) : min(vStart, u.totalQueryCount - 1u);
    bool isVirt = (myRv >= u.vertexCount);
    uint myU0 = myRv, myU1 = myRv;
    if (isVirt) {
        uint4 vs = virtSampleInfo[myRv - u.vertexCount];
        myU0 = min(vs.x, u.vertexCount - 1u);
        myU1 = min(vs.y, u.vertexCount - 1u);
    }

    float3 myP = pos4[myRv].xyz;
    if (active && !isVirt) prevPos4[myRv] = float4(myP, 0.0f);

    half3 myLoH = msRoundDownHalf3(myP), myHiH = msRoundUpHalf3(myP);
    MeshletVertLocalMask myLoc = vertLocalMask[myRv];
    half3 qLoH = msRoundDownHalf3(simd_min(myP)), qHiH = msRoundUpHalf3(simd_max(myP));

    float r2 = u.queryRadiusSq;
    uint maxSlot = u.meshletCount * 32u;
    Top4 top = msInitTop4(r2);

    // Warm-start top-4 from previous frame + lane neighbors + adjacent faces
    uint prevX = MS_INVALID_ID;
    {
        bool adjLoaded = false;
        MeshletDirectNeighbors myAdj0;
        if (active) {
            uint4 prev = vtTop4In[myRv];
            prevX = prev.x & MS_ID_MASK;
            if (prevX < maxSlot) {
                for (uint k = 0u; k < 4u; k++) {
                    msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(prev, k) & MS_ID_MASK, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
        }
        uint nbr1 = simd_shuffle_xor(prevX, 1), nbr4 = simd_shuffle_xor(prevX, 4);
        if (active && top.worst > 0.25f * r2) {
            msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr1, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
            msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr4, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        }
        if (active) {
            msTop4PromoteTop2(top);
            uint seeds[2] = { top.b0, top.b1 };
            for (uint si = 0u; si < 2u; si++) {
                if (seeds[si] < maxSlot) {
                    uint4 fa = faceAdj4[seeds[si]];
                    for (uint k = 0u; k < 3u; k++) {
                        msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                     msLane4(fa, k), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    }
                }
            }
        }
    }

    // FP16 culls only: relative + absolute slack keeps them conservative even when r^2 is subnormal in half.
    half worstD2H = half(top.worst * 1.005f + 1.0e-6f);
    half creaseH  = half(MS_CREASE_R2 * 1.005f + 1.0e-6f);

    // 2-level SuperBox32 + MeshletBox32 FP16 broadphase
    uint head = 0u, tail = MS_CAND_CAP;
    half sgMaxWorstH = half(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);

    uint numBlk = (u.meshletCount + 31u) >> 5u;
    uint numSuperBlk = (numBlk + 31u) >> 5u;
    for (uint sb = 0u; sb < numSuperBlk; sb++) {
        uint s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < numBlk) {
            half3 sLo = half3(superBoxes[sb].minX[lane], superBoxes[sb].minY[lane], superBoxes[sb].minZ[lane]);
            half3 sHi = half3(superBoxes[sb].maxX[lane], superBoxes[sb].maxY[lane], superBoxes[sb].maxZ[lane]);
            half3 sg = max(max(sLo - qHiH, qLoH - sHi), half3(0.0h));
            sHit = (fma(sg.x, sg.x, fma(sg.y, sg.y, sg.z * sg.z)) <= sgMaxWorstH);
        }
        uint sMask = uint(simd_vote::vote_t(simd_ballot(sHit)));
        while (sMask != 0u) {
            uint blk = (sb << 5u) + ctz(sMask);
            sMask &= (sMask - 1u);
            uint m = (blk << 5u) + lane;
            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                half3 mLo = half3(meshletBoxes32[blk].minX[lane], meshletBoxes32[blk].minY[lane], meshletBoxes32[blk].minZ[lane]);
                half3 mHi = half3(meshletBoxes32[blk].maxX[lane], meshletBoxes32[blk].maxY[lane], meshletBoxes32[blk].maxZ[lane]);
                half3 g = max(max(mLo - qHiH, qLoH - mHi), half3(0.0h));
                half cd2 = fma(g.x, g.x, fma(g.y, g.y, g.z * g.z));
                hitZero = (cd2 == 0.0h);
                hitFar  = (cd2 > 0.0h) && (cd2 <= sgMaxWorstH);
            }
            uint nZ = popcount(uint(simd_vote::vote_t(simd_ballot(hitZero))));
            uint nF = popcount(uint(simd_vote::vote_t(simd_ballot(hitFar))));
            if (nZ + nF > 0u) {
                if (head + nZ + (MS_CAND_CAP - tail) + nF > MS_CAND_CAP) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    msFlushCandList(sWork[sgId], head, tail, active, isVirt, myU0, myU1, myP, myLoH, myHiH, myLoc, creaseH,
                                    meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
                    head = 0u; tail = MS_CAND_CAP;
                    sgMaxWorstH = half(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
                }
                if (nZ > 0u) {
                    uint offZ = simd_prefix_exclusive_sum(uint(hitZero));
                    if (hitZero) sWork[sgId][head + offZ] = m;
                    head += nZ;
                }
                if (nF > 0u) {
                    uint offF = simd_prefix_exclusive_sum(uint(hitFar));
                    if (hitFar) sWork[sgId][tail - 1u - offF] = m;
                    tail -= nF;
                }
            }
        }
    }
    if (head > 0u || tail < MS_CAND_CAP) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        msFlushCandList(sWork[sgId], head, tail, active, isVirt, myU0, myU1, myP, myLoH, myHiH, myLoc, creaseH,
                        meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
    }

    uint origV = 0u;
    if (active) {
        if (top.d0 < MS_CREASE_R2 || top.d1 < MS_CREASE_R2 || top.d2 < MS_CREASE_R2 || top.d3 < MS_CREASE_R2) {
            MeshletDirectNeighbors adj0 = reordVertAdj8[myU0];
            msTagLocalSlot(top.b0, top.d0, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b1, top.d1, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b2, top.d2, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b3, top.d3, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv] = uint4(top.b0, top.b1, top.b2, top.b3);
        if (!isVirt) origV = reordToOrigV[myRv];
    }

    msEmitVtTop4(active && !isVirt, origV, lane, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 4: Local-Propagation Reuse VT (clean CFL steps only)
// ============================================================================
inline void msReverifyOwnFace(
    uint packedSlot, uint u0, uint u1, bool isVirt, float3 myP,
    uint maxSlot, uint faceCount,
    device const uint4* meshletFaceReordVerts, device const float4* pos4,
    thread Top4& top
) {
    if (packedSlot == MS_INVALID_ID) return;
    uint slot = packedSlot & MS_ID_MASK;
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    float thresh = ((packedSlot & MS_LOCAL_BIT) != 0u) ? min(top.worst, MS_CREASE_R2) : top.worst;
    uint4 fv = meshletFaceReordVerts[slot];
    if (fv.w >= faceCount) return;
    uint ra = fv.x, rb = fv.y, rc = fv.z;
    if (u0 == ra || u0 == rb || u0 == rc) return;
    if (isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
    float td2 = msTriDistSqBounded(pos4[ra].xyz, pos4[rb].xyz, pos4[rc].xyz, myP, thresh);
    if (td2 < thresh) msTop4Insert(top, packedSlot, td2);
}

kernel void ms_reuse_vt(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint* reordToOrigV [[buffer(2)]],
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(3)]],
    device const uint4* vtTop4In [[buffer(4)]],
    device uint4* vtTop4Out [[buffer(5)]],
    device const uint4* meshletFaceReordVerts [[buffer(6)]],
    device const uint4* faceAdj4 [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* vtPairV [[buffer(9)]],
    device uint* vtPairF [[buffer(10)]],
    device atomic_uint* doDiscFlag [[buffer(11)]],
    device const uint4* virtSampleInfo [[buffer(12)]],
    uint rv [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) != 0u) return;

    uint maxSlot = u.meshletCount * 32u;
    bool active = (rv < u.totalQueryCount);
    bool isVirt = (rv >= u.vertexCount);
    uint4 own = active ? vtTop4In[rv] : uint4(MS_INVALID_ID);
    uint own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    uint simdN1 = simd_shuffle_xor(own0Id, 1);
    uint simdN2 = simd_shuffle_xor(own0Id, 2);
    uint simdN4 = simd_shuffle_xor(own0Id, 4);

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint origV = 0u;

    if (active) {
        uint u0 = rv, u1 = rv, wingSv = MS_INVALID_ID;
        MeshletDirectNeighbors myAdj = { uint4(MS_INVALID_ID), uint4(MS_INVALID_ID) };
        bool adjLoaded = false;
        bool hasSeed = (own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN4 < maxSlot);
        if (!isVirt) {
            myAdj = reordVertAdj8[rv];
            adjLoaded = true;
            for (uint tk = 0u; tk < 6u && !hasSeed; tk++) {
                uint nb = (tk < 4u) ? msLane4(myAdj.first, tk) : ((tk == 4u) ? myAdj.second.x : myAdj.second.y);
                if (nb < u.vertexCount && (vtTop4In[nb].x & MS_ID_MASK) < maxSlot) hasSeed = true;
            }
        } else {
            uint4 vs = virtSampleInfo[rv - u.vertexCount];
            u0 = min(vs.x, u.vertexCount - 1u);
            u1 = min(vs.y, u.vertexCount - 1u);
            wingSv = vs.w;
            if (!hasSeed) {
                hasSeed = (simdN2 < maxSlot) ||
                          ((vtTop4In[u0].x & MS_ID_MASK) < maxSlot) ||
                          ((vtTop4In[u1].x & MS_ID_MASK) < maxSlot) ||
                          (wingSv < u.totalQueryCount && (vtTop4In[wingSv].x & MS_ID_MASK) < maxSlot);
            }
        }

        if (!hasSeed) {
            vtTop4Out[rv] = uint4(MS_INVALID_ID);
        } else {
            float3 myP = pos4[rv].xyz;

            // 1) Own previous top-4
            if (own0Id < maxSlot) {
                for (uint k = 0u; k < 4u; k++) {
                    msReverifyOwnFace(msLane4(own, k), u0, u1, isVirt, myP, maxSlot, u.faceCount,
                                      meshletFaceReordVerts, pos4, top);
                }
            }

            // 2) Spatial + topological neighbor seed propagation
            uint lastNs = MS_INVALID_ID, lastNs2 = MS_INVALID_ID;
            for (uint k = 0u; k < 8u && top.worst > 0.0f; k++) {
                uint ns = MS_INVALID_ID;
                if (!isVirt) {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN4;
                    else {
                        uint tk = k - 2u;
                        uint nb = (tk < 4u) ? msLane4(myAdj.first, tk) : ((tk == 4u) ? myAdj.second.x : myAdj.second.y);
                        if (nb >= u.vertexCount) break;
                        ns = vtTop4In[nb].x & MS_ID_MASK;
                    }
                } else {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN2;
                    else if (k == 2u) ns = simdN4;
                    else if (k == 3u) ns = vtTop4In[u0].x & MS_ID_MASK;
                    else if (k == 4u) ns = vtTop4In[u0].y & MS_ID_MASK;
                    else if (k == 5u) ns = vtTop4In[u1].x & MS_ID_MASK;
                    else if (k == 6u) ns = vtTop4In[u1].y & MS_ID_MASK;
                    else ns = (wingSv < u.totalQueryCount) ? (vtTop4In[wingSv].x & MS_ID_MASK) : MS_INVALID_ID;
                }
                if (ns < maxSlot && ns != lastNs && ns != lastNs2) {
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 ns, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    lastNs2 = lastNs;
                    lastNs = ns;
                }
            }

            // 3) 1-ring edge-adjacent face expansion around surviving seeds (+ 2-hop slot 3 on closest)
            msTop4PromoteBest(top);
            uint4 surv = uint4(
                (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
            );
            for (uint j = 0u; j < 4u && top.worst > 0.0f; j++) {
                uint s = msLane4(surv, j);
                if (s >= maxSlot) continue;
                uint4 fa = faceAdj4[s];
                uint mLim = (j == 0u) ? 4u : 3u;
                for (uint m = 0u; m < mLim; m++) {
                    uint nf = msLane4(fa, m);
                    if (nf >= maxSlot) break;
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 nf, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }

            msPromoteDiverseSlot0(top, u.queryRadiusSq);
            vtTop4Out[rv] = uint4(top.b0, top.b1, top.b2, top.b3);
            if (!isVirt) { origV = reordToOrigV[rv]; doEmit = true; }
        }
    }

    msEmitVtTop4(doEmit, origV, lane, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// EE Discovery & Reuse Helpers
// ============================================================================
struct QueryEdge {
    uint re, origE, u0, u1;
    float3 p0, d1, loP, hiP;
    float aLenSq, invA;
};

inline QueryEdge msLoadQueryEdge(uint re, uint origE, uint u0, uint u1, device const float4* pos4) {
    float3 p0 = pos4[u0].xyz, p1 = pos4[u1].xyz, d1 = p1 - p0;
    float aLenSq = dot(d1, d1);
    return { re, origE, u0, u1, p0, d1, min(p0, p1), max(p0, p1), aLenSq, (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f };
}

inline uint4 msConsumeRev(uint readRev, uint re, device uint4* eeRevIn, thread bool& hasRev) {
    if (readRev == 0u) { hasRev = false; return uint4(MS_INVALID_ID); }
    uint4 rev = eeRevIn[re];
    hasRev = any(rev != uint4(MS_INVALID_ID));
    if (hasRev) eeRevIn[re] = uint4(MS_INVALID_ID);
    return rev;
}

inline bool msHasVirtSeed(uint vCnt, uint vBase, uint totalQueryCount, uint maxSlot, device const uint4* vtTop4Slot) {
    uint lim = min(vCnt, 32u);
    for (uint vi = 0u; vi < lim; vi++) {
        uint sv = vBase + vi;
        if (sv < totalQueryCount && (vtTop4Slot[sv].x & MS_ID_MASK) < maxSlot) return true;
    }
    return false;
}

inline void msReverifyOwnEdges(
    uint4 own, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const uint4* reordEdgeInfo, device const float4* pos4, thread Top4& top
) {
    if (own.x == MS_INVALID_ID) return;
    for (uint k = 0u; k < 4u; k++) {
        uint packed = msLane4(own, k);
        if (packed == MS_INVALID_ID) continue;
        uint oe = packed & MS_ID_MASK;
        if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) continue;
        float thresh = ((packed & MS_LOCAL_BIT) != 0u) ? min(top.worst, MS_CREASE_R2) : top.worst;
        uint4 oInfo = reordEdgeInfo[oe];
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        float3 q0 = pos4[oInfo.x].xyz;
        float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, pos4[oInfo.y].xyz - q0);
        if (dist2 < thresh) msTop4Insert(top, packed, dist2);
    }
}

inline void msTestEeCand(
    thread const QueryEdge& qe, uint oe, uint edgeCount, uint vertexCount,
    float revGateSq, uint revSlot, bool doRevScatter,
    device const uint4* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device atomic_uint* eeRevOut,
    thread Top4& top
) {
    if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) return;
    if (!doRevScatter && top.worst == 0.0f) return;
    uint4 oInfo = reordEdgeInfo[oe];
    uint origO = oInfo.z;
    uint v0 = oInfo.x, v1 = oInfo.y;
    if (v0 >= vertexCount || v1 >= vertexCount) return;
    if (qe.u0 == v0 || qe.u0 == v1 || qe.u1 == v0 || qe.u1 == v1) return;

    bool isHi = (origO > qe.origE);
    if (!isHi && !doRevScatter) return;

    float3 q0 = pos4[v0].xyz, q1 = pos4[v1].xyz;
    float3 gap = max(max(qe.loP - max(q0, q1), min(q0, q1) - qe.hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (!isHi) {
        if (gap2 < revGateSq) {
            atomic_store_explicit(&eeRevOut[oe * 4u + (revSlot & 3u)], qe.re, memory_order_relaxed);
        }
        return;
    }
    if (gap2 >= top.worst) return;

    float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, q1 - q0);
    if (dist2 >= top.worst) return;

    MeshletDirectNeighbors a0 = reordVertAdj8[qe.u0];
    bool isLoc = msIsDirectNeighbor(v0, a0) || msIsDirectNeighbor(v1, a0);
    if (!isLoc) {
        MeshletDirectNeighbors a1 = reordVertAdj8[qe.u1];
        isLoc = msIsDirectNeighbor(v0, a1) || msIsDirectNeighbor(v1, a1);
    }
    if (isLoc && dist2 >= MS_CREASE_R2) return;
    msTop4Insert(top, oe | (isLoc ? MS_LOCAL_BIT : 0u), dist2);
}

inline void msTestEeQuad(
    uint4 q, uint count, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    float revGateSq, uint revSlot, bool doRevScatter,
    device const uint4* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device atomic_uint* eeRevOut,
    thread Top4& top
) {
    for (uint k = 0u; k < count; k++) {
        msTestEeCand(qe, msLane4(q, k), edgeCount, vertexCount, revGateSq, revSlot + k, doRevScatter,
                     reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
    }
}

inline void msTestEeCreaseQuad(
    uint4 q, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const uint4* reordEdgeInfo, device const float4* pos4, thread Top4& top
) {
    float thresh = min(top.worst, MS_CREASE_R2);
    if (thresh <= 0.0f) return;
    for (uint k = 0u; k < 4u; k++) {
        uint oe = msLane4(q, k);
        if (oe >= edgeCount) break;
        if (msTop4Contains(top, oe)) continue;
        uint4 oInfo = reordEdgeInfo[oe];
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        float3 q0 = pos4[oInfo.x].xyz, q1 = pos4[oInfo.y].xyz;
        float3 gap = max(max(qe.loP - max(q0, q1), min(q0, q1) - qe.hiP), float3(0.0f));
        if (dot(gap, gap) >= thresh) continue;
        float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, q1 - q0);
        if (dist2 < thresh) {
            msTop4Insert(top, oe | MS_LOCAL_BIT, dist2);
            thresh = min(top.worst, MS_CREASE_R2);
        }
    }
}

inline void msPullEdgeNeighbors(
    uint re, uint count, uint stepIdx, bool useExtra, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const uint4* reordEdgeAdj4, device const uint4* reordEdgeAdjExtra4,
    device const uint4* eeTop4In, device const uint4* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, thread Top4& top
) {
    uint secSlot = 1u + (stepIdx % 3u);
    uint4 a0 = reordEdgeAdj4[re];
    uint4 a1 = (useExtra && ((stepIdx & 1u) != 0u || count > 4u)) ? reordEdgeAdjExtra4[re] : uint4(MS_INVALID_ID);
    uint rot = ((stepIdx >> 1u) & 1u) << 1u;
    uint lastCand = MS_INVALID_ID;
    for (uint k = 0u; k < count && top.worst > 0.0f; k++) {
        uint ne;
        if (!useExtra) {
            ne = msLane4(a0, k);
        } else if (count == 4u) {
            if ((stepIdx & 1u) == 0u) {
                ne = msLane4(a0, k);
            } else if (k < 2u) {
                ne = msLane4(a0, rot + k);
            } else {
                uint cand = msLane4(a1, (rot + (k - 2u)) & 3u);
                ne = (cand < edgeCount) ? cand : msLane4(a0, (rot ^ 2u) + (k - 2u));
            }
        } else {
            ne = (k < 4u) ? msLane4(a0, k) : msLane4(a1, (((stepIdx & 1u) << 1u) + (k - 4u)) & 3u);
        }
        if (ne >= edgeCount) continue;
        uint4 nOwn = eeTop4In[ne];
        if (nOwn.x == MS_INVALID_ID) continue;
        uint c0 = nOwn.x & MS_ID_MASK;
        if (c0 != lastCand) {
            msTestEeCand(qe, c0, edgeCount, vertexCount, 0.0f, 0u, false,
                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
            lastCand = c0;
        }
        uint rawSec = msLane4(nOwn, secSlot);
        if (rawSec == MS_INVALID_ID) rawSec = nOwn.y;
        if (rawSec != MS_INVALID_ID) {
            uint c1 = rawSec & MS_ID_MASK;
            if (c1 != lastCand) {
                msTestEeCand(qe, c1, edgeCount, vertexCount, 0.0f, 0u, false,
                             reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                lastCand = c1;
            }
        }
    }
}

inline void msExpandEdgeWings(
    uint wingLim, uint stepIdx, float revGateSq, uint revSlot, bool expandSec, bool scatP0, bool scatAll,
    thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const uint4* reordEdgeAdj4, device const uint4* reordEdgeAdjExtra4,
    device const uint4* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    device atomic_uint* eeRevOut, thread Top4& top
) {
    uint4 pids = uint4(
        (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
    );
    if (wingLim == 2u) {
        // Split expansion (PR #63): always expand closest entry + one rotating other live Top-4 entry.
        uint rot = 1u + (stepIdx % 3u);
        uint p0 = pids.x;
        uint p1 = msLane4(pids, rot);
        if (p1 >= edgeCount) p1 = pids.y;
        if (p0 < edgeCount) {
            msTestEeQuad(reordEdgeAdj4[p0], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot, scatP0,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            if (expandSec) {
                uint4 s0 = reordEdgeAdjExtra4[p0];
                uint off = (stepIdx & 1u) << 1u;
                msTestEeCand(qe, msLane4(s0, off), edgeCount, vertexCount, revGateSq, revSlot + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                msTestEeCand(qe, msLane4(s0, off + 1u), edgeCount, vertexCount, revGateSq, revSlot + 3u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
        if (p1 < edgeCount && p1 != p0) {
            msTestEeQuad(reordEdgeAdj4[p1], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + 1u, scatAll,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        return;
    }
    for (uint pi = 0u; pi < wingLim; pi++) {
        uint pid = msLane4(pids, pi);
        if (pid < edgeCount) {
            msTestEeQuad(reordEdgeAdj4[pid], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi, scatAll,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            if (expandSec) {
                msTestEeQuad(reordEdgeAdjExtra4[pid], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
    }
}

inline void msEmitEeTop4(
    bool doEmit, uint origE, uint lane, uint maxEePairs, thread const Top4& top,
    device const uint4* reordEdgeInfo, device atomic_uint* pairCounts,
    device uint* eePair0, device uint* eePair1
) {
    uint eB0 = MS_INVALID_ID, eB1 = MS_INVALID_ID, eB2 = MS_INVALID_ID, eB3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        uint ids[4] = { top.b0, top.b1, top.b2, top.b3 };
        for (uint k = 0u; k < 4u; k++) {
            if (ids[k] != MS_INVALID_ID) {
                uint o = reordEdgeInfo[ids[k] & MS_ID_MASK].z;
                if (o > origE) {
                    if (cnt == 0u) eB0 = o; else if (cnt == 1u) eB1 = o; else if (cnt == 2u) eB2 = o; else eB3 = o;
                    cnt++;
                }
            }
        }
    }
    msEmitSimdPairs(lane, cnt, origE, eB0, origE, eB1, origE, eB2, origE, eB3,
                    maxEePairs, &pairCounts[1], eePair0, eePair1);
}

// ============================================================================
// Kernel 5: Discovery EE (runs on discovery & CFL-triggered steps)
// ============================================================================
kernel void ms_query_ee(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* reordEdgeInfo [[buffer(2)]],
    device const uint4* vtTop4Slot [[buffer(3)]],
    device const uint4* meshletFaceReordEdges4 [[buffer(4)]], // (e0, e1, e2, maxOrigE)
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* eePair0 [[buffer(7)]],
    device uint* eePair1 [[buffer(8)]],
    device const uint4* eeTop4In [[buffer(9)]],
    device uint4* eeTop4Out [[buffer(10)]],
    device uint4* eeRevIn [[buffer(11)]],
    device atomic_uint* eeRevOut [[buffer(12)]],
    device const uint4* reordEdgeAdj4 [[buffer(13)]],
#if MS_HIGH_RECALL
    device const uint4* reordEdgeAdjExtra4 [[buffer(14)]],
    device atomic_uint* doDiscFlag [[buffer(15)]],
    device const uint4* reordEdgeHop4 [[buffer(16)]],
    device const uint4* reordEdgeCrease4 [[buffer(17)]],
#else
    device atomic_uint* doDiscFlag [[buffer(14)]],
    device const uint4* reordEdgeHop4 [[buffer(15)]],
#endif
    uint re [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
#if MS_HIGH_RECALL
    uint readRev = 1u;
#else
    if (re == 0u) atomic_store_explicit(&doDiscFlag[2u + (u.flagSlot ^ 1u)], 1u, memory_order_relaxed);
    uint readRev = atomic_load_explicit(&doDiscFlag[2u + u.flagSlot], memory_order_relaxed);
#endif

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint origE = 0u;

    if (re < u.edgeCount) {
        uint4 eInfo = reordEdgeInfo[re];
        uint u0 = eInfo.x, u1 = eInfo.y, vCnt = eInfo.w & 0xFFu;
        origE = eInfo.z;
        uint vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            uint maxSlot = u.meshletCount * 32u;
            uint4 vt0 = vtTop4Slot[u0] & MS_ID_MASK, vt1 = vtTop4Slot[u1] & MS_ID_MASK;
            uint4 own = eeTop4In[re];
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);
            bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);

            if (vt0.x >= maxSlot && vt1.x >= maxSlot && own.x == MS_INVALID_ID && !hasRev && !hasVirt) {
                eeTop4Out[re] = uint4(MS_INVALID_ID);
            } else {
                QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                float r2 = u.queryRadiusSq;
#if MS_HIGH_RECALL
                float revGateSq = r2;
#else
                float revGateSq = r2 * MS_EE_REVGATE_SCALE_SQ;
#endif
                uint revSlot = ((re * 2654435761u) + u.stepIdx) & 3u;

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
#if MS_HIGH_RECALL
                msPullEdgeNeighbors(re, 6u, u.stepIdx, true, qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, top);
#endif

                // VT faces from endpoints (u0, u1) + interior virtual samples
                uint totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
                uint prevF = MS_INVALID_ID;
                for (uint qi = 0u; qi < totalQ; qi++) {
                    uint4 vts = (qi == 0u) ? vt0 : ((qi == 1u) ? vt1 : uint4(MS_INVALID_ID));
                    if (qi >= 2u) {
                        uint sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        vts = vtTop4Slot[sv] & MS_ID_MASK;
                    }
                    for (uint fj = 0u; fj < 4u; fj++) {
                        uint fSlot = msLane4(vts, fj);
                        if (fSlot >= maxSlot) continue;
                        if (qi == 1u && any(vt0 == fSlot)) continue;
                        if (qi >= 2u && (fSlot == prevF || fSlot == vt0.x || fSlot == vt1.x)) continue;
                        prevF = fSlot;
                        bool doScat = (fj <= 1u);
                        uint4 fe4 = meshletFaceReordEdges4[fSlot];
                        if (fe4.w <= origE && !doScat) continue;
                        uint rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe4, 3u, qe, u.edgeCount, u.vertexCount, revGateSq, rs, doScat, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                    }
                }

#if MS_HIGH_RECALL
                uint4 crease4 = reordEdgeCrease4[re];
                if (crease4.x < u.edgeCount) {
                    msTestEeCreaseQuad(crease4, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                }
#endif

                // Topological 2-ring fallback when slots remain open
                if (top.worst == r2) {
                    uint4 hop4 = reordEdgeHop4[re];
                    if (hop4.x < u.edgeCount) {
                        msTestEeQuad(hop4, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    }
                }

                msTop4PromoteTop2(top);
                uint wingLim = (vCnt > 0u) ? 4u : 2u;
#if MS_HIGH_RECALL
                msExpandEdgeWings(wingLim, u.stepIdx, revGateSq, revSlot, true, true, true,
                                  qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                  reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
#else
                msExpandEdgeWings(wingLim, u.stepIdx, 0.0f, 0u, false, false, false,
                                  qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, nullptr,
                                  reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
#endif
                msTop4PromoteBest(top);
                eeTop4Out[re] = uint4(top.b0, top.b1, top.b2, top.b3);
                doEmit = true;
            }
        } else {
            eeTop4Out[re] = uint4(MS_INVALID_ID);
        }
    }

    msEmitEeTop4(doEmit, origE, lane, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Kernel 6: Amortized Reuse EE (clean CFL steps only)
// ============================================================================
kernel void ms_reuse_ee(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* reordEdgeInfo [[buffer(2)]],
    device const uint4* vtTop4Slot [[buffer(3)]],
    device const uint4* meshletFaceReordEdges4 [[buffer(4)]],
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* eePair0 [[buffer(7)]],
    device uint* eePair1 [[buffer(8)]],
    device const uint4* eeTop4In [[buffer(9)]],
    device uint4* eeTop4Out [[buffer(10)]],
    device uint4* eeRevIn [[buffer(11)]],
#if MS_HIGH_RECALL
    device atomic_uint* eeRevOut [[buffer(12)]],
    device const uint4* reordEdgeAdj4 [[buffer(13)]],
    device const uint4* reordEdgeAdjExtra4 [[buffer(14)]],
    device atomic_uint* doDiscFlag [[buffer(15)]],
#else
    device const uint4* reordEdgeAdj4 [[buffer(12)]],
    device atomic_uint* doDiscFlag [[buffer(13)]],
#endif
    uint re [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) != 0u) return;
#if MS_HIGH_RECALL
    uint readRev = 1u;
#else
    uint readRev = atomic_load_explicit(&doDiscFlag[2u + u.flagSlot], memory_order_relaxed);
#endif

    bool active = (re < u.edgeCount);
    uint4 own = active ? eeTop4In[re] : uint4(MS_INVALID_ID);
    uint own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    uint simdN1 = simd_shuffle_xor(own0Id, 1);

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint origE = 0u;

    if (active) {
        uint4 eInfo = reordEdgeInfo[re];
        uint u0 = eInfo.x, u1 = eInfo.y, vCnt = eInfo.w & 0xFFu;
        origE = eInfo.z;
        uint vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);
            uint maxSlot = u.meshletCount * 32u;
            uint vt0x = vtTop4Slot[u0].x & MS_ID_MASK, vt1x = vtTop4Slot[u1].x & MS_ID_MASK;
            uint4 fe0 = (vt0x < maxSlot) ? meshletFaceReordEdges4[vt0x] : uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            uint4 fe1 = (vt1x < maxSlot && vt1x != vt0x) ? meshletFaceReordEdges4[vt1x] : uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            bool fe0Ok = (fe0.w > origE), fe1Ok = (fe1.w > origE);
            bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);

            bool skip = own.x == MS_INVALID_ID && !hasRev && simdN1 >= u.edgeCount && !fe0Ok && !fe1Ok && !hasVirt;
            if (skip) {
                uint vt0y = vtTop4Slot[u0].y & MS_ID_MASK, vt1y = vtTop4Slot[u1].y & MS_ID_MASK;
                skip = (vt0y >= maxSlot || meshletFaceReordEdges4[vt0y].w <= origE)
                    && (vt1y >= maxSlot || meshletFaceReordEdges4[vt1y].w <= origE);
            }
            if (skip) {
#if MS_HIGH_RECALL
                if (vt0x < maxSlot || vt1x < maxSlot) {
                    QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                    uint revSlot = ((re * 2654435761u) + u.stepIdx) & 3u;
                    if (vt0x < maxSlot) msTestEeQuad(fe0, 3u, qe, u.edgeCount, u.vertexCount, u.queryRadiusSq, revSlot, true, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                    if (vt1x < maxSlot && vt1x != vt0x) msTestEeQuad(fe1, 3u, qe, u.edgeCount, u.vertexCount, u.queryRadiusSq, revSlot + 1u, true, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                }
#endif
                eeTop4Out[re] = uint4(MS_INVALID_ID);
            } else {
                QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                float r2 = u.queryRadiusSq;
#if MS_HIGH_RECALL
                uint revSlot = ((re * 2654435761u) + u.stepIdx) & 3u;
                bool evenStep = ((u.stepIdx & 1u) == 0u);
#endif

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);

                // Current-step VT faces: top-2 in fast mode; + rotating {2,3} & reverse scatter in high-recall mode
                uint totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
                uint prevF = MS_INVALID_ID;
                for (uint qi = 0u; qi < totalQ; qi++) {
                    uint4 vts;
                    if (qi == 0u)      vts = vtTop4Slot[u0] & MS_ID_MASK;
                    else if (qi == 1u) vts = vtTop4Slot[u1] & MS_ID_MASK;
                    else {
                        uint sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        vts = vtTop4Slot[sv] & MS_ID_MASK;
                    }
#if MS_HIGH_RECALL
                    uint fLim = (qi < 2u) ? 3u : 2u;
#else
                    uint fLim = 2u;
#endif
                    for (uint fj = 0u; fj < fLim; fj++) {
#if MS_HIGH_RECALL
                        uint fSlot = (fj == 0u) ? vts.x : ((fj == 1u) ? vts.y : (evenStep ? vts.z : vts.w));
#else
                        uint fSlot = (fj == 0u) ? vts.x : vts.y;
#endif
                        if (fSlot >= maxSlot) continue;
                        if (fSlot == prevF || (qi >= 1u && fSlot == vt0x) || (qi >= 2u && fSlot == vt1x)) continue;
                        prevF = fSlot;
#if MS_HIGH_RECALL
                        bool doScat = (fj == 0u) || (fj == 1u && evenStep);
                        uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : meshletFaceReordEdges4[fSlot]);
                        if (fe.w <= origE && !doScat) continue;
#else
                        uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : meshletFaceReordEdges4[fSlot]);
                        if (fe.w <= origE) continue;
#endif
                        if (qi == 1u && fj == 0u && fe0Ok) {
                            if (fe.x == fe0.x || fe.x == fe0.y || fe.x == fe0.z) fe.x = MS_INVALID_ID;
                            if (fe.y == fe0.x || fe.y == fe0.y || fe.y == fe0.z) fe.y = MS_INVALID_ID;
                            if (fe.z == fe0.x || fe.z == fe0.y || fe.z == fe0.z) fe.z = MS_INVALID_ID;
                        }
#if MS_HIGH_RECALL
                        uint rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, r2, rs, doScat,
                                     reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
#else
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
#endif
                    }
                }

#if !MS_HIGH_RECALL
                // Fast mode: also test the 3rd/4th cached VT faces of the two edge endpoints (Reuse4).
                // Separate pass keeps the shared face loop unchanged; virtual samples stay at 2 faces.
                {
                    uint4 ep0 = vtTop4Slot[u0] & MS_ID_MASK;
                    uint4 ep1 = vtTop4Slot[u1] & MS_ID_MASK;
                    uint4 extra = uint4(ep0.z, ep0.w, ep1.z, ep1.w);
                    for (uint k = 0u; k < 4u; k++) {
                        uint fSlot = extra[k];
                        if (fSlot >= maxSlot || fSlot == vt0x || fSlot == vt1x) continue;
                        if (k >= 2u && (fSlot == ep0.z || fSlot == ep0.w)) continue;
                        uint4 fe = meshletFaceReordEdges4[fSlot];
                        if (fe.w <= origE) continue;
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    }
                }
#endif

                // Topological neighbor propagation (ST-kNN Graph-JFA): pull rotating top-2 from 4 adjacent edges.
#if MS_HIGH_RECALL
                msPullEdgeNeighbors(re, 4u, u.stepIdx, true, qe, u.edgeCount, u.vertexCount,
                                    reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, top);
#else
                msPullEdgeNeighbors(re, 4u, u.stepIdx, false, qe, u.edgeCount, u.vertexCount,
                                    reordEdgeAdj4, nullptr, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, top);
#endif

                msTop4PromoteTop2(top);
                if (simdN1 < u.edgeCount && (vCnt > 0u || top.worst == r2 || top.d0 < 0.72f * r2)) {
                    msTestEeCand(qe, simdN1, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }
#if MS_HIGH_RECALL
                if (top.b0 != MS_INVALID_ID) {
                    msExpandEdgeWings((vCnt > 0u) ? 4u : 2u, u.stepIdx, r2, revSlot,
                                      false, evenStep, false,
                                      qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                      reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                }
#else
                if (vCnt > 0u || top.d0 < 0.72f * r2) {
                    msExpandEdgeWings((vCnt > 0u) ? 4u : 2u, u.stepIdx, 0.0f, 0u,
                                      false, false, false,
                                      qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, nullptr,
                                      reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }
#endif

                msTop4PromoteBest(top);
                eeTop4Out[re] = uint4(top.b0, top.b1, top.b2, top.b3);
                doEmit = true;
            }
        } else {
            eeTop4Out[re] = uint4(MS_INVALID_ID);
        }
    }

    msEmitEeTop4(doEmit, origE, lane, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}
