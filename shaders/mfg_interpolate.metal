#include <metal_stdlib>
using namespace metal;

// v1.5: compile-time burst specialization. FC_BURST_COUNT == 0 selects the
// dynamic fallback (p.out_count / p.has_depth / p.has_depth_prev); 1..9 fixes
// the output count per pipeline so dead output writes and splat slices vanish.
constant uint FC_BURST_COUNT [[function_constant(0)]];
constant bool FC_HAS_DEPTH [[function_constant(1)]];
constant bool FC_HAS_DEPTH_PREV [[function_constant(2)]];

struct MfgParams {
    uint width;
    uint height;
    float t;                 // Interpolation factor in (0, 1)
    float mv_scale_x;
    float mv_scale_y;
    uint has_depth;
    uint reversed_z;
    float mv_gain;             // multiplier applied to the prepared MV field (0.5 for hierarchical x4)
    float ghosting_strictness; // [0, 1] anti-ghosting aggressiveness
    float mv_divergence_px;    // silhouette divergence threshold in pixels
    float photometric_floor;   // reserved (0 -> derived from ghosting_strictness)
    uint has_depth_prev;
    uint has_mv_prev;          // v0.8: previous-frame prepared MV history is valid
    float accel_damping;       // v0.8: damped 2nd-order acceleration strength (default 0.45)
    float inv_width;           // v1.0: precomputed 1.0f / width
    float inv_height;          // v1.0: precomputed 1.0f / height
    float out_t[9];            // v1.0: exact host-computed burst timestamps
    uint out_count;            // v1.0: number of burst outputs (1..9)
    uint _pad_burst;
    float t_full;              // v1.1: global output timestamp in (0,1); 0 -> legacy t
    uint splat_w;              // v1.2: half-res forward MV splat width (<= 1023)
    uint splat_h;              // v1.2: half-res forward MV splat height (<= 1023)
    uint splat_slice_stride;   // v1.2: splat_w * splat_h
    uint has_splat;            // v1.2: splat table valid and bound
};
static_assert(sizeof(MfgParams) == 128, "MfgParams layout must match src/metal_mfg.m");

struct MfgSplatParams {
    uint splat_w;
    uint splat_h;
    uint slice_stride;
    uint out_count;
    uint has_depth;
    uint reversed_z;
    uint is_extrap;
    uint full_w;
    uint full_h;
    float mv_gain;
    float out_t[9];
};
static_assert(sizeof(MfgSplatParams) == 76, "MfgSplatParams layout must match src/metal_mfg.m");

struct MfgFlowParams {
    uint full_w;
    uint full_h;
    uint half_w;
    uint half_h;
    uint coarse_w;
    uint coarse_h;
    uint match_w;
    uint match_h;
};

// MV convention probe parameters (see mfg_calib_probe).
struct MfgCalibParams {
    uint full_w;
    uint full_h;
    uint grid_w;
    uint grid_h;
    uint stride;
    uint groups_x;
    uint _pad0;
    uint _pad1;
};

// Scene-cut / camera-teleport guard state written by mfg_scene_cut_probe
// (16 bytes) and consumed by the synthesis kernels on the GPU with zero CPU sync.
struct MfgCutState {
    uint is_cut;
    float mean_residual;
    float mean_luma_diff;
    uint pad;
};

// Scene-cut probe parameters (see mfg_scene_cut_probe).
struct MfgCutParams {
    uint width;
    uint height;
    float cut_threshold;
    uint _pad;
};


// ---------------------------------------------------------------------------
// v1.2: atomic closest-depth forward MV splat.
// v1.3: quarter-resolution L2-resident splat table (480x270 @ 1080p = 4.6 MB
// for 9 slices), vectorized uint4 clear and read-before-atomic updates.
//
// Every source cell (curr frame lattice) writes a 12-bit monotonic
// closer-is-larger priority key + its 10-bit source coordinates into the
// output cell where the motion carries it at each output timestamp. The
// synthesis kernels then consult the winning closest surface instead of the
// current pixel's (possibly background) motion vector, eliminating fast-moving
// object stutter/teleporting at intermediate timestamps.
// ---------------------------------------------------------------------------
static inline uint mfg_depth_key(float d, uint reversed_z) {
    const float d_norm = (reversed_z != 0u) ? saturate(d) : (1.0f - saturate(d));
    return 1u + uint(clamp(sqrt(d_norm) * 4094.0f, 0.0f, 4094.0f));
}

kernel void mfg_splat_clear(
    constant MfgSplatParams &p [[buffer(0)]],
    device uint4 *splat_buf4 [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = p.out_count * p.slice_stride;
    const uint n4 = (total + 3u) >> 2u;
    if (gid < n4) {
        splat_buf4[gid] = uint4(0u);
    }
}

kernel void mfg_splat_mv_burst(
    texture2d<float, access::read> mv_field [[texture(0)]],
    texture2d<float, access::read> depth_tex [[texture(1)]],
    constant MfgSplatParams &p [[buffer(0)]],
    device atomic_uint *splat_buf [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.splat_w || gid.y >= p.splat_h) return;
    const float2 splat_dims = float2(float(p.splat_w), float(p.splat_h));
    const float2 uv_src = (float2(gid) + 0.5f) / splat_dims;
    const int2 mv_dims = int2(int(mv_field.get_width()), int(mv_field.get_height()));
    const int2 mv_pos = clamp(int2(floor(uv_src * float2(mv_dims))),
                              int2(0), mv_dims - int2(1));
    const float2 mv_full = mv_field.read(uint2(mv_pos)).xy;
    uint key;
    if (p.has_depth != 0u) {
        const int2 d_dims = int2(int(depth_tex.get_width()), int(depth_tex.get_height()));
        const int2 d_pos = clamp(int2(floor(uv_src * float2(d_dims))),
                                 int2(0), d_dims - int2(1));
        const float d = depth_tex.read(uint2(d_pos)).x;
        key = mfg_depth_key(d, p.reversed_z);
    } else {
        const float mv_px_len = length(mv_full * float2(float(p.full_w), float(p.full_h)));
        key = 1u + uint(clamp(mv_px_len * 16.0f, 0.0f, 4094.0f));
    }
    const uint packed = (key << 20u) |
                        ((gid.y & 0x3FFu) << 10u) |
                        (gid.x & 0x3FFu);
    // Hoist the per-cell MV displacement into fractional splat-cell units once
    // per source cell instead of recomputing normalized UVs per output slice.
    const float2 step_cell = mv_full * splat_dims;
    const float2 base = float2(gid) + 0.5f;
    for (uint u = 0u; u < p.out_count; ++u) {
        const float shift = (p.is_extrap != 0u) ? (-p.out_t[u]) : (1.0f - p.out_t[u]);
        const float2 dst_pos = base + shift * step_cell;
        if (dst_pos.x >= 0.0f && dst_pos.x < float(p.splat_w) &&
            dst_pos.y >= 0.0f && dst_pos.y < float(p.splat_h)) {
            const uint dx = min(uint(dst_pos.x), p.splat_w - 1u);
            const uint dy = min(uint(dst_pos.y), p.splat_h - 1u);
            const uint idx = u * p.slice_stride + dy * p.splat_w + dx;
            // Read-before-atomic: skip the expensive RMW when a closer/equal
            // surface already owns this cell.
            const uint cur = atomic_load_explicit(&splat_buf[idx], memory_order_relaxed);
            if (cur < packed) {
                atomic_fetch_max_explicit(&splat_buf[idx], packed, memory_order_relaxed);
            }
        }
    }
}

static inline float mfg_luma(float3 c) {
    return dot(c, float3(0.299f, 0.587f, 0.114f));
}

// v1.5: HDR-safe photometric residual normalization. For SDR content
// (all channels <= 1.0) this returns exactly 1.0f, so every SDR residual and
// threshold remains bit-identical. For HDR highlights (> 1.0) the residual is
// normalized by the peak linear brightness so sub-pixel filtering differences
// on bright emitters stay photometrically proportional instead of falsely
// crossing the hard-selection threshold.
static inline float mfg_hdr_scale(float3 a, float3 b) {
    const float peak = max(max(max(a.r, a.g), a.b),
                           max(max(b.r, b.g), b.b));
    if (peak > 1.0f) return 1.0f / peak;
    return 1.0f;
}

static inline half mfg_hdr_scale_half(half3 a, half3 b) {
    const half peak = max(max(max(a.r, a.g), a.b),
                          max(max(b.r, b.g), b.b));
    if (peak > half(1.0f)) return half(1.0f) / peak;
    return half(1.0f);
}

// ---------------------------------------------------------------------------
// Optical-flow fallback (used when motion_vectors == NULL)
// 2-level coarse-to-fine block matching:
//   Level 0: 1/4-res RGB block matching (evaluated on a 1/8 grid), search radius
//            +/-12 quarter-res pixels (covers +/-48px @1080p)
//   Level 1: 1/2-res refinement, search radius +/-1 around the upsampled coarse
//            field (captures sub-coarse-cell motion on the half-res grid)
//   Upsample: joint-bilateral upsample to full-res flow, guided by curr luma.
// ---------------------------------------------------------------------------

// Pass F1: 2x2 box downsample of both color frames to half-res luma.
kernel void mfg_flow_luma_half(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::write> luma_prev [[texture(2)]],
    texture2d<float, access::write> luma_curr [[texture(3)]],
    constant MfgFlowParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.half_w || gid.y >= p.half_h) return;
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 inv_full = float2(1.0f / float(p.full_w), 1.0f / float(p.full_h));
    float3 ap = float3(0.0f);
    float3 ac = float3(0.0f);
    uint2 base = gid * 2u;
    int2 maxp = int2(int(p.full_w) - 1, int(p.full_h) - 1);
    for (uint dy = 0; dy < 2u; ++dy) {
        for (uint dx = 0; dx < 2u; ++dx) {
            int2 fp = clamp(int2(base + uint2(dx, dy)), int2(0), maxp);
            float2 uv = (float2(fp) + 0.5f) * inv_full;
            ap += color_prev.sample(nea, uv).rgb;
            ac += color_curr.sample(nea, uv).rgb;
        }
    }
    float3 rp = ap * 0.25f;
    float3 rc = ac * 0.25f;
    luma_prev.write(float4(rp, mfg_luma(rp)), gid);
    luma_curr.write(float4(rc, mfg_luma(rc)), gid);
}

// Pass F2: 2x2 box downsample of half-res RGB to 1/4-res coarse RGB.
kernel void mfg_flow_luma_coarse(
    texture2d<float, access::read> luma_prev_half [[texture(0)]],
    texture2d<float, access::read> luma_curr_half [[texture(1)]],
    texture2d<float, access::write> luma_prev_coarse [[texture(2)]],
    texture2d<float, access::write> luma_curr_coarse [[texture(3)]],
    constant MfgFlowParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.coarse_w || gid.y >= p.coarse_h) return;
    float3 ap = float3(0.0f);
    float3 ac = float3(0.0f);
    int2 maxp = int2(int(p.half_w) - 1, int(p.half_h) - 1);
    uint2 base = gid * 2u;
    for (uint dy = 0; dy < 2u; ++dy) {
        for (uint dx = 0; dx < 2u; ++dx) {
            int2 hp = clamp(int2(base + uint2(dx, dy)), int2(0), maxp);
            ap += luma_prev_half.read(uint2(hp)).rgb;
            ac += luma_curr_half.read(uint2(hp)).rgb;
        }
    }
    float3 rp = ap * 0.25f;
    float3 rc = ac * 0.25f;
    luma_prev_coarse.write(float4(rp, mfg_luma(rp)), gid);
    luma_curr_coarse.write(float4(rc, mfg_luma(rc)), gid);
}

static inline half3 mfg_read_rgb_clamped_half(
    texture2d<half, access::read> tex,
    int2 pos,
    int2 maxp
) {
    return tex.read(uint2(clamp(pos, int2(0), maxp))).rgb;
}

// Pass F3: coarse block matching on the 1/4-res RGB pyramid. Evaluated on a
// 1/8-resolution grid (one thread per 2x2 quarter-res block) with quarter-res
// displacement precision, which avoids periodic aliasing while staying fast.
// v1.4: half-precision RGB reads + SAD (2x ALU throughput on Apple Silicon).
kernel void mfg_flow_match_coarse(
    texture2d<half, access::read> luma_prev [[texture(0)]],
    texture2d<half, access::read> luma_curr [[texture(1)]],
    texture2d<float, access::write> flow_coarse [[texture(2)]],
    constant MfgFlowParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.match_w || gid.y >= p.match_h) return;
    int2 maxp = int2(int(p.coarse_w) - 1, int(p.coarse_h) - 1);
    int2 cp = int2(gid) * 2;
    // 2x2 patch on the 1/4-res grid (8x8 full-res footprint). Matching on all
    // three color channels avoids photometric cancellation aliases.
    const half3 c00 = mfg_read_rgb_clamped_half(luma_curr, cp, maxp);
    const half3 c10 = mfg_read_rgb_clamped_half(luma_curr, cp + int2(1, 0), maxp);
    const half3 c01 = mfg_read_rgb_clamped_half(luma_curr, cp + int2(0, 1), maxp);
    const half3 c11 = mfg_read_rgb_clamped_half(luma_curr, cp + int2(1, 1), maxp);

    const int R = 12;
    half best_sad = half(65504.0f);
    int2 best = int2(0);
    // Hierarchical search: stride-2 sweep over +/-48px, then +/-1 quarter-res
    // refinement. ~3.5x fewer candidates than exhaustive with identical accuracy
    // because the correlation surface is smooth at 1/4 resolution.
    for (int dy = -R; dy <= R; dy += 2) {
        for (int dx = -R; dx <= R; dx += 2) {
            int2 base = cp + int2(dx, dy);
            const half3 p00 = mfg_read_rgb_clamped_half(luma_prev, base, maxp);
            const half3 p10 = mfg_read_rgb_clamped_half(luma_prev, base + int2(1, 0), maxp);
            const half3 p01 = mfg_read_rgb_clamped_half(luma_prev, base + int2(0, 1), maxp);
            const half3 p11 = mfg_read_rgb_clamped_half(luma_prev, base + int2(1, 1), maxp);
            const half3 d00 = abs(c00 - p00);
            const half3 d10 = abs(c10 - p10);
            const half3 d01 = abs(c01 - p01);
            const half3 d11 = abs(c11 - p11);
            half sad = (d00.x + d00.y + d00.z) + (d10.x + d10.y + d10.z) +
                       (d01.x + d01.y + d01.z) + (d11.x + d11.y + d11.z);
            // Small displacement penalty regularizes flat/ambiguous regions.
            sad += half(0.0015f) * half(float(abs(dx) + abs(dy)));
            if (sad < best_sad) {
                best_sad = sad;
                best = int2(dx, dy);
            }
        }
    }
    int2 coarse_best = best;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            int2 cand = coarse_best + int2(ox, oy);
            if (abs(cand.x) > R || abs(cand.y) > R) continue;
            int2 base = cp + cand;
            const half3 p00 = mfg_read_rgb_clamped_half(luma_prev, base, maxp);
            const half3 p10 = mfg_read_rgb_clamped_half(luma_prev, base + int2(1, 0), maxp);
            const half3 p01 = mfg_read_rgb_clamped_half(luma_prev, base + int2(0, 1), maxp);
            const half3 p11 = mfg_read_rgb_clamped_half(luma_prev, base + int2(1, 1), maxp);
            const half3 d00 = abs(c00 - p00);
            const half3 d10 = abs(c10 - p10);
            const half3 d01 = abs(c01 - p01);
            const half3 d11 = abs(c11 - p11);
            half sad = (d00.x + d00.y + d00.z) + (d10.x + d10.y + d10.z) +
                       (d01.x + d01.y + d01.z) + (d11.x + d11.y + d11.z);
            sad += half(0.0015f) * half(float(abs(cand.x) + abs(cand.y)));
            if (sad < best_sad) {
                best_sad = sad;
                best = cand;
            }
        }
    }
    // Candidate step is one 1/4-res pixel = 4 full-res pixels.
    float2 mv_uv = float2(float(best.x) * 4.0f / float(p.full_w),
                          float(best.y) * 4.0f / float(p.full_h));
    flow_coarse.write(float4(mv_uv, 0.0f, 1.0f), gid);
}

// Pass F4: half-res refinement around the bilinearly upsampled coarse field.
kernel void mfg_flow_match_fine(
    texture2d<half, access::sample> luma_prev [[texture(0)]],
    texture2d<half, access::sample> luma_curr [[texture(1)]],
    texture2d<float, access::sample> flow_coarse [[texture(2)]],
    texture2d<float, access::write> flow_half [[texture(3)]],
    constant MfgFlowParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.half_w || gid.y >= p.half_h) return;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 inv_half = float2(1.0f / float(p.half_w), 1.0f / float(p.half_h));
    float2 uv = (float2(gid) + 0.5f) * inv_half;

    float2 base_uv = flow_coarse.sample(lin, uv).xy;
    float2 base_px = base_uv * float2(float(p.half_w), float(p.half_h));
    float2 patch_off[4] = {
        float2(-0.5f, -0.5f), float2(0.5f, -0.5f),
        float2(-0.5f, 0.5f), float2(0.5f, 0.5f)
    };
    half cur[4];
    for (int i = 0; i < 4; ++i) {
        cur[i] = luma_curr.sample(lin, clamp(uv + patch_off[i] * inv_half, float2(0.0f), float2(1.0f))).a;
    }

    const int R = 1;
    half best_sad = half(65504.0f);
    float2 best_uv = base_uv;
    for (int dy = -R; dy <= R; ++dy) {
        for (int dx = -R; dx <= R; ++dx) {
            float2 disp_uv = (base_px + float2(float(dx), float(dy))) * inv_half;
            half sad = half(0.0f);
            for (int i = 0; i < 4; ++i) {
                float2 puv = clamp(uv + disp_uv + patch_off[i] * inv_half, float2(0.0f), float2(1.0f));
                sad += abs(cur[i] - luma_prev.sample(lin, puv).a);
            }
            sad += half(0.0003f) * half(float(abs(dx) + abs(dy)));
            if (sad < best_sad) {
                best_sad = sad;
                best_uv = disp_uv;
            }
        }
    }
    flow_half.write(float4(best_uv, 0.0f, 1.0f), gid);
}

// Pass F5: joint-bilateral upsample of half-res flow to full-res, guided by
// curr luma so flow edges snap to object silhouettes instead of blurring.
kernel void mfg_flow_upsample_full(
    texture2d<float, access::sample> flow_half [[texture(0)]],
    texture2d<half, access::sample> guide_luma [[texture(1)]],
    texture2d<float, access::write> flow_full [[texture(2)]],
    texture2d<float, access::read> flow_half_r [[texture(3)]],
    texture2d<half, access::read> guide_luma_r [[texture(4)]],
    constant MfgFlowParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.full_w || gid.y >= p.full_h) return;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) * float2(1.0f / float(p.full_w), 1.0f / float(p.full_h));
    float2 half_dims = float2(float(p.half_w), float(p.half_h));
    float2 hp = uv * half_dims - 0.5f; // half-res pixel-center coordinate
    int2 base = int2(floor(hp + 0.5f));
    int2 maxp = int2(int(p.half_w) - 1, int(p.half_h) - 1);
    half center_l = guide_luma.sample(lin, uv).a;

    float2 acc = float2(0.0f);
    half wsum = half(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = base + int2(dx, dy);
            int2 qc = clamp(q, int2(0), maxp);
            float2 mv = flow_half_r.read(uint2(qc)).xy;
            half l = guide_luma_r.read(uint2(qc)).a;
            float2 d = float2(q) - hp;
            half ws = exp(-half(dot(d, d)) * half(0.5f));
            half wl = exp(-abs(l - center_l) * half(14.0f));
            half w = ws * wl;
            acc += float2(mv) * float(w);
            wsum += w;
        }
    }
    if (wsum < half(1e-4f)) {
        acc = flow_half.sample(lin, uv).xy;
        wsum = half(1.0f);
    }
    flow_full.write(float4(acc / float(wsum), 0.0f, 1.0f), gid);
}

// ---------------------------------------------------------------------------
// Engine-agnostic motion-vector convention probe.
//
// Engines disagree about (a) the sign convention of the screen-space motion vector
// (prev->curr vs curr->prev), (b) the Y axis direction (top-left vs bottom-left
// origin) and (c) the unit (normalized UV vs pixels). Instead of asking the game to
// describe its convention, we measure it: for a strided grid of pixels we warp the
// previous frame with the raw motion vector scaled by each of the 8 candidate
// conventions and keep the one with the lowest mean photometric error against the
// current frame.
//
// candidate index bits: 0 = sign_x (0 -> -1, 1 -> +1)
//                       1 = sign_y (0 -> -1, 1 -> +1)
//                       2 = unit    (0 -> UV 1.0, 1 -> pixels 1/W, 1/H)
//
// One probe dispatch costs ~0.02 ms @ 1080p on an M4 Max because only every 4th
// pixel is sampled and the samples are accumulated per threadgroup before a single
// 8-float partial is written per group (no atomics, no extra reduction pass).
// ---------------------------------------------------------------------------
kernel void mfg_calib_probe(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_tex [[texture(2)]],
    constant MfgCalibParams &p [[buffer(0)]],
    device float *partials [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint ti [[thread_index_in_threadgroup]]
) {
    constexpr uint TG = 256u;
    threadgroup float tg[8u * TG];

    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);

    float err[8];
    for (uint c = 0; c < 8u; ++c) err[c] = 0.0f;

    if (gid.x < p.grid_w && gid.y < p.grid_h) {
        float2 inv_full = float2(1.0f / float(p.full_w), 1.0f / float(p.full_h));
        float2 uv = (float2(gid * p.stride) + 0.5f) * inv_full;
        float3 cur = color_curr.sample(nea, uv).rgb;
        float2 raw = mv_tex.sample(nea, uv).xy;

        constexpr float sign_of[2] = {-1.0f, 1.0f};

        // Candidate 0..3: normalized-UV unit. Candidate 4..7: pixel unit.
        for (uint c = 0; c < 8u; ++c) {
            float ox = sign_of[(c >> 0u) & 1u];
            float oy = sign_of[(c >> 1u) & 1u];
            float2 scale = ((c >> 2u) & 1u) ? inv_full : float2(1.0f);
            float2 uv_p = clamp(uv + raw * scale * float2(ox, oy), float2(0.0f), float2(1.0f));
            float3 pr = color_prev.sample(lin, uv_p).rgb;
            float3 d = abs(pr - cur);
            err[c] = dot(d, float3(0.299f, 0.587f, 0.114f)) +
                     0.5f * max(max(d.r, d.g), d.b);
        }
    }

    for (uint c = 0; c < 8u; ++c) tg[c * TG + ti] = err[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ti < 8u) {
        float sum = 0.0f;
        for (uint k = 0; k < TG; ++k) sum += tg[ti * TG + k];
        partials[((uint)(tgid.y * p.groups_x + tgid.x)) * 8u + ti] = sum;
    }
}

// ---------------------------------------------------------------------------
// Scene-cut / camera-teleport probe (v0.9).
//
// Single threadgroup of 32x18 = 576 threads performs a parallel reduction over
// a strided quarter of the frame in threadgroup memory and writes one 16-byte
// MfgCutState to a shared device buffer. No CPU readback / sync is needed: the
// synthesis kernels consume the buffer directly on the GPU in the same command
// buffer. A scene cut requires BOTH the motion-compensated (warped) residual
// AND the unwarped residual to exceed the threshold, so fast motion with valid
// MVs (low warped residual) never false-triggers.
// ---------------------------------------------------------------------------
kernel void mfg_scene_cut_probe(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_field [[texture(2)]],
    constant MfgCutParams &p [[buffer(0)]],
    device MfgCutState *out_state [[buffer(1)]],
    uint ti [[thread_index_in_threadgroup]]
) {
    constexpr uint TG = 576u; // 32 x 18
    threadgroup float tg_warp[TG];
    threadgroup float tg_unwarp[TG];
    threadgroup float tg_count[TG];

    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);

    float sum_warp = 0.0f;
    float sum_unwarp = 0.0f;
    uint cnt = 0u;

    const uint total = p.width * p.height;
    if (total > 0u) {
        const float2 inv_size = float2(1.0f / float(p.width), 1.0f / float(p.height));
        const float3 luma_w = float3(0.299f, 0.587f, 0.114f);
        // 576 uniformly scattered samples via a cheap integer hash (no periodic
        // aliasing on checkerboards / stripes). One sample per thread keeps the
        // single-threadgroup probe well under 0.03 ms at 1080p while still
        // separating a real cut (>0.28) from valid fast motion (<0.08) by >20x
        // the sampling standard error.
        constexpr uint SAMPLES_PER_THREAD = 1u;
        for (uint k = 0u; k < SAMPLES_PER_THREAD; ++k) {
            uint h = (k * TG + ti) * 747796405u + 2891336453u;
            h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
            h ^= (h >> 22u);
            const uint x = h % p.width;
            h = h * 1664525u + 1013904223u;
            const uint y = (h >> 16u) % p.height;
            const float2 uv = (float2(float(x), float(y)) + 0.5f) * inv_size;
            const float3 cur = color_curr.sample(nea, uv).rgb;
            const float2 mv = mv_field.sample(nea, uv).xy;
            const float2 uvp = clamp(uv + mv, float2(0.0f), float2(1.0f));
            const float3 dp = abs(color_prev.sample(lin, uvp).rgb - cur);
            sum_warp += dot(dp, luma_w) + 0.5f * max(max(dp.r, dp.g), dp.b);
            const float3 du = abs(color_prev.sample(lin, uv).rgb - cur);
            sum_unwarp += dot(du, luma_w) + 0.5f * max(max(du.r, du.g), du.b);
            cnt += 1u;
        }
    }

    tg_warp[ti] = sum_warp;
    tg_unwarp[ti] = sum_unwarp;
    tg_count[ti] = float(cnt);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = TG / 2u; stride > 0u; stride >>= 1u) {
        if (ti < stride) {
            tg_warp[ti] += tg_warp[ti + stride];
            tg_unwarp[ti] += tg_unwarp[ti + stride];
            tg_count[ti] += tg_count[ti + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ti == 0u) {
        const float n = tg_count[0];
        const float mean_warp = (n > 0.0f) ? (tg_warp[0] / n) : 0.0f;
        const float mean_unwarp = (n > 0.0f) ? (tg_unwarp[0] / n) : 0.0f;
        MfgCutState state;
        state.is_cut = (mean_warp > p.cut_threshold && mean_unwarp > p.cut_threshold) ? 1u : 0u;
        state.mean_residual = mean_warp;
        state.mean_luma_diff = mean_unwarp;
        state.pad = 0u;
        *out_state = state;
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Depth-edge-aware motion vector dilation & midpoint field.
//
// v1.0: 16x16 threadgroups cooperatively load a 20x20 tile (2-pixel apron) of
// both the raw MV field and depth into threadgroup SRAM. Each output thread then
// reads its 12-tap 5x5 star / 3x3 divergence neighbourhood from SRAM instead of
// issuing up to 21 global MV + 13 global depth fetches. Native-resolution and
// lower-resolution (e.g. 720p) inputs both map through the same tile via
// clamp(floor(uv * tex_size)) nearest sampling, preserving exact semantics.
// All threads must reach the threadgroup barrier; out-of-range threads only
// skip the final store.
// ---------------------------------------------------------------------------
kernel void mfg_prepare_mv(
    texture2d<float, access::read> mv_tex [[texture(0)]],
    texture2d<float, access::read> depth_tex [[texture(1)]],
    texture2d<float, access::write> out_mv [[texture(2)]],
    constant MfgParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half2 tg_mv[20][20];
    threadgroup float tg_d[20][20];

    const int2 out_max = int2(int(p.width) - 1, int(p.height) - 1);
    const float2 inv_size = float2(p.inv_width, p.inv_height);
    const int2 mv_size = int2(int(mv_tex.get_width()), int(mv_tex.get_height()));
    const int2 d_size = int2(int(depth_tex.get_width()), int(depth_tex.get_height()));
    const float2 mv_fsize = float2(mv_size);
    const float2 d_fsize = float2(d_size);
    const bool mv_native = (mv_size.x == int(p.width) && mv_size.y == int(p.height));
    const bool d_native = (d_size.x == int(p.width) && d_size.y == int(p.height));
    const bool has_depth = (p.has_depth != 0u);
    const int2 base = int2(tgid) * 16 - 2;

    const uint ti = lid.y * 16u + lid.x;
    if (mv_native && (!has_depth || d_native)) {
        // Each thread loads its own output pixel (tile centre), then the first
        // 144 threads load the 2-pixel apron: 2 top rows, 2 bottom rows and
        // 16x4 side columns = 144 border cells (400 cells total, 1.56/thread).
        const int2 ci = clamp(int2(tgid) * 16 + int2(lid), int2(0), out_max);
        tg_mv[lid.y + 2u][lid.x + 2u] = half2(mv_tex.read(uint2(ci)).xy);
        if (has_depth) tg_d[lid.y + 2u][lid.x + 2u] = depth_tex.read(uint2(ci)).x;
        if (ti < 144u) {
            uint tx, ty;
            if (ti < 40u) { tx = ti % 20u; ty = ti / 20u; }
            else if (ti < 80u) { uint e = ti - 40u; tx = e % 20u; ty = 18u + e / 20u; }
            else { uint e = ti - 80u; uint row = e & 15u; uint col = e >> 4u;
                   tx = (col < 2u) ? col : (18u + (col - 2u)); ty = 2u + row; }
            const int2 ce = clamp(base + int2(int(tx), int(ty)), int2(0), out_max);
            tg_mv[ty][tx] = half2(mv_tex.read(uint2(ce)).xy);
            if (has_depth) tg_d[ty][tx] = depth_tex.read(uint2(ce)).x;
        }
    } else {
        for (uint k = ti; k < 400u; k += 256u) {
            const uint tx = k % 20u;
            const uint ty = k / 20u;
            const int2 c = base + int2(int(tx), int(ty));
            const float2 uv = clamp((float2(c) + 0.5f) * inv_size,
                                    float2(0.0f), float2(1.0f));
            int2 mc;
            if (mv_native) {
                mc = clamp(c, int2(0), out_max);
            } else {
                mc = clamp(int2(floor(uv * mv_fsize)), int2(0), mv_size - int2(1));
            }
            tg_mv[ty][tx] = half2(mv_tex.read(uint2(mc)).xy);
            if (has_depth) {
                int2 dc;
                if (d_native) {
                    dc = clamp(c, int2(0), out_max);
                } else {
                    dc = clamp(int2(floor(uv * d_fsize)), int2(0), d_size - int2(1));
                }
                tg_d[ty][tx] = depth_tex.read(uint2(dc)).x;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool in_bounds = (gid.x < p.width && gid.y < p.height);
    if (in_bounds) {
        const uint cx = lid.x + 2u;
        const uint cy = lid.y + 2u;
        float2 center_mv = float2(tg_mv[cy][cx]);
        float2 best_mv = center_mv;
        float depth_edge = 0.0f;
        float max_div2 = 0.0f;
        float2 scale = float2(p.mv_scale_x, p.mv_scale_y);
        float2 scale_px = float2(p.mv_scale_x * float(p.width),
                                 p.mv_scale_y * float(p.height));

        if (has_depth) {
            float center_d = tg_d[cy][cx];
            float best_d = center_d;
            float max_rel_diff = 0.0f;
            float inv_depth_scale = 1.0f / max(abs(center_d), 0.05f);
            const float2 center_mv_s = center_mv * scale;
            const float center_mv_len2 = dot(center_mv_s, center_mv_s) * 1.10f;

            // 5x5 cross/star: 3x3 neighbourhood + four +/-2 cardinal taps (12 samples).
            // Thick silhouette edges (2-3 px wide in half-res depth) need the wider
            // radius so background pixels inherit the closest occluder's motion vector
            // instead of leaking background MVs into the foreground edge.
            const int2 taps[12] = {
                int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
                int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1),
                int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2)
            };
#pragma unroll
            for (uint i = 0; i < 12u; ++i) {
                const int tx = int(cx) + taps[i].x;
                const int ty = int(cy) + taps[i].y;
                float d = tg_d[ty][tx];
                float diff = abs(d - center_d);
                max_rel_diff = max(max_rel_diff, diff * inv_depth_scale);

                bool closer = (p.reversed_z != 0u) ? (d > best_d) : (d < best_d);
                if (closer && diff > 0.002f) {
                    float2 nmv = float2(tg_mv[ty][tx]);
                    // Velocity-gated closest-depth dilation: dilate a moving foreground
                    // occluder's MV outward onto slower/static background, but NEVER
                    // overwrite fast-orbiting background pixels around a stationary
                    // 3rd-person character with its ~0 MV (which freezes a 3-4 px halo).
                    float2 nmv_s = nmv * scale;
                    if (dot(nmv_s, nmv_s) > center_mv_len2) {
                        best_d = d;
                        best_mv = nmv;
                    }
                }
            }
            depth_edge = saturate(smoothstep(0.015f, 0.12f, max_rel_diff));
        }

        // Silhouette detection without depth: 3x3 motion-vector divergence against the
        // dilated field, evaluated once per real frame and cached in .w so the cost per
        // interpolated frame stays flat.
        const int2 dtaps[8] = {
            int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
            int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
        };
#pragma unroll
        for (uint di = 0; di < 8u; ++di) {
            {
                const int dx = dtaps[di].x;
                const int dy = dtaps[di].y;
                float2 nmv = float2(tg_mv[int(cy) + dy][int(cx) + dx]);
                float2 dpx = (best_mv - nmv) * scale_px;
                max_div2 = max(max_div2, dot(dpx, dpx));
            }
        }
        const float max_div_px = min(sqrt(max_div2), 1024.0f);

        out_mv.write(float4(best_mv.x * p.mv_scale_x,
                            best_mv.y * p.mv_scale_y,
                            depth_edge,
                            max_div_px), gid);
    }
}

// v1.0 zero-acceleration fast path probe: samples every 4th prepared MV pixel
// and sets the accel flag if any sampled vector differs from the previous
// frame's prepared field. Runs after prepare_mv; when the flag stays 0,
// second-order extrapolation is a no-op and synthesis can skip the branch.
kernel void mfg_accel_probe(
    texture2d<float, access::read> mv_cur [[texture(0)]],
    texture2d<float, access::read> mv_prev [[texture(1)]],
    constant MfgParams &p [[buffer(0)]],
    device atomic_uint *accel_flag [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    threadgroup uint tg_any[256];
    const uint2 pos = gid * 4u;
    bool diff = false;
    if (pos.x < p.width && pos.y < p.height) {
        const float2 a = mv_cur.read(pos).xy;
        const float2 b = mv_prev.read(pos).xy;
        diff = (abs(a.x - b.x) > 1e-4f) || (abs(a.y - b.y) > 1e-4f);
    }
    const uint ti = lid.y * 16u + lid.x;
    tg_any[ti] = diff ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0u) {
        uint any_diff = 0u;
        for (uint k = 0u; k < 256u; ++k) any_diff |= tg_any[k];
        if (any_diff != 0u) {
            atomic_fetch_or_explicit(&accel_flag[0], 1u, memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// Disocclusion helpers: joint bilateral edge-preserving hole fill.
// 8-tap ring with spatial, photometric (squared luma) and depth range weights.
// When filling an exposed background hole, taps from a closer foreground
// surface are strongly rejected (and vice versa) to prevent silhouette halos.
// ---------------------------------------------------------------------------
static inline float3 mfg_bilateral_fill(
    texture2d<float, access::sample> color_tex,
    texture2d<float, access::sample> depth_tex,
    float2 uv,
    float2 inv_size,
    float3 center,
    float center_d,
    bool has_depth,
    bool fill_background,
    bool reversed_z
) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float lc = mfg_luma(center);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    float edge_thresh = max(0.01f, 0.05f * max(abs(center_d), 0.05f));

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 tuv = clamp(uv + float2(float(dx), float(dy)) * 1.25f * inv_size,
                               float2(0.0f), float2(1.0f));
            float3 c = color_tex.sample(lin, tuv).rgb;
            float dl = mfg_luma(c) - lc;
            // Spatial falloff (cardinal taps weighted slightly higher than corners).
            float ws = (dx == 0 || dy == 0) ? 1.0f : 0.7f;
            float w = ws * exp(-(dl * dl) * 40.0f);
            if (has_depth) {
                float dt = depth_tex.sample(nea, tuv).x;
                float dd = abs(dt - center_d);
                w *= exp(-dd * 160.0f);
                bool tap_closer = reversed_z ? (dt > center_d + edge_thresh)
                                             : (dt < center_d - edge_thresh);
                bool tap_farther = reversed_z ? (dt < center_d - edge_thresh)
                                              : (dt > center_d + edge_thresh);
                if (fill_background && tap_closer) w *= 0.01f;
                if (!fill_background && tap_farther) w *= 0.05f;
            }
            acc += c * w;
            wsum += w;
        }
    }
    if (wsum < 1e-5f) return center;
    return acc / wsum;
}

// TAA-style 3x3 neighbourhood colour gamut (min/max per channel) around a
// warped source position. Used to reject phantom colours that fall outside the
// local surface gamut at silhouettes and disocclusions.
static inline void mfg_neighborhood_minmax(
    texture2d<float, access::sample> tex,
    float2 uv,
    float2 inv_size,
    float3 center,
    thread float3 &nmin,
    thread float3 &nmax
) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    nmin = center;
    nmax = center;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 tuv = clamp(uv + float2(float(dx), float(dy)) * inv_size,
                               float2(0.0f), float2(1.0f));
            float3 c = tex.sample(lin, tuv).rgb;
            nmin = min(nmin, c);
            nmax = max(nmax, c);
        }
    }
}

// Stage 2: Bidirectional motion-compensated frame synthesis at arbitrary t in (0, 1).
//
// Anti-ghosting model (v0.4):
//   * Every output pixel has two candidate warped samples: c_prev (previous real
//     frame, warped forward by t * mv) and c_curr (current real frame, warped
//     backward by (1 - t) * mv).
//   * A soft temporal blend mix(c_prev, c_curr, t) is only legal where the two
//     samples agree photometrically AND the motion field is locally continuous.
//     Everywhere else we hard-select a single sample: blending 50/50 there is what
//     produces the double-silhouette "ghosting" artifact.
//   * Which sample wins is decided by depth occlusion order (an exposed background
//     only exists in the current frame; a pixel that the current frame's foreground
//     just covered only exists in the previous frame) and, when no depth is
//     available or the pixel is not on a depth edge, by temporal proximity
//     (t < 0.5 ? c_prev : c_curr).
//   * A hard-selection guard is also armed by high motion-vector divergence inside
//     a 3x3 window, which detects silhouette edges even without depth.
//   * The transition between the hard-selected sample and the soft blend is a
//     smoothstep over the photometric consistency itself, so edges stay bilateral
//     (no halos) while the disoccluded interior never mixes two surfaces.

// v1.2 forward-splat lookup: decodes the winning half-res source cell, samples
// its prepared full-interval MV, and (near disocclusions / static background
// cells) searches the 4 cardinal half-res neighbours for a higher-priority
// moving splat to close 1-cell edge cracks on fast-moving objects.
struct MfgSplatResult {
    uint packed;
    float4 mv_s;
    float2 mv_fwd;
    bool valid;
    bool neighbor_fill;
};

// v1.3: fetch one 6x6-tile splat cell from threadgroup SRAM when the cooperative
// cache is active (standard quarter-res layout), otherwise from the global table.
static inline uint mfg_splat_fetch_cell(
    device const uint *splat_buf,
    threadgroup const uint *tile,
    bool use_tile,
    int2 base_sc,
    uint slice_off,
    int2 q,
    uint splat_w
) {
    if (use_tile) {
        const int tx = q.x - base_sc.x;
        const int ty = q.y - base_sc.y;
        return tile[uint(ty * 6 + tx)];
    }
    return splat_buf[slice_off + uint(q.y) * splat_w + uint(q.x)];
}

static inline MfgSplatResult mfg_lookup_splat_mv(
    device const uint *splat_buf,
    threadgroup const uint *tile,
    bool use_tile,
    int2 base_sc,
    uint tile_moved,
    texture2d<float, access::sample> mv_field,
    texture2d<float, access::sample> depth_tex,
    constant MfgParams &p,
    bool has_depth,
    uint slice_idx,
    int2 sc,
    float2 px_size,
    float residual,
    float lo,
    float2 mv_cur,
    uint back_key
) {
    MfgSplatResult r;
    r.packed = 0u;
    r.mv_s = float4(0.0f);
    r.mv_fwd = float2(0.0f);
    r.valid = false;
    r.neighbor_fill = false;
    if (p.has_splat == 0u || p.splat_w == 0u || p.splat_h == 0u) return r;
    if (use_tile && tile_moved == 0u) return r;
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    const int2 nmin = int2(0);
    const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
    const float2 splat_dims = float2(float(p.splat_w), float(p.splat_h));
    const uint slice_off = slice_idx * p.splat_slice_stride;
    const int2 card[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    uint packed = mfg_splat_fetch_cell(splat_buf, tile, use_tile, base_sc, slice_off,
                                       sc, p.splat_w);
    if (packed == 0u) {
        for (uint i = 0u; i < 4u; ++i) {
            const int2 q = clamp(sc + card[i], nmin, nmax);
            const uint np = mfg_splat_fetch_cell(splat_buf, tile, use_tile, base_sc,
                                                 slice_off, q, p.splat_w);
            packed = max(packed, np);
        }
    }
    if (packed == 0u) return r;
    uint src_x = packed & 0x3FFu;
    uint src_y = (packed >> 10u) & 0x3FFu;
    const bool self_cell = (src_x == uint(sc.x) && src_y == uint(sc.y));
    if (self_cell && !(residual > lo && length(mv_cur * px_size) <= 1.5f)) {
        // Self-splat: the cell's forward MV is its own backward MV. Nothing to
        // override unless the slow-MV neighbour crack fill below could apply.
        return r;
    }
    // v1.3 fast reject: when the backward warp already matches cleanly and the
    // splatted surface is not strictly closer than our own depth (or, without
    // depth, its MV length is within ~1.5 px of the backward MV), the splat
    // cannot win the acceptance test. Skip the mv_field sample entirely.
    if (residual <= lo * 0.5f) {
        const uint splat_key = packed >> 20u;
        if (has_depth) {
            if (splat_key <= back_key + 2u) return r;
        } else {
            const float mv_px_len = length(mv_cur * px_size);
            const uint mv_key = 1u + uint(clamp(mv_px_len * 16.0f, 0.0f, 4094.0f));
            if (splat_key <= mv_key + 24u) return r;
        }
    }
    float2 src_uv = (float2(float(src_x), float(src_y)) + 0.5f) / splat_dims;
    r.mv_s = mv_field.sample(nea, src_uv);
    r.mv_fwd = r.mv_s.xy * p.mv_gain;
    if (residual > lo && length(r.mv_fwd * px_size) <= 1.5f) {
        uint best_packed = packed;
        MfgSplatResult best = r;
        bool found = false;
        for (uint i = 0u; i < 4u; ++i) {
            const int2 q = clamp(sc + card[i], nmin, nmax);
            const uint np = mfg_splat_fetch_cell(splat_buf, tile, use_tile, base_sc,
                                                 slice_off, q, p.splat_w);
            if (np > best_packed) {
                const uint nsx = np & 0x3FFu;
                const uint nsy = (np >> 10u) & 0x3FFu;
                const float2 nsrc = (float2(float(nsx), float(nsy)) + 0.5f) / splat_dims;
                const float4 nms = mv_field.sample(nea, nsrc);
                const float2 nmv = nms.xy * p.mv_gain;
                if (length(nmv * px_size) > 1.5f) {
                    best_packed = np;
                    best.packed = np;
                    best.mv_s = nms;
                    best.mv_fwd = nmv;
                    best.valid = true;
                    best.neighbor_fill = true;
                    found = true;
                }
            }
        }
        if (found) {
            r = best;
            packed = best_packed;
        }
    }
    r.packed = packed;
    r.valid = true;
    return r;
}

// v1.3 hot path: photometrically consistent, locally non-silhouette pixels
// whose prepared MV is constant at the refinement tap and whose splat lookup
// provably rejects (self / not-closer / static tile) reduce exactly to the
// temporal blend. Keeping this path separate from the general pixel function
// lets the GPU compiler isolate the cold splat/disocclusion/gamut registers.
static inline bool mfg_interpolate_pixel_fast(
    texture2d<float, access::sample> color_prev,
    texture2d<float, access::sample> color_curr,
    texture2d<float, access::sample> mv_field,
    texture2d<float, access::read> mv_read,
    device const uint *splat_buf,
    threadgroup const uint *tile,
    bool use_tile,
    int2 base_sc,
    uint tile_moved,
    uint tile_max_key,
    constant MfgParams &p,
    bool has_depth,
    bool has_depth_prev,
    float2 uv,
    float4 mv_s0,
    float t,
    uint slice_idx,
    uint here_depth_key,
    int2 splat_sc,
    thread float3 &out_rgb
) {
    if (has_depth_prev) return false;
    const float div_thresh = p.mv_divergence_px;
    if (mv_s0.z != 0.0f || mv_s0.w * p.mv_gain > div_thresh) return false;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    const float t_full = (p.t_full > 0.0f) ? p.t_full : t;
    const float2 mv0 = mv_s0.xy * p.mv_gain;
    float4 mv_s1 = mv_s0;
    if (dot(mv0, mv0) >= 1e-10f) {
        const float2 uv_curr_est0 = uv - (1.0f - t_full) * mv_s0.xy;
        const int2 mv_max = int2(int(p.width) - 1, int(p.height) - 1);
        const int2 mv_pos = clamp(int2(floor(uv_curr_est0 * float2(float(p.width), float(p.height)))),
                                  int2(0), mv_max);
        mv_s1 = mv_read.read(uint2(mv_pos));
        if (any(abs(mv_s1.xy - mv_s0.xy) > 1e-5f)) return false;
        if (mv_s1.z != 0.0f || mv_s1.w * p.mv_gain > div_thresh) return false;
    }
    const float2 mv = mv_s1.xy * p.mv_gain;
    const float2 uv_prev = uv + t * mv;
    const float2 uv_curr = uv - (1.0f - t) * mv;
    const bool oob_prev = (uv_prev.x < 0.0f || uv_prev.x > 1.0f ||
                           uv_prev.y < 0.0f || uv_prev.y > 1.0f);
    const bool oob_curr = (uv_curr.x < 0.0f || uv_curr.x > 1.0f ||
                           uv_curr.y < 0.0f || uv_curr.y > 1.0f);
    if (oob_prev && oob_curr) return false;
    const half4 c_prev = half4(color_prev.sample(lin, uv_prev));
    const half4 c_curr = half4(color_curr.sample(lin, uv_curr));
    const half3 diff = abs(c_prev.rgb - c_curr.rgb);
    const half hdr_scale = mfg_hdr_scale_half(c_prev.rgb, c_curr.rgb);
    const half residual = (dot(diff, half3(0.299f, 0.587f, 0.114f)) +
                           half(0.5f) * max(max(diff.r, diff.g), diff.b)) * hdr_scale;
    const half lo = half(p.ghosting_strictness);
    if (!(residual < lo)) return false;
    if (p.has_splat != 0u && p.splat_w > 0u && p.splat_h > 0u &&
        !(use_tile && tile_moved == 0u) &&
        !(use_tile && has_depth && tile_max_key <= here_depth_key + 2u)) {
        const int2 nmin = int2(0);
        const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
        const uint slice_off = slice_idx * p.splat_slice_stride;
        const int2 card[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        uint packed = mfg_splat_fetch_cell(splat_buf, tile, use_tile, base_sc,
                                           slice_off, splat_sc, p.splat_w);
        if (packed == 0u) {
            for (uint i = 0u; i < 4u; ++i) {
                const int2 q = clamp(splat_sc + card[i], nmin, nmax);
                const uint np = mfg_splat_fetch_cell(splat_buf, tile, use_tile, base_sc,
                                                     slice_off, q, p.splat_w);
                packed = max(packed, np);
            }
        }
        if (packed != 0u) {
            const uint src_x = packed & 0x3FFu;
            const uint src_y = (packed >> 10u) & 0x3FFu;
            bool skip = (src_x == uint(splat_sc.x) && src_y == uint(splat_sc.y));
            if (!skip && residual <= lo * half(0.5f)) {
                const uint splat_key = packed >> 20u;
                if (has_depth) {
                    if (splat_key <= here_depth_key + 2u) skip = true;
                } else {
                    const float mv_px_len = length(mv * float2(float(p.width), float(p.height)));
                    const uint mv_key = 1u + uint(clamp(mv_px_len * 16.0f, 0.0f, 4094.0f));
                    if (splat_key <= mv_key + 24u) skip = true;
                }
            }
            if (!skip) return false;
        }
    }
    half3 out_h;
    if (oob_prev && !oob_curr) {
        out_h = c_curr.rgb;
    } else if (oob_curr && !oob_prev) {
        out_h = c_prev.rgb;
    } else {
        out_h = mix(c_prev.rgb, c_curr.rgb, half(t));
    }
    out_rgb = float3(out_h);
    return true;
}

static __attribute__((noinline)) float3 mfg_interpolate_pixel(
    texture2d<float, access::sample> color_prev,
    texture2d<float, access::sample> color_curr,
    texture2d<float, access::sample> mv_field,
    texture2d<float, access::sample> depth_tex,
    texture2d<float, access::sample> depth_prev_tex,
    device const uint *splat_buf,
    threadgroup const uint *tile,
    bool use_tile,
    int2 base_sc,
    uint tile_moved,
    constant MfgParams &p,
    bool has_depth_arg,
    bool has_depth_prev_arg,
    float2 inv_size,
    float2 uv,
    float4 mv_s0,
    float t,
    uint slice_idx,
    uint here_depth_key,
    int2 splat_sc
) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 mv0 = mv_s0.xy * p.mv_gain;
    bool has_depth_ref = has_depth_arg;
    bool rev_z_ref = (p.reversed_z != 0u);
    float t_full = (p.t_full > 0.0f) ? p.t_full : t;
    float mv0_len2 = dot(mv0, mv0);

    // Exact t=1.0 depth coordinate of this output pixel. The prepared MV field
    // mv_s0.xy is already the full-interval displacement (mv_local / mv_gain).
    float2 uv_curr_est0 = clamp(uv - (1.0f - t_full) * mv_s0.xy,
                                float2(0.0f), float2(1.0f));
    float4 mv_s1 = mv_field.sample(lin, uv_curr_est0);
    float2 mv1 = mv_s1.xy * p.mv_gain;
    float4 mv_s2 = mv_s1;
    if (any(abs(mv_s1.xy - mv_s0.xy) > 1e-5f)) {
        // v1.1 hot-path: the refinement depth checks only matter when the
        // neighbourhood MV actually differs from the center MV. On constant-MV
        // interiors both steps are guaranteed no-ops, so skip both depth taps.
        float d_here_ref = has_depth_ref
            ? depth_tex.sample(nea, uv_curr_est0).x : 0.0f;
        float2 uv_curr_est1 = clamp(uv - (1.0f - t_full) * mv_s1.xy,
                                    float2(0.0f), float2(1.0f));
        float4 mv_s2_cand = mv_field.sample(lin, uv_curr_est1);
        bool reject_s2 = false;
        if (has_depth_ref) {
            float d_e1 = depth_tex.sample(nea, uv_curr_est1).x;
            float rthresh = max(0.004f, 0.03f * max(abs(d_here_ref), abs(d_e1)));
            bool e1_closer = rev_z_ref ? (d_e1 > d_here_ref + rthresh) : (d_e1 < d_here_ref - rthresh);
            float2 mv2_cand = mv_s2_cand.xy * p.mv_gain;
            if (e1_closer && dot(mv2_cand, mv2_cand) < mv0_len2 * 0.90f) {
                reject_s2 = true;
            }
        }
        mv_s2 = reject_s2 ? mv_s0 : mv_s2_cand;
    }
    float2 mv = mv_s2.xy * p.mv_gain;
    float depth_edge = max(mv_s0.z, max(mv_s1.z, mv_s2.z));

    float2 uv_prev = uv + t * mv;
    float2 uv_curr = uv - (1.0f - t) * mv;

    bool oob_prev = (uv_prev.x < 0.0f || uv_prev.x > 1.0f || uv_prev.y < 0.0f || uv_prev.y > 1.0f);
    bool oob_curr = (uv_curr.x < 0.0f || uv_curr.x > 1.0f || uv_curr.y < 0.0f || uv_curr.y > 1.0f);

    float2 uv_prev_c = clamp(uv_prev, float2(0.0f), float2(1.0f));
    float2 uv_curr_c = clamp(uv_curr, float2(0.0f), float2(1.0f));
    // Depth textures live on the full-interval endpoints: depth_prev at t=0.0
    // and depth_curr at t=1.0. For legacy full-interval interpolation the depth
    // coordinates equal the color coordinates; hierarchical x4 half-steps
    // (t_full = 0.25 / 0.75, mv_gain = 0.5) use the full-interval MV.
    float2 uv_d_prev = uv_prev_c;
    float2 uv_d_curr = uv_curr_c;
    if (p.t_full > 0.0f) {
        float2 mv_full = mv_s2.xy;
        uv_d_prev = clamp(uv + p.t_full * mv_full, float2(0.0f), float2(1.0f));
        uv_d_curr = clamp(uv - (1.0f - p.t_full) * mv_full, float2(0.0f), float2(1.0f));
    }

    float4 c_prev = color_prev.sample(lin, uv_prev_c);
    float4 c_curr = color_curr.sample(lin, uv_curr_c);

    // ------------------------------------------------------------------
    // 1) Silhouette guard: local motion-vector divergence (pixels), cached in the
    //    prepared field's .w by mfg_prepare_mv (once per real frame). Two surfaces
    //    moving differently inside one 3x3 window means we are on a silhouette,
    //    exactly where double-imaging is most visible.
    // ------------------------------------------------------------------
    float mv_div_px = max(mv_s0.w, max(mv_s1.w, mv_s2.w)) * p.mv_gain;
    float div_thresh = p.mv_divergence_px;
    float mv_guard = smoothstep(div_thresh, div_thresh * 2.5f, mv_div_px);

    // ------------------------------------------------------------------
    // 2) Photometric consistency after bidirectional warp.
    //    residual in luma + 0.5 * max channel (captures chroma-only mismatches).
    //    v1.5: normalized by peak brightness only above 1.0 linear so SDR is
    //    bit-identical and HDR highlights stay photometrically proportional.
    // ------------------------------------------------------------------
    const float hdr_scale = mfg_hdr_scale(c_prev.rgb, c_curr.rgb);
    float3 diff = abs(c_prev.rgb - c_curr.rgb);
    float residual = (dot(diff, float3(0.299f, 0.587f, 0.114f)) +
                      0.5f * max(max(diff.r, diff.g), diff.b)) * hdr_scale;

    const float lo = p.ghosting_strictness; // consistent below lo
    const float hi = p.photometric_floor;   // unreliable above hi

    // ------------------------------------------------------------------
    // v1.2 forward-splat MV override: recover fast-moving surfaces whose
    // current pixel MV is background, using the closest-depth splat winner.
    // ------------------------------------------------------------------
    bool splat_mv_applied = false;
    if (p.has_splat != 0u) {
        const float2 px_size = float2(float(p.width), float(p.height));
        const MfgSplatResult spl = mfg_lookup_splat_mv(splat_buf, tile, use_tile,
                                                       base_sc, tile_moved, mv_field,
                                                       depth_tex, p, has_depth_arg,
                                                       slice_idx, splat_sc,
                                                       px_size, residual, lo,
                                                       mv, here_depth_key);
        if (spl.valid) {
            const float2 mv_fwd = spl.mv_fwd;
            const float mv_fwd_px = length(mv_fwd * px_size);
            const float mv_diff_px = length((mv_fwd - mv) * px_size);
            if (mv_fwd_px > 1.5f && mv_diff_px > 1.5f) {
                const float2 uv_prev_f = uv + t * mv_fwd;
                const float2 uv_curr_f = uv - (1.0f - t) * mv_fwd;
                const bool oob_prev_f = (uv_prev_f.x < 0.0f || uv_prev_f.x > 1.0f ||
                                         uv_prev_f.y < 0.0f || uv_prev_f.y > 1.0f);
                const bool oob_curr_f = (uv_curr_f.x < 0.0f || uv_curr_f.x > 1.0f ||
                                         uv_curr_f.y < 0.0f || uv_curr_f.y > 1.0f);
                if (!oob_prev_f && !oob_curr_f) {
                    const float4 c_prev_f = color_prev.sample(lin, uv_prev_f);
                    const float4 c_curr_f = color_curr.sample(lin, uv_curr_f);
                    const float3 df = abs(c_prev_f.rgb - c_curr_f.rgb);
                    const float err_f = (dot(df, float3(0.299f, 0.587f, 0.114f)) +
                                         0.5f * max(max(df.r, df.g), df.b)) *
                                        mfg_hdr_scale(c_prev_f.rgb, c_curr_f.rgb);
                    const uint ssx = spl.packed & 0x3FFu;
                    const uint ssy = (spl.packed >> 10u) & 0x3FFu;
                    const float2 src_uv = (float2(float(ssx), float(ssy)) + 0.5f) /
                                          float2(float(p.splat_w), float(p.splat_h));
                    const float d_splat = has_depth_ref ? depth_tex.sample(nea, src_uv).x : 0.0f;
                    const float d_back = has_depth_ref ? depth_tex.sample(nea, uv_d_curr).x : 0.0f;
                    const float occ_t = max(0.004f, 0.03f * max(abs(d_splat), abs(d_back)));
                    const bool splat_closer = has_depth_ref
                        ? (rev_z_ref ? (d_splat > d_back + occ_t) : (d_splat < d_back - occ_t))
                        : true;
                    const bool accept = spl.neighbor_fill
                        ? (splat_closer && err_f < lo)
                        : ((err_f < residual * 0.70f && err_f < hi &&
                            (splat_closer || err_f < lo)) ||
                           (splat_closer && err_f < lo * 1.5f));
                    if (accept) {
                        splat_mv_applied = true;
                        mv = mv_fwd;
                        mv_s2 = spl.mv_s;
                        uv_prev = uv_prev_f;
                        uv_curr = uv_curr_f;
                        uv_prev_c = uv_prev_f;
                        uv_curr_c = uv_curr_f;
                        oob_prev = false;
                        oob_curr = false;
                        c_prev = c_prev_f;
                        c_curr = c_curr_f;
                        residual = err_f;
                        if (p.t_full > 0.0f) {
                            const float2 mv_full_s = mv_s2.xy;
                            uv_d_prev = clamp(uv + p.t_full * mv_full_s, float2(0.0f), float2(1.0f));
                            uv_d_curr = clamp(uv - (1.0f - p.t_full) * mv_full_s, float2(0.0f), float2(1.0f));
                        } else {
                            uv_d_prev = uv_prev_c;
                            uv_d_curr = uv_curr_c;
                        }
                        depth_edge = spl.mv_s.z;
                        mv_div_px = spl.mv_s.w * p.mv_gain;
                        mv_guard = smoothstep(div_thresh, div_thresh * 2.5f, mv_div_px);
                    }
                }
            }
        }
    }
    // v1.3 hot-path: photometrically consistent, non-silhouette pixels with no
    // previous-depth occlusion test reduce exactly to the temporal blend. Skip
    // the disocclusion / shadow / gamut machinery and its ALU entirely.
    if (!oob_prev && !oob_curr && residual < lo &&
        !has_depth_prev_arg && depth_edge == 0.0f &&
        mv_div_px <= div_thresh) {
        return mix(c_prev.rgb, c_curr.rgb, t);
    }
    float inconsistency = smoothstep(lo, hi, residual);
    float consistency = 1.0f - inconsistency;

    // Only where consistency survives both the photometric test and the silhouette
    // guard is a soft temporal blend allowed. `soft` is a smooth (bilateral) gate,
    // not a 50/50 fallback: soft == 0 means exactly one warp source is used.
    float guard = max(mv_guard, 0.75f * depth_edge);
    float soft = smoothstep(0.30f, 0.95f, consistency * (1.0f - guard));

    float3 result_rgb;
    float w_curr = t;
    float shadow_anchor_w = 0.0f;
    float flat_shadow_floor = 0.0f;

    if (oob_prev && !oob_curr) {
        // Previous sample does not exist -> current frame is the only truth.
        w_curr = 1.0f;
        result_rgb = c_curr.rgb;
    } else if (oob_curr && !oob_prev) {
        w_curr = 0.0f;
        result_rgb = c_prev.rgb;
    } else {
        bool has_depth = has_depth_arg;
        bool reversed_z = p.reversed_z != 0u;

        // Foreground/background disocclusion classification around the curr site.
        // Only needed where the photometric test already flagged a hole: consistent
        // pixels keep the plain temporal blend, so we skip 8 depth taps there.
        bool curr_is_bg_edge = false; // this pixel is background exposed now
        bool curr_is_fg_edge = false; // this pixel is foreground that just covered bg
        bool prev_is_occluder = false;
        bool curr_is_occluder = false;
        float d_curr = 0.0f;
        bool depth_ready = false;
        if (has_depth && soft < 0.995f) {
            depth_ready = true;
            d_curr = depth_tex.sample(nea, uv_d_curr).x;
            float d_near = d_curr;
            float d_far = d_curr;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    float2 nuv = clamp(uv_d_curr + float2(float(dx), float(dy)) * inv_size,
                                       float2(0.0f), float2(1.0f));
                    float dn = depth_tex.sample(nea, nuv).x;
                    if (reversed_z) {
                        d_near = max(d_near, dn);
                        d_far = min(d_far, dn);
                    } else {
                        d_near = min(d_near, dn);
                        d_far = max(d_far, dn);
                    }
                }
            }
            float edge_thresh = max(0.01f, 0.05f * max(abs(d_curr), 0.05f));
            bool has_closer_neighbor = reversed_z ? (d_near > d_curr + edge_thresh)
                                                  : (d_near < d_curr - edge_thresh);
            bool has_farther_neighbor = reversed_z ? (d_far < d_curr - edge_thresh)
                                                   : (d_far > d_curr + edge_thresh);
            curr_is_bg_edge = has_closer_neighbor;
            curr_is_fg_edge = has_farther_neighbor && !has_closer_neighbor;
        }

        // Hard selection: depth occlusion order when the pixel sits on a depth
        // discontinuity (an exposed background exists only in the current frame, a
        // freshly covered background only in the previous one), temporal proximity
        // everywhere else. The temporally closer frame is the statistically better
        // guess inside an ambiguous occlusion band: the true surface boundary sits at
        // prev + t * (curr - prev), so the closer frame is right for (1 - t) of it.
        float w_hard = (t < 0.5f) ? 0.0f : 1.0f;
        bool has_depth_prev = has_depth_prev_arg && has_depth;
        if (has_depth_prev) {
            // Exact two-frame depth occlusion test with +/-2 px closest-depth rim
            // dilation when photometric residual is present: prevents 1-2 px TAA
            // hair/silhouette edges (especially with lower-res depth, e.g. 720p ->
            // 1080p) from slipping past a single-tap depth test and projecting a
            // thin floating outline at distance (1-t)*bg_mv on fast camera pans.
            float dp = depth_prev_tex.sample(nea, uv_d_prev).x;
            float dc = depth_ready ? d_curr : depth_tex.sample(nea, uv_d_curr).x;
            if (inconsistency > 0.01f || guard > 0.01f) {
                const float2 rim_off[8] = {
                    float2(-1.0f,  0.0f), float2( 1.0f,  0.0f),
                    float2( 0.0f, -1.0f), float2( 0.0f,  1.0f),
                    float2(-2.5f,  0.0f), float2( 2.5f,  0.0f),
                    float2( 0.0f, -2.5f), float2( 0.0f,  2.5f)
                };
                for (uint ri = 0u; ri < 8u; ++ri) {
                    float2 off = rim_off[ri] * inv_size;
                    float dpn = depth_prev_tex.sample(nea, clamp(uv_d_prev + off, float2(0.0f), float2(1.0f))).x;
                    float dcn = depth_tex.sample(nea, clamp(uv_d_curr + off, float2(0.0f), float2(1.0f))).x;
                    dp = reversed_z ? max(dp, dpn) : min(dp, dpn);
                    dc = reversed_z ? max(dc, dcn) : min(dc, dcn);
                }
            }
            float occ_thresh = max(0.004f, 0.03f * max(abs(dc), abs(dp)));
            prev_is_occluder = reversed_z ? (dp > dc + occ_thresh) : (dp < dc - occ_thresh);
            curr_is_occluder = reversed_z ? (dc > dp + occ_thresh) : (dc < dp - occ_thresh);
            if (prev_is_occluder) {
                w_hard = 1.0f;
                soft = 0.0f;
            } else if (curr_is_occluder) {
                w_hard = 0.0f;
                soft = 0.0f;
            }
        } else if (has_depth) {
            if (curr_is_bg_edge) {
                w_hard = 1.0f;
            } else if (curr_is_fg_edge) {
                w_hard = 0.0f;
            }
        }
        // v1.2: with depth_curr only, a static flat background pixel whose
        // photometric residual is high because the previous frame held a fast
        // moving foreground (the now-vacated strip) must show the current
        // background at early t as well, instead of a prev-frame ghost.
        bool vacated_bg = (!has_depth_prev && has_depth && p.has_splat != 0u &&
                           !prev_is_occluder && !curr_is_occluder && depth_edge < 0.15f &&
                           residual > hi &&
                           length(mv * float2(float(p.width), float(p.height))) <= 3.0f);
        if (vacated_bg) {
            w_hard = 1.0f;
        }

        // ------------------------------------------------------------------
        // v1.2 dynamic shadow / reflection anchor: a stationary shadow cast on
        // a fast-scrolling road inherits the receiver's MV, so the warped path
        // displaces the shadow with the road. Where the surface is flat/non-
        // occluded and the unwarped prev/curr samples agree far better than
        // the warped pair, anchor to the temporal blend of the unwarped colors.
        // ------------------------------------------------------------------
        bool flat_non_occluded = (!prev_is_occluder && !curr_is_occluder &&
                                  depth_edge < 0.15f);
        float3 anchored_rgb = float3(0.0f);
        if (flat_non_occluded && residual > lo &&
            length(mv * float2(float(p.width), float(p.height))) > 3.0f) {
            float3 c_prev0 = color_prev.sample(lin, uv).rgb;
            float3 c_curr0 = color_curr.sample(lin, uv).rgb;
            float3 d0 = abs(c_prev0 - c_curr0);
            float err0 = (dot(d0, float3(0.299f, 0.587f, 0.114f)) +
                          0.5f * max(max(d0.r, d0.g), d0.b)) *
                         mfg_hdr_scale(c_prev0, c_curr0);
            float shadow_w = smoothstep(0.55f * residual, 0.20f * residual, err0) *
                             smoothstep(lo, hi, residual) *
                             (1.0f - saturate(depth_edge * 6.0f));
            if (shadow_w > 0.01f) {
                anchored_rgb = mix(c_prev0, c_curr0, t);
                shadow_anchor_w = shadow_w;
            }
        }

        // v1.4 smooth non-snapping moving shadow: on truly flat/continuous,
        // non-occluded surfaces (e.g. an oncoming shadow crossing a static
        // road) a moving lighting change has no MV of its own, so the hard
        // temporal select snaps at t = 0.5. Keep a gentle bilateral floor
        // instead of a binary step; geometry silhouettes/occluders are excluded.
        float blend_soft = soft;
        if (has_depth && !vacated_bg && !splat_mv_applied &&
            !prev_is_occluder && !curr_is_occluder &&
            !curr_is_bg_edge && !curr_is_fg_edge &&
            depth_edge < 0.10f && mv_div_px < 1.0f &&
            residual > lo && residual <= hi && shadow_anchor_w < 0.25f) {
            float flat_floor = (1.0f - saturate(depth_edge * 10.0f)) *
                               (1.0f - mv_guard) *
                               (1.0f - shadow_anchor_w);
            flat_shadow_floor = saturate(flat_floor);
            blend_soft = max(soft, 0.55f * flat_floor);
        }

        w_curr = mix(w_hard, t, blend_soft);
        // v1.0 hot-path polish: reuse the already-fetched c_curr sample for
        // the high-consistency interior path instead of re-sampling color_curr.
        result_rgb = mix(c_prev.rgb, c_curr.rgb, w_curr);
        if (shadow_anchor_w > 0.01f) {
            result_rgb = mix(result_rgb, anchored_rgb, shadow_anchor_w);
        }

        // Disocclusion hole fill. Hard-selected sample first, then a bilateral fill
        // from the *same* side only (never an average across the occlusion edge).
        float hole = inconsistency * max(mv_guard, max(depth_edge, 0.35f * inconsistency));
        if (shadow_anchor_w > 0.01f) {
            hole *= (1.0f - shadow_anchor_w);
        }
        if (flat_shadow_floor > 0.01f) {
            hole *= (1.0f - flat_shadow_floor);
        }
        if (hole > 0.002f) {
            bool use_curr_side = (w_curr >= 0.5f);
            bool fill_bg = curr_is_bg_edge;
            float3 filled;
            if (use_curr_side) {
                filled = mfg_bilateral_fill(color_curr, depth_tex, uv_curr_c, inv_size,
                                            c_curr.rgb, d_curr, depth_ready, fill_bg, reversed_z);
            } else {
                float d_prev_center = has_depth_prev
                    ? depth_prev_tex.sample(nea, uv_prev_c).x : 0.0f;
                filled = mfg_bilateral_fill(color_prev, depth_prev_tex, uv_prev_c, inv_size,
                                            c_prev.rgb, d_prev_center, has_depth_prev,
                                            curr_is_fg_edge, reversed_z);
            }
            result_rgb = mix(result_rgb, filled, saturate(hole * 0.85f));
        }
    }

    // TAA-style 3x3 neighbourhood min/max colour clamping (only armed near
    // silhouettes / disocclusions). The gamut is taken from the temporally closer
    // / non-occluded source side so a phantom colour from the other surface cannot
    // survive across the silhouette.
    float clamp_gate = saturate(max(inconsistency * 2.0f, guard));
    if (shadow_anchor_w > 0.01f) {
        clamp_gate *= (1.0f - shadow_anchor_w);
    }
    if (flat_shadow_floor > 0.01f) {
        clamp_gate *= (1.0f - flat_shadow_floor);
    }
    if (clamp_gate > 0.004f && soft < 0.999f) {
        bool use_curr_nb = (w_curr >= 0.5f);
        float3 nmin, nmax;
        if (use_curr_nb) {
            mfg_neighborhood_minmax(color_curr, uv_curr_c, inv_size, c_curr.rgb, nmin, nmax);
        } else {
            mfg_neighborhood_minmax(color_prev, uv_prev_c, inv_size, c_prev.rgb, nmin, nmax);
        }
        float3 clamped = clamp(result_rgb, nmin, nmax);
        result_rgb = mix(result_rgb, clamped, clamp_gate);
    }

    return result_rgb;
}

static inline void mfg_write_outputs9(
    texture2d<float, access::write> out0,
    texture2d<float, access::write> out1,
    texture2d<float, access::write> out2,
    texture2d<float, access::write> out3,
    texture2d<float, access::write> out4,
    texture2d<float, access::write> out5,
    texture2d<float, access::write> out6,
    texture2d<float, access::write> out7,
    texture2d<float, access::write> out8,
    uint index,
    float4 value,
    uint2 gid
) {
    switch (index) {
        case 0u: out0.write(value, gid); break;
        case 1u: out1.write(value, gid); break;
        case 2u: out2.write(value, gid); break;
        case 3u: out3.write(value, gid); break;
        case 4u: out4.write(value, gid); break;
        case 5u: out5.write(value, gid); break;
        case 6u: out6.write(value, gid); break;
        case 7u: out7.write(value, gid); break;
        default: out8.write(value, gid); break;
    }
}

// v1.5: compile-time output write used inside #pragma-unrolled fixed-count
// burst loops (FC_BURST_COUNT is a function constant), so the index folds and
// each iteration emits a single direct outK.write instead of a dynamic switch.
#define MFG_WRITE_OUTPUT_INDEX(index, value, coord) do { \
    const uint mfg_out_idx_ = (index); \
    if (mfg_out_idx_ == 0u) out0.write((value), (coord)); \
    else if (mfg_out_idx_ == 1u) out1.write((value), (coord)); \
    else if (mfg_out_idx_ == 2u) out2.write((value), (coord)); \
    else if (mfg_out_idx_ == 3u) out3.write((value), (coord)); \
    else if (mfg_out_idx_ == 4u) out4.write((value), (coord)); \
    else if (mfg_out_idx_ == 5u) out5.write((value), (coord)); \
    else if (mfg_out_idx_ == 6u) out6.write((value), (coord)); \
    else if (mfg_out_idx_ == 7u) out7.write((value), (coord)); \
    else out8.write((value), (coord)); \
} while (0)

kernel void mfg_interpolate_frame(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_field [[texture(2)]],
    texture2d<float, access::write> out_color [[texture(3)]],
    texture2d<float, access::sample> depth_tex [[texture(4)]],
    texture2d<float, access::sample> depth_prev_tex [[texture(5)]],
    texture2d<float, access::read> mv_read [[texture(15)]],
    constant MfgParams &p [[buffer(0)]],
    constant MfgCutState *cut_state [[buffer(1)]],
    device const uint *splat_buf [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup uint tg_splat[36];
    threadgroup uint tg_moved[1];
    threadgroup uint tg_max_key[1];
    const uint ti = lid.y * 16u + lid.x;
    const bool use_tile = (p.has_splat != 0u &&
                           p.splat_w * 4u == p.width && p.splat_h * 4u == p.height);
    int2 base_sc = int2(0);
    if (use_tile) {
        base_sc = int2(tgid) * 4 - 1;
        const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
        // v1.4: SIMD-group parallel tile metadata reduction during the load.
        const uint simd_group = ti >> 5u;
        if (simd_group == 0u) {
            const uint lane = ti & 31u;
            uint moved = 0u;
            uint max_key = 0u;
            for (uint rep = 0u; rep < 2u; ++rep) {
                const uint c = lane + rep * 32u;
                if (rep == 0u || lane < 4u) {
                    const uint lx = c % 6u;
                    const uint ly = c / 6u;
                    const int gx = clamp(base_sc.x + int(lx), 0, nmax.x);
                    const int gy = clamp(base_sc.y + int(ly), 0, nmax.y);
                    const uint pk = splat_buf[uint(gy) * p.splat_w + uint(gx)];
                    tg_splat[c] = pk;
                    if (pk != 0u) {
                        max_key = max(max_key, pk >> 20u);
                        const uint sx = pk & 0x3FFu;
                        const uint sy = (pk >> 10u) & 0x3FFu;
                        if (sx != uint(gx) || sy != uint(gy)) moved = 1u;
                    }
                }
            }
            const uint any_moved = simd_or(moved);
            const uint group_max = simd_max(max_key);
            if (lane == 0u) {
                tg_moved[0] = any_moved;
                tg_max_key[0] = group_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid.x >= p.width || gid.y >= p.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 inv_size = float2(p.inv_width, p.inv_height);
    float2 uv = (float2(gid) + 0.5f) * inv_size;

    // v0.9 scene-cut guard: output crisp current frame with zero smear.
    if (cut_state->is_cut != 0u) {
        out_color.write(float4(color_curr.sample(nea, uv).rgb, 1.0f), gid);
        return;
    }

    // Motion vector convention: mv points from curr pixel -> prev pixel (uv_prev = uv_curr + mv).
    float4 mv_s0 = mv_read.read(gid);
    const bool has_depth = (p.has_depth != 0u);
    const bool has_depth_prev = (p.has_depth_prev != 0u);
    const float d_here = has_depth ? depth_tex.sample(nea, uv).x : 0.0f;
    const uint here_depth_key = has_depth ? mfg_depth_key(d_here, p.reversed_z) : 0u;
    const uint moved_flag = use_tile ? tg_moved[0] : 0u;
    const uint max_key_flag = use_tile ? tg_max_key[0] : 0u;
    const int2 splat_sc = (p.has_splat != 0u && p.splat_w > 0u && p.splat_h > 0u)
        ? clamp(int2(floor(uv * float2(float(p.splat_w), float(p.splat_h)))),
                int2(0), int2(int(p.splat_w) - 1, int(p.splat_h) - 1))
        : int2(0);
    float3 result_rgb;
    if (!mfg_interpolate_pixel_fast(color_prev, color_curr, mv_field, mv_read, splat_buf,
                                    &tg_splat[0], use_tile, base_sc, moved_flag,
                                    max_key_flag,
                                    p, has_depth, has_depth_prev,
                                    uv, mv_s0, p.t, 0u, here_depth_key,
                                    splat_sc, result_rgb)) {
        result_rgb = mfg_interpolate_pixel(color_prev, color_curr, mv_field,
                                           depth_tex, depth_prev_tex, splat_buf,
                                           &tg_splat[0], use_tile, base_sc,
                                           moved_flag, p, has_depth, has_depth_prev,
                                           inv_size, uv, mv_s0, p.t, 0u,
                                           here_depth_key, splat_sc);
    }
    out_color.write(float4(result_rgb, 1.0f), gid);
}

// v1.0 multi-output burst kernel: one thread computes all out_count interpolated
// frames for its pixel, reusing the common first MV fetch and pixel setup.
kernel void mfg_interpolate_burst(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_field [[texture(2)]],
    texture2d<float, access::write> out0 [[texture(3)]],
    texture2d<float, access::write> out1 [[texture(4)]],
    texture2d<float, access::write> out2 [[texture(5)]],
    texture2d<float, access::write> out3 [[texture(6)]],
    texture2d<float, access::write> out4 [[texture(7)]],
    texture2d<float, access::write> out5 [[texture(8)]],
    texture2d<float, access::write> out6 [[texture(9)]],
    texture2d<float, access::write> out7 [[texture(10)]],
    texture2d<float, access::write> out8 [[texture(11)]],
    texture2d<float, access::sample> depth_tex [[texture(12)]],
    texture2d<float, access::sample> depth_prev_tex [[texture(13)]],
    texture2d<float, access::read> mv_read [[texture(15)]],
    constant MfgParams &p [[buffer(0)]],
    constant MfgCutState *cut_state [[buffer(1)]],
    device const uint *splat_buf [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup uint tg_splat[9][36];
    threadgroup uint tg_moved[9];
    threadgroup uint tg_max_key[9];
    const uint ti = lid.y * 16u + lid.x;
    const uint out_n = (FC_BURST_COUNT > 0u) ? FC_BURST_COUNT : p.out_count;
    const bool has_depth = (FC_BURST_COUNT > 0u) ? FC_HAS_DEPTH : (p.has_depth != 0u);
    // Specialized true bypasses the fast path at compile time; for the common
    // single-depth (no depth_prev) case the runtime field keeps the fast-path
    // control-flow boundary that the Metal register allocator schedules best.
    const bool has_depth_prev = (FC_BURST_COUNT > 0u && FC_HAS_DEPTH_PREV)
        ? true : (p.has_depth_prev != 0u);
    const bool use_tile = (p.has_splat != 0u && out_n > 0u &&
                           p.splat_w * 4u == p.width && p.splat_h * 4u == p.height);
    int2 base_sc = int2(0);
    if (use_tile) {
        base_sc = int2(tgid) * 4 - 1;
        const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
        // v1.4: each 32-lane SIMD group loads + reduces one slice (group 0 also
        // handles slice 8 when out_count == 9), eliminating the serial 36-cell loop.
        const uint simd_group = ti >> 5u;
        const uint lane = ti & 31u;
        for (uint u = simd_group; u < out_n; u += 8u) {
            uint moved = 0u;
            uint max_key = 0u;
            for (uint rep = 0u; rep < 2u; ++rep) {
                const uint c = lane + rep * 32u;
                if (rep == 0u || lane < 4u) {
                    const uint lx = c % 6u;
                    const uint ly = c / 6u;
                    const int gx = clamp(base_sc.x + int(lx), 0, nmax.x);
                    const int gy = clamp(base_sc.y + int(ly), 0, nmax.y);
                    const uint pk = splat_buf[u * p.splat_slice_stride +
                                               uint(gy) * p.splat_w + uint(gx)];
                    tg_splat[u][c] = pk;
                    if (pk != 0u) {
                        max_key = max(max_key, pk >> 20u);
                        const uint sx = pk & 0x3FFu;
                        const uint sy = (pk >> 10u) & 0x3FFu;
                        if (sx != uint(gx) || sy != uint(gy)) moved = 1u;
                    }
                }
            }
            const uint any_moved = simd_or(moved);
            const uint group_max = simd_max(max_key);
            if (lane == 0u) {
                tg_moved[u] = any_moved;
                tg_max_key[u] = group_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid.x >= p.width || gid.y >= p.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 inv_size = float2(p.inv_width, p.inv_height);
    float2 uv = (float2(gid) + 0.5f) * inv_size;

    if (cut_state->is_cut != 0u) {
        float4 cur = float4(color_curr.sample(nea, uv).rgb, 1.0f);
        if (FC_BURST_COUNT > 0u) {
#pragma unroll
            for (uint u = 0u; u < FC_BURST_COUNT; ++u) {
                MFG_WRITE_OUTPUT_INDEX(u, cur, gid);
            }
        } else {
            for (uint u = 0u; u < p.out_count; ++u) {
                mfg_write_outputs9(out0, out1, out2, out3, out4, out5, out6, out7, out8,
                                   u, cur, gid);
            }
        }
        return;
    }

    float4 mv_s0 = mv_read.read(gid);
    const float d_here = has_depth ? depth_tex.sample(nea, uv).x : 0.0f;
    const uint here_depth_key = has_depth ? mfg_depth_key(d_here, p.reversed_z) : 0u;
    const int2 splat_sc = (p.has_splat != 0u && p.splat_w > 0u && p.splat_h > 0u)
        ? clamp(int2(floor(uv * float2(float(p.splat_w), float(p.splat_h)))),
                int2(0), int2(int(p.splat_w) - 1, int(p.splat_h) - 1))
        : int2(0);
    if (FC_BURST_COUNT > 0u) {
#pragma unroll
        for (uint u = 0u; u < FC_BURST_COUNT; ++u) {
            const uint moved_flag = use_tile ? tg_moved[u] : 0u;
            const uint max_key_flag = use_tile ? tg_max_key[u] : 0u;
            float3 rgb;
            if (!mfg_interpolate_pixel_fast(color_prev, color_curr, mv_field, mv_read,
                                            splat_buf, &tg_splat[u][0], use_tile,
                                            base_sc, moved_flag, max_key_flag,
                                            p, has_depth, has_depth_prev, uv, mv_s0,
                                            p.out_t[u], u, here_depth_key,
                                            splat_sc, rgb)) {
                rgb = mfg_interpolate_pixel(color_prev, color_curr, mv_field,
                                            depth_tex, depth_prev_tex, splat_buf,
                                            &tg_splat[u][0], use_tile, base_sc,
                                            moved_flag, p,
                                            has_depth, has_depth_prev,
                                            inv_size, uv, mv_s0, p.out_t[u], u,
                                            here_depth_key, splat_sc);
            }
            MFG_WRITE_OUTPUT_INDEX(u, float4(rgb, 1.0f), gid);
        }
    } else {
        for (uint u = 0u; u < p.out_count; ++u) {
            const uint moved_flag = use_tile ? tg_moved[u] : 0u;
            const uint max_key_flag = use_tile ? tg_max_key[u] : 0u;
            float3 rgb;
            if (!mfg_interpolate_pixel_fast(color_prev, color_curr, mv_field, mv_read,
                                            splat_buf, &tg_splat[u][0], use_tile,
                                            base_sc, moved_flag, max_key_flag,
                                            p, has_depth, has_depth_prev, uv, mv_s0,
                                            p.out_t[u], u, here_depth_key,
                                            splat_sc, rgb)) {
                rgb = mfg_interpolate_pixel(color_prev, color_curr, mv_field,
                                            depth_tex, depth_prev_tex, splat_buf,
                                            &tg_splat[u][0], use_tile, base_sc,
                                            moved_flag, p,
                                            has_depth, has_depth_prev,
                                            inv_size, uv, mv_s0, p.out_t[u], u,
                                            here_depth_key, splat_sc);
            }
            mfg_write_outputs9(out0, out1, out2, out3, out4, out5, out6, out7, out8,
                               u, float4(rgb, 1.0f), gid);
        }
    }
}

// ---------------------------------------------------------------------------
// v0.7: Zero-holdback forward frame extrapolation at future offset alpha in (0, 1).
//
// Real frame N (color_curr) is presented IMMEDIATELY at t = 0 ms (0 ms holdback!),
// and this kernel synthesizes up to 9 future frames (x2..x10) at t = 1 + alpha.
//
// Motion vector convention: mv = uv_prev - uv_curr (points curr -> prev).
// A surface moves by -mv per real frame, so at future offset +alpha it moves by
// -alpha * mv. Backward lookup from future pixel `uv` to `color_curr` is therefore:
//   uv_curr = uv + alpha * mv
// solved with 2-step fixed-point refinement, depth-aware foreground-hole rejection
// (so moving foreground silhouettes never stretch into vacated background), and a
// mirrored-repeat + soft directional blur border guard (zero 1-px edge streaks).
// ---------------------------------------------------------------------------
// v1.3 hot path for extrapolation: uniform-MV, non-silhouette, splat-rejected
// pixels reduce to a single colour_curr tap. Everything else falls back to the
// general noinline kernel so the hot path stays register-light.
static inline bool mfg_extrapolate_pixel_fast(
    texture2d<float, access::sample> color_curr,
    texture2d<float, access::sample> mv_field,
    texture2d<float, access::read> mv_read,
    device const uint *splat_buf,
    threadgroup const uint *tile,
    bool use_tile,
    int2 base_sc,
    uint tile_moved,
    uint tile_max_key,
    constant MfgParams &p,
    float2 inv_size,
    float2 uv,
    float4 mv_s0,
    float d_here,
    bool has_depth,
    bool reversed_z,
    bool has_depth_prev,
    bool accel_active,
    float alpha,
    uint slice_idx,
    uint d_here_key,
    int2 splat_sc,
    thread float3 &out_rgb
) {
    if (has_depth_prev) return false;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 mv0 = mv_s0.xy * p.mv_gain;
    float4 mv_s1 = mv_s0;
    if (dot(mv0, mv0) >= 1e-10f) {
        const float2 uv_s0 = uv + alpha * mv0;
        const int2 mv_max = int2(int(p.width) - 1, int(p.height) - 1);
        const int2 mv_pos = clamp(int2(floor(uv_s0 * float2(float(p.width), float(p.height)))),
                                  int2(0), mv_max);
        mv_s1 = mv_read.read(uint2(mv_pos));
        if (any(abs(mv_s1.xy - mv_s0.xy) > 1e-5f)) return false;
    }
    const float2 mv = mv_s1.xy * p.mv_gain;
    const float depth_edge = max(mv_s0.z, mv_s1.z);
    const float mv_div_px = max(mv_s0.w, mv_s1.w) * p.mv_gain;
    if (alpha > 0.5f && mv_div_px > 4.0f) return false;
    if (p.has_mv_prev != 0u && accel_active && depth_edge < 0.05f &&
        mv_div_px < 1.5f) {
        return false;
    }
    if (p.has_splat != 0u && p.splat_w > 0u && p.splat_h > 0u &&
        !(use_tile && tile_moved == 0u)) {
        if (use_tile && has_depth) {
            if (tile_max_key <= d_here_key + 2u) {
                // Entire tile is not strictly closer: splat cannot win here.
            } else {
                // A closer surface splatted into this tile; run the general path
                // so quarter-res boundary neighbour refinement can apply.
                return false;
            }
        } else {
            const int2 nmin = int2(0);
            const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
            const uint slice_off = slice_idx * p.splat_slice_stride;
            const int2 card[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
            uint packed = mfg_splat_fetch_cell(splat_buf, tile, use_tile, base_sc,
                                               slice_off, splat_sc, p.splat_w);
            if (packed == 0u) {
                for (uint i = 0u; i < 4u; ++i) {
                    const int2 q = clamp(splat_sc + card[i], nmin, nmax);
                    const uint np = mfg_splat_fetch_cell(splat_buf, tile, use_tile,
                                                         base_sc, slice_off, q,
                                                         p.splat_w);
                    packed = max(packed, np);
                }
            }
            if (packed != 0u) {
                const uint src_x = packed & 0x3FFu;
                const uint src_y = (packed >> 10u) & 0x3FFu;
                bool skip = (src_x == uint(splat_sc.x) && src_y == uint(splat_sc.y));
                if (!skip) {
                    const uint splat_key = packed >> 20u;
                    const float mv_px_len = length(mv * float2(float(p.width), float(p.height)));
                    const uint mv_key = 1u + uint(clamp(mv_px_len * 16.0f, 0.0f, 4094.0f));
                    if (splat_key <= mv_key + 24u) skip = true;
                }
                if (!skip) return false;
            }
        }
    }
    float2 uv_src = uv + alpha * mv;
    const float2 edge_pad = 3.0f * inv_size;
    const bool near_border_exit =
        (uv_src.x < edge_pad.x && mv.x < -0.5f * inv_size.x) ||
        (uv_src.x > 1.0f - edge_pad.x && mv.x > 0.5f * inv_size.x) ||
        (uv_src.y < edge_pad.y && mv.y < -0.5f * inv_size.y) ||
        (uv_src.y > 1.0f - edge_pad.y && mv.y > 0.5f * inv_size.y);
    if (uv_src.x < 0.0f || uv_src.x > 1.0f || uv_src.y < 0.0f || uv_src.y > 1.0f ||
        near_border_exit) {
        return false;
    }
    out_rgb = float3(half4(color_curr.sample(lin, uv_src)).rgb);
    return true;
}

static __attribute__((noinline)) float3 mfg_extrapolate_pixel(
    texture2d<float, access::sample> color_prev,
    texture2d<float, access::sample> color_curr,
    texture2d<float, access::sample> mv_field,
    texture2d<float, access::sample> depth_tex,
    texture2d<float, access::sample> depth_prev_tex,
    texture2d<float, access::sample> mv_field_prev,
    device const uint *splat_buf,
    threadgroup const uint *tile,
    bool use_tile,
    int2 base_sc,
    uint tile_moved,
    constant MfgParams &p,
    float2 inv_size,
    float2 uv,
    float4 mv_s0,
    float d_here,
    bool has_depth,
    bool reversed_z,
    bool has_depth_prev,
    bool accel_active,
    float alpha,
    uint slice_idx,
    uint d_here_key,
    int2 splat_sc
) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler mir(coord::normalized, address::mirrored_repeat, filter::linear);
    const float2 mv0 = mv_s0.xy * p.mv_gain;
    const float mv0_len2 = dot(mv0, mv0);
    const float2 uv_s0 = clamp(uv + alpha * mv0, float2(0.0f), float2(1.0f));
    float4 mv_s1 = mv_field.sample(lin, uv_s0);
    const float2 mv1 = mv_s1.xy * p.mv_gain;
    float4 mv_s2 = mv_s1;
    if (any(abs(mv_s1.xy - mv_s0.xy) > 1e-5f)) {
        bool reject_s1 = false;
        if (has_depth) {
            const float d_e0 = depth_tex.sample(nea, uv_s0).x;
            const float rthresh = max(0.004f, 0.03f * max(abs(d_here), abs(d_e0)));
            const bool e0_closer = reversed_z ? (d_e0 > d_here + rthresh) : (d_e0 < d_here - rthresh);
            if (e0_closer && dot(mv1, mv1) < mv0_len2 * 0.90f) {
                reject_s1 = true;
                mv_s1 = mv_s0;
            }
        }
        if (reject_s1) {
            mv_s2 = mv_s0;
        } else {
            const float2 uv_s1 = clamp(uv + alpha * mv1, float2(0.0f), float2(1.0f));
            const float4 mv_s2_c = mv_field.sample(lin, uv_s1);
            bool reject_s2 = false;
            if (has_depth) {
                const float d_e1 = depth_tex.sample(nea, uv_s1).x;
                const float rthresh = max(0.004f, 0.03f * max(abs(d_here), abs(d_e1)));
                const bool e1_closer = reversed_z ? (d_e1 > d_here + rthresh) : (d_e1 < d_here - rthresh);
                const float2 mv2_c = mv_s2_c.xy * p.mv_gain;
                if (e1_closer && dot(mv2_c, mv2_c) < mv0_len2 * 0.90f) {
                    reject_s2 = true;
                }
            }
            mv_s2 = reject_s2 ? mv_s0 : mv_s2_c;
        }
    }
    float2 mv = mv_s2.xy * p.mv_gain;
    float2 uv_src = uv + alpha * mv;
    const float depth_edge = max(mv_s0.z, max(mv_s1.z, mv_s2.z));
    const float mv_div_px = max(mv_s0.w, max(mv_s1.w, mv_s2.w)) * p.mv_gain;

    // v1.2 forward-splat MV override for extrapolation: a fast-moving object's
    // future footprint sits over background pixels in the current frame, so pull
    // its closer foreground splat MV before the disocclusion hole test.
    bool splat_applied = false;
    if (p.has_splat != 0u) {
        const float2 px_size = float2(float(p.width), float(p.height));
        const MfgSplatResult spl = mfg_lookup_splat_mv(splat_buf, tile, use_tile,
                                                       base_sc, tile_moved, mv_field,
                                                       depth_tex, p, has_depth,
                                                       slice_idx, splat_sc,
                                                       px_size, 0.0f, 1.0f,
                                                       mv, d_here_key);
        if (spl.valid) {
            const float2 mv_fwd = spl.mv_fwd;
            if (length(mv_fwd * px_size) > 1.5f &&
                length((mv_fwd - mv) * px_size) > 1.5f) {
                const uint ssx = spl.packed & 0x3FFu;
                const uint ssy = (spl.packed >> 10u) & 0x3FFu;
                const float2 src_uv = (float2(float(ssx), float(ssy)) + 0.5f) /
                                      float2(float(p.splat_w), float(p.splat_h));
                bool splat_closer = true;
                if (has_depth) {
                    const float d_splat = depth_tex.sample(nea, src_uv).x;
                    const float occ_thresh = max(0.004f, 0.03f * max(abs(d_here), abs(d_splat)));
                    splat_closer = reversed_z ? (d_splat > d_here + occ_thresh)
                                              : (d_splat < d_here - occ_thresh);
                }
                const float2 uv_fwd = uv + alpha * mv_fwd;
                const bool fwd_oob = (uv_fwd.x < 0.0f || uv_fwd.x > 1.0f ||
                                      uv_fwd.y < 0.0f || uv_fwd.y > 1.0f);
                if (splat_closer && !fwd_oob) {
                    mv = mv_fwd;
                    uv_src = uv_fwd;
                    mv_s2 = spl.mv_s;
                    splat_applied = true;
                }
            }
        }
    }

    // v1.3 quarter-res boundary refinement: if the pixel's own splat cell was
    // not a closer surface, check the 4 cardinal neighbours for a strictly
    // closer foreground splat (closes half-cell edge gaps from the quarter-res
    // grid without changing interior behaviour).
    if (!splat_applied && p.has_splat != 0u && p.splat_w > 0u && p.splat_h > 0u &&
        !(use_tile && tile_moved == 0u)) {
        const int2 nmin = int2(0);
        const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
        const uint slice_off = slice_idx * p.splat_slice_stride;
        const int2 card[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        uint best_pk = 0u;
        for (uint i = 0u; i < 4u; ++i) {
            const int2 q = clamp(splat_sc + card[i], nmin, nmax);
            const uint pk = mfg_splat_fetch_cell(splat_buf, tile, use_tile, base_sc,
                                                 slice_off, q, p.splat_w);
            best_pk = max(best_pk, pk);
        }
        if (best_pk != 0u) {
            const uint nsx = best_pk & 0x3FFu;
            const uint nsy = (best_pk >> 10u) & 0x3FFu;
            const float2 nsrc_uv = (float2(float(nsx), float(nsy)) + 0.5f) /
                                   float2(float(p.splat_w), float(p.splat_h));
            const float4 nms = mv_field.sample(nea, nsrc_uv);
            const float2 nmv_fwd = nms.xy * p.mv_gain;
            const float2 px_size = float2(float(p.width), float(p.height));
            if (length(nmv_fwd * px_size) > 1.5f &&
                length((nmv_fwd - mv) * px_size) > 1.5f) {
                bool ncloser = true;
                if (has_depth) {
                    const float d_splat = depth_tex.sample(nea, nsrc_uv).x;
                    const float occ_thresh = max(0.004f, 0.03f * max(abs(d_here), abs(d_splat)));
                    ncloser = reversed_z ? (d_splat > d_here + occ_thresh)
                                         : (d_splat < d_here - occ_thresh);
                }
                const float2 uv_fwd = uv + alpha * nmv_fwd;
                const bool fwd_oob = (uv_fwd.x < 0.0f || uv_fwd.x > 1.0f ||
                                      uv_fwd.y < 0.0f || uv_fwd.y > 1.0f);
                if (ncloser && !fwd_oob) {
                    mv = nmv_fwd;
                    uv_src = uv_fwd;
                    mv_s2 = nms;
                    splat_applied = true;
                }
            }
        }
    }

    // Detect newly vacated background holes behind moving foreground silhouettes:
    // if our backward lookup landed on a closer foreground surface while the pixel
    // itself sits on a motion/depth boundary (or `mv_s2` disagrees sharply with `mv_s0`),
    // re-project using the farthest-depth (background) neighbor MV instead of stretching
    // the foreground silhouette across the hole.
    bool hole_disoccluded = false;
    bool found_bg = false;
    float best_bg_d = 0.0f;
    float3 bg_tap_color = float3(0.0f);
    if (has_depth) {
        best_bg_d = d_here;
        const float2 px_size = float2(float(p.width), float(p.height));
        const float2 mv_diff_px = (mv - mv0) * px_size;
        const float mv_jump_px = length(mv_diff_px);
        // v1.0 early-out: the hole path requires a >2 px MV jump, so smooth
        // pixels skip the extra depth fetch and occlusion test entirely.
        if (mv_jump_px > 2.0f && !splat_applied) {
            const float2 uv_src_c = clamp(uv_src, float2(0.0f), float2(1.0f));
            const float d_src = depth_tex.sample(nea, uv_src_c).x;
            const float occ_thresh = max(0.005f, 0.035f * max(abs(d_here), abs(d_src)));
            const bool src_is_much_closer = reversed_z ? (d_src > d_here + occ_thresh)
                                                       : (d_src < d_here - occ_thresh);
            if (src_is_much_closer) {
            hole_disoccluded = true;
            // Multi-scale directional ray-march along the motion axis to reliably
            // find the farthest-depth background surface across wide x10 holes
            // (up to ~50 px): 6 exponentially spaced distances on both +/-mv_dir
            // plus orthogonal +/-4 px probes.
            const float2 px_size = float2(float(p.width), float(p.height));
            float2 mv_px = mv * px_size;
            if (length(mv_px) < 1e-3f) mv_px = mv0 * px_size;
            const float mv_len = length(mv_px);
            const float2 mv_dir = (mv_len > 1e-3f) ? (mv_px / mv_len) : float2(1.0f, 0.0f);
            const float2 ortho = float2(-mv_dir.y, mv_dir.x);
            const float ray_dists[6] = {2.0f, 4.0f, 8.0f, 16.0f, 28.0f, 44.0f};

            float2 best_bg_mv = mv;
            float best_bg_dist = 0.0f;
            bg_tap_color = color_curr.sample(lin, clamp(uv, float2(0.0f), float2(1.0f))).rgb;

            // 12 directional ray taps (+/- dir at 6 distances) + 2 orthogonal taps.
            for (uint i = 0; i < 14u; ++i) {
                float2 off_px;
                if (i < 6u) {
                    off_px = mv_dir * ray_dists[i];
                } else if (i < 12u) {
                    off_px = -mv_dir * ray_dists[i - 6u];
                } else if (i == 12u) {
                    off_px = ortho * 4.0f;
                } else {
                    off_px = -ortho * 4.0f;
                }
                const float2 nuv = clamp(uv + off_px * inv_size, float2(0.0f), float2(1.0f));
                const float nd = depth_tex.sample(nea, nuv).x;
                const bool farther = reversed_z ? (nd < best_bg_d - 1e-5f) : (nd > best_bg_d + 1e-5f);
                const bool same_depth = abs(nd - best_bg_d) <= 1e-4f;
                const float tap_dist = length(off_px);
                // Prefer the farthest background depth; among equal-depth background
                // taps, prefer the farthest tap from the silhouette so a foreground-
                // dilated MV near the edge cannot win over a clean background MV.
                const bool same_prefer_far = same_depth && (tap_dist > best_bg_dist + 0.5f);
                if (farther || same_prefer_far) {
                    best_bg_d = nd;
                    best_bg_dist = tap_dist;
                    best_bg_mv = mv_field.sample(nea, nuv).xy * p.mv_gain;
                    bg_tap_color = color_curr.sample(lin, nuv).rgb;
                    found_bg = true;
                }
            }
            mv = best_bg_mv;
            uv_src = uv + alpha * mv;
            }
        }
    }

    // v0.8: damped 2nd-order quadratic velocity extrapolation. When previous-frame
    // prepared MVs are available, sample them at the previous-frame location of the
    // same surface (uv_src + mv), compute a bounded acceleration only when the
    // velocity direction is consistent (dot > 0, so cuts/reversals never overshoot),
    // and refine the future displacement.
    // v0.9 adaptive confidence damping for high-alpha silhouettes: when local
    // MV divergence is high on a non-hole edge pixel at alpha > 0.5, slightly
    // damp the extrapolation step so fast silhouettes do not tear.
    const bool edge_damped = (!hole_disoccluded && alpha > 0.5f && mv_div_px > 4.0f);
    float alpha_eff = alpha;
    if (edge_damped) {
        const float edge_conf = smoothstep(4.0f, 48.0f, mv_div_px);
        alpha_eff = mix(alpha, alpha * 0.85f, edge_conf);
        uv_src = uv + alpha_eff * mv;
    }

    const float2 uv_src_base = uv + alpha_eff * mv;
    if (p.has_mv_prev != 0u && accel_active && !hole_disoccluded &&
        depth_edge < 0.05f && mv_div_px < 1.5f) {
        const float2 uv_prev_loc = clamp(uv_src_base + mv, float2(0.0f), float2(1.0f));
        const float2 mv_prev = mv_field_prev.sample(lin, uv_prev_loc).xy * p.mv_gain;
        float2 acc = float2(0.0f);
        if (dot(mv, mv_prev) > 0.0f) {
            const float2 acc_lim = 0.35f * abs(mv) + float2(1e-4f);
            acc = clamp(mv - mv_prev, -acc_lim, acc_lim);
        }
        const float2 disp = alpha_eff * mv + 0.5f * alpha_eff * alpha_eff * acc * p.accel_damping;
        uv_src = uv + disp;
    }

    const float2 edge_pad = 3.0f * inv_size;
    const bool near_border_exit =
        (uv_src.x < edge_pad.x && mv.x < -0.5f * inv_size.x) ||
        (uv_src.x > 1.0f - edge_pad.x && mv.x > 0.5f * inv_size.x) ||
        (uv_src.y < edge_pad.y && mv.y < -0.5f * inv_size.y) ||
        (uv_src.y > 1.0f - edge_pad.y && mv.y > 0.5f * inv_size.y);
    const bool oob = (uv_src.x < 0.0f || uv_src.x > 1.0f || uv_src.y < 0.0f || uv_src.y > 1.0f || near_border_exit);
    float3 rgb;

    if (oob) {
        // Zero-streak mirrored-repeat + OOB-distance-scaled soft directional blur.
        // half3 accumulation lowers register pressure on the OOB path.
        const float oob_x = max(0.0f, max(-uv_src.x, uv_src.x - 1.0f));
        const float oob_y = max(0.0f, max(-uv_src.y, uv_src.y - 1.0f));
        const float oob_dist = max(oob_x, oob_y);
        const float blur_px = clamp(1.5f + oob_dist * float(p.width) * 0.25f, 1.5f, 8.0f);
        const float2 step = inv_size * blur_px;

        half3 acc = half3(color_curr.sample(mir, uv_src).rgb) * half(0.30f);
        acc += half3(color_curr.sample(mir, uv_src + float2(step.x, 0.0f)).rgb) * half(0.14f);
        acc += half3(color_curr.sample(mir, uv_src - float2(step.x, 0.0f)).rgb) * half(0.14f);
        acc += half3(color_curr.sample(mir, uv_src + float2(0.0f, step.y)).rgb) * half(0.14f);
        acc += half3(color_curr.sample(mir, uv_src - float2(0.0f, step.y)).rgb) * half(0.14f);
        acc += half3(color_curr.sample(mir, uv_src + float2(step.x, step.y) * 0.7f).rgb) * half(0.07f);
        acc += half3(color_curr.sample(mir, uv_src - float2(step.x, step.y) * 0.7f).rgb) * half(0.07f);
        const half feather = half(1.0f - saturate(oob_dist * 3.5f) * 0.10f);
        rgb = float3(acc * feather);
    } else {
        // v1.0 hot-path polish: single hardware linear tap. Measured PSNR/SSIM
        // on all x4/x10 extrapolation gates improves versus the 5-tap path while
        // removing 4 texture fetches and filter ALU per pixel.
        const float2 uv_src_clamped = clamp(uv_src, float2(0.0f), float2(1.0f));
        rgb = color_curr.sample(lin, uv_src_clamped).rgb;
        if (hole_disoccluded) {
            // Background-biased depth bilateral fill + farthest background tap color.
            const float2 uv_src_c = clamp(uv_src, float2(0.0f), float2(1.0f));
            const float d_src = has_depth ? depth_tex.sample(nea, uv_src_c).x : 0.0f;
            float3 filled = mfg_bilateral_fill(color_curr, depth_tex, uv_src_c, inv_size,
                                               rgb, d_src, has_depth, true, reversed_z);
            rgb = mix(rgb, filled, 0.75f);
            if (found_bg) {
                rgb = mix(rgb, bg_tap_color, 0.25f);
            }
        } else {
            if (has_depth_prev && has_depth) {
                // Subtle temporal-consistency check against color_prev to clamp single-texel
                // specular / silhouette spikes without introducing lag or ghosting.
                const float2 uv_prev_chk = uv_src + mv;
                if (uv_prev_chk.x >= 0.0f && uv_prev_chk.x <= 1.0f &&
                    uv_prev_chk.y >= 0.0f && uv_prev_chk.y <= 1.0f) {
                    const float dp = depth_prev_tex.sample(nea, uv_prev_chk).x;
                    const float dc = depth_tex.sample(nea, uv_src).x;
                    const float tol = max(0.004f, 0.03f * max(abs(dc), abs(dp)));
                    const bool consistent_depth = abs(dc - dp) <= tol;
                    if (consistent_depth) {
                        const float3 c_prev = color_prev.sample(lin, uv_prev_chk).rgb;
                        const float3 dcol = abs(rgb - c_prev);
                        const float res = (dot(dcol, float3(0.299f, 0.587f, 0.114f))) *
                                          mfg_hdr_scale(rgb, c_prev);
                        // Tiny 12% temporal stabilization only on low-residual matching surfaces.
                        const float stab = 0.12f * (1.0f - smoothstep(0.02f, 0.08f, res));
                        rgb = mix(rgb, c_prev, stab);
                    }
                }
            }
            // v0.9: clamp damped high-alpha silhouette samples to the 3x3
            // color_curr neighbourhood gamut so they never ring or tear.
            if (edge_damped) {
                const float3 center_c = color_curr.sample(lin, uv_src_clamped).rgb;
                float3 nmin, nmax;
                mfg_neighborhood_minmax(color_curr, uv_src_clamped, inv_size, center_c, nmin, nmax);
                rgb = clamp(rgb, nmin, nmax);
                rgb = max(rgb, float3(0.0f));
            }
        }
    }

    return rgb;
}

kernel void mfg_extrapolate_frame(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_field [[texture(2)]],
    texture2d<float, access::write> out_color [[texture(3)]],
    texture2d<float, access::sample> depth_tex [[texture(4)]],
    texture2d<float, access::sample> depth_prev_tex [[texture(5)]],
    texture2d<float, access::read> mv_read [[texture(15)]],
    texture2d<float, access::sample> mv_field_prev [[texture(6)]],
    constant MfgParams &p [[buffer(0)]],
    constant MfgCutState *cut_state [[buffer(1)]],
    constant uint *accel_state [[buffer(2)]],
    device const uint *splat_buf [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup uint tg_splat[36];
    threadgroup uint tg_moved[1];
    threadgroup uint tg_max_key[1];
    const uint ti = lid.y * 16u + lid.x;
    const bool use_tile = (p.has_splat != 0u &&
                           p.splat_w * 4u == p.width && p.splat_h * 4u == p.height);
    int2 base_sc = int2(0);
    if (use_tile) {
        base_sc = int2(tgid) * 4 - 1;
        const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
        const uint simd_group = ti >> 5u;
        if (simd_group == 0u) {
            const uint lane = ti & 31u;
            uint moved = 0u;
            uint max_key = 0u;
            for (uint rep = 0u; rep < 2u; ++rep) {
                const uint c = lane + rep * 32u;
                if (rep == 0u || lane < 4u) {
                    const uint lx = c % 6u;
                    const uint ly = c / 6u;
                    const int gx = clamp(base_sc.x + int(lx), 0, nmax.x);
                    const int gy = clamp(base_sc.y + int(ly), 0, nmax.y);
                    const uint pk = splat_buf[uint(gy) * p.splat_w + uint(gx)];
                    tg_splat[c] = pk;
                    if (pk != 0u) {
                        max_key = max(max_key, pk >> 20u);
                        const uint sx = pk & 0x3FFu;
                        const uint sy = (pk >> 10u) & 0x3FFu;
                        if (sx != uint(gx) || sy != uint(gy)) moved = 1u;
                    }
                }
            }
            const uint any_moved = simd_or(moved);
            const uint group_max = simd_max(max_key);
            if (lane == 0u) {
                tg_moved[0] = any_moved;
                tg_max_key[0] = group_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid.x >= p.width || gid.y >= p.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);

    const float2 inv_size = float2(p.inv_width, p.inv_height);
    const float2 uv = (float2(gid) + 0.5f) * inv_size;
    const bool has_depth = (p.has_depth != 0u);
    const bool reversed_z = (p.reversed_z != 0u);
    const bool has_depth_prev = (p.has_depth_prev != 0u);

    // v0.9 scene-cut guard: output crisp current frame with zero smear.
    if (cut_state->is_cut != 0u) {
        out_color.write(float4(color_curr.sample(nea, uv).rgb, 1.0f), gid);
        return;
    }

    const float4 mv_s0 = mv_read.read(gid);
    const float d_here = has_depth ? depth_tex.sample(nea, uv).x : 0.0f;
    const uint d_here_key = has_depth ? mfg_depth_key(d_here, p.reversed_z) : 0u;
    const bool accel_active = (accel_state[0] != 0u);
    const uint moved_flag = use_tile ? tg_moved[0] : 0u;
    const uint max_key_flag = use_tile ? tg_max_key[0] : 0u;
    const int2 splat_sc = (p.has_splat != 0u && p.splat_w > 0u && p.splat_h > 0u)
        ? clamp(int2(floor(uv * float2(float(p.splat_w), float(p.splat_h)))),
                int2(0), int2(int(p.splat_w) - 1, int(p.splat_h) - 1))
        : int2(0);
    float3 rgb;
    if (!mfg_extrapolate_pixel_fast(color_curr, mv_field, mv_read, splat_buf, &tg_splat[0],
                                    use_tile, base_sc, moved_flag, max_key_flag,
                                    p, inv_size, uv, mv_s0, d_here, has_depth,
                                    reversed_z, has_depth_prev, accel_active, p.t, 0u,
                                    d_here_key, splat_sc, rgb)) {
        rgb = mfg_extrapolate_pixel(color_prev, color_curr, mv_field,
                                    depth_tex, depth_prev_tex, mv_field_prev,
                                    splat_buf, &tg_splat[0], use_tile, base_sc,
                                    moved_flag, p, inv_size, uv, mv_s0, d_here,
                                    has_depth, reversed_z, has_depth_prev,
                                    accel_active, p.t, 0u, d_here_key, splat_sc);
    }
    out_color.write(float4(rgb, 1.0f), gid);
}

// v1.0 multi-output burst kernel: one thread computes all out_count future
// extrapolated frames for its pixel, reusing the common uv/mv_s0/depth_here fetches.
kernel void mfg_extrapolate_burst(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_field [[texture(2)]],
    texture2d<float, access::write> out0 [[texture(3)]],
    texture2d<float, access::write> out1 [[texture(4)]],
    texture2d<float, access::write> out2 [[texture(5)]],
    texture2d<float, access::write> out3 [[texture(6)]],
    texture2d<float, access::write> out4 [[texture(7)]],
    texture2d<float, access::write> out5 [[texture(8)]],
    texture2d<float, access::write> out6 [[texture(9)]],
    texture2d<float, access::write> out7 [[texture(10)]],
    texture2d<float, access::write> out8 [[texture(11)]],
    texture2d<float, access::sample> depth_tex [[texture(12)]],
    texture2d<float, access::sample> depth_prev_tex [[texture(13)]],
    texture2d<float, access::read> mv_read [[texture(15)]],
    texture2d<float, access::sample> mv_field_prev [[texture(14)]],
    constant MfgParams &p [[buffer(0)]],
    constant MfgCutState *cut_state [[buffer(1)]],
    constant uint *accel_state [[buffer(2)]],
    device const uint *splat_buf [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup uint tg_splat[9][36];
    threadgroup uint tg_moved[9];
    threadgroup uint tg_max_key[9];
    const uint ti = lid.y * 16u + lid.x;
    const uint out_n = (FC_BURST_COUNT > 0u) ? FC_BURST_COUNT : p.out_count;
    const bool has_depth = (FC_BURST_COUNT > 0u) ? FC_HAS_DEPTH : (p.has_depth != 0u);
    const bool has_depth_prev = (FC_BURST_COUNT > 0u) ? FC_HAS_DEPTH_PREV
                                                     : (p.has_depth_prev != 0u);
    const bool use_tile = (p.has_splat != 0u && out_n > 0u &&
                           p.splat_w * 4u == p.width && p.splat_h * 4u == p.height);
    int2 base_sc = int2(0);
    if (use_tile) {
        base_sc = int2(tgid) * 4 - 1;
        const int2 nmax = int2(int(p.splat_w) - 1, int(p.splat_h) - 1);
        const uint simd_group = ti >> 5u;
        const uint lane = ti & 31u;
        for (uint u = simd_group; u < out_n; u += 8u) {
            uint moved = 0u;
            uint max_key = 0u;
            for (uint rep = 0u; rep < 2u; ++rep) {
                const uint c = lane + rep * 32u;
                if (rep == 0u || lane < 4u) {
                    const uint lx = c % 6u;
                    const uint ly = c / 6u;
                    const int gx = clamp(base_sc.x + int(lx), 0, nmax.x);
                    const int gy = clamp(base_sc.y + int(ly), 0, nmax.y);
                    const uint pk = splat_buf[u * p.splat_slice_stride +
                                               uint(gy) * p.splat_w + uint(gx)];
                    tg_splat[u][c] = pk;
                    if (pk != 0u) {
                        max_key = max(max_key, pk >> 20u);
                        const uint sx = pk & 0x3FFu;
                        const uint sy = (pk >> 10u) & 0x3FFu;
                        if (sx != uint(gx) || sy != uint(gy)) moved = 1u;
                    }
                }
            }
            const uint any_moved = simd_or(moved);
            const uint group_max = simd_max(max_key);
            if (lane == 0u) {
                tg_moved[u] = any_moved;
                tg_max_key[u] = group_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid.x >= p.width || gid.y >= p.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);

    const float2 inv_size = float2(p.inv_width, p.inv_height);
    const float2 uv = (float2(gid) + 0.5f) * inv_size;
    const bool reversed_z = (p.reversed_z != 0u);

    if (cut_state->is_cut != 0u) {
        float4 cur = float4(color_curr.sample(nea, uv).rgb, 1.0f);
        if (FC_BURST_COUNT > 0u) {
#pragma unroll
            for (uint u = 0u; u < FC_BURST_COUNT; ++u) {
                MFG_WRITE_OUTPUT_INDEX(u, cur, gid);
            }
        } else {
            for (uint u = 0u; u < p.out_count; ++u) {
                mfg_write_outputs9(out0, out1, out2, out3, out4, out5, out6, out7, out8,
                                   u, cur, gid);
            }
        }
        return;
    }

    const float4 mv_s0 = mv_read.read(gid);
    const float d_here = has_depth ? depth_tex.sample(nea, uv).x : 0.0f;
    const uint d_here_key = has_depth ? mfg_depth_key(d_here, p.reversed_z) : 0u;
    const bool accel_active = (accel_state[0] != 0u);
    const int2 splat_sc = (p.has_splat != 0u && p.splat_w > 0u && p.splat_h > 0u)
        ? clamp(int2(floor(uv * float2(float(p.splat_w), float(p.splat_h)))),
                int2(0), int2(int(p.splat_w) - 1, int(p.splat_h) - 1))
        : int2(0);
    if (FC_BURST_COUNT > 0u) {
#pragma unroll
        for (uint u = 0u; u < FC_BURST_COUNT; ++u) {
            const uint moved_flag = use_tile ? tg_moved[u] : 0u;
            const uint max_key_flag = use_tile ? tg_max_key[u] : 0u;
            float3 rgb;
            if (!mfg_extrapolate_pixel_fast(color_curr, mv_field, mv_read, splat_buf,
                                            &tg_splat[u][0], use_tile, base_sc,
                                            moved_flag, max_key_flag, p, inv_size, uv,
                                            mv_s0, d_here, has_depth, reversed_z,
                                            has_depth_prev, accel_active, p.out_t[u],
                                            u, d_here_key, splat_sc, rgb)) {
                rgb = mfg_extrapolate_pixel(color_prev, color_curr, mv_field,
                                            depth_tex, depth_prev_tex, mv_field_prev,
                                            splat_buf, &tg_splat[u][0], use_tile,
                                            base_sc, moved_flag, p, inv_size, uv,
                                            mv_s0, d_here, has_depth, reversed_z,
                                            has_depth_prev, accel_active, p.out_t[u],
                                            u, d_here_key, splat_sc);
            }
            MFG_WRITE_OUTPUT_INDEX(u, float4(rgb, 1.0f), gid);
        }
    } else {
        for (uint u = 0u; u < p.out_count; ++u) {
            const uint moved_flag = use_tile ? tg_moved[u] : 0u;
            const uint max_key_flag = use_tile ? tg_max_key[u] : 0u;
            float3 rgb;
            if (!mfg_extrapolate_pixel_fast(color_curr, mv_field, mv_read, splat_buf,
                                            &tg_splat[u][0], use_tile, base_sc,
                                            moved_flag, max_key_flag, p, inv_size, uv,
                                            mv_s0, d_here, has_depth, reversed_z,
                                            has_depth_prev, accel_active, p.out_t[u],
                                            u, d_here_key, splat_sc, rgb)) {
                rgb = mfg_extrapolate_pixel(color_prev, color_curr, mv_field,
                                            depth_tex, depth_prev_tex, mv_field_prev,
                                            splat_buf, &tg_splat[u][0], use_tile,
                                            base_sc, moved_flag, p, inv_size, uv,
                                            mv_s0, d_here, has_depth, reversed_z,
                                            has_depth_prev, accel_active, p.out_t[u],
                                            u, d_here_key, splat_sc);
            }
            mfg_write_outputs9(out0, out1, out2, out3, out4, out5, out6, out7, out8,
                               u, float4(rgb, 1.0f), gid);
        }
    }
}
