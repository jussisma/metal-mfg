#include <metal_stdlib>
using namespace metal;

struct MfgParams {
    uint width;
    uint height;
    float t;            // Interpolation factor in (0, 1)
    float mv_scale_x;
    float mv_scale_y;
    uint has_depth;
    uint reversed_z;
    uint _pad;
};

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

static inline float mfg_luma(float3 c) {
    return dot(c, float3(0.299f, 0.587f, 0.114f));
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

static inline float3 mfg_read_rgb_clamped(
    texture2d<float, access::read> tex,
    int2 pos,
    int2 maxp
) {
    return tex.read(uint2(clamp(pos, int2(0), maxp))).rgb;
}

// Pass F3: coarse block matching on the 1/4-res RGB pyramid. Evaluated on a
// 1/8-resolution grid (one thread per 2x2 quarter-res block) with quarter-res
// displacement precision, which avoids periodic aliasing while staying fast.
kernel void mfg_flow_match_coarse(
    texture2d<float, access::read> luma_prev [[texture(0)]],
    texture2d<float, access::read> luma_curr [[texture(1)]],
    texture2d<float, access::write> flow_coarse [[texture(2)]],
    constant MfgFlowParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.match_w || gid.y >= p.match_h) return;
    int2 maxp = int2(int(p.coarse_w) - 1, int(p.coarse_h) - 1);
    int2 cp = int2(gid) * 2;
    // 2x2 patch on the 1/4-res grid (8x8 full-res footprint). Matching on all
    // three color channels avoids photometric cancellation aliases.
    float3 c00 = mfg_read_rgb_clamped(luma_curr, cp, maxp);
    float3 c10 = mfg_read_rgb_clamped(luma_curr, cp + int2(1, 0), maxp);
    float3 c01 = mfg_read_rgb_clamped(luma_curr, cp + int2(0, 1), maxp);
    float3 c11 = mfg_read_rgb_clamped(luma_curr, cp + int2(1, 1), maxp);

    const int R = 12;
    float best_sad = 1e30f;
    int2 best = int2(0);
    // Hierarchical search: stride-2 sweep over +/-48px, then +/-1 quarter-res
    // refinement. ~3.5x fewer candidates than exhaustive with identical accuracy
    // because the correlation surface is smooth at 1/4 resolution.
    for (int dy = -R; dy <= R; dy += 2) {
        for (int dx = -R; dx <= R; dx += 2) {
            int2 base = cp + int2(dx, dy);
            float3 p00 = mfg_read_rgb_clamped(luma_prev, base, maxp);
            float3 p10 = mfg_read_rgb_clamped(luma_prev, base + int2(1, 0), maxp);
            float3 p01 = mfg_read_rgb_clamped(luma_prev, base + int2(0, 1), maxp);
            float3 p11 = mfg_read_rgb_clamped(luma_prev, base + int2(1, 1), maxp);
            float3 d00 = abs(c00 - p00);
            float3 d10 = abs(c10 - p10);
            float3 d01 = abs(c01 - p01);
            float3 d11 = abs(c11 - p11);
            float sad = (d00.x + d00.y + d00.z) + (d10.x + d10.y + d10.z) +
                        (d01.x + d01.y + d01.z) + (d11.x + d11.y + d11.z);
            // Small displacement penalty regularizes flat/ambiguous regions.
            sad += 0.0015f * float(abs(dx) + abs(dy));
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
            float3 p00 = mfg_read_rgb_clamped(luma_prev, base, maxp);
            float3 p10 = mfg_read_rgb_clamped(luma_prev, base + int2(1, 0), maxp);
            float3 p01 = mfg_read_rgb_clamped(luma_prev, base + int2(0, 1), maxp);
            float3 p11 = mfg_read_rgb_clamped(luma_prev, base + int2(1, 1), maxp);
            float3 d00 = abs(c00 - p00);
            float3 d10 = abs(c10 - p10);
            float3 d01 = abs(c01 - p01);
            float3 d11 = abs(c11 - p11);
            float sad = (d00.x + d00.y + d00.z) + (d10.x + d10.y + d10.z) +
                        (d01.x + d01.y + d01.z) + (d11.x + d11.y + d11.z);
            sad += 0.0015f * float(abs(cand.x) + abs(cand.y));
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
    texture2d<float, access::sample> luma_prev [[texture(0)]],
    texture2d<float, access::sample> luma_curr [[texture(1)]],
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
    float cur[4];
    for (int i = 0; i < 4; ++i) {
        cur[i] = luma_curr.sample(lin, clamp(uv + patch_off[i] * inv_half, float2(0.0f), float2(1.0f))).a;
    }

    const int R = 1;
    float best_sad = 1e30f;
    float2 best_uv = base_uv;
    for (int dy = -R; dy <= R; ++dy) {
        for (int dx = -R; dx <= R; ++dx) {
            float2 disp_uv = (base_px + float2(float(dx), float(dy))) * inv_half;
            float sad = 0.0f;
            for (int i = 0; i < 4; ++i) {
                float2 puv = clamp(uv + disp_uv + patch_off[i] * inv_half, float2(0.0f), float2(1.0f));
                sad += abs(cur[i] - luma_prev.sample(lin, puv).a);
            }
            sad += 0.0003f * float(abs(dx) + abs(dy));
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
    texture2d<float, access::sample> guide_luma [[texture(1)]],
    texture2d<float, access::write> flow_full [[texture(2)]],
    constant MfgFlowParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.full_w || gid.y >= p.full_h) return;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 uv = (float2(gid) + 0.5f) * float2(1.0f / float(p.full_w), 1.0f / float(p.full_h));
    float2 half_dims = float2(float(p.half_w), float(p.half_h));
    float2 hp = uv * half_dims - 0.5f; // half-res pixel-center coordinate
    int2 base = int2(floor(hp + 0.5f));
    int2 maxp = int2(int(p.half_w) - 1, int(p.half_h) - 1);
    float center_l = guide_luma.sample(lin, uv).a;

    float2 acc = float2(0.0f);
    float wsum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = base + int2(dx, dy);
            int2 qc = clamp(q, int2(0), maxp);
            float2 quv = (float2(qc) + 0.5f) / half_dims;
            float2 mv = flow_half.sample(nea, quv).xy;
            float l = guide_luma.sample(nea, quv).a;
            float2 d = float2(q) - hp;
            float ws = exp(-dot(d, d) * 0.5f);
            float wl = exp(-abs(l - center_l) * 14.0f);
            float w = ws * wl;
            acc += mv * w;
            wsum += w;
        }
    }
    if (wsum < 1e-4f) {
        acc = flow_half.sample(lin, uv).xy;
        wsum = 1.0f;
    }
    flow_full.write(float4(acc / wsum, 0.0f, 1.0f), gid);
}

// ---------------------------------------------------------------------------
// Stage 1: Depth-edge-aware motion vector dilation & midpoint field.
// ---------------------------------------------------------------------------
kernel void mfg_prepare_mv(
    texture2d<float, access::sample> mv_tex [[texture(0)]],
    texture2d<float, access::sample> depth_tex [[texture(1)]],
    texture2d<float, access::write> out_mv [[texture(2)]],
    constant MfgParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 inv_size = float2(1.0f / float(p.width), 1.0f / float(p.height));
    float2 uv = (float2(gid) + 0.5f) * inv_size;

    float2 best_mv = mv_tex.sample(s, uv).xy;
    float depth_edge = 0.0f;

    if (p.has_depth != 0u) {
        float center_d = depth_tex.sample(s, uv).x;
        float best_d = center_d;
        float max_rel_diff = 0.0f;
        float depth_scale = max(abs(center_d), 0.05f);

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float2 nuv = uv + float2(float(dx), float(dy)) * inv_size;
                float d = depth_tex.sample(s, nuv).x;
                float diff = abs(d - center_d);
                max_rel_diff = max(max_rel_diff, diff / depth_scale);

                bool closer = (p.reversed_z != 0u) ? (d > best_d) : (d < best_d);
                if (closer && diff > 0.002f) {
                    best_d = d;
                    best_mv = mv_tex.sample(s, nuv).xy;
                }
            }
        }
        depth_edge = saturate(smoothstep(0.015f, 0.12f, max_rel_diff));
    }

    out_mv.write(float4(best_mv.x * p.mv_scale_x,
                        best_mv.y * p.mv_scale_y,
                        depth_edge,
                        0.0f), gid);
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

// Stage 2: Bidirectional motion-compensated frame synthesis at arbitrary t in (0, 1).
// Supports x2 (t=0.5), x3 (1/3, 2/3), x4 (1/4..3/4), x6 (1/6..5/6).
// Adds bidirectional motion-vector consistency, foreground/background depth
// disocclusion classification and bilateral edge-preserving hole filling.
kernel void mfg_interpolate_frame(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_field [[texture(2)]],
    texture2d<float, access::write> out_color [[texture(3)]],
    texture2d<float, access::sample> depth_tex [[texture(4)]],
    constant MfgParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 inv_size = float2(1.0f / float(p.width), 1.0f / float(p.height));
    float2 uv = (float2(gid) + 0.5f) * inv_size;

    // Motion vector convention: mv points from curr pixel -> prev pixel (uv_prev = uv_curr + mv).
    float4 mv_s0 = mv_field.sample(lin, uv);
    float2 mv0 = mv_s0.xy;
    float2 uv_curr_est = clamp(uv - (1.0f - p.t) * mv0, float2(0.0f), float2(1.0f));
    float4 mv_s1 = mv_field.sample(lin, uv_curr_est);
    float2 mv = mv_s1.xy;
    float depth_edge = max(mv_s0.z, mv_s1.z);

    float2 uv_prev = uv + p.t * mv;
    float2 uv_curr = uv - (1.0f - p.t) * mv;

    bool oob_prev = (uv_prev.x < 0.0f || uv_prev.x > 1.0f || uv_prev.y < 0.0f || uv_prev.y > 1.0f);
    bool oob_curr = (uv_curr.x < 0.0f || uv_curr.x > 1.0f || uv_curr.y < 0.0f || uv_curr.y > 1.0f);

    float2 uv_prev_c = clamp(uv_prev, float2(0.0f), float2(1.0f));
    float2 uv_curr_c = clamp(uv_curr, float2(0.0f), float2(1.0f));

    float4 c_prev = color_prev.sample(lin, uv_prev_c);
    float4 c_curr = color_curr.sample(lin, uv_curr_c);

    // Photometric consistency check.
    float3 diff = abs(c_prev.rgb - c_curr.rgb);
    float luma_diff = dot(diff, float3(0.299f, 0.587f, 0.114f));
    float disocc = smoothstep(0.18f, 0.45f, luma_diff);

    // Bidirectional motion consistency: compare midpoint flow against flow at the
    // previous-frame warped site; divergence flags motion boundaries / holes.
    float mv_inconsistency = 0.0f;
    if (disocc <= 0.004f && (depth_edge > 0.02f || p.has_depth == 0u)) {
        float2 mv_at_prev = mv_field.sample(lin, uv_prev_c).xy;
        float2 mv_px = float2(float(p.width), float(p.height));
        float fb_err_px = length((mv - mv_at_prev) * mv_px);
        mv_inconsistency = saturate(fb_err_px / 12.0f);
        // Combined confidence: motion divergence only flags a hole when the
        // photometric residual is also non-trivial (e.g. textured silhouettes).
        float disocc_mv = smoothstep(0.85f, 0.99f, mv_inconsistency) *
                          smoothstep(0.14f, 0.24f, luma_diff) * 0.8f;
        disocc = max(disocc, disocc_mv);
    }

    float w_curr = p.t;
    float3 result_rgb = c_prev.rgb;

    if (oob_prev && !oob_curr) {
        w_curr = 1.0f;
        result_rgb = mix(c_prev.rgb, c_curr.rgb, w_curr);
    } else if (oob_curr && !oob_prev) {
        w_curr = 0.0f;
        result_rgb = mix(c_prev.rgb, c_curr.rgb, w_curr);
    } else if (disocc > 0.004f) {
        bool has_depth = p.has_depth != 0u;
        bool reversed_z = p.reversed_z != 0u;

        // Foreground/background depth disocclusion classification around curr site.
        bool curr_is_bg_edge = false;
        bool curr_is_fg_edge = false;
        float d_curr = 0.0f;
        if (has_depth) {
            d_curr = depth_tex.sample(nea, uv_curr_c).x;
            float d_near = d_curr;
            float d_far = d_curr;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    float2 nuv = clamp(uv_curr_c + float2(float(dx), float(dy)) * inv_size,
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

        // Exposed background behind a foreground silhouette is only valid in the
        // current frame -> always source the hole fill from the current side.
        float hard_side = (p.t >= 0.5f) ? 1.0f : 0.0f;
        if (curr_is_bg_edge) hard_side = 1.0f;
        float blend = disocc * 0.85f;
        w_curr = mix(p.t, hard_side, blend);
        float3 base = mix(c_prev.rgb, c_curr.rgb, w_curr);

        bool use_curr_side = (curr_is_bg_edge || hard_side > 0.5f);
        bool fill_bg = curr_is_bg_edge;
        float3 filled;
        if (curr_is_bg_edge || curr_is_fg_edge) {
            if (use_curr_side) {
                filled = mfg_bilateral_fill(color_curr, depth_tex, uv_curr_c, inv_size,
                                            c_curr.rgb, d_curr, has_depth, fill_bg, reversed_z);
            } else {
                filled = mfg_bilateral_fill(color_prev, depth_tex, uv_prev_c, inv_size,
                                            c_prev.rgb, d_curr, has_depth, fill_bg, reversed_z);
            }
        } else if (use_curr_side) {
            filled = mfg_bilateral_fill(color_curr, depth_tex, uv_curr_c, inv_size,
                                        c_curr.rgb, d_curr, has_depth, fill_bg, reversed_z);
        } else {
            filled = mfg_bilateral_fill(color_prev, depth_tex, uv_prev_c, inv_size,
                                        c_prev.rgb, 0.0f, false, false, reversed_z);
        }
        float inpaint_mix = saturate(blend * smoothstep(0.12f, 0.65f, depth_edge) *
                                     mix(0.85f, 1.10f, mv_inconsistency));
        result_rgb = mix(base, filled, inpaint_mix);
    } else {
        result_rgb = mix(c_prev.rgb, c_curr.rgb, w_curr);
    }

    out_color.write(float4(result_rgb, 1.0f), gid);
}
