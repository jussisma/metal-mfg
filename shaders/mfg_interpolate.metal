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

static inline float mfg_luma(float3 c) {
    return dot(c, float3(0.299f, 0.587f, 0.114f));
}

// Stage 1: Depth-edge-aware motion vector dilation & midpoint field.
// Compares center depth against the full 3x3 neighborhood to detect silhouettes,
// then propagates the foreground (closest-depth) motion vector across the edge.
// Output: RGBA16F = (mv.x * scale, mv.y * scale, depth_edge_mask, 0).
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
        // Relative depth discontinuity comparing center vs 3x3 neighborhood.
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

// 4-tap edge-preserving spatial inpainting (plain photometric edge stopping).
static inline float3 mfg_inpaint4_plain(
    texture2d<float, access::sample> tex,
    float2 uv,
    float2 inv_size,
    float3 center
) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 offsets[4] = { float2(1.5f, 0.0f), float2(-1.5f, 0.0f),
                          float2(0.0f, 1.5f), float2(0.0f, -1.5f) };
    float lc = mfg_luma(center);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float2 tuv = clamp(uv + offsets[i] * inv_size, float2(0.0f), float2(1.0f));
        float3 c = tex.sample(lin, tuv).rgb;
        float lt = mfg_luma(c);
        float w = exp(-abs(lt - lc) * 8.0f);
        acc += c * w;
        wsum += w;
    }
    return acc / max(wsum, 1e-4f);
}

// 4-tap edge-preserving inpainting guided by depth similarity so taps from the
// foreground silhouette never bleed into an exposed background pixel.
static inline float3 mfg_inpaint4_depth(
    texture2d<float, access::sample> color_tex,
    texture2d<float, access::sample> depth_tex,
    float2 uv,
    float2 inv_size,
    float3 center,
    float center_d,
    bool has_depth
) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nea(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 offsets[4] = { float2(1.5f, 0.0f), float2(-1.5f, 0.0f),
                          float2(0.0f, 1.5f), float2(0.0f, -1.5f) };
    float lc = mfg_luma(center);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float2 tuv = clamp(uv + offsets[i] * inv_size, float2(0.0f), float2(1.0f));
        float3 c = color_tex.sample(lin, tuv).rgb;
        float lt = mfg_luma(c);
        float w = exp(-abs(lt - lc) * 6.0f);
        if (has_depth) {
            float dt = depth_tex.sample(nea, tuv).x;
            float dd = abs(dt - center_d);
            w *= exp(-dd * 180.0f);
        }
        acc += c * w;
        wsum += w;
    }
    return acc / max(wsum, 1e-4f);
}

// Stage 2: Bidirectional motion-compensated frame synthesis at arbitrary t in (0, 1).
// Supports x2 (t=0.5), x3 (1/3, 2/3), x4 (1/4..3/4), x6 (1/6..5/6).
// Depth-edge aware disocclusion detection + photometric consistency check drive a
// 4-tap edge-preserving inpainting pass around fast foreground silhouettes.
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

    float w_curr = p.t;
    float3 result_rgb = c_prev.rgb;

    if (oob_prev && !oob_curr) {
        w_curr = 1.0f;
        result_rgb = mix(c_prev.rgb, c_curr.rgb, w_curr);
    } else if (oob_curr && !oob_prev) {
        w_curr = 0.0f;
        result_rgb = mix(c_prev.rgb, c_curr.rgb, w_curr);
    } else if (disocc > 0.004f) {
        // Under disocclusion, bias toward the temporally nearer frame, then replace
        // the ghosted blend with 4-tap edge-preserving inpainting on that side.
        float hard_side = (p.t >= 0.5f) ? 1.0f : 0.0f;
        float blend = disocc * 0.85f;
        w_curr = mix(p.t, hard_side, blend);
        float3 base = mix(c_prev.rgb, c_curr.rgb, w_curr);

        // Detect whether the current-frame sample sits on a background pixel next to
        // a closer foreground surface using depth discontinuity (3x3 center check).
        bool curr_is_bg_edge = false;
        float d_curr = 0.0f;
        if (p.has_depth != 0u) {
            d_curr = depth_tex.sample(nea, uv_curr_c).x;
            float d_min = d_curr;
            float d_max = d_curr;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    float2 nuv = clamp(uv_curr_c + float2(float(dx), float(dy)) * inv_size,
                                       float2(0.0f), float2(1.0f));
                    float dn = depth_tex.sample(nea, nuv).x;
                    d_min = min(d_min, dn);
                    d_max = max(d_max, dn);
                }
            }
            float depth_span = abs(d_max - d_min);
            float edge_thresh = max(0.01f, 0.05f * max(abs(d_curr), 0.05f));
            if (depth_span > edge_thresh) {
                bool has_closer = (p.reversed_z != 0u) ? (d_max > d_curr + edge_thresh)
                                                       : (d_min < d_curr - edge_thresh);
                curr_is_bg_edge = has_closer;
            }
        }

        float3 filled;
        if (curr_is_bg_edge || hard_side > 0.5f) {
            filled = mfg_inpaint4_depth(color_curr, depth_tex, uv_curr_c, inv_size,
                                        c_curr.rgb, d_curr, p.has_depth != 0u);
        } else {
            filled = mfg_inpaint4_plain(color_prev, uv_prev_c, inv_size, c_prev.rgb);
        }
        // Edge-aware blend: stronger depth edge => trust the 4-tap reconstruction more.
        float inpaint_mix = saturate(blend * smoothstep(0.12f, 0.65f, depth_edge));
        result_rgb = mix(base, filled, inpaint_mix);
    } else {
        result_rgb = mix(c_prev.rgb, c_curr.rgb, w_curr);
    }

    out_color.write(float4(result_rgb, 1.0f), gid);
}
