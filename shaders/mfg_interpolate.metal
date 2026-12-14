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

// Stage 1: Depth-aware motion vector dilation & temporal midpoint field.
// Samples a 3x3 neighborhood and picks the foreground (closest-depth) motion vector
// to prevent background bleeding around moving silhouettes.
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

    if (p.has_depth != 0u) {
        float best_d = depth_tex.sample(s, uv).x;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float2 nuv = uv + float2(float(dx), float(dy)) * inv_size;
                float d = depth_tex.sample(s, nuv).x;
                bool closer = (p.reversed_z != 0u) ? (d > best_d) : (d < best_d);
                if (closer) {
                    best_d = d;
                    best_mv = mv_tex.sample(s, nuv).xy;
                }
            }
        }
    }

    out_mv.write(float4(best_mv.x * p.mv_scale_x, best_mv.y * p.mv_scale_y, 0.0f, 0.0f), gid);
}

// Stage 2: Bidirectional motion-compensated frame synthesis at arbitrary t in (0, 1).
// Supports x2 (t=0.5), x3 (1/3, 2/3), x4 (1/4..3/4), x6 (1/6..5/6) with disocclusion handling.
kernel void mfg_interpolate_frame(
    texture2d<float, access::sample> color_prev [[texture(0)]],
    texture2d<float, access::sample> color_curr [[texture(1)]],
    texture2d<float, access::sample> mv_field [[texture(2)]],
    texture2d<float, access::write> out_color [[texture(3)]],
    constant MfgParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 inv_size = float2(1.0f / float(p.width), 1.0f / float(p.height));
    float2 uv = (float2(gid) + 0.5f) * inv_size;

    // Motion vector convention: mv points from curr pixel -> prev pixel (uv_prev = uv_curr + mv).
    // At intermediate time t in (0, 1):
    //   pos(t) = pos(0)*(1-t) + pos(1)*t
    //   so sample prev at uv + (1 - t) * mv  ( Wait: if object moved by +delta from prev->curr,
    //   then uv_prev = uv_curr - delta, so mv = uv_prev - uv_curr = -delta.
    //   At time t, object is at uv_prev + t*delta = uv_curr - (1-t)*delta = uv_curr + (1-t)*mv.
    //   Therefore for a pixel at uv at time t:
    //     corresponding uv in prev (t=0): uv + t * mv
    //     corresponding uv in curr (t=1): uv - (1 - t) * mv
    //   Verify: when t=0 -> uv_prev = uv, uv_curr = uv - mv = uv + delta.
    //           when t=1 -> uv_prev = uv + mv, uv_curr = uv.
    //   And refine mv once via midpoint lookup for curved / fast motion!
    float2 mv0 = mv_field.sample(lin, uv).xy;
    float2 uv_curr_est = clamp(uv - (1.0f - p.t) * mv0, float2(0.0f), float2(1.0f));
    float2 mv = mv_field.sample(lin, uv_curr_est).xy;

    float2 uv_prev = uv + p.t * mv;
    float2 uv_curr = uv - (1.0f - p.t) * mv;

    bool oob_prev = (uv_prev.x < 0.0f || uv_prev.x > 1.0f || uv_prev.y < 0.0f || uv_prev.y > 1.0f);
    bool oob_curr = (uv_curr.x < 0.0f || uv_curr.x > 1.0f || uv_curr.y < 0.0f || uv_curr.y > 1.0f);

    float4 c_prev = color_prev.sample(lin, clamp(uv_prev, float2(0.0f), float2(1.0f)));
    float4 c_curr = color_curr.sample(lin, clamp(uv_curr, float2(0.0f), float2(1.0f)));

    // Compute photometric consistency & local motion gradient to detect disocclusions.
    float3 diff = abs(c_prev.rgb - c_curr.rgb);
    float luma_diff = dot(diff, float3(0.299f, 0.587f, 0.114f));
    float disocc = smoothstep(0.18f, 0.45f, luma_diff);

    float w_curr = p.t;
    if (oob_prev && !oob_curr) {
        w_curr = 1.0f;
    } else if (oob_curr && !oob_prev) {
        w_curr = 0.0f;
    } else if (disocc > 0.01f) {
        // Under disocclusion, bias toward the temporally nearer frame to avoid double-vision ghosting.
        float hard_side = (p.t >= 0.5f) ? 1.0f : 0.0f;
        w_curr = mix(p.t, hard_side, disocc * 0.85f);
    }

    float4 result = mix(c_prev, c_curr, w_curr);
    out_color.write(float4(result.rgb, 1.0f), gid);
}
