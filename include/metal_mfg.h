#ifndef METAL_MFG_H
#define METAL_MFG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalMfgContext MetalMfgContext;

typedef enum MetalMfgBackend {
    METAL_MFG_BACKEND_COMPUTE_WARP = 0, // Bidirectional MV warp + depth disocclusion (x2..x6)
    METAL_MFG_BACKEND_HYBRID_MTLFX = 1, // Uses MTLFXFrameInterpolator when available + compute fallback
} MetalMfgBackend;

// Version of the public ABI/implementation shipped in this header.
#define METAL_MFG_VERSION_MAJOR 0
#define METAL_MFG_VERSION_MINOR 6
#define METAL_MFG_VERSION_PATCH 0
#define METAL_MFG_VERSION_STRING "0.6.0"

// Default anti-ghosting strictness applied when ghosting_strictness <= 0.
#define METAL_MFG_DEFAULT_GHOSTING_STRICTNESS 0.75f
// Default silhouette MV-divergence threshold (in pixels) used by the guard.
#define METAL_MFG_DEFAULT_MV_DIVERGENCE_PX 4.0f

typedef struct MetalMfgConfig {
    uint32_t width;
    uint32_t height;
    uint32_t multiplier;      // 2, 3, 4, 5, or 6 (generates multiplier - 1 intermediate frames)
    MetalMfgBackend backend;
    float mv_scale_x;         // Scale converting raw MV texture values to normalized UV delta
    float mv_scale_y;
    bool reversed_z;          // true if near = 1.0, far = 0.0 (common in DX12/Metal)
    // When true, the first encode (or an explicit metal_mfg_calibrate_mv call) probes the
    // 8 candidate MV conventions (sign_x, sign_y) x (UV, pixel) on the GPU and locks
    // mv_scale_x / mv_scale_y to the lowest photometric warp error. Backward compatible
    // default is false (zero-initialized structs keep v0.3 behaviour).
    bool auto_calibrate_mv;
    // Anti-ghosting aggressiveness in [0, 1]. Higher values shrink the photometric
    // consistency window, so more inconsistent pixels take the hard single-sample path.
    // Values <= 0 select METAL_MFG_DEFAULT_GHOSTING_STRICTNESS.
    float ghosting_strictness;
} MetalMfgConfig;

typedef struct MetalMfgFrameInputs {
    void *color_prev;         // id<MTLTexture> (previous real frame, RGBA8/RGBA16F/BGRA8)
    void *color_curr;         // id<MTLTexture> (current real frame)
    void *depth_curr;         // id<MTLTexture> (optional; pass NULL if unavailable)
    void *motion_vectors;     // id<MTLTexture> (RG16F/RG32F: curr -> prev screen-space delta)
    void *depth_prev;         // id<MTLTexture> (optional v0.5: previous real frame depth for exact disocclusion rejection)
} MetalMfgFrameInputs;

typedef struct MetalMfgStats {
    double last_gpu_ms;
    uint64_t frames_generated;
    uint32_t active_multiplier;
    MetalMfgBackend active_backend;

    // MV convention calibration diagnostics.
    bool mv_calibrated;              // true once a convention has been probed and locked
    uint32_t mv_calibration_probes;  // number of probe dispatches performed
    float mv_scale_x;                // currently locked scale_x (raw MV -> UV delta)
    float mv_scale_y;                // currently locked scale_y (raw MV -> UV delta)
    double last_calibration_ms;      // GPU time of the most recent probe dispatch
    float mv_calib_error[8];         // mean photometric error per candidate (see docs)
} MetalMfgStats;

// Create/destroy context bound to an existing id<MTLDevice>.
MetalMfgContext *metal_mfg_create(void *mtl_device, const MetalMfgConfig *config);
void metal_mfg_destroy(MetalMfgContext *ctx);

// Encode a single interpolated frame at t in (0.0, 1.0) into out_color (id<MTLTexture>).
// Returns true on success.
bool metal_mfg_encode_at(
    MetalMfgContext *ctx,
    void *mtl_command_buffer,
    const MetalMfgFrameInputs *inputs,
    float t,
    void *out_color
);

// Encode all (multiplier - 1) intermediate frames for a burst:
// out_textures must have length (multiplier - 1), corresponding to t = 1/M, 2/M, ..., (M-1)/M.
bool metal_mfg_encode_burst(
    MetalMfgContext *ctx,
    void *mtl_command_buffer,
    const MetalMfgFrameInputs *inputs,
    void *const *out_textures,
    uint32_t out_count
);

// Probe the 8 candidate motion-vector conventions on the GPU and lock the one with the
// lowest photometric warp error, i.e. mean(|color_prev(uv + raw_mv * candidate) -
// color_curr(uv)|) over a strided sample grid. Candidates are (sign_x, sign_y) in {-1, +1}^2 crossed with
// (normalized UV scale 1.0, pixel scale 1/W and 1/H). Blocks until the probe completes.
// out_scale_x / out_scale_y (optional) receive the locked raw-MV -> UV-delta scales, so a
// caller can feed them back into MetalMfgConfig. Returns false on invalid inputs, or
// when the frame is static (all 8 candidate errors within 0.002 of each other): in that
// case no scale is locked and auto-calibration retries on the next frame with motion.
bool metal_mfg_calibrate_mv(
    MetalMfgContext *ctx,
    void *mtl_queue,
    const MetalMfgFrameInputs *inputs,
    float *out_scale_x,
    float *out_scale_y
);

void metal_mfg_get_stats(const MetalMfgContext *ctx, MetalMfgStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif // METAL_MFG_H
