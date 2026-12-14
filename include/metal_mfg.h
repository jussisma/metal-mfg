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

typedef struct MetalMfgConfig {
    uint32_t width;
    uint32_t height;
    uint32_t multiplier;      // 2, 3, 4, 5, or 6 (generates multiplier - 1 intermediate frames)
    MetalMfgBackend backend;
    float mv_scale_x;         // Scale converting raw MV texture values to normalized UV delta
    float mv_scale_y;
    bool reversed_z;          // true if near = 1.0, far = 0.0 (common in DX12/Metal)
} MetalMfgConfig;

typedef struct MetalMfgFrameInputs {
    void *color_prev;         // id<MTLTexture> (previous real frame, RGBA8/RGBA16F/BGRA8)
    void *color_curr;         // id<MTLTexture> (current real frame)
    void *depth_curr;         // id<MTLTexture> (optional; pass NULL if unavailable)
    void *motion_vectors;     // id<MTLTexture> (RG16F/RG32F: curr -> prev screen-space delta)
} MetalMfgFrameInputs;

typedef struct MetalMfgStats {
    double last_gpu_ms;
    uint64_t frames_generated;
    uint32_t active_multiplier;
    MetalMfgBackend active_backend;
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

void metal_mfg_get_stats(const MetalMfgContext *ctx, MetalMfgStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif // METAL_MFG_H
