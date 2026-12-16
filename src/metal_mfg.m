#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#if defined(__has_include)
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#import <MetalFX/MetalFX.h>
#define MFG_HAS_MTLFX 1
#endif
#endif
#ifndef MFG_HAS_MTLFX
#define MFG_HAS_MTLFX 0
#endif
#include "metal_mfg.h"
#include "mfg_shader_embed.h"
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct MfgParams {
    uint32_t width;
    uint32_t height;
    float t;
    float mv_scale_x;
    float mv_scale_y;
    uint32_t has_depth;
    uint32_t reversed_z;
    float mv_gain;
    float ghosting_strictness;
    float mv_divergence_px;
    float photometric_floor;
    uint32_t has_depth_prev;
    uint32_t has_mv_prev;
    float accel_damping;
    float inv_width;
    float inv_height;
    float out_t[9];
    uint32_t out_count;
    uint32_t _pad_burst;
    float t_full;
    uint32_t splat_w;
    uint32_t splat_h;
    uint32_t splat_slice_stride;
    uint32_t has_splat;
} MfgParams;

_Static_assert(sizeof(MfgParams) == 128, "MfgParams size must match MSL layout");
_Static_assert(offsetof(MfgParams, t_full) == 108, "MfgParams t_full offset must match MSL layout");
_Static_assert(offsetof(MfgParams, splat_w) == 112, "MfgParams splat_w offset must match MSL layout");
_Static_assert(offsetof(MfgParams, splat_slice_stride) == 120, "MfgParams splat_slice_stride offset must match MSL layout");
_Static_assert(offsetof(MfgParams, has_splat) == 124, "MfgParams has_splat offset must match MSL layout");

typedef struct MfgSplatParams {
    uint32_t splat_w;
    uint32_t splat_h;
    uint32_t slice_stride;
    uint32_t out_count;
    uint32_t has_depth;
    uint32_t reversed_z;
    uint32_t is_extrap;
    uint32_t full_w;
    uint32_t full_h;
    float mv_gain;
    float out_t[9];
} MfgSplatParams;

_Static_assert(sizeof(MfgSplatParams) == 76, "MfgSplatParams size must match MSL layout");
_Static_assert(offsetof(MfgSplatParams, slice_stride) == 8, "MfgSplatParams slice_stride offset");
_Static_assert(offsetof(MfgSplatParams, mv_gain) == 36, "MfgSplatParams mv_gain offset");
_Static_assert(offsetof(MfgSplatParams, out_t) == 40, "MfgSplatParams out_t offset");

typedef struct MfgCalibParams {
    uint32_t full_w;
    uint32_t full_h;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t stride;
    uint32_t groups_x;
    uint32_t _pad0;
    uint32_t _pad1;
} MfgCalibParams;

typedef struct MfgFlowParams {
    uint32_t full_w;
    uint32_t full_h;
    uint32_t half_w;
    uint32_t half_h;
    uint32_t coarse_w;
    uint32_t coarse_h;
    uint32_t match_w;
    uint32_t match_h;
} MfgFlowParams;

typedef struct MfgCutState {
    uint32_t is_cut;
    float mean_residual;
    float mean_luma_diff;
    uint32_t pad;
} MfgCutState;

typedef struct MfgCutParams {
    uint32_t width;
    uint32_t height;
    float cut_threshold;
    uint32_t _pad;
} MfgCutParams;

#define MFG_BURST_SPEC_SLOTS (2u * 10u * 2u * 2u)

struct MetalMfgContext {
    id<MTLDevice> device;
    id<MTLLibrary> shader_library;
    id<MTLComputePipelineState> pso_prepare_mv;
    id<MTLComputePipelineState> pso_interpolate;
    id<MTLComputePipelineState> pso_interpolate_burst;
    id<MTLComputePipelineState> pso_extrapolate;
    id<MTLComputePipelineState> pso_extrapolate_burst;
    // v1.5: specialized burst pipelines keyed by
    // (is_extrap, out_count, has_depth, has_depth_prev).
    id<MTLComputePipelineState> burst_spec_psos[MFG_BURST_SPEC_SLOTS];
    id<MTLComputePipelineState> pso_flow_luma_half;
    id<MTLComputePipelineState> pso_flow_luma_coarse;
    id<MTLComputePipelineState> pso_flow_match_coarse;
    id<MTLComputePipelineState> pso_flow_match_fine;
    id<MTLComputePipelineState> pso_flow_upsample;
    id<MTLComputePipelineState> pso_calib_probe;
    id<MTLComputePipelineState> pso_scene_cut_probe;
    id<MTLComputePipelineState> pso_accel_probe;
    id<MTLComputePipelineState> pso_splat_clear;
    id<MTLComputePipelineState> pso_splat_mv_burst;
    id<MTLTexture> mv_prepared;
    id<MTLTexture> mv_prepared_prev;
    bool has_mv_prev;
    bool mv_calibrated;
    bool mv_calibration_attempted;
    id<MTLBuffer> cut_buf_ring[8];
    uint32_t cut_buf_idx;
    id<MTLBuffer> splat_buf;
    uint32_t splat_w;
    uint32_t splat_h;

    // Optical-flow fallback textures (motion_vectors == NULL).
    id<MTLTexture> luma_prev_half;
    id<MTLTexture> luma_curr_half;
    id<MTLTexture> luma_prev_coarse;
    id<MTLTexture> luma_curr_coarse;
    id<MTLTexture> flow_coarse;
    id<MTLTexture> flow_half;
    id<MTLTexture> flow_full;
    uint32_t half_w;
    uint32_t half_h;
    uint32_t coarse_w;
    uint32_t coarse_h;
    uint32_t match_w;
    uint32_t match_h;

#if MFG_HAS_MTLFX
    id<MTLFXFrameInterpolator> mtlfx_interp;
    id<MTLTexture> mtlfx_scratch;
    MTLPixelFormat mtlfx_color_fmt;
    MTLPixelFormat mtlfx_depth_fmt;
    MTLPixelFormat mtlfx_mv_fmt;
    bool mtlfx_tried;
    bool mtlfx_primed;
    __weak id<MTLTexture> mtlfx_last_curr;
#endif

    MetalMfgConfig config;
    MetalMfgStats stats;
    _Atomic uint64_t scene_cuts_detected;
};

static NSString *load_shader_source(void) {
    NSArray<NSString *> *candidates = @[
        @"shaders/mfg_interpolate.metal",
        @"../shaders/mfg_interpolate.metal",
    ];
    for (NSString *path in candidates) {
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
        if (src) return src;
    }
    return [NSString stringWithUTF8String:MFG_SHADER_EMBED];
}

static id<MTLLibrary> load_shader_library(id<MTLDevice> device, NSError **err) {
    NSString *src = load_shader_source();
    if (!src) {
        if (err) {
            NSDictionary *info = @{NSLocalizedDescriptionKey:
                @"could not locate shaders/mfg_interpolate.metal"};
            *err = [NSError errorWithDomain:@"MetalMfg" code:1 userInfo:info];
        }
        return nil;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_2;
    return [device newLibraryWithSource:src options:opts error:err];
}

static id<MTLFunction> new_burst_function(
    id<MTLLibrary> lib,
    bool is_extrap,
    uint32_t out_count,
    bool has_depth,
    bool has_depth_prev,
    NSError **err
) {
    MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
    uint32_t count = out_count;
    bool bd = has_depth;
    bool bp = has_depth_prev;
    [cv setConstantValue:&count type:MTLDataTypeUInt atIndex:0];
    [cv setConstantValue:&bd type:MTLDataTypeBool atIndex:1];
    [cv setConstantValue:&bp type:MTLDataTypeBool atIndex:2];
    NSString *name = is_extrap ? @"mfg_extrapolate_burst" : @"mfg_interpolate_burst";
    return [lib newFunctionWithName:name constantValues:cv error:err];
}

static uint32_t burst_spec_index(bool is_extrap, uint32_t out_count,
                                 bool has_depth, bool has_depth_prev) {
    return ((((is_extrap ? 1u : 0u) * 10u + out_count) * 2u +
             (has_depth ? 1u : 0u)) * 2u + (has_depth_prev ? 1u : 0u));
}

static id<MTLComputePipelineState> get_burst_spec_pso(
    MetalMfgContext *ctx,
    bool is_extrap,
    uint32_t out_count,
    bool has_depth,
    bool has_depth_prev
) {
    if (!ctx || out_count < 1u || out_count > 9u) return nil;
    const uint32_t slot = burst_spec_index(is_extrap, out_count, has_depth, has_depth_prev);
    if (ctx->burst_spec_psos[slot]) return ctx->burst_spec_psos[slot];
    if (!ctx->shader_library) return nil;
    NSError *err = nil;
    id<MTLFunction> fn = new_burst_function(ctx->shader_library, is_extrap, out_count,
                                            has_depth, has_depth_prev, &err);
    if (!fn) {
        fprintf(stderr, "[metal-mfg] burst specialized function failed (%s x%u d=%d dp=%d): %s\n",
                is_extrap ? "extrap" : "interp", (unsigned)out_count,
                has_depth ? 1 : 0, has_depth_prev ? 1 : 0,
                err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [ctx->device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[metal-mfg] burst specialized pipeline failed (%s x%u): %s\n",
                is_extrap ? "extrap" : "interp", (unsigned)out_count,
                err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    ctx->burst_spec_psos[slot] = pso;
    return pso;
}

static id<MTLTexture> mfg_make_private_texture(id<MTLDevice> device, uint32_t w, uint32_t h, MTLPixelFormat fmt) {
    MTLTextureDescriptor *d =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:d];
}

MetalMfgContext *metal_mfg_create(void *mtl_device, const MetalMfgConfig *config) {
    if (!mtl_device || !config || config->width == 0 || config->height == 0) {
        return NULL;
    }
    if (config->multiplier < 2 || config->multiplier > METAL_MFG_MAX_MULTIPLIER) {
        fprintf(stderr, "[metal-mfg] multiplier must be in 2..%u (got %u)\n",
                (unsigned)METAL_MFG_MAX_MULTIPLIER, config->multiplier);
        return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        NSError *err = nil;
        id<MTLLibrary> lib = load_shader_library(device, &err);
        if (!lib) {
            fprintf(stderr, "[metal-mfg] MSL compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "no shader source");
            return NULL;
        }

        NSArray<NSString *> *fn_names = @[
            @"mfg_prepare_mv",
            @"mfg_interpolate_frame",
            @"mfg_interpolate_burst",
            @"mfg_extrapolate_frame",
            @"mfg_extrapolate_burst",
            @"mfg_flow_luma_half",
            @"mfg_flow_luma_coarse",
            @"mfg_flow_match_coarse",
            @"mfg_flow_match_fine",
            @"mfg_flow_upsample_full",
            @"mfg_calib_probe",
            @"mfg_scene_cut_probe",
            @"mfg_accel_probe",
            @"mfg_splat_clear",
            @"mfg_splat_mv_burst",
        ];
        id<MTLFunction> fns[15] = {nil};
        id<MTLComputePipelineState> psos[15] = {nil};
        for (NSUInteger i = 0; i < fn_names.count; ++i) {
            if (i == 2u || i == 4u) {
                // v1.5: functional burst entry points consume function constants;
                // dynamic fallback uses FC_BURST_COUNT = 0 and runtime p fields.
                fns[i] = new_burst_function(lib, i == 4u, 0u, false, false, &err);
            } else {
                fns[i] = [lib newFunctionWithName:fn_names[i]];
            }
            if (!fns[i]) {
                fprintf(stderr, "[metal-mfg] missing compute entry point %s%s%s\n",
                        fn_names[i].UTF8String,
                        (i == 2u || i == 4u) ? ": " : "",
                        (i == 2u || i == 4u) && err
                            ? err.localizedDescription.UTF8String : "");
                return NULL;
            }
            psos[i] = [device newComputePipelineStateWithFunction:fns[i] error:&err];
            if (!psos[i]) {
                fprintf(stderr, "[metal-mfg] pipeline creation failed for %s: %s\n",
                        fn_names[i].UTF8String, err.localizedDescription.UTF8String);
                return NULL;
            }
        }

        // RGBA16F: xy = prepared motion vector, z = depth-edge discontinuity mask,
        // w = local 3x3 motion-vector divergence in pixels (silhouette guard)
        id<MTLTexture> mv_prepared = mfg_make_private_texture(device, config->width, config->height,
                                                              MTLPixelFormatRGBA16Float);
        if (!mv_prepared) return NULL;
        id<MTLTexture> mv_prepared_prev = mfg_make_private_texture(device, config->width, config->height,
                                                                   MTLPixelFormatRGBA16Float);
        if (!mv_prepared_prev) return NULL;

        // v1.3: quarter-resolution L2-resident splat table (480x270 @ 1080p).
        uint32_t splat_w = (config->width + 3u) / 4u;
        uint32_t splat_h = (config->height + 3u) / 4u;
        while (splat_w > 1023u || splat_h > 1023u) {
            splat_w = (splat_w + 1u) / 2u;
            splat_h = (splat_h + 1u) / 2u;
        }
        if (splat_w == 0u) splat_w = 1u;
        if (splat_h == 0u) splat_h = 1u;
        // Pad the table to a multiple of 4 uints so the vectorized uint4 clear
        // never touches past the end of the allocation.
        const NSUInteger splat_uints = (NSUInteger)9u * (NSUInteger)splat_w *
                                       (NSUInteger)splat_h;
        const NSUInteger splat_uints_padded = ((splat_uints + 3u) / 4u) * 4u;
        id<MTLBuffer> splat_buf =
            [device newBufferWithLength:splat_uints_padded * sizeof(uint32_t)
                                options:MTLResourceStorageModePrivate];
        if (!splat_buf) return NULL;

        uint32_t half_w = (config->width + 1u) / 2u;
        uint32_t half_h = (config->height + 1u) / 2u;
        uint32_t coarse_w = (half_w + 1u) / 2u;
        uint32_t coarse_h = (half_h + 1u) / 2u;
        uint32_t match_w = (coarse_w + 1u) / 2u;
        uint32_t match_h = (coarse_h + 1u) / 2u;

        id<MTLTexture> luma_prev_half = mfg_make_private_texture(device, half_w, half_h, MTLPixelFormatRGBA16Float);
        id<MTLTexture> luma_curr_half = mfg_make_private_texture(device, half_w, half_h, MTLPixelFormatRGBA16Float);
        id<MTLTexture> luma_prev_coarse = mfg_make_private_texture(device, coarse_w, coarse_h, MTLPixelFormatRGBA16Float);
        id<MTLTexture> luma_curr_coarse = mfg_make_private_texture(device, coarse_w, coarse_h, MTLPixelFormatRGBA16Float);
        id<MTLTexture> flow_coarse = mfg_make_private_texture(device, match_w, match_h, MTLPixelFormatRG16Float);
        id<MTLTexture> flow_half = mfg_make_private_texture(device, half_w, half_h, MTLPixelFormatRG16Float);
        id<MTLTexture> flow_full = mfg_make_private_texture(device, config->width, config->height, MTLPixelFormatRGBA16Float);
        if (!luma_prev_half || !luma_curr_half || !luma_prev_coarse || !luma_curr_coarse ||
            !flow_coarse || !flow_half || !flow_full) {
            return NULL;
        }

        MetalMfgContext *ctx = (MetalMfgContext *)calloc(1, sizeof(MetalMfgContext));
        ctx->device = device;
        ctx->shader_library = lib;
        ctx->pso_prepare_mv = psos[0];
        ctx->pso_interpolate = psos[1];
        ctx->pso_interpolate_burst = psos[2];
        ctx->pso_extrapolate = psos[3];
        ctx->pso_extrapolate_burst = psos[4];
        ctx->pso_flow_luma_half = psos[5];
        ctx->pso_flow_luma_coarse = psos[6];
        ctx->pso_flow_match_coarse = psos[7];
        ctx->pso_flow_match_fine = psos[8];
        ctx->pso_flow_upsample = psos[9];
        ctx->pso_calib_probe = psos[10];
        ctx->pso_scene_cut_probe = psos[11];
        ctx->pso_accel_probe = psos[12];
        ctx->pso_splat_clear = psos[13];
        ctx->pso_splat_mv_burst = psos[14];
        ctx->splat_buf = splat_buf;
        ctx->splat_w = splat_w;
        ctx->splat_h = splat_h;
        ctx->mv_prepared = mv_prepared;
        ctx->mv_prepared_prev = mv_prepared_prev;
        ctx->has_mv_prev = false;
        ctx->luma_prev_half = luma_prev_half;
        ctx->luma_curr_half = luma_curr_half;
        ctx->luma_prev_coarse = luma_prev_coarse;
        ctx->luma_curr_coarse = luma_curr_coarse;
        ctx->flow_coarse = flow_coarse;
        ctx->flow_half = flow_half;
        ctx->flow_full = flow_full;
        ctx->half_w = half_w;
        ctx->half_h = half_h;
        ctx->coarse_w = coarse_w;
        ctx->coarse_h = coarse_h;
        ctx->match_w = match_w;
        ctx->match_h = match_h;
        ctx->config = *config;
        atomic_init(&ctx->scene_cuts_detected, 0u);
        ctx->stats.active_multiplier = config->multiplier;
        ctx->stats.active_backend = METAL_MFG_BACKEND_COMPUTE_WARP;
        ctx->stats.mv_scale_x = config->mv_scale_x == 0.0f ? 1.0f : config->mv_scale_x;
        ctx->stats.mv_scale_y = config->mv_scale_y == 0.0f ? 1.0f : config->mv_scale_y;
        for (int i = 0; i < 8; ++i) {
            ctx->cut_buf_ring[i] =
                [device newBufferWithLength:(sizeof(MfgCutState) + 16u)
                                    options:MTLResourceStorageModeShared];
            if (!ctx->cut_buf_ring[i]) {
                metal_mfg_destroy(ctx);
                return NULL;
            }
        }
        ctx->cut_buf_idx = 0u;
        // v1.5: eagerly compile the hottest specialized burst combinations
        // (x4/x6/x10 with depth_curr, single-frame depth) for this context mode.
        const bool pre_extrap = (config->mode == METAL_MFG_MODE_EXTRAPOLATE);
        const uint32_t max_out = config->multiplier - 1u;
        const uint32_t hot_counts[3] = {3u, 5u, 9u};
        for (int hi = 0; hi < 3; ++hi) {
            if (hot_counts[hi] <= max_out) {
                (void)get_burst_spec_pso(ctx, pre_extrap, hot_counts[hi], true, false);
            }
        }
        return ctx;
    }
}

void metal_mfg_destroy(MetalMfgContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        for (int i = 0; i < 8; ++i) {
            ctx->cut_buf_ring[i] = nil;
        }
        ctx->splat_buf = nil;
        ctx->flow_full = nil;
        ctx->flow_half = nil;
        ctx->flow_coarse = nil;
        ctx->luma_curr_coarse = nil;
        ctx->luma_prev_coarse = nil;
        ctx->luma_curr_half = nil;
        ctx->luma_prev_half = nil;
        ctx->mv_prepared_prev = nil;
        ctx->mv_prepared = nil;
#if MFG_HAS_MTLFX
        ctx->mtlfx_scratch = nil;
        ctx->mtlfx_interp = nil;
#endif
        for (uint32_t i = 0; i < MFG_BURST_SPEC_SLOTS; ++i) {
            ctx->burst_spec_psos[i] = nil;
        }
        ctx->shader_library = nil;
        ctx->pso_splat_mv_burst = nil;
        ctx->pso_splat_clear = nil;
        ctx->pso_flow_upsample = nil;
        ctx->pso_flow_match_fine = nil;
        ctx->pso_flow_match_coarse = nil;
        ctx->pso_flow_luma_coarse = nil;
        ctx->pso_flow_luma_half = nil;
        ctx->pso_extrapolate_burst = nil;
        ctx->pso_interpolate_burst = nil;
        ctx->pso_interpolate = nil;
        ctx->pso_accel_probe = nil;
        ctx->pso_scene_cut_probe = nil;
        ctx->pso_calib_probe = nil;
        ctx->pso_prepare_mv = nil;
        ctx->device = nil;
        free(ctx);
    }
}

static MfgParams make_base_params(const MetalMfgContext *ctx, const MetalMfgFrameInputs *inputs, float t) {
    float strict = ctx->config.ghosting_strictness;
    if (!(strict > 0.0f)) strict = METAL_MFG_DEFAULT_GHOSTING_STRICTNESS;
    if (strict > 1.0f) strict = 1.0f;
    // v1.3: precompute the smoothstep photometric lo/hi thresholds on the host
    // (fields kept in the same slots to preserve the 128-byte parameter block).
    MfgParams params = {
        .width = ctx->config.width,
        .height = ctx->config.height,
        .t = t,
        .mv_scale_x = ctx->config.mv_scale_x == 0.0f ? 1.0f : ctx->config.mv_scale_x,
        .mv_scale_y = ctx->config.mv_scale_y == 0.0f ? 1.0f : ctx->config.mv_scale_y,
        .has_depth = inputs->depth_curr != NULL ? 1u : 0u,
        .reversed_z = ctx->config.reversed_z ? 1u : 0u,
        .mv_gain = 1.0f,
        .ghosting_strictness = 0.100f + (0.030f - 0.100f) * strict,
        .mv_divergence_px = METAL_MFG_DEFAULT_MV_DIVERGENCE_PX > 0.25f
            ? METAL_MFG_DEFAULT_MV_DIVERGENCE_PX : 0.25f,
        .photometric_floor = 0.300f + (0.090f - 0.300f) * strict,
        .has_depth_prev = inputs->depth_prev != NULL ? 1u : 0u,
        .has_mv_prev = 0u,
        .accel_damping = 0.45f,
        .inv_width = 1.0f / (float)ctx->config.width,
        .inv_height = 1.0f / (float)ctx->config.height,
        .t_full = 0.0f,
        .splat_w = ctx->splat_w,
        .splat_h = ctx->splat_h,
        .splat_slice_stride = ctx->splat_w * ctx->splat_h,
        .has_splat = 0u,
    };
    return params;
}

static void encode_prepare_mv_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    id<MTLTexture> mv_source,
    id<MTLTexture> depth_src,
    bool has_depth,
    id<MTLTexture> out_mv
) {
    id<MTLTexture> depth_tex = (has_depth && depth_src) ? depth_src : mv_source;
    MfgParams params = make_base_params(ctx, inputs, 0.5f);
    params.has_depth = has_depth ? 1u : 0u;

    [enc setComputePipelineState:ctx->pso_prepare_mv];
    [enc setTexture:mv_source atIndex:0];
    [enc setTexture:depth_tex atIndex:1];
    [enc setTexture:out_mv atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:0];

    // mfg_prepare_mv uses a 16x16 threadgroup with a 20x20 SRAM tile and a
    // threadgroup barrier, so it must be dispatched as full threadgroups
    // covering ceil(W/16) x ceil(H/16); out-of-range threads only skip the write.
    MTLSize groups = MTLSizeMake((ctx->config.width + 15u) / 16u,
                                 (ctx->config.height + 15u) / 16u, 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

// Ping-pong prepared-MV textures so the current frame's prepared field becomes the
// next real frame's previous-MV history at zero GPU cost.
static void commit_mv_history(MetalMfgContext *ctx) {
    id<MTLTexture> tmp = ctx->mv_prepared;
    ctx->mv_prepared = ctx->mv_prepared_prev;
    ctx->mv_prepared_prev = tmp;
    ctx->has_mv_prev = true;
}

// Encode the 5-pass GPU optical-flow fallback into the supplied encoder:
// produces ctx->flow_full (dense full-res curr -> prev UV-delta motion field).
// Dependent stages are separated by texture memory barriers so the whole burst
// can share one concurrent compute encoder.
static void encode_optical_flow_into(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs
) {
    MfgFlowParams fp = {
        .full_w = ctx->config.width,
        .full_h = ctx->config.height,
        .half_w = ctx->half_w,
        .half_h = ctx->half_h,
        .coarse_w = ctx->coarse_w,
        .coarse_h = ctx->coarse_h,
        .match_w = ctx->match_w,
        .match_h = ctx->match_h,
    };
    id<MTLTexture> color_prev = (__bridge id<MTLTexture>)inputs->color_prev;
    id<MTLTexture> color_curr = (__bridge id<MTLTexture>)inputs->color_curr;
    MTLSize tg16 = MTLSizeMake(16, 16, 1);

    // F1: half-res luma for both frames.
    [enc setComputePipelineState:ctx->pso_flow_luma_half];
    [enc setTexture:color_prev atIndex:0];
    [enc setTexture:color_curr atIndex:1];
    [enc setTexture:ctx->luma_prev_half atIndex:2];
    [enc setTexture:ctx->luma_curr_half atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(ctx->half_w, ctx->half_h, 1) threadsPerThreadgroup:tg16];
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];

    // F2: coarse (1/8-res) luma.
    [enc setComputePipelineState:ctx->pso_flow_luma_coarse];
    [enc setTexture:ctx->luma_prev_half atIndex:0];
    [enc setTexture:ctx->luma_curr_half atIndex:1];
    [enc setTexture:ctx->luma_prev_coarse atIndex:2];
    [enc setTexture:ctx->luma_curr_coarse atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(ctx->coarse_w, ctx->coarse_h, 1) threadsPerThreadgroup:tg16];
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];

    // F3: coarse block matching.
    [enc setComputePipelineState:ctx->pso_flow_match_coarse];
    [enc setTexture:ctx->luma_prev_coarse atIndex:0];
    [enc setTexture:ctx->luma_curr_coarse atIndex:1];
    [enc setTexture:ctx->flow_coarse atIndex:2];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(ctx->match_w, ctx->match_h, 1) threadsPerThreadgroup:tg16];
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];

    // F4: half-res refinement.
    [enc setComputePipelineState:ctx->pso_flow_match_fine];
    [enc setTexture:ctx->luma_prev_half atIndex:0];
    [enc setTexture:ctx->luma_curr_half atIndex:1];
    [enc setTexture:ctx->flow_coarse atIndex:2];
    [enc setTexture:ctx->flow_half atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(ctx->half_w, ctx->half_h, 1) threadsPerThreadgroup:tg16];
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];

    // F5: joint-bilateral upsample to full-res flow.
    [enc setComputePipelineState:ctx->pso_flow_upsample];
    [enc setTexture:ctx->flow_half atIndex:0];
    [enc setTexture:ctx->luma_curr_half atIndex:1];
    [enc setTexture:ctx->flow_full atIndex:2];
    // Read-only aliases for direct texel fetches in the 3x3 nearest loop.
    [enc setTexture:ctx->flow_half atIndex:3];
    [enc setTexture:ctx->luma_curr_half atIndex:4];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(ctx->config.width, ctx->config.height, 1) threadsPerThreadgroup:tg16];
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];
}

// Runs motion-vector preparation into the supplied encoder: uses supplied MVs,
// or the GPU optical-flow fallback. Optionally also prepares caller-supplied
// previous-frame MVs into mv_prepared_prev (independent of the current field,
// so both can overlap before the caller's texture barrier).
static void encode_mv_preparation_into(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    bool prepare_mv_prev
) {
    id<MTLTexture> mv_source = nil;
    if (inputs->motion_vectors != NULL) {
        mv_source = (__bridge id<MTLTexture>)inputs->motion_vectors;
    } else {
        encode_optical_flow_into(ctx, enc, inputs);
        mv_source = ctx->flow_full;
    }
    id<MTLTexture> depth_tex =
        inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : nil;
    encode_prepare_mv_dispatch(ctx, enc, inputs, mv_source, depth_tex,
                               inputs->depth_curr != NULL, ctx->mv_prepared);
    if (prepare_mv_prev && inputs->motion_vectors_prev != NULL) {
        id<MTLTexture> mv_prev_src =
            (__bridge id<MTLTexture>)inputs->motion_vectors_prev;
        id<MTLTexture> depth_prev =
            inputs->depth_prev ? (__bridge id<MTLTexture>)inputs->depth_prev : nil;
        encode_prepare_mv_dispatch(ctx, enc, inputs, mv_prev_src, depth_prev,
                                   inputs->depth_prev != NULL, ctx->mv_prepared_prev);
    }
}

static MfgParams make_interp_params(const MetalMfgContext *ctx, const MetalMfgFrameInputs *inputs, float t) {
    return make_base_params(ctx, inputs, t);
}

// ---------------------------------------------------------------------------
// GPU scene-cut / camera-teleport guard (v0.9, ring-buffered in v1.0).
//
// Reuses one of 8 pre-allocated shared MfgCutState buffers (zero allocation in
// the hot path), resets only the selected 16-byte slot, and registers an async
// completion handler to accumulate scene_cuts_detected. The synthesis kernels
// consume the same buffer directly on the GPU in the same command buffer.
// ---------------------------------------------------------------------------
static uint32_t *mfg_accel_flag_ptr(id<MTLBuffer> cut_buf) {
    return (uint32_t *)((uint8_t *)cut_buf.contents + sizeof(MfgCutState));
}

static id<MTLBuffer> mfg_prepare_cut_state(
    MetalMfgContext *ctx,
    id<MTLCommandBuffer> cb,
    const MetalMfgFrameInputs *inputs,
    bool *out_probe
) {
    const uint32_t slot = ctx->cut_buf_idx & 7u;
    ctx->cut_buf_idx = (ctx->cut_buf_idx + 1u) & 7u;
    id<MTLBuffer> buf = ctx->cut_buf_ring[slot];
    if (!buf) {
        if (out_probe) *out_probe = false;
        return nil;
    }
    MfgCutState zero = {0u, 0.0f, 0.0f, 0u};
    *(MfgCutState *)buf.contents = zero;
    bool probe = !ctx->config.disable_scene_cut_guard &&
                 inputs->color_prev != NULL && inputs->color_curr != NULL;
    if (out_probe) *out_probe = probe;
    if (probe) {
        __block id<MTLBuffer> cut_buf = buf;
        MetalMfgContext *ctx_ptr = ctx;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            if (completed.status != MTLCommandBufferStatusCompleted) return;
            const MfgCutState *cs = (const MfgCutState *)cut_buf.contents;
            if (cs && cs->is_cut != 0u) {
                atomic_fetch_add_explicit(&ctx_ptr->scene_cuts_detected, 1u, memory_order_relaxed);
            }
            cut_buf = nil;
        }];
    }
    return buf;
}

static void encode_scene_cut_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    id<MTLBuffer> cut_buf
) {
    MfgCutParams cp = {
        .width = ctx->config.width,
        .height = ctx->config.height,
        .cut_threshold = 0.28f,
        ._pad = 0u,
    };
    [enc setComputePipelineState:ctx->pso_scene_cut_probe];
    [enc setTexture:(__bridge id<MTLTexture>)inputs->color_prev atIndex:0];
    [enc setTexture:(__bridge id<MTLTexture>)inputs->color_curr atIndex:1];
    [enc setTexture:ctx->mv_prepared atIndex:2];
    [enc setBytes:&cp length:sizeof(cp) atIndex:0];
    [enc setBuffer:cut_buf offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 18, 1)];
}

static void encode_accel_probe_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    id<MTLBuffer> cut_buf
) {
    MfgParams params = make_base_params(ctx, inputs, 0.5f);
    [enc setComputePipelineState:ctx->pso_accel_probe];
    [enc setTexture:ctx->mv_prepared atIndex:0];
    [enc setTexture:ctx->mv_prepared_prev atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:cut_buf offset:sizeof(MfgCutState) atIndex:1];
    const uint32_t sample_w = (ctx->config.width + 3u) / 4u;
    const uint32_t sample_h = (ctx->config.height + 3u) / 4u;
    [enc dispatchThreadgroups:MTLSizeMake((sample_w + 15u) / 16u,
                                          (sample_h + 15u) / 16u, 1)
         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}


// v1.2: half-res atomic closest-depth forward MV splat for one or more output
// timestamps. Must be called after encode_compute_preamble in the same
// concurrent compute encoder; the trailing buffer barrier makes the splat
// table visible to the synthesis kernels.
static void encode_splat_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    uint32_t out_count,
    const float *out_t,
    bool is_extrap,
    float mv_gain
) {
    MfgSplatParams sp = {
        .splat_w = ctx->splat_w,
        .splat_h = ctx->splat_h,
        .slice_stride = ctx->splat_w * ctx->splat_h,
        .out_count = out_count,
        .has_depth = inputs->depth_curr != NULL ? 1u : 0u,
        .reversed_z = ctx->config.reversed_z ? 1u : 0u,
        .is_extrap = is_extrap ? 1u : 0u,
        .full_w = ctx->config.width,
        .full_h = ctx->config.height,
        .mv_gain = mv_gain,
        .out_t = {0.0f},
    };
    for (uint32_t i = 0; i < out_count && i < 9u; ++i) {
        sp.out_t[i] = out_t[i];
    }
    id<MTLTexture> depth_tex = inputs->depth_curr
        ? (__bridge id<MTLTexture>)inputs->depth_curr
        : ctx->mv_prepared;

    MTLSize grid = MTLSizeMake(ctx->splat_w, ctx->splat_h, 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);

    // v1.3: one 1D uint4 clear thread per 4 table entries (4x fewer threads +
    // vectorized 128-bit stores), dispatched inside the same compute encoder.
    const uint32_t total_uints = out_count * ctx->splat_w * ctx->splat_h;
    const uint32_t clear_threads = (total_uints + 3u) / 4u;
    if (clear_threads > 0u) {
        [enc setComputePipelineState:ctx->pso_splat_clear];
        [enc setBytes:&sp length:sizeof(sp) atIndex:0];
        [enc setBuffer:ctx->splat_buf offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(clear_threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:ctx->pso_splat_mv_burst];
    [enc setTexture:ctx->mv_prepared atIndex:0];
    [enc setTexture:depth_tex atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
    [enc setBuffer:ctx->splat_buf offset:0 atIndex:1];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void encode_interp_dispatch_ex(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    id<MTLTexture> color_prev,
    id<MTLTexture> color_curr,
    float t,
    float mv_gain,
    float t_full,
    id<MTLTexture> out_color,
    id<MTLBuffer> cut_buf
) {
    MfgParams params = make_interp_params(ctx, inputs, t);
    params.mv_gain = mv_gain;
    params.t_full = t_full;
    params.has_splat = 1u;
    id<MTLTexture> depth_tex = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : ctx->mv_prepared;
    id<MTLTexture> depth_prev_tex = inputs->depth_prev ? (__bridge id<MTLTexture>)inputs->depth_prev : depth_tex;

    [enc setComputePipelineState:ctx->pso_interpolate];
    [enc setTexture:color_prev atIndex:0];
    [enc setTexture:color_curr atIndex:1];
    [enc setTexture:ctx->mv_prepared atIndex:2];
    [enc setTexture:out_color atIndex:3];
    [enc setTexture:depth_tex atIndex:4];
    [enc setTexture:depth_prev_tex atIndex:5];
    [enc setTexture:ctx->mv_prepared atIndex:15];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:cut_buf offset:0 atIndex:1];
    [enc setBuffer:ctx->splat_buf offset:0 atIndex:2];
    MTLSize groups = MTLSizeMake((ctx->config.width + 15u) / 16u,
                                 (ctx->config.height + 15u) / 16u, 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

static void encode_interp_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    float t,
    id<MTLTexture> out_color,
    id<MTLBuffer> cut_buf
) {
    encode_interp_dispatch_ex(ctx, enc, inputs,
                              (__bridge id<MTLTexture>)inputs->color_prev,
                              (__bridge id<MTLTexture>)inputs->color_curr,
                              t, 1.0f, 0.0f, out_color, cut_buf);
}

// v1.0: multi-output burst dispatch. One thread computes all out_count frames;
// the host passes the exact timestamps in params.out_t[0..out_count-1].
static void encode_interp_burst_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    void *const *out_textures,
    uint32_t out_count,
    uint32_t eff_mult,
    id<MTLBuffer> cut_buf
) {
    MfgParams params = make_interp_params(ctx, inputs, 0.5f);
    params.mv_gain = 1.0f;
    params.has_splat = 1u;
    params.out_count = out_count;
    float out_t[9] = {0.0f};
    for (uint32_t i = 0; i < out_count; ++i) {
        out_t[i] = (float)(i + 1u) / (float)eff_mult;
        params.out_t[i] = out_t[i];
    }
    encode_splat_dispatch(ctx, enc, inputs, out_count, out_t, false, 1.0f);
    id<MTLTexture> depth_tex = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : ctx->mv_prepared;
    id<MTLTexture> depth_prev_tex = inputs->depth_prev ? (__bridge id<MTLTexture>)inputs->depth_prev : depth_tex;
    id<MTLTexture> default_out = (__bridge id<MTLTexture>)out_textures[0];
    id<MTLComputePipelineState> burst_pso =
        get_burst_spec_pso(ctx, false, out_count,
                           inputs->depth_curr != NULL,
                           inputs->depth_prev != NULL);
    if (!burst_pso) burst_pso = ctx->pso_interpolate_burst;

    [enc setComputePipelineState:burst_pso];
    [enc setTexture:(__bridge id<MTLTexture>)inputs->color_prev atIndex:0];
    [enc setTexture:(__bridge id<MTLTexture>)inputs->color_curr atIndex:1];
    [enc setTexture:ctx->mv_prepared atIndex:2];
    for (uint32_t i = 0; i < 9u; ++i) {
        id<MTLTexture> out_tex = (i < out_count)
            ? (__bridge id<MTLTexture>)out_textures[i]
            : default_out;
        [enc setTexture:out_tex atIndex:(NSUInteger)(3u + i)];
    }
    [enc setTexture:depth_tex atIndex:12];
    [enc setTexture:depth_prev_tex atIndex:13];
    [enc setTexture:ctx->mv_prepared atIndex:15];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:cut_buf offset:0 atIndex:1];
    [enc setBuffer:ctx->splat_buf offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((ctx->config.width + 15u) / 16u,
                                          (ctx->config.height + 15u) / 16u, 1)
         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

// Shared preamble for the single concurrent compute encoder: prepare the MV
// field (plus optional previous-frame MVs), make texture writes visible, run
// the scene-cut probe if enabled, then make its 16-byte state visible to the
// synthesis kernels.
static void encode_compute_preamble(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    id<MTLBuffer> cut_buf,
    bool cut_probe,
    bool prepare_mv_prev,
    bool accel_check
) {
    encode_mv_preparation_into(ctx, enc, inputs, prepare_mv_prev);
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];
    if (cut_probe) encode_scene_cut_dispatch(ctx, enc, inputs, cut_buf);
    if (accel_check) encode_accel_probe_dispatch(ctx, enc, inputs, cut_buf);
    // Both texture (prepared MVs) and buffer (cut state + accel flag) barriers
    // are required before synthesis reads those resources.
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
}

static void encode_compute_frame_concurrent(
    MetalMfgContext *ctx,
    id<MTLCommandBuffer> cb,
    const MetalMfgFrameInputs *inputs,
    float t,
    id<MTLTexture> out_color,
    id<MTLBuffer> cut_buf,
    bool cut_probe
) {
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encode_compute_preamble(ctx, enc, inputs, cut_buf, cut_probe, false, false);
    float out_t[1] = {t};
    encode_splat_dispatch(ctx, enc, inputs, 1u, out_t, false, 1.0f);
    encode_interp_dispatch(ctx, enc, inputs, t, out_color, cut_buf);
    [enc endEncoding];
}

static void encode_extrap_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    float alpha,
    bool use_mv_prev,
    id<MTLTexture> out_color,
    id<MTLBuffer> cut_buf
) {
    float out_t[1] = {alpha};
    encode_splat_dispatch(ctx, enc, inputs, 1u, out_t, true, 1.0f);
    MfgParams params = make_interp_params(ctx, inputs, alpha);
    params.mv_gain = 1.0f;
    params.has_mv_prev = use_mv_prev ? 1u : 0u;
    params.has_splat = 1u;
    id<MTLTexture> color_prev = inputs->color_prev
        ? (__bridge id<MTLTexture>)inputs->color_prev
        : (__bridge id<MTLTexture>)inputs->color_curr;
    id<MTLTexture> color_curr = (__bridge id<MTLTexture>)inputs->color_curr;
    id<MTLTexture> depth_tex = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : ctx->mv_prepared;
    id<MTLTexture> depth_prev_tex = inputs->depth_prev ? (__bridge id<MTLTexture>)inputs->depth_prev : depth_tex;

    [enc setComputePipelineState:ctx->pso_extrapolate];
    [enc setTexture:color_prev atIndex:0];
    [enc setTexture:color_curr atIndex:1];
    [enc setTexture:ctx->mv_prepared atIndex:2];
    [enc setTexture:out_color atIndex:3];
    [enc setTexture:depth_tex atIndex:4];
    [enc setTexture:depth_prev_tex atIndex:5];
    [enc setTexture:ctx->mv_prepared_prev atIndex:6];
    [enc setTexture:ctx->mv_prepared atIndex:15];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:cut_buf offset:0 atIndex:1];
    [enc setBuffer:cut_buf offset:sizeof(MfgCutState) atIndex:2];
    [enc setBuffer:ctx->splat_buf offset:0 atIndex:3];
    MTLSize groups = MTLSizeMake((ctx->config.width + 15u) / 16u,
                                 (ctx->config.height + 15u) / 16u, 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

static void encode_extrap_burst_dispatch(
    MetalMfgContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const MetalMfgFrameInputs *inputs,
    void *const *out_textures,
    uint32_t out_count,
    uint32_t eff_mult,
    bool use_mv_prev,
    id<MTLBuffer> cut_buf
) {
    MfgParams params = make_interp_params(ctx, inputs, 0.5f);
    params.mv_gain = 1.0f;
    params.has_mv_prev = use_mv_prev ? 1u : 0u;
    params.has_splat = 1u;
    params.out_count = out_count;
    float out_t[9] = {0.0f};
    for (uint32_t i = 0; i < out_count; ++i) {
        out_t[i] = (float)(i + 1u) / (float)eff_mult;
        params.out_t[i] = out_t[i];
    }
    encode_splat_dispatch(ctx, enc, inputs, out_count, out_t, true, 1.0f);
    id<MTLTexture> color_prev = inputs->color_prev
        ? (__bridge id<MTLTexture>)inputs->color_prev
        : (__bridge id<MTLTexture>)inputs->color_curr;
    id<MTLTexture> color_curr = (__bridge id<MTLTexture>)inputs->color_curr;
    id<MTLTexture> depth_tex = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : ctx->mv_prepared;
    id<MTLTexture> depth_prev_tex = inputs->depth_prev ? (__bridge id<MTLTexture>)inputs->depth_prev : depth_tex;
    id<MTLTexture> default_out = (__bridge id<MTLTexture>)out_textures[0];
    id<MTLComputePipelineState> burst_pso =
        get_burst_spec_pso(ctx, true, out_count,
                           inputs->depth_curr != NULL,
                           inputs->depth_prev != NULL);
    if (!burst_pso) burst_pso = ctx->pso_extrapolate_burst;

    [enc setComputePipelineState:burst_pso];
    [enc setTexture:color_prev atIndex:0];
    [enc setTexture:color_curr atIndex:1];
    [enc setTexture:ctx->mv_prepared atIndex:2];
    for (uint32_t i = 0; i < 9u; ++i) {
        id<MTLTexture> out_tex = (i < out_count)
            ? (__bridge id<MTLTexture>)out_textures[i]
            : default_out;
        [enc setTexture:out_tex atIndex:(NSUInteger)(3u + i)];
    }
    [enc setTexture:depth_tex atIndex:12];
    [enc setTexture:depth_prev_tex atIndex:13];
    [enc setTexture:ctx->mv_prepared_prev atIndex:14];
    [enc setTexture:ctx->mv_prepared atIndex:15];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    [enc setBuffer:cut_buf offset:0 atIndex:1];
    [enc setBuffer:cut_buf offset:sizeof(MfgCutState) atIndex:2];
    [enc setBuffer:ctx->splat_buf offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((ctx->config.width + 15u) / 16u,
                                          (ctx->config.height + 15u) / 16u, 1)
         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

// ---------------------------------------------------------------------------
// MV convention auto-calibration.
//
// Candidate index layout (shared with mfg_calib_probe):
//   bit 0: sign_x negative -> 0, positive -> 1
//   bit 1: sign_y negative -> 0, positive -> 1
//   bit 2: unit normalized UV -> 0, pixels (1/W, 1/H) -> 1
// ---------------------------------------------------------------------------
static void mfg_calib_candidate(int idx, uint32_t w, uint32_t h, float *out_sx, float *out_sy) {
    float sign_x = (idx & 1) ? 1.0f : -1.0f;
    float sign_y = (idx & 2) ? 1.0f : -1.0f;
    if (idx & 4) {
        *out_sx = sign_x / (float)w;
        *out_sy = sign_y / (float)h;
    } else {
        *out_sx = sign_x;
        *out_sy = sign_y;
    }
}

bool metal_mfg_calibrate_mv(
    MetalMfgContext *ctx,
    void *mtl_queue,
    const MetalMfgFrameInputs *inputs,
    float *out_scale_x,
    float *out_scale_y
) {
    if (!ctx || !mtl_queue || !inputs) return false;
    if (!inputs->color_prev || !inputs->color_curr || !inputs->motion_vectors) return false;

    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)mtl_queue;
        const uint32_t stride = 4u;
        uint32_t grid_w = (ctx->config.width + stride - 1u) / stride;
        uint32_t grid_h = (ctx->config.height + stride - 1u) / stride;
        uint32_t groups_x = (grid_w + 15u) / 16u;
        uint32_t groups_y = (grid_h + 15u) / 16u;
        if (groups_x == 0 || groups_y == 0) return false;
        NSUInteger group_count = (NSUInteger)groups_x * (NSUInteger)groups_y;
        NSUInteger partial_count = group_count * 8u;

        id<MTLBuffer> partials =
            [ctx->device newBufferWithLength:partial_count * sizeof(float)
                                     options:MTLResourceStorageModeShared];
        if (!partials) return false;

        MfgCalibParams cp = {
            .full_w = ctx->config.width,
            .full_h = ctx->config.height,
            .grid_w = grid_w,
            .grid_h = grid_h,
            .stride = stride,
            .groups_x = groups_x,
            ._pad0 = 0u,
            ._pad1 = 0u,
        };

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_calib_probe];
        [enc setTexture:(__bridge id<MTLTexture>)inputs->color_prev atIndex:0];
        [enc setTexture:(__bridge id<MTLTexture>)inputs->color_curr atIndex:1];
        [enc setTexture:(__bridge id<MTLTexture>)inputs->motion_vectors atIndex:2];
        [enc setBytes:&cp length:sizeof(cp) atIndex:0];
        [enc setBuffer:partials offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(grid_w, grid_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        const float *raw = (const float *)partials.contents;
        if (!raw) return false;

        float err[8] = {0};
        for (NSUInteger g = 0; g < group_count; ++g) {
            for (int c = 0; c < 8; ++c) err[c] += raw[g * 8u + (NSUInteger)c];
        }
        // Normalize to a mean per-sample photometric error in [0, 1.25].
        float inv_samples = 1.0f / (float)(grid_w * grid_h);
        for (int c = 0; c < 8; ++c) err[c] *= inv_samples;

        ctx->stats.mv_calibration_probes += 1u;
        ctx->stats.last_calibration_ms = gpu_ms;
        for (int c = 0; c < 8; ++c) ctx->stats.mv_calib_error[c] = err[c];

        // Static-frame guard: when every MV candidate produces essentially the same
        // photometric error (zero motion / loading screen), the probe cannot
        // discriminate the convention. Refuse to lock a bogus scale and leave the
        // calibration flags unset so auto-calibration retries on real motion.
        float min_err = err[0], max_err = err[0];
        for (int c = 1; c < 8; ++c) {
            if (err[c] < min_err) min_err = err[c];
            if (err[c] > max_err) max_err = err[c];
        }
        if (max_err - min_err < 0.002f) {
            ctx->mv_calibrated = false;
            ctx->mv_calibration_attempted = false;
            ctx->stats.mv_calibrated = false;
            return false;
        }

        int best = 0;
        for (int c = 1; c < 8; ++c) {
            if (err[c] < err[best]) best = c;
        }
        float scale_x = 1.0f, scale_y = 1.0f;
        mfg_calib_candidate(best, ctx->config.width, ctx->config.height, &scale_x, &scale_y);

        ctx->config.mv_scale_x = scale_x;
        ctx->config.mv_scale_y = scale_y;
        ctx->mv_calibrated = true;
        ctx->mv_calibration_attempted = true;

        ctx->stats.mv_calibrated = true;
        ctx->stats.mv_scale_x = scale_x;
        ctx->stats.mv_scale_y = scale_y;
        if (out_scale_x) *out_scale_x = scale_x;
        if (out_scale_y) *out_scale_y = scale_y;
        return true;
    }
}

// One-shot auto-calibration on the first encode when cfg.auto_calibrate_mv is set.
// Runs on a private command buffer from the same queue (blocking once), so the
// subsequent interpolation dispatch in the caller's command buffer already sees the
// locked mv_scale_x / mv_scale_y.
static void maybe_auto_calibrate_mv(
    MetalMfgContext *ctx,
    id<MTLCommandBuffer> cb,
    const MetalMfgFrameInputs *inputs
) {
    if (ctx->mv_calibrated || ctx->mv_calibration_attempted) return;
    if (!ctx->config.auto_calibrate_mv) return;
    if (!inputs->motion_vectors) return;
    id<MTLCommandQueue> queue = cb.commandQueue;
    if (!queue) return;
    // On success metal_mfg_calibrate_mv locks mv_calibrated/attempted. On a static
    // frame it returns false with attempted=false so the next encode retries.
    metal_mfg_calibrate_mv(ctx, (__bridge void *)queue, inputs, NULL, NULL);
}

#if MFG_HAS_MTLFX
static void destroy_mtlfx(MetalMfgContext *ctx) {
    ctx->mtlfx_scratch = nil;
    ctx->mtlfx_interp = nil;
    ctx->mtlfx_color_fmt = MTLPixelFormatInvalid;
    ctx->mtlfx_depth_fmt = MTLPixelFormatInvalid;
    ctx->mtlfx_mv_fmt = MTLPixelFormatInvalid;
    ctx->mtlfx_primed = false;
}

static bool ensure_mtlfx(MetalMfgContext *ctx, id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> mv) {
    if (@available(macOS 26.0, *)) {
        // MTLFXFrameInterpolatorDescriptor inputWidth/inputHeight describe the
        // shared input motion+depth resolution, so mismatched depth/MV sizes
        // (e.g. 720p depth with 1080p color+motion) are not a legal MTLFX
        // configuration; fall back to the compute-warp backend cleanly.
        if (!color || !depth || !mv) return false;
        if (depth.width != mv.width || depth.height != mv.height) return false;
        if (color.width != ctx->config.width || color.height != ctx->config.height) return false;
        if (mv.width == 0 || mv.height == 0) return false;
        MTLPixelFormat cfmt = color.pixelFormat;
        MTLPixelFormat dfmt = depth.pixelFormat;
        MTLPixelFormat mfmt = mv.pixelFormat;
        if (ctx->mtlfx_interp &&
            ctx->mtlfx_color_fmt == cfmt &&
            ctx->mtlfx_depth_fmt == dfmt &&
            ctx->mtlfx_mv_fmt == mfmt &&
            ctx->mtlfx_scratch &&
            ctx->mtlfx_scratch.width == ctx->config.width &&
            ctx->mtlfx_scratch.height == ctx->config.height) {
            return true;
        }
        destroy_mtlfx(ctx);
        if (![MTLFXFrameInterpolatorDescriptor supportsDevice:ctx->device]) {
            return false;
        }
        MTLFXFrameInterpolatorDescriptor *desc = [[MTLFXFrameInterpolatorDescriptor alloc] init];
        desc.colorTextureFormat = cfmt;
        desc.outputTextureFormat = cfmt;
        desc.depthTextureFormat = dfmt;
        desc.motionTextureFormat = mfmt;
        desc.inputWidth = mv.width;
        desc.inputHeight = mv.height;
        desc.outputWidth = ctx->config.width;
        desc.outputHeight = ctx->config.height;

        id<MTLFXFrameInterpolator> interp = nil;
        @try {
            interp = [desc newFrameInterpolatorWithDevice:ctx->device];
        } @catch (NSException *ex) {
            fprintf(stderr, "[metal-mfg] MetalFX frame interpolator unavailable: %s\n",
                    ex.reason.UTF8String);
            interp = nil;
        }
        if (!interp) {
            ctx->mtlfx_tried = true;
            return false;
        }
        MTLTextureDescriptor *sdesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:cfmt
                                                               width:ctx->config.width
                                                              height:ctx->config.height
                                                           mipmapped:NO];
        // Must advertise the interpolator's required output usage (render target).
        sdesc.usage = interp.outputTextureUsage | MTLTextureUsageShaderRead;
        sdesc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> scratch = [ctx->device newTextureWithDescriptor:sdesc];
        if (!scratch) {
            interp = nil;
            ctx->mtlfx_tried = true;
            return false;
        }
        ctx->mtlfx_interp = interp;
        ctx->mtlfx_scratch = scratch;
        ctx->mtlfx_color_fmt = cfmt;
        ctx->mtlfx_depth_fmt = dfmt;
        ctx->mtlfx_mv_fmt = mfmt;
        ctx->mtlfx_tried = true;
        return true;
    }
    ctx->mtlfx_tried = true;
    return false;
}

static bool encode_mtlfx_frame(
    MetalMfgContext *ctx,
    id<MTLCommandBuffer> cb,
    const MetalMfgFrameInputs *inputs,
    id<MTLTexture> out_color
) {
    if (!inputs->depth_curr || !inputs->motion_vectors) return false;
    id<MTLTexture> color_prev = (__bridge id<MTLTexture>)inputs->color_prev;
    id<MTLTexture> color_curr = (__bridge id<MTLTexture>)inputs->color_curr;
    id<MTLTexture> depth_tex = (__bridge id<MTLTexture>)inputs->depth_curr;
    id<MTLTexture> mv_tex = (__bridge id<MTLTexture>)inputs->motion_vectors;
    if (!ensure_mtlfx(ctx, color_curr, depth_tex, mv_tex)) return false;

    if (@available(macOS 26.0, *)) {
        id<MTLFXFrameInterpolator> interp = ctx->mtlfx_interp;
        interp.colorTexture = color_curr;
        interp.prevColorTexture = color_prev;
        interp.depthTexture = depth_tex;
        interp.motionTexture = mv_tex;
        interp.outputTexture = ctx->mtlfx_scratch;
        float sx = ctx->config.mv_scale_x == 0.0f ? 1.0f : ctx->config.mv_scale_x;
        float sy = ctx->config.mv_scale_y == 0.0f ? 1.0f : ctx->config.mv_scale_y;
        // Raw MV * mv_scale = normalized UV delta; MetalFX consumes input-resolution pixel deltas.
        interp.motionVectorScaleX = sx * (float)mv_tex.width;
        interp.motionVectorScaleY = sy * (float)mv_tex.height;
        interp.depthReversed = ctx->config.reversed_z ? YES : NO;
        interp.deltaTime = 1.0f / 60.0f;
        interp.nearPlane = 0.1f;
        interp.farPlane = 1000.0f;
        interp.fieldOfView = 60.0f;
        interp.aspectRatio = (float)ctx->config.width / (float)ctx->config.height;

        @try {
            // MTLFXFrameInterpolator maintains internal temporal history. On the
            // first encode after creation/reset, prime with the previous frame so
            // the t=0.5 midpoint is generated; afterwards feeding [prev, curr]
            // each call keeps history valid and produces the midpoint directly.
            if (!ctx->mtlfx_primed) {
                interp.colorTexture = color_prev;
                interp.prevColorTexture = color_prev;
                interp.shouldResetHistory = YES;
                [interp encodeToCommandBuffer:cb];
                interp.shouldResetHistory = NO;
                [interp encodeToCommandBuffer:cb];
            } else if (ctx->mtlfx_last_curr != color_prev) {
                interp.colorTexture = color_prev;
                interp.prevColorTexture = color_prev;
                interp.shouldResetHistory = NO;
                [interp encodeToCommandBuffer:cb];
            }
            interp.colorTexture = color_curr;
            interp.prevColorTexture = color_prev;
            interp.shouldResetHistory = NO;
            [interp encodeToCommandBuffer:cb];
            ctx->mtlfx_primed = true;
            ctx->mtlfx_last_curr = color_curr;
        } @catch (NSException *ex) {
            fprintf(stderr, "[metal-mfg] MetalFX encode failed: %s\n", ex.reason.UTF8String);
            return false;
        }
        // MetalFX requires a private output texture; blit to the caller's texture.
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:ctx->mtlfx_scratch
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(ctx->config.width, ctx->config.height, 1)
                    toTexture:out_color
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        return true;
    }
    return false;
}
#endif

bool metal_mfg_encode_at(
    MetalMfgContext *ctx,
    void *mtl_command_buffer,
    const MetalMfgFrameInputs *inputs,
    float t,
    void *out_color
) {
    if (!ctx || !mtl_command_buffer || !inputs || !inputs->color_prev || !inputs->color_curr || !out_color) {
        return false;
    }
    if (!(t > 0.0f && t < 1.0f)) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        id<MTLTexture> out_tex = (__bridge id<MTLTexture>)out_color;
        maybe_auto_calibrate_mv(ctx, cb, inputs);
        bool used_hybrid = false;
        bool prepared_mv = false;
        bool want_hybrid = (ctx->config.backend == METAL_MFG_BACKEND_HYBRID_MTLFX) &&
                           inputs->motion_vectors != NULL && inputs->depth_curr != NULL &&
                           fabsf(t - 0.5f) < 1e-4f;
#if MFG_HAS_MTLFX
        if (want_hybrid) {
            used_hybrid = encode_mtlfx_frame(ctx, cb, inputs, out_tex);
        }
#endif
        if (!used_hybrid) {
            bool cut_probe = false;
            id<MTLBuffer> cut_buf = mfg_prepare_cut_state(ctx, cb, inputs, &cut_probe);
            if (!cut_buf) return false;
            encode_compute_frame_concurrent(ctx, cb, inputs, t, out_tex, cut_buf, cut_probe);
            prepared_mv = true;
        }
        if (prepared_mv) commit_mv_history(ctx);
        ctx->stats.active_backend = used_hybrid ? METAL_MFG_BACKEND_HYBRID_MTLFX
                                                 : METAL_MFG_BACKEND_COMPUTE_WARP;
        ctx->stats.frames_generated += 1;
        return true;
    }
}

bool metal_mfg_encode_burst(
    MetalMfgContext *ctx,
    void *mtl_command_buffer,
    const MetalMfgFrameInputs *inputs,
    void *const *out_textures,
    uint32_t out_count
) {
    if (!ctx || !mtl_command_buffer || !inputs || !out_textures) return false;
    if (!inputs->color_prev || !inputs->color_curr) return false;
    uint32_t max_out = ctx->config.multiplier - 1;
    // Allow dynamic per-frame adaptive bursts: any out_count in [1 .. multiplier - 1]
    // synthesizes evenly spaced timestamps t = (i + 1) / (out_count + 1) without
    // recreating the context (e.g. dropping cleanly to x2 MTLFX at 60+ real FPS on 144 Hz).
    if (out_count < 1 || out_count > max_out) return false;
    if (ctx->config.mode == METAL_MFG_MODE_EXTRAPOLATE) {
        return metal_mfg_encode_extrapolate_burst(ctx, mtl_command_buffer, inputs, out_textures, out_count);
    }
    const uint32_t eff_mult = out_count + 1;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        maybe_auto_calibrate_mv(ctx, cb, inputs);
        bool used_hybrid = false;
        bool prepared_mv = false;
        bool cut_probe = false;
        id<MTLBuffer> cut_buf = mfg_prepare_cut_state(ctx, cb, inputs, &cut_probe);
        if (!cut_buf) return false;
#if MFG_HAS_MTLFX
        if (ctx->config.backend == METAL_MFG_BACKEND_HYBRID_MTLFX &&
            inputs->motion_vectors != NULL && inputs->depth_curr != NULL &&
            (eff_mult == 2 || eff_mult == 4)) {
            id<MTLTexture> c0 = (__bridge id<MTLTexture>)out_textures[0];
            if (eff_mult == 2) {
                used_hybrid = encode_mtlfx_frame(ctx, cb, inputs, c0);
                if (!used_hybrid) {
                    encode_compute_frame_concurrent(ctx, cb, inputs, 0.5f, c0,
                                                    cut_buf, cut_probe);
                    prepared_mv = true;
                }
            } else {
                // x4 hierarchical midpoint chaining:
                //   1) mid = out_textures[1] (t = 0.50) via MetalFXFrameInterpolator
                //   2) out_textures[0] (t = 0.25) = interp(color_prev, mid) at local 0.5, mv * 0.5
                //   3) out_textures[2] (t = 0.75) = interp(mid, color_curr) at local 0.5, mv * 0.5
                // Each half-step displaces by half the frame motion, halving the
                // disocclusion band. ctx->mtlfx_scratch already has ShaderRead, so the
                // caller's out_textures[1] needs no extra usage flags.
                id<MTLTexture> c1 = (__bridge id<MTLTexture>)out_textures[1];
                id<MTLTexture> c2 = (__bridge id<MTLTexture>)out_textures[2];
                id<MTLTexture> color_prev = (__bridge id<MTLTexture>)inputs->color_prev;
                id<MTLTexture> color_curr = (__bridge id<MTLTexture>)inputs->color_curr;
                id<MTLTexture> depth_tex = (__bridge id<MTLTexture>)inputs->depth_curr;
                id<MTLTexture> mv_tex = (__bridge id<MTLTexture>)inputs->motion_vectors;
                if (ensure_mtlfx(ctx, color_curr, depth_tex, mv_tex)) {
                    // Produce the midpoint first so the two half-step frames can read it
                    // directly from the MetalFX scratch texture.
                    used_hybrid = encode_mtlfx_frame(ctx, cb, inputs, c1);
                    if (used_hybrid) {
                        id<MTLComputeCommandEncoder> enc =
                            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        encode_compute_preamble(ctx, enc, inputs, cut_buf, cut_probe, false, false);
                        float t_half0[1] = {0.25f};
                        encode_splat_dispatch(ctx, enc, inputs, 1u, t_half0, false, 0.5f);
                        encode_interp_dispatch_ex(ctx, enc, inputs, color_prev, ctx->mtlfx_scratch,
                                                  0.5f, 0.5f, 0.25f, c0, cut_buf);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        float t_half1[1] = {0.75f};
                        encode_splat_dispatch(ctx, enc, inputs, 1u, t_half1, false, 0.5f);
                        encode_interp_dispatch_ex(ctx, enc, inputs, ctx->mtlfx_scratch, color_curr,
                                                  0.5f, 0.5f, 0.75f, c2, cut_buf);
                        [enc endEncoding];
                        prepared_mv = true;
                    }
                }
                if (!used_hybrid) {
                    id<MTLComputeCommandEncoder> enc =
                        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_compute_preamble(ctx, enc, inputs, cut_buf, cut_probe, false, false);
                    encode_interp_burst_dispatch(ctx, enc, inputs, out_textures,
                                                 out_count, eff_mult, cut_buf);
                    [enc endEncoding];
                    prepared_mv = true;
                }
            }
        } else
#endif
        {
            // ONE concurrent compute encoder: prepare MV field once per real frame,
            // barrier, run scene-cut probe (if enabled), barrier, then dispatch all
            // (eff_mult - 1) synthesis frames concurrently. Output textures are
            // disjoint and all shared inputs (MV/depth/color/cut state) are read-only,
            // so the GPU can overlap threadgroups across frames and hide tail waves.
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_compute_preamble(ctx, enc, inputs, cut_buf, cut_probe, false, false);
            encode_interp_burst_dispatch(ctx, enc, inputs, out_textures,
                                         out_count, eff_mult, cut_buf);
            [enc endEncoding];
            prepared_mv = true;
        }
        if (prepared_mv) commit_mv_history(ctx);
        ctx->stats.active_backend = used_hybrid ? METAL_MFG_BACKEND_HYBRID_MTLFX
                                                 : METAL_MFG_BACKEND_COMPUTE_WARP;
        ctx->stats.frames_generated += out_count;
        return true;
    }
}

bool metal_mfg_encode_extrapolate_at(
    MetalMfgContext *ctx,
    void *mtl_command_buffer,
    const MetalMfgFrameInputs *inputs,
    float alpha,
    void *out_color
) {
    if (!ctx || !mtl_command_buffer || !inputs || !inputs->color_curr || !out_color) {
        return false;
    }
    if (!(alpha > 0.0f && alpha < 1.0f)) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        id<MTLTexture> out_tex = (__bridge id<MTLTexture>)out_color;
        if (inputs->color_prev) maybe_auto_calibrate_mv(ctx, cb, inputs);
        bool cut_probe = false;
        id<MTLBuffer> cut_buf = mfg_prepare_cut_state(ctx, cb, inputs, &cut_probe);
        if (!cut_buf) return false;
        const bool use_mv_prev = (inputs->motion_vectors_prev != NULL) || ctx->has_mv_prev;
        const bool accel_check = ctx->has_mv_prev && (inputs->motion_vectors_prev == NULL);
        *mfg_accel_flag_ptr(cut_buf) = accel_check ? 0u : 1u;
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_compute_preamble(ctx, enc, inputs, cut_buf, cut_probe, true, accel_check);
        encode_extrap_dispatch(ctx, enc, inputs, alpha, use_mv_prev, out_tex, cut_buf);
        [enc endEncoding];
        commit_mv_history(ctx);
        ctx->stats.active_backend = METAL_MFG_BACKEND_COMPUTE_WARP;
        ctx->stats.frames_generated += 1;
        return true;
    }
}

bool metal_mfg_encode_extrapolate_burst(
    MetalMfgContext *ctx,
    void *mtl_command_buffer,
    const MetalMfgFrameInputs *inputs,
    void *const *out_textures,
    uint32_t out_count
) {
    if (!ctx || !mtl_command_buffer || !inputs || !inputs->color_curr || !out_textures) return false;
    uint32_t max_out = ctx->config.multiplier - 1;
    if (out_count < 1 || out_count > max_out) return false;
    const uint32_t eff_mult = out_count + 1;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        if (inputs->color_prev) maybe_auto_calibrate_mv(ctx, cb, inputs);
        bool cut_probe = false;
        id<MTLBuffer> cut_buf = mfg_prepare_cut_state(ctx, cb, inputs, &cut_probe);
        if (!cut_buf) return false;
        // ONE concurrent compute encoder: prepare current (and optional previous)
        // MV fields once, run the scene-cut probe, then dispatch all (eff_mult - 1)
        // forward-extrapolated frames concurrently into disjoint output textures.
        const bool use_mv_prev = (inputs->motion_vectors_prev != NULL) || ctx->has_mv_prev;
        const bool accel_check = ctx->has_mv_prev && (inputs->motion_vectors_prev == NULL);
        *mfg_accel_flag_ptr(cut_buf) = accel_check ? 0u : 1u;
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_compute_preamble(ctx, enc, inputs, cut_buf, cut_probe, true, accel_check);
        encode_extrap_burst_dispatch(ctx, enc, inputs, out_textures,
                                     out_count, eff_mult, use_mv_prev, cut_buf);
        [enc endEncoding];
        commit_mv_history(ctx);
        ctx->stats.active_backend = METAL_MFG_BACKEND_COMPUTE_WARP;
        ctx->stats.frames_generated += out_count;
        return true;
    }
}

void metal_mfg_get_stats(const MetalMfgContext *ctx, MetalMfgStats *out_stats) {
    if (!ctx || !out_stats) return;
    *out_stats = ctx->stats;
    const _Atomic uint64_t *cuts = &ctx->scene_cuts_detected;
    out_stats->scene_cuts_detected = atomic_load_explicit(cuts, memory_order_relaxed);
}
