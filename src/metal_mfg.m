#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_mfg.h"
#include "mfg_shader_embed.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct MfgParams {
    uint32_t width;
    uint32_t height;
    float t;
    float mv_scale_x;
    float mv_scale_y;
    uint32_t has_depth;
    uint32_t reversed_z;
    uint32_t _pad;
} MfgParams;

struct MetalMfgContext {
    id<MTLDevice> device;
    id<MTLComputePipelineState> pso_prepare_mv;
    id<MTLComputePipelineState> pso_interpolate;
    id<MTLTexture> mv_prepared;
    MetalMfgConfig config;
    MetalMfgStats stats;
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

MetalMfgContext *metal_mfg_create(void *mtl_device, const MetalMfgConfig *config) {
    if (!mtl_device || !config || config->width == 0 || config->height == 0) {
        return NULL;
    }
    if (config->multiplier < 2 || config->multiplier > 6) {
        fprintf(stderr, "[metal-mfg] multiplier must be in 2..6 (got %u)\n", config->multiplier);
        return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        NSError *err = nil;

        NSString *src = load_shader_source();
        if (!src) {
            fprintf(stderr, "[metal-mfg] could not locate shaders/mfg_interpolate.metal\n");
            return NULL;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[metal-mfg] MSL compile failed: %s\n", err.localizedDescription.UTF8String);
            return NULL;
        }

        id<MTLFunction> fn_prep = [lib newFunctionWithName:@"mfg_prepare_mv"];
        id<MTLFunction> fn_interp = [lib newFunctionWithName:@"mfg_interpolate_frame"];
        if (!fn_prep || !fn_interp) {
            fprintf(stderr, "[metal-mfg] missing compute entry points\n");
            return NULL;
        }

        id<MTLComputePipelineState> pso_prep = [device newComputePipelineStateWithFunction:fn_prep error:&err];
        id<MTLComputePipelineState> pso_interp = [device newComputePipelineStateWithFunction:fn_interp error:&err];
        if (!pso_prep || !pso_interp) {
            fprintf(stderr, "[metal-mfg] pipeline creation failed: %s\n", err.localizedDescription.UTF8String);
            return NULL;
        }

        // RGBA16F: xy = prepared motion vector, z = depth-edge discontinuity mask, w = reserved
        MTLTextureDescriptor *mv_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                               width:config->width
                                                              height:config->height
                                                           mipmapped:NO];
        mv_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        mv_desc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> mv_prepared = [device newTextureWithDescriptor:mv_desc];
        if (!mv_prepared) return NULL;

        MetalMfgContext *ctx = (MetalMfgContext *)calloc(1, sizeof(MetalMfgContext));
        ctx->device = device;
        ctx->pso_prepare_mv = pso_prep;
        ctx->pso_interpolate = pso_interp;
        ctx->mv_prepared = mv_prepared;
        ctx->config = *config;
        ctx->stats.active_multiplier = config->multiplier;
        ctx->stats.active_backend = METAL_MFG_BACKEND_COMPUTE_WARP;
        return ctx;
    }
}

void metal_mfg_destroy(MetalMfgContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->mv_prepared = nil;
        ctx->pso_interpolate = nil;
        ctx->pso_prepare_mv = nil;
        ctx->device = nil;
        free(ctx);
    }
}

static void encode_prepare_mv(
    MetalMfgContext *ctx,
    id<MTLCommandBuffer> cb,
    const MetalMfgFrameInputs *inputs
) {
    id<MTLTexture> mv_tex = (__bridge id<MTLTexture>)inputs->motion_vectors;
    id<MTLTexture> depth_tex = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : mv_tex;

    MfgParams params = {
        .width = ctx->config.width,
        .height = ctx->config.height,
        .t = 0.5f,
        .mv_scale_x = ctx->config.mv_scale_x == 0.0f ? 1.0f : ctx->config.mv_scale_x,
        .mv_scale_y = ctx->config.mv_scale_y == 0.0f ? 1.0f : ctx->config.mv_scale_y,
        .has_depth = inputs->depth_curr != NULL ? 1u : 0u,
        .reversed_z = ctx->config.reversed_z ? 1u : 0u,
        ._pad = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx->pso_prepare_mv];
    [enc setTexture:mv_tex atIndex:0];
    [enc setTexture:depth_tex atIndex:1];
    [enc setTexture:ctx->mv_prepared atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:0];

    MTLSize grid = MTLSizeMake(ctx->config.width, ctx->config.height, 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
}

static MfgParams make_interp_params(const MetalMfgContext *ctx, const MetalMfgFrameInputs *inputs, float t) {
    MfgParams params = {
        .width = ctx->config.width,
        .height = ctx->config.height,
        .t = t,
        .mv_scale_x = ctx->config.mv_scale_x == 0.0f ? 1.0f : ctx->config.mv_scale_x,
        .mv_scale_y = ctx->config.mv_scale_y == 0.0f ? 1.0f : ctx->config.mv_scale_y,
        .has_depth = inputs->depth_curr != NULL ? 1u : 0u,
        .reversed_z = ctx->config.reversed_z ? 1u : 0u,
        ._pad = 0u,
    };
    return params;
}

static void encode_interp_only(
    MetalMfgContext *ctx,
    id<MTLCommandBuffer> cb,
    const MetalMfgFrameInputs *inputs,
    float t,
    id<MTLTexture> out_color
) {
    MfgParams params = make_interp_params(ctx, inputs, t);

    id<MTLTexture> mv_tex = (__bridge id<MTLTexture>)inputs->motion_vectors;
    id<MTLTexture> depth_tex = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : mv_tex;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx->pso_interpolate];
    [enc setTexture:(__bridge id<MTLTexture>)inputs->color_prev atIndex:0];
    [enc setTexture:(__bridge id<MTLTexture>)inputs->color_curr atIndex:1];
    [enc setTexture:ctx->mv_prepared atIndex:2];
    [enc setTexture:out_color atIndex:3];
    [enc setTexture:depth_tex atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:0];

    MTLSize grid = MTLSizeMake(ctx->config.width, ctx->config.height, 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
}

bool metal_mfg_encode_at(
    MetalMfgContext *ctx,
    void *mtl_command_buffer,
    const MetalMfgFrameInputs *inputs,
    float t,
    void *out_color
) {
    if (!ctx || !mtl_command_buffer || !inputs || !inputs->color_prev || !inputs->color_curr || !inputs->motion_vectors || !out_color) {
        return false;
    }
    if (!(t > 0.0f && t < 1.0f)) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        encode_prepare_mv(ctx, cb, inputs);
        encode_interp_only(ctx, cb, inputs, t, (__bridge id<MTLTexture>)out_color);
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
    uint32_t expected = ctx->config.multiplier - 1;
    if (out_count != expected) return false;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        // Prepare motion vector field ONCE per real frame, then synthesize all (M - 1)
        // frames in a single compute encoder to minimize encoder-switch overhead.
        encode_prepare_mv(ctx, cb, inputs);
        id<MTLTexture> mv_tex = (__bridge id<MTLTexture>)inputs->motion_vectors;
        id<MTLTexture> depth_tex = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : mv_tex;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_interpolate];
        [enc setTexture:(__bridge id<MTLTexture>)inputs->color_prev atIndex:0];
        [enc setTexture:(__bridge id<MTLTexture>)inputs->color_curr atIndex:1];
        [enc setTexture:ctx->mv_prepared atIndex:2];
        [enc setTexture:depth_tex atIndex:4];
        MTLSize grid = MTLSizeMake(ctx->config.width, ctx->config.height, 1);
        MTLSize tg = MTLSizeMake(16, 16, 1);
        for (uint32_t i = 0; i < out_count; ++i) {
            float t = (float)(i + 1) / (float)ctx->config.multiplier;
            MfgParams params = make_interp_params(ctx, inputs, t);
            [enc setTexture:(__bridge id<MTLTexture>)out_textures[i] atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:0];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        ctx->stats.frames_generated += out_count;
        return true;
    }
}

void metal_mfg_get_stats(const MetalMfgContext *ctx, MetalMfgStats *out_stats) {
    if (!ctx || !out_stats) return;
    *out_stats = ctx->stats;
}
