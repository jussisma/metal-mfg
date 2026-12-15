#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include "metal_mfg.h"
#include "metal_mfg_presenter.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MFG_PRESENTER_RING 3          // one slot per in-flight drawable
#define MFG_PRESENTER_MAX_INTERP 9    // x10 -> 9 synthesized frames
#define MFG_PRESENTER_ORDER_STRIDE 16u // multiplier <= 10

enum {
    SLOT_FREE = 0,
    SLOT_QUEUED = 1,
    SLOT_ACTIVE = 2,
};

typedef struct PresenterSlot {
    id<MTLTexture> prev;
    id<MTLTexture> curr;
    id<MTLTexture> depth;
    id<MTLTexture> mv;
    id<MTLTexture> ui;
    id<MTLTexture> interp[MFG_PRESENTER_MAX_INTERP];
    id<MTLCommandBuffer> copy_cb;
    struct PresenterJob *job;
    int state;
    uint64_t seq;
} PresenterSlot;

typedef struct PresenterJob {
    uint64_t seq;
    uint32_t slot_index;
    uint32_t multiplier;
    double step_dt;
    _Atomic bool cancelled;
} PresenterJob;

struct MetalMfgPresenter {
    id<MTLDevice> device;
    id<MTLCommandQueue> cmd_queue;
    CAMetalLayer * layer;
    MetalMfgContext *mfg;
    bool created_mfg;
    MetalMfgConfig config;
    MTLPixelFormat interp_format;
    id<MTLRenderPipelineState> pso_frame;
    id<MTLRenderPipelineState> pso_ui;

    PresenterSlot slots[MFG_PRESENTER_RING];

    dispatch_queue_t presenter_queue;
    pthread_mutex_t lock;
    _Atomic uint64_t latest_seq;
    _Atomic bool shutting_down;
    uint64_t seq_counter;
    uint64_t last_present_order;
    double last_present_wall;
    MetalMfgPresenterStats stats;
};

static const char kPresenterShader[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct PresenterVOut {\n"
    "    float4 pos [[position]];\n"
    "    float2 uv;\n"
    "};\n"
    "vertex PresenterVOut mfg_present_vs(uint vid [[vertex_id]]) {\n"
    "    float2 uv = float2(float((vid << 1) & 2), float(vid & 2));\n"
    "    PresenterVOut o;\n"
    "    o.uv = uv;\n"
    "    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);\n"
    "    return o;\n"
    "}\n"
    "fragment float4 mfg_present_fs_frame(PresenterVOut in [[stage_in]],\n"
    "                                     texture2d<float> tex [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    float4 c = tex.sample(s, in.uv);\n"
    "    return float4(c.rgb, 1.0f);\n"
    "}\n"
    "fragment float4 mfg_present_fs_ui(PresenterVOut in [[stage_in]],\n"
    "                                  texture2d<float> tex [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);\n"
    "    return tex.sample(s, in.uv);\n"
    "}\n";

static double mfg_media_time(void) {
    return CACurrentMediaTime();
}

static uint64_t mfg_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static id<MTLTexture> ensure_snapshot_texture(
    id<MTLTexture> current,
    id<MTLDevice> device,
    uint32_t width,
    uint32_t height,
    MTLPixelFormat format
) {
    if (current && current.width == width && current.height == height && current.pixelFormat == format) {
        return current;
    }
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                    width:width
                                                                                   height:height
                                                                                mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    desc.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:desc];
}

static void encode_copy_texture(id<MTLBlitCommandEncoder> blit, id<MTLTexture> src, id<MTLTexture> dst) {
    if (!src || !dst) return;
    NSUInteger w = MIN(src.width, dst.width);
    NSUInteger h = MIN(src.height, dst.height);
    if (w == 0 || h == 0) return;
    [blit copyFromTexture:src
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                toTexture:dst
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
}

static void destroy_presenter_resources(MetalMfgPresenter *p) {
    if (!p) return;
    for (int i = 0; i < MFG_PRESENTER_RING; ++i) {
        PresenterSlot *s = &p->slots[i];
        s->prev = nil;
        s->curr = nil;
        s->depth = nil;
        s->mv = nil;
        s->ui = nil;
        s->copy_cb = nil;
        for (int k = 0; k < MFG_PRESENTER_MAX_INTERP; ++k) {
            s->interp[k] = nil;
        }
    }
    p->pso_ui = nil;
    p->pso_frame = nil;
    if (p->created_mfg) {
        metal_mfg_destroy(p->mfg);
        p->mfg = NULL;
    }
    p->layer = nil;
    p->cmd_queue = nil;
    p->device = nil;
    free(p);
}

MetalMfgPresenter *metal_mfg_presenter_create(
    void *mtl_device,
    void *mtl_queue,
    void *ca_metal_layer,
    const MetalMfgConfig *cfg
) {
    if (!mtl_device || !mtl_queue || !cfg || cfg->width == 0 || cfg->height == 0) {
        return NULL;
    }
    if (cfg->multiplier < 1 || cfg->multiplier > METAL_MFG_MAX_MULTIPLIER) {
        fprintf(stderr, "[metal-mfg] presenter multiplier must be in 1..%u (got %u)\n",
                (unsigned)METAL_MFG_MAX_MULTIPLIER, cfg->multiplier);
        return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        id<MTLCommandQueue> cmd_queue = (__bridge id<MTLCommandQueue>)mtl_queue;
        CAMetalLayer * layer = ca_metal_layer ? (__bridge CAMetalLayer *)ca_metal_layer : nil;

        MetalMfgPresenter *p = (MetalMfgPresenter *)calloc(1, sizeof(MetalMfgPresenter));
        if (!p) return NULL;

        p->device = device;
        p->cmd_queue = cmd_queue;
        p->layer = layer;
        p->config = *cfg;
        p->config.width = cfg->width;
        p->config.height = cfg->height;
        p->config.multiplier = cfg->multiplier;
        if (p->config.mv_scale_x == 0.0f) p->config.mv_scale_x = 1.0f;
        if (p->config.mv_scale_y == 0.0f) p->config.mv_scale_y = 1.0f;

        pthread_mutex_init(&p->lock, NULL);
        p->presenter_queue = dispatch_queue_create("com.metalmfg.presenter", DISPATCH_QUEUE_SERIAL);
        atomic_init(&p->latest_seq, 0);
        atomic_init(&p->shutting_down, false);
        p->stats.active_multiplier = cfg->multiplier;

        if (layer) {
            layer.device = device;
            layer.maximumDrawableCount = 3;
            layer.framebufferOnly = YES;
            layer.presentsWithTransaction = NO;
            MTLPixelFormat fmt = layer.pixelFormat;
            if (fmt == MTLPixelFormatInvalid) fmt = MTLPixelFormatBGRA8Unorm;
            p->interp_format = fmt;
        } else {
            p->interp_format = MTLPixelFormatBGRA8Unorm;
        }

        if (cfg->multiplier == 1) {
            // Pass-through real frames only; no interpolation context needed.
            p->mfg = NULL;
            p->created_mfg = false;
        } else {
            MetalMfgConfig mcfg = *cfg;
            mcfg.multiplier = cfg->multiplier;
            mcfg.mv_scale_x = p->config.mv_scale_x;
            mcfg.mv_scale_y = p->config.mv_scale_y;
            p->mfg = metal_mfg_create(mtl_device, &mcfg);
            if (!p->mfg) {
                destroy_presenter_resources(p);
                return NULL;
            }
            p->created_mfg = true;
        }

        // Presenter render pipelines (fullscreen frame blit + crisp un-warped UI overlay).
        NSError *err = nil;
        MTLCompileOptions *copt = [[MTLCompileOptions alloc] init];
        copt.languageVersion = MTLLanguageVersion3_2;
        NSString *psrc = [NSString stringWithUTF8String:kPresenterShader];
        id<MTLLibrary> plib = [device newLibraryWithSource:psrc options:copt error:&err];
        if (!plib) {
            fprintf(stderr, "[metal-mfg] presenter shader compile failed: %s\n",
                    err.localizedDescription.UTF8String);
            destroy_presenter_resources(p);
            return NULL;
        }
        id<MTLFunction> fn_vs = [plib newFunctionWithName:@"mfg_present_vs"];
        id<MTLFunction> fn_fs_frame = [plib newFunctionWithName:@"mfg_present_fs_frame"];
        id<MTLFunction> fn_fs_ui = [plib newFunctionWithName:@"mfg_present_fs_ui"];
        if (!fn_vs || !fn_fs_frame || !fn_fs_ui) {
            fprintf(stderr, "[metal-mfg] presenter shader missing functions\n");
            destroy_presenter_resources(p);
            return NULL;
        }
        MTLRenderPipelineDescriptor *rd_frame = [[MTLRenderPipelineDescriptor alloc] init];
        rd_frame.vertexFunction = fn_vs;
        rd_frame.fragmentFunction = fn_fs_frame;
        rd_frame.colorAttachments[0].pixelFormat = p->interp_format;
        p->pso_frame = [device newRenderPipelineStateWithDescriptor:rd_frame error:&err];
        if (!p->pso_frame) {
            fprintf(stderr, "[metal-mfg] presenter frame pipeline failed: %s\n",
                    err.localizedDescription.UTF8String);
            destroy_presenter_resources(p);
            return NULL;
        }
        MTLRenderPipelineDescriptor *rd_ui = [[MTLRenderPipelineDescriptor alloc] init];
        rd_ui.vertexFunction = fn_vs;
        rd_ui.fragmentFunction = fn_fs_ui;
        rd_ui.colorAttachments[0].pixelFormat = p->interp_format;
        rd_ui.colorAttachments[0].blendingEnabled = YES;
        rd_ui.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne; // premultiplied UI
        rd_ui.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        rd_ui.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        rd_ui.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        rd_ui.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        rd_ui.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        p->pso_ui = [device newRenderPipelineStateWithDescriptor:rd_ui error:&err];
        if (!p->pso_ui) {
            fprintf(stderr, "[metal-mfg] presenter UI pipeline failed: %s\n",
                    err.localizedDescription.UTF8String);
            destroy_presenter_resources(p);
            return NULL;
        }

        uint32_t gen_count = cfg->multiplier > 1 ? cfg->multiplier - 1 : 0;
        MTLPixelFormat snapshot_color_fmt = layer ? p->interp_format : MTLPixelFormatRGBA8Unorm;
        for (int s = 0; s < MFG_PRESENTER_RING; ++s) {
            PresenterSlot *slot = &p->slots[s];
            slot->state = SLOT_FREE;
            // Pre-allocate the snapshot ring textures so steady-state submit() stays
            // allocation-free and well under the 0.5 ms CPU budget.
            slot->prev = ensure_snapshot_texture(nil, device, cfg->width, cfg->height, snapshot_color_fmt);
            slot->curr = ensure_snapshot_texture(nil, device, cfg->width, cfg->height, snapshot_color_fmt);
            slot->depth = ensure_snapshot_texture(nil, device, cfg->width, cfg->height, MTLPixelFormatR32Float);
            slot->mv = ensure_snapshot_texture(nil, device, cfg->width, cfg->height, MTLPixelFormatRG32Float);
            slot->ui = ensure_snapshot_texture(nil, device, cfg->width, cfg->height, MTLPixelFormatRGBA8Unorm);
            if (!slot->prev || !slot->curr || !slot->depth || !slot->mv || !slot->ui) {
                destroy_presenter_resources(p);
                return NULL;
            }
            for (uint32_t i = 0; i < gen_count; ++i) {
                MTLTextureDescriptor *idesc =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:p->interp_format
                                                                       width:cfg->width
                                                                      height:cfg->height
                                                                   mipmapped:NO];
                idesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                idesc.storageMode = MTLStorageModePrivate;
                p->slots[s].interp[i] = [device newTextureWithDescriptor:idesc];
                if (!p->slots[s].interp[i]) {
                    destroy_presenter_resources(p);
                    return NULL;
                }
            }
        }
        return p;
    }
}

void metal_mfg_presenter_destroy(MetalMfgPresenter *p) {
    if (!p) return;
    atomic_store(&p->shutting_down, true);
    // Wait for every dispatched presenter block to observe shutdown and return.
    dispatch_sync(p->presenter_queue, ^{
        // no-op barrier
    });
    pthread_mutex_destroy(&p->lock);
    destroy_presenter_resources(p);
}

static void record_present(MetalMfgPresenter *p, PresenterJob *job, uint32_t frame_idx, bool is_interp) {
    double now = mfg_media_time();
    uint64_t order = job->seq * (uint64_t)MFG_PRESENTER_ORDER_STRIDE + (uint64_t)frame_idx;
    pthread_mutex_lock(&p->lock);
    if (order <= p->last_present_order) {
        p->stats.monotonic_violations += 1;
    }
    if (now + 1e-9 < p->last_present_wall) {
        p->stats.monotonic_violations += 1;
    }
    p->last_present_order = order;
    p->last_present_wall = now;
    p->stats.frames_presented += 1;
    if (is_interp) {
        p->stats.intermediates_presented += 1;
    } else {
        p->stats.real_frames_presented += 1;
    }
    pthread_mutex_unlock(&p->lock);
}

static void add_stale_drops(MetalMfgPresenter *p, uint64_t count) {
    if (count == 0) return;
    pthread_mutex_lock(&p->lock);
    p->stats.stale_drops += count;
    pthread_mutex_unlock(&p->lock);
}

static bool present_texture_real(
    MetalMfgPresenter *p,
    PresenterJob *job,
    PresenterSlot *slot,
    id<MTLTexture> frame_tex
) {
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [p->layer nextDrawable];
        if (!drawable) return false;

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = drawable.texture;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

        id<MTLCommandBuffer> cb = [p->cmd_queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:p->pso_frame];
        [enc setFragmentTexture:frame_tex atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        if (slot->ui) {
            [enc setRenderPipelineState:p->pso_ui];
            [enc setFragmentTexture:slot->ui atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [enc endEncoding];

        [cb presentDrawable:drawable afterMinimumDuration:job->step_dt];
        [cb commit];
        [cb waitUntilCompleted];
        return true;
    }
}

static void release_job_slot(MetalMfgPresenter *p, PresenterJob *job) {
    pthread_mutex_lock(&p->lock);
    PresenterSlot *slot = &p->slots[job->slot_index];
    if (slot->seq == job->seq) {
        slot->state = SLOT_FREE;
        slot->seq = 0;
        slot->job = NULL;
        slot->copy_cb = nil;
    }
    pthread_mutex_unlock(&p->lock);
}

static void process_job(MetalMfgPresenter *p, PresenterJob *job) {
    @autoreleasepool {
        if (atomic_load(&job->cancelled)) {
            free(job);
            return;
        }

        pthread_mutex_lock(&p->lock);
        bool shutting_down = atomic_load(&p->shutting_down);
        if (shutting_down || atomic_load(&job->cancelled)) {
            pthread_mutex_unlock(&p->lock);
            free(job);
            return;
        }
        PresenterSlot *slot = &p->slots[job->slot_index];
        slot->state = SLOT_ACTIVE;
        pthread_mutex_unlock(&p->lock);

        uint32_t M = job->multiplier;
        uint32_t gen_count = M > 1 ? M - 1 : 0;
        bool stale = atomic_load(&p->latest_seq) > job->seq;

        // 1) Run ONE interpolation burst for all (M - 1) intermediate frames.
        if (M > 1 && !stale && !atomic_load(&p->shutting_down)) {
            id<MTLCommandBuffer> copy_cb = slot->copy_cb;
            if (copy_cb) {
                [copy_cb waitUntilCompleted];
            }
            id<MTLCommandBuffer> cb = [p->cmd_queue commandBuffer];
            MetalMfgFrameInputs inputs = {
                .color_prev = (__bridge void *)slot->prev,
                .color_curr = (__bridge void *)slot->curr,
                .depth_curr = slot->depth ? (__bridge void *)slot->depth : NULL,
                .motion_vectors = slot->mv ? (__bridge void *)slot->mv : NULL,
            };
            void *out_ptrs[MFG_PRESENTER_MAX_INTERP];
            for (uint32_t i = 0; i < gen_count; ++i) {
                out_ptrs[i] = (__bridge void *)slot->interp[i];
            }
            bool ok = metal_mfg_encode_burst(p->mfg, (__bridge void *)cb, &inputs, out_ptrs, gen_count);
            if (!ok) {
                release_job_slot(p, job);
                free(job);
                return;
            }
            [cb commit];
            [cb waitUntilCompleted];
            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            pthread_mutex_lock(&p->lock);
            p->stats.last_gpu_ms = gpu_ms;
            pthread_mutex_unlock(&p->lock);
        }

        if (atomic_load(&job->cancelled) || atomic_load(&p->shutting_down)) {
            release_job_slot(p, job);
            free(job);
            return;
        }
        stale = atomic_load(&p->latest_seq) > job->seq;
        if (stale) {
            add_stale_drops(p, gen_count);
            release_job_slot(p, job);
            free(job);
            return;
        }

        // 2) Present strictly monotonically:
        //    - INTERPOLATE: interp[0..M-2] then real_curr (t=1.0)
        //    - EXTRAPOLATE (v0.7 zero-holdback): real_curr FIRST at t=0.0 ms, then extrap[0..M-2] (t=1+alpha)!
        const bool is_extrap = (p->config.mode == METAL_MFG_MODE_EXTRAPOLATE);
        for (uint32_t idx = 0; idx < M; ++idx) {
            if (atomic_load(&job->cancelled) || atomic_load(&p->shutting_down)) {
                break;
            }
            if (atomic_load(&p->latest_seq) > job->seq) {
                uint64_t remaining = is_extrap
                    ? (uint64_t)(M - idx)
                    : ((idx < gen_count) ? (uint64_t)(gen_count - idx) : 0);
                add_stale_drops(p, remaining);
                break;
            }
            if (idx > 0 && !p->layer) {
                // Headless: emulate presentation spacing so stale handling is observable.
                if (job->step_dt > 0.0) {
                    useconds_t us = (useconds_t)llround(job->step_dt * 1e6);
                    if (us > 0) usleep(us);
                }
                if (atomic_load(&p->latest_seq) > job->seq) {
                    uint64_t remaining = is_extrap
                        ? (uint64_t)(M - idx)
                        : ((idx < gen_count) ? (uint64_t)(gen_count - idx) : 0);
                    add_stale_drops(p, remaining);
                    break;
                }
            }

            bool is_interp = is_extrap ? (idx > 0) : (idx < gen_count);
            id<MTLTexture> frame_tex = is_extrap
                ? (idx == 0 ? slot->curr : slot->interp[idx - 1])
                : (is_interp ? slot->interp[idx] : slot->curr);

            if (p->layer) {
                if (!present_texture_real(p, job, slot, frame_tex)) {
                    // Drawable unavailable (e.g. window occluded/minimized): stop cleanly.
                    break;
                }
            }
            record_present(p, job, idx, is_interp);
        }

        release_job_slot(p, job);
        free(job);
    }
}

bool metal_mfg_presenter_submit(
    MetalMfgPresenter *p,
    const MetalMfgFrameInputs *inputs,
    void *optional_ui_tex,
    double frame_interval_s
) {
    if (!p || !inputs || !inputs->color_prev || !inputs->color_curr) {
        return false;
    }
    if (!(frame_interval_s > 0.0) || !isfinite(frame_interval_s)) return false;

    uint64_t submit_start_ns = mfg_monotonic_ns();

    @autoreleasepool {
        // Strong locals keep caller textures alive until the snapshot blit is committed.
        id<MTLTexture> src_prev = (__bridge id<MTLTexture>)inputs->color_prev;
        id<MTLTexture> src_curr = (__bridge id<MTLTexture>)inputs->color_curr;
        id<MTLTexture> src_depth = inputs->depth_curr ? (__bridge id<MTLTexture>)inputs->depth_curr : nil;
        id<MTLTexture> src_mv = inputs->motion_vectors ? (__bridge id<MTLTexture>)inputs->motion_vectors : nil;
        id<MTLTexture> src_ui = optional_ui_tex ? (__bridge id<MTLTexture>)optional_ui_tex : nil;

        uint32_t width = p->config.width;
        uint32_t height = p->config.height;
        if (src_curr.width < width || src_curr.height < height ||
            src_prev.width < width || src_prev.height < height ||
            (src_mv && (src_mv.width < width || src_mv.height < height))) {
            return false;
        }

        uint32_t slot_index = 0;
        uint64_t seq = 0;
        PresenterJob *job = NULL;

        pthread_mutex_lock(&p->lock);
        if (atomic_load(&p->shutting_down)) {
            pthread_mutex_unlock(&p->lock);
            return false;
        }

        // Find a free ring slot; if all three are busy, evict the oldest not-yet-active job.
        int chosen = -1;
        for (int i = 0; i < MFG_PRESENTER_RING; ++i) {
            if (p->slots[i].state == SLOT_FREE) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0) {
            int evict = -1;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < MFG_PRESENTER_RING; ++i) {
                if (p->slots[i].state == SLOT_QUEUED && p->slots[i].seq < oldest) {
                    oldest = p->slots[i].seq;
                    evict = i;
                }
            }
            if (evict < 0) {
                pthread_mutex_unlock(&p->lock);
                return false;
            }
            // The queued job's block still holds its PresenterJob pointer; mark it cancelled.
            PresenterSlot *es = &p->slots[evict];
            if (es->job) {
                atomic_store(&es->job->cancelled, true);
            }
            es->state = SLOT_FREE;
            es->seq = 0;
            es->job = NULL;
            es->copy_cb = nil;
            chosen = evict;
        }
        slot_index = (uint32_t)chosen;

        PresenterSlot *slot = &p->slots[slot_index];
        id<MTLTexture> new_prev = ensure_snapshot_texture(slot->prev, p->device, width, height, src_prev.pixelFormat);
        id<MTLTexture> new_curr = ensure_snapshot_texture(slot->curr, p->device, width, height, src_curr.pixelFormat);
        id<MTLTexture> new_depth = nil;
        if (src_depth) {
            new_depth = ensure_snapshot_texture(slot->depth, p->device, width, height, src_depth.pixelFormat);
        }
        id<MTLTexture> new_mv = src_mv
            ? ensure_snapshot_texture(slot->mv, p->device, width, height, src_mv.pixelFormat)
            : nil;
        id<MTLTexture> new_ui = nil;
        if (src_ui) {
            new_ui = ensure_snapshot_texture(slot->ui, p->device, width, height, src_ui.pixelFormat);
        }
        if (!new_prev || !new_curr || (src_mv && !new_mv) || (src_depth && !new_depth) || (src_ui && !new_ui)) {
            pthread_mutex_unlock(&p->lock);
            return false;
        }
        slot->prev = new_prev;
        slot->curr = new_curr;
        slot->depth = new_depth;
        slot->mv = new_mv;
        slot->ui = new_ui;

        // Snapshot all inputs into the private ring slot with one non-blocking blit.
        // This guarantees the caller may reuse its source textures immediately.
        id<MTLCommandBuffer> copy_cb = [p->cmd_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [copy_cb blitCommandEncoder];
        encode_copy_texture(blit, src_prev, slot->prev);
        encode_copy_texture(blit, src_curr, slot->curr);
        if (src_depth) encode_copy_texture(blit, src_depth, slot->depth);
        if (src_mv) encode_copy_texture(blit, src_mv, slot->mv);
        if (src_ui) encode_copy_texture(blit, src_ui, slot->ui);
        [blit endEncoding];
        [copy_cb commit];
        slot->copy_cb = copy_cb;

        seq = ++p->seq_counter;
        job = (PresenterJob *)calloc(1, sizeof(PresenterJob));
        if (!job) {
            pthread_mutex_unlock(&p->lock);
            return false;
        }
        job->seq = seq;
        job->slot_index = slot_index;
        job->multiplier = p->config.multiplier;
        job->step_dt = frame_interval_s / (double)p->config.multiplier;
        atomic_init(&job->cancelled, false);

        slot->state = SLOT_QUEUED;
        slot->seq = seq;
        slot->job = job;
        p->stats.frames_submitted += 1;
        atomic_store(&p->latest_seq, seq);

        double submit_cpu_ms = (double)(mfg_monotonic_ns() - submit_start_ns) / 1e6;
        p->stats.last_submit_cpu_ms = submit_cpu_ms;
        pthread_mutex_unlock(&p->lock);

        dispatch_async(p->presenter_queue, ^{
            process_job(p, job);
        });
        return true;
    }
}

void metal_mfg_presenter_get_stats(const MetalMfgPresenter *p, MetalMfgPresenterStats *out_stats) {
    if (!p || !out_stats) return;
    MetalMfgPresenter *mp = (MetalMfgPresenter *)p;
    pthread_mutex_lock(&mp->lock);
    *out_stats = mp->stats;
    pthread_mutex_unlock(&mp->lock);
}
