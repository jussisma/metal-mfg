#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_mfg.h"
#include "metal_mfg_presenter.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

// Render a deterministic moving 2D/3D-like scene at normalized time t in [0, 1]
// with known exact analytical motion vectors (panning grid + moving foreground box).
static void render_synthetic_frame(
    uint8_t *rgba,
    float *depth,
    float *mv_rg, // only populated when non-NULL (curr -> prev UV delta)
    uint32_t w,
    uint32_t h,
    float t
) {
    float pan_x = 18.0f; // background shifts +18px from t=0 to t=1
    float pan_y = -6.0f;
    float box_dx = 42.0f; // foreground object shifts +42px in X
    float box_dy = 12.0f;

    float box_x0 = 420.0f + t * box_dx;
    float box_y0 = 320.0f + t * box_dy;
    float box_w = 240.0f;
    float box_h = 200.0f;

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (size_t)y * w + x;
            bool in_box = (x >= box_x0 && x < box_x0 + box_w && y >= box_y0 && y < box_y0 + box_h);

            float r, g, b, d;
            float mvx, mvy;
            if (in_box) {
                float lx = ((float)x - box_x0) / box_w;
                float ly = ((float)y - box_y0) / box_h;
                r = 0.85f * (0.6f + 0.4f * sinf(lx * 18.0f));
                g = 0.35f * (0.6f + 0.4f * cosf(ly * 18.0f));
                b = 0.15f + 0.5f * lx;
                d = 0.85f; // reversed-Z: closer
                mvx = -box_dx / (float)w;
                mvy = -box_dy / (float)h;
            } else {
                float bx = (float)x - t * pan_x;
                float by = (float)y - t * pan_y;
                float wave = 0.5f + 0.5f * sinf(bx * 0.035f) * cosf(by * 0.035f);
                r = 0.15f + 0.35f * wave;
                g = 0.25f + 0.45f * (0.5f + 0.5f * sinf(by * 0.02f));
                b = 0.40f + 0.40f * wave;
                d = 0.10f; // reversed-Z: far background
                mvx = -pan_x / (float)w;
                mvy = -pan_y / (float)h;
            }

            rgba[idx * 4 + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f));
            rgba[idx * 4 + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f));
            rgba[idx * 4 + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f));
            rgba[idx * 4 + 3] = 255;
            if (depth) depth[idx] = d;
            if (mv_rg) {
                mv_rg[idx * 2 + 0] = mvx;
                mv_rg[idx * 2 + 1] = mvy;
            }
        }
    }
}

static double compute_psnr(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h) {
    // Evaluate interior (avoid 32px screen-border disocclusion)
    double mse = 0.0;
    size_t count = 0;
    for (uint32_t y = 32; y < h - 32; ++y) {
        for (uint32_t x = 32; x < w - 32; ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            for (int c = 0; c < 3; ++c) {
                double d = (double)a[idx + c] - (double)b[idx + c];
                mse += d * d;
                count++;
            }
        }
    }
    mse /= (double)count;
    if (mse < 1e-9) return 99.0;
    return 10.0 * log10((255.0 * 255.0) / mse);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "No Metal device available\n");
            return 1;
        }
        printf("GPU: %s\n", device.name.UTF8String);

        const uint32_t W = 1920, H = 1080;
        id<MTLCommandQueue> queue = [device newCommandQueue];

        uint8_t *prev_cpu = malloc((size_t)W * H * 4);
        uint8_t *curr_cpu = malloc((size_t)W * H * 4);
        uint8_t *gt_cpu = malloc((size_t)W * H * 4);
        uint8_t *out_cpu = malloc((size_t)W * H * 4);
        float *depth_cpu = malloc((size_t)W * H * sizeof(float));
        float *mv_cpu = malloc((size_t)W * H * 2 * sizeof(float));

        render_synthetic_frame(prev_cpu, NULL, NULL, W, H, 0.0f);
        render_synthetic_frame(curr_cpu, depth_cpu, mv_cpu, W, H, 1.0f);

        MTLTextureDescriptor *rgba_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        rgba_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        rgba_desc.storageMode = MTLStorageModeShared;

        MTLTextureDescriptor *depth_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:W height:H mipmapped:NO];
        depth_desc.usage = MTLTextureUsageShaderRead;
        depth_desc.storageMode = MTLStorageModeShared;

        MTLTextureDescriptor *mv_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float width:W height:H mipmapped:NO];
        mv_desc.usage = MTLTextureUsageShaderRead;
        mv_desc.storageMode = MTLStorageModeShared;

        id<MTLTexture> tex_prev = [device newTextureWithDescriptor:rgba_desc];
        id<MTLTexture> tex_curr = [device newTextureWithDescriptor:rgba_desc];
        id<MTLTexture> tex_depth = [device newTextureWithDescriptor:depth_desc];
        id<MTLTexture> tex_mv = [device newTextureWithDescriptor:mv_desc];

        MTLRegion region = MTLRegionMake2D(0, 0, W, H);
        [tex_prev replaceRegion:region mipmapLevel:0 withBytes:prev_cpu bytesPerRow:W * 4];
        [tex_curr replaceRegion:region mipmapLevel:0 withBytes:curr_cpu bytesPerRow:W * 4];
        [tex_depth replaceRegion:region mipmapLevel:0 withBytes:depth_cpu bytesPerRow:W * sizeof(float)];
        [tex_mv replaceRegion:region mipmapLevel:0 withBytes:mv_cpu bytesPerRow:W * 2 * sizeof(float)];

        MetalMfgFrameInputs inputs = {
            .color_prev = (__bridge void *)tex_prev,
            .color_curr = (__bridge void *)tex_curr,
            .depth_curr = (__bridge void *)tex_depth,
            .motion_vectors = (__bridge void *)tex_mv,
        };

        const uint32_t multipliers[] = {2, 3, 4, 6};
        for (size_t mi = 0; mi < 4; ++mi) {
            uint32_t M = multipliers[mi];
            MetalMfgConfig cfg = {
                .width = W,
                .height = H,
                .multiplier = M,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
            };
            MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &cfg);
            if (!ctx) {
                fprintf(stderr, "Failed to create context for x%u\n", M);
                return 2;
            }

            uint32_t gen_count = M - 1;
            id<MTLTexture> outs[5];
            void *out_ptrs[5];
            for (uint32_t i = 0; i < gen_count; ++i) {
                outs[i] = [device newTextureWithDescriptor:rgba_desc];
                out_ptrs[i] = (__bridge void *)outs[i];
            }

            // Warmup + timed run
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!metal_mfg_encode_burst(ctx, (__bridge void *)cb, &inputs, out_ptrs, gen_count)) {
                fprintf(stderr, "Burst encode failed for x%u\n", M);
                return 3;
            }
            [cb commit];
            [cb waitUntilCompleted];

            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            double min_psnr = 999.0;
            double avg_psnr = 0.0;
            for (uint32_t i = 0; i < gen_count; ++i) {
                float t = (float)(i + 1) / (float)M;
                render_synthetic_frame(gt_cpu, NULL, NULL, W, H, t);
                [outs[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                double psnr = compute_psnr(out_cpu, gt_cpu, W, H);
                avg_psnr += psnr;
                if (psnr < min_psnr) min_psnr = psnr;
            }
            avg_psnr /= (double)gen_count;
            printf("  x%u (%u gen frames @ 1080p): burst_gpu=%.3f ms (%.3f ms/gen-frame) | avg_PSNR=%.2f dB, min_PSNR=%.2f dB\n",
                   M, gen_count, gpu_ms, gpu_ms / (double)gen_count, avg_psnr, min_psnr);

            if (min_psnr < 34.0) {
                fprintf(stderr, "FAIL: PSNR too low for x%u (%.2f dB)\n", M, min_psnr);
                return 4;
            }
            metal_mfg_destroy(ctx);
        }

        // ---- Headless presenter monotonic ordering / stale-drop unit check ----
        {
            const uint32_t PW = 640, PH = 360;
            MTLTextureDescriptor *p_rgba =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:PW height:PH mipmapped:NO];
            p_rgba.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            p_rgba.storageMode = MTLStorageModeShared;
            MTLTextureDescriptor *p_depth =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:PW height:PH mipmapped:NO];
            p_depth.usage = MTLTextureUsageShaderRead;
            p_depth.storageMode = MTLStorageModeShared;
            MTLTextureDescriptor *p_mv =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:PW height:PH mipmapped:NO];
            p_mv.usage = MTLTextureUsageShaderRead;
            p_mv.storageMode = MTLStorageModeShared;

            uint8_t *p_prev_cpu = calloc((size_t)PW * PH * 4, 1);
            uint8_t *p_curr_cpu = calloc((size_t)PW * PH * 4, 1);
            uint8_t *p_ui_cpu = calloc((size_t)PW * PH * 4, 1);
            float *p_depth_cpu = calloc((size_t)PW * PH, sizeof(float));
            float *p_mv_cpu = calloc((size_t)PW * PH * 2, sizeof(float));
            for (uint32_t y = 0; y < PH; ++y) {
                for (uint32_t x = 0; x < PW; ++x) {
                    size_t i = (size_t)y * PW + x;
                    p_prev_cpu[i * 4 + 0] = (uint8_t)(x & 0xFF);
                    p_prev_cpu[i * 4 + 1] = (uint8_t)(y & 0xFF);
                    p_prev_cpu[i * 4 + 2] = 120;
                    p_prev_cpu[i * 4 + 3] = 255;
                    p_curr_cpu[i * 4 + 0] = (uint8_t)((x + 3) & 0xFF);
                    p_curr_cpu[i * 4 + 1] = (uint8_t)((y + 1) & 0xFF);
                    p_curr_cpu[i * 4 + 2] = 140;
                    p_curr_cpu[i * 4 + 3] = 255;
                    p_ui_cpu[i * 4 + 0] = 255;
                    p_ui_cpu[i * 4 + 1] = 255;
                    p_ui_cpu[i * 4 + 2] = 255;
                    p_ui_cpu[i * 4 + 3] = 0; // fully transparent HUD overlay
                    p_depth_cpu[i] = 0.25f;
                    p_mv_cpu[i * 2 + 0] = -3.0f / (float)PW;
                    p_mv_cpu[i * 2 + 1] = -1.0f / (float)PH;
                }
            }
            id<MTLTexture> p_tex_prev = [device newTextureWithDescriptor:p_rgba];
            id<MTLTexture> p_tex_curr = [device newTextureWithDescriptor:p_rgba];
            id<MTLTexture> p_tex_ui = [device newTextureWithDescriptor:p_rgba];
            id<MTLTexture> p_tex_depth = [device newTextureWithDescriptor:p_depth];
            id<MTLTexture> p_tex_mv = [device newTextureWithDescriptor:p_mv];
            MTLRegion pregion = MTLRegionMake2D(0, 0, PW, PH);
            [p_tex_prev replaceRegion:pregion mipmapLevel:0 withBytes:p_prev_cpu bytesPerRow:PW * 4];
            [p_tex_curr replaceRegion:pregion mipmapLevel:0 withBytes:p_curr_cpu bytesPerRow:PW * 4];
            [p_tex_ui replaceRegion:pregion mipmapLevel:0 withBytes:p_ui_cpu bytesPerRow:PW * 4];
            [p_tex_depth replaceRegion:pregion mipmapLevel:0 withBytes:p_depth_cpu bytesPerRow:PW * sizeof(float)];
            [p_tex_mv replaceRegion:pregion mipmapLevel:0 withBytes:p_mv_cpu bytesPerRow:PW * 2 * sizeof(float)];

            MetalMfgFrameInputs p_inputs = {
                .color_prev = (__bridge void *)p_tex_prev,
                .color_curr = (__bridge void *)p_tex_curr,
                .depth_curr = (__bridge void *)p_tex_depth,
                .motion_vectors = (__bridge void *)p_tex_mv,
            };

            MetalMfgConfig pcfg = {
                .width = PW,
                .height = PH,
                .multiplier = 6,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
            };
            MetalMfgPresenter *pres =
                metal_mfg_presenter_create((__bridge void *)device, (__bridge void *)queue, NULL, &pcfg);
            if (!pres) {
                fprintf(stderr, "FAIL: headless presenter create failed\n");
                return 5;
            }
            MetalMfgPresenterStats st;
            metal_mfg_presenter_get_stats(pres, &st);
            if (st.monotonic_violations != 0 || st.frames_presented != 0) {
                fprintf(stderr, "FAIL: presenter initial stats invalid\n");
                return 6;
            }

            // Submit 1: all 6 output frames must present in monotonic order.
            if (!metal_mfg_presenter_submit(pres, &p_inputs, (__bridge void *)p_tex_ui, 0.03)) {
                fprintf(stderr, "FAIL: presenter submit 1 rejected\n");
                return 7;
            }
            double wait_s = 0.0;
            do {
                metal_mfg_presenter_get_stats(pres, &st);
                if (st.frames_presented >= 6) break;
                usleep(500);
                wait_s += 0.0005;
            } while (wait_s < 1.0);
            if (st.frames_presented != 6 || st.intermediates_presented != 5 ||
                st.real_frames_presented != 1 || st.stale_drops != 0 ||
                st.monotonic_violations != 0 || st.active_multiplier != 6 ||
                st.frames_submitted != 1) {
                fprintf(stderr,
                        "FAIL: presenter ordering stats: presented=%llu interp=%llu real=%llu stale=%llu violations=%llu\n",
                        (unsigned long long)st.frames_presented,
                        (unsigned long long)st.intermediates_presented,
                        (unsigned long long)st.real_frames_presented,
                        (unsigned long long)st.stale_drops,
                        (unsigned long long)st.monotonic_violations);
                return 8;
            }
            printf("  presenter headless: 6 frames ordered (5 interp + real), monotonic_violations=0, submit_cpu=%.3f ms, burst_gpu=%.3f ms\n",
                   st.last_submit_cpu_ms, st.last_gpu_ms);

            // Submit 2+3: a newer real frame arrives mid-burst/mid-presentation -> stale skip.
            uint64_t base_presented = st.frames_presented;
            if (!metal_mfg_presenter_submit(pres, &p_inputs, NULL, 0.04)) {
                fprintf(stderr, "FAIL: presenter submit A rejected\n");
                return 9;
            }
            wait_s = 0.0;
            do {
                metal_mfg_presenter_get_stats(pres, &st);
                if (st.frames_presented >= base_presented + 1) break;
                usleep(100);
                wait_s += 0.0001;
            } while (wait_s < 1.0);
            if (!metal_mfg_presenter_submit(pres, &p_inputs, (__bridge void *)p_tex_ui, 0.04)) {
                fprintf(stderr, "FAIL: presenter submit B rejected\n");
                return 10;
            }
            usleep(90000); // B needs at most 6 * 6.67 ms to finish
            metal_mfg_presenter_get_stats(pres, &st);
            if (st.frames_submitted != 3 || st.stale_drops == 0 ||
                st.monotonic_violations != 0 ||
                st.frames_presented < base_presented + 6) {
                fprintf(stderr,
                        "FAIL: presenter stale stats: submitted=%llu presented=%llu stale_drops=%llu violations=%llu\n",
                        (unsigned long long)st.frames_submitted,
                        (unsigned long long)st.frames_presented,
                        (unsigned long long)st.stale_drops,
                        (unsigned long long)st.monotonic_violations);
                return 11;
            }
            printf("  presenter stale skip: stale_drops=%llu, frames_presented=%llu, monotonic_violations=0\n",
                   (unsigned long long)st.stale_drops,
                   (unsigned long long)st.frames_presented);
            metal_mfg_presenter_destroy(pres);

            // x1 pass-through headless check (no interpolation context).
            MetalMfgConfig x1cfg = pcfg;
            x1cfg.multiplier = 1;
            MetalMfgPresenter *p1 =
                metal_mfg_presenter_create((__bridge void *)device, (__bridge void *)queue, NULL, &x1cfg);
            if (!p1) {
                fprintf(stderr, "FAIL: x1 presenter create failed\n");
                return 12;
            }
            if (!metal_mfg_presenter_submit(p1, &p_inputs, NULL, 0.03)) {
                fprintf(stderr, "FAIL: x1 presenter submit failed\n");
                return 13;
            }
            wait_s = 0.0;
            do {
                metal_mfg_presenter_get_stats(p1, &st);
                if (st.frames_presented >= 1) break;
                usleep(500);
                wait_s += 0.0005;
            } while (wait_s < 1.0);
            if (st.frames_presented != 1 || st.real_frames_presented != 1 ||
                st.intermediates_presented != 0 || st.monotonic_violations != 0 ||
                st.active_multiplier != 1) {
                fprintf(stderr, "FAIL: x1 presenter stats invalid\n");
                return 14;
            }
            printf("  presenter x1 pass-through: 1 real frame, monotonic_violations=0\n");
            metal_mfg_presenter_destroy(p1);

            free(p_prev_cpu);
            free(p_curr_cpu);
            free(p_ui_cpu);
            free(p_depth_cpu);
            free(p_mv_cpu);
        }

        free(prev_cpu);
        free(curr_cpu);
        free(gt_cpu);
        free(out_cpu);
        free(depth_cpu);
        free(mv_cpu);
        printf("ALL metal-mfg GPU TESTS PASSED!\n");
        return 0;
    }
}
