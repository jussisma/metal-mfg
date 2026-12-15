#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_mfg.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

// Deterministic 1080p synthetic benchmark scene: panning textured background +
// moving foreground slab with exact analytic motion vectors and depth.
static void render_synthetic_frame(
    uint8_t *rgba,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    const float pan_x = 18.0f;
    const float pan_y = -6.0f;
    const float box_dx = 42.0f;
    const float box_dy = 12.0f;
    const float box_x0 = 420.0f + t * box_dx;
    const float box_y0 = 320.0f + t * box_dy;
    const float box_w = 240.0f;
    const float box_h = 200.0f;

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (size_t)y * w + x;
            bool in_box = (x >= box_x0 && x < box_x0 + box_w &&
                           y >= box_y0 && y < box_y0 + box_h);
            float r, g, b, d, mvx, mvy;
            if (in_box) {
                float lx = ((float)x - box_x0) / box_w;
                float ly = ((float)y - box_y0) / box_h;
                r = 0.85f * (0.6f + 0.4f * sinf(lx * 18.0f));
                g = 0.35f * (0.6f + 0.4f * cosf(ly * 18.0f));
                b = 0.15f + 0.5f * lx;
                d = 0.85f;
                mvx = -box_dx / (float)w;
                mvy = -box_dy / (float)h;
            } else {
                float bx = (float)x - t * pan_x;
                float by = (float)y - t * pan_y;
                float wave = 0.5f + 0.5f * sinf(bx * 0.035f) * cosf(by * 0.035f);
                r = 0.15f + 0.35f * wave;
                g = 0.25f + 0.45f * (0.5f + 0.5f * sinf(by * 0.02f));
                b = 0.40f + 0.40f * wave;
                d = 0.10f;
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

static double compute_psnr_margin(const uint8_t *a, const uint8_t *b,
                                  uint32_t w, uint32_t h, uint32_t margin) {
    double mse = 0.0;
    size_t count = 0;
    for (uint32_t y = margin; y < h - margin; ++y) {
        for (uint32_t x = margin; x < w - margin; ++x) {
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

static inline double luma_at(const uint8_t *p) {
    return 0.299 * (double)p[0] + 0.587 * (double)p[1] + 0.114 * (double)p[2];
}

static double compute_ssim(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h) {
    const double C1 = (0.01 * 255.0) * (0.01 * 255.0);
    const double C2 = (0.03 * 255.0) * (0.03 * 255.0);
    double sum = 0.0;
    size_t blocks = 0;
    const uint32_t margin = 32;
    for (uint32_t by = margin; by + 8 <= h - margin; by += 8) {
        for (uint32_t bx = margin; bx + 8 <= w - margin; bx += 8) {
            double ma = 0.0, mb = 0.0;
            double la[64], lb[64];
            int k = 0;
            for (uint32_t y = 0; y < 8; ++y) {
                for (uint32_t x = 0; x < 8; ++x) {
                    size_t idx = ((size_t)(by + y) * w + (bx + x)) * 4;
                    double va = luma_at(a + idx);
                    double vb = luma_at(b + idx);
                    la[k] = va;
                    lb[k] = vb;
                    k++;
                    ma += va;
                    mb += vb;
                }
            }
            ma /= 64.0;
            mb /= 64.0;
            double va = 0.0, vb = 0.0, cov = 0.0;
            for (int i = 0; i < 64; ++i) {
                double da = la[i] - ma;
                double db = lb[i] - mb;
                va += da * da;
                vb += db * db;
                cov += da * db;
            }
            va /= 64.0;
            vb /= 64.0;
            cov /= 64.0;
            double num = (2.0 * ma * mb + C1) * (2.0 * cov + C2);
            double den = (ma * ma + mb * mb + C1) * (va + vb + C2);
            sum += num / den;
            blocks++;
        }
    }
    return blocks ? sum / (double)blocks : 0.0;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "No Metal device available\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            fprintf(stderr, "Failed to create Metal command queue\n");
            return 2;
        }

        const uint32_t W = 1920, H = 1080;
        uint8_t *prev_cpu = malloc((size_t)W * H * 4);
        uint8_t *curr_cpu = malloc((size_t)W * H * 4);
        uint8_t *gt_cpu = malloc((size_t)W * H * 4);
        uint8_t *out_cpu = malloc((size_t)W * H * 4);
        float *depth_cpu = malloc((size_t)W * H * sizeof(float));
        float *mv_cpu = malloc((size_t)W * H * 2 * sizeof(float));
        if (!prev_cpu || !curr_cpu || !gt_cpu || !out_cpu || !depth_cpu || !mv_cpu) {
            fprintf(stderr, "Out of memory\n");
            return 3;
        }
        render_synthetic_frame(prev_cpu, NULL, NULL, W, H, 0.0f);
        render_synthetic_frame(curr_cpu, depth_cpu, mv_cpu, W, H, 1.0f);

        MTLTextureDescriptor *rgba_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:W height:H mipmapped:NO];
        rgba_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        rgba_desc.storageMode = MTLStorageModeShared;
        MTLTextureDescriptor *depth_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                               width:W height:H mipmapped:NO];
        depth_desc.usage = MTLTextureUsageShaderRead;
        depth_desc.storageMode = MTLStorageModeShared;
        MTLTextureDescriptor *mv_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                               width:W height:H mipmapped:NO];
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

        id<MTLTexture> outs[9];
        void *out_ptrs[9];
        for (int i = 0; i < 9; ++i) {
            outs[i] = [device newTextureWithDescriptor:rgba_desc];
            out_ptrs[i] = (__bridge void *)outs[i];
        }

        const uint32_t multipliers[] = {2, 3, 4, 6, 8, 10};
        const MetalMfgMode modes[] = {METAL_MFG_MODE_INTERPOLATE, METAL_MFG_MODE_EXTRAPOLATE};
        const char *mode_names[] = {"INTERPOLATE", "EXTRAPOLATE"};

        printf("metal-mfg %s benchmark | GPU: %s | %ux%u | best of 5 bursts\n",
               METAL_MFG_VERSION_STRING, device.name.UTF8String, W, H);
        printf("%-12s %5s %7s %14s %12s %12s %12s %10s %15s\n",
               "Mode", "Mult", "Frames", "Burst GPU ms", "ms/frame",
               "PSNR avg dB", "PSNR min dB", "SSIM", "Holdback ms");
        printf("-----------------------------------------------------------------------------------------------"
               "-------\n");

        bool failed = false;
        uint64_t table_false_cuts = 0;
        for (size_t mi = 0; mi < 2; ++mi) {
            MetalMfgMode mode = modes[mi];
            for (size_t k = 0; k < sizeof(multipliers) / sizeof(multipliers[0]); ++k) {
                const uint32_t M = multipliers[k];
                const uint32_t gen = M - 1u;
                MetalMfgConfig cfg = {
                    .width = W,
                    .height = H,
                    .multiplier = M,
                    .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                    .mv_scale_x = 1.0f,
                    .mv_scale_y = 1.0f,
                    .reversed_z = true,
                    .mode = mode,
                };
                MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &cfg);
                if (!ctx) {
                    fprintf(stderr, "Failed to create context for %s x%u\n", mode_names[mi], M);
                    failed = true;
                    continue;
                }

                id<MTLCommandBuffer> warm = [queue commandBuffer];
                if (!metal_mfg_encode_burst(ctx, (__bridge void *)warm, &inputs, out_ptrs, gen)) {
                    fprintf(stderr, "Burst encode failed for %s x%u\n", mode_names[mi], M);
                    metal_mfg_destroy(ctx);
                    failed = true;
                    continue;
                }
                [warm commit];
                [warm waitUntilCompleted];

                double best_ms = 1e9;
                for (int rep = 0; rep < 5; ++rep) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    if (!metal_mfg_encode_burst(ctx, (__bridge void *)cb, &inputs, out_ptrs, gen)) {
                        fprintf(stderr, "Timed burst encode failed for %s x%u\n", mode_names[mi], M);
                        metal_mfg_destroy(ctx);
                        failed = true;
                        break;
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms > 0.0 && ms < best_ms) best_ms = ms;
                }
                if (failed) continue;

                double psnr_sum = 0.0, min_psnr = 999.0, ssim_sum = 0.0;
                for (uint32_t i = 0; i < gen; ++i) {
                    float t = (mode == METAL_MFG_MODE_EXTRAPOLATE)
                        ? (1.0f + (float)(i + 1) / (float)M)
                        : ((float)(i + 1) / (float)M);
                    render_synthetic_frame(gt_cpu, NULL, NULL, W, H, t);
                    [outs[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                    uint32_t margin = (mode == METAL_MFG_MODE_EXTRAPOLATE) ? 48u : 32u;
                    double psnr = compute_psnr_margin(out_cpu, gt_cpu, W, H, margin);
                    double ssim = compute_ssim(out_cpu, gt_cpu, W, H);
                    psnr_sum += psnr;
                    if (psnr < min_psnr) min_psnr = psnr;
                    ssim_sum += ssim;
                }
                double avg_psnr = psnr_sum / (double)gen;
                double avg_ssim = ssim_sum / (double)gen;
                double holdback_ms = (mode == METAL_MFG_MODE_EXTRAPOLATE)
                    ? 0.0
                    : (1.0 - 1.0 / (double)M) * (1000.0 / 30.0);
                usleep(500);
                MetalMfgStats bstats;
                metal_mfg_get_stats(ctx, &bstats);
                table_false_cuts += bstats.scene_cuts_detected;

                printf("%-12s %5ux %7u %14.3f %12.3f %12.2f %12.2f %10.4f %15.2f\n",
                       mode_names[mi], M, gen, best_ms, best_ms / (double)gen,
                       avg_psnr, min_psnr, avg_ssim, holdback_ms);
                metal_mfg_destroy(ctx);
            }
        }
        if (failed) return 4;
        printf("Holdback is theoretical real-frame latency at 30 FPS real input "
               "(interpolate) or 0.0 ms (zero-holdback extrapolate).\n");

        // ---- v0.9 GPU scene-cut guard sanity (x10 zero-holdback extrapolate) ----
        {
            for (uint32_t y = 0; y < H; ++y) {
                float fy = (float)y / (float)(H > 1 ? H - 1 : 1);
                for (uint32_t x = 0; x < W; ++x) {
                    size_t i = (size_t)y * W + x;
                    bool white = (((x / 32u) ^ (y / 32u)) & 1u) != 0u;
                    prev_cpu[i * 4 + 0] = white ? 255u : 0u;
                    prev_cpu[i * 4 + 1] = white ? 0u : 255u;
                    prev_cpu[i * 4 + 2] = white ? 255u : 0u;
                    prev_cpu[i * 4 + 3] = 255u;
                    float fx = (float)x / (float)(W > 1 ? W - 1 : 1);
                    float r = 0.30f + 0.55f * fx;
                    float g = 0.40f + 0.45f * fy;
                    float b = 0.35f + 0.40f * (0.5f * (fx + fy));
                    curr_cpu[i * 4 + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f));
                    curr_cpu[i * 4 + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f));
                    curr_cpu[i * 4 + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f));
                    curr_cpu[i * 4 + 3] = 255u;
                    mv_cpu[i * 2 + 0] = 2.75f;
                    mv_cpu[i * 2 + 1] = -1.50f;
                }
            }
            [tex_prev replaceRegion:region mipmapLevel:0 withBytes:prev_cpu bytesPerRow:W * 4];
            [tex_curr replaceRegion:region mipmapLevel:0 withBytes:curr_cpu bytesPerRow:W * 4];
            [tex_mv replaceRegion:region mipmapLevel:0 withBytes:mv_cpu bytesPerRow:W * 2 * sizeof(float)];

            MetalMfgConfig ccfg = {
                .width = W,
                .height = H,
                .multiplier = 10,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
                .mode = METAL_MFG_MODE_EXTRAPOLATE,
            };
            MetalMfgContext *cctx = metal_mfg_create((__bridge void *)device, &ccfg);
            if (!cctx) {
                fprintf(stderr, "Failed to create scene-cut context\n");
                return 5;
            }
            double cut_best_ms = 1e9;
            bool cut_ok = true;
            for (int rep = 0; rep < 6; ++rep) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(cctx, (__bridge void *)cb, &inputs, out_ptrs, 9)) {
                    cut_ok = false;
                    break;
                }
                [cb commit];
                [cb waitUntilCompleted];
                if (rep > 0) {
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms > 0.0 && ms < cut_best_ms) cut_best_ms = ms;
                }
            }
            MetalMfgStats cstats;
            double cut_wait_ms = 0.0;
            do {
                metal_mfg_get_stats(cctx, &cstats);
                if (cstats.scene_cuts_detected >= 6u) break;
                usleep(1000);
                cut_wait_ms += 1.0;
            } while (cut_wait_ms < 500.0);
            double cut_min_psnr = 999.0;
            if (cut_ok) {
                for (uint32_t i = 0; i < 9; ++i) {
                    [outs[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                    double psnr = compute_psnr_margin(out_cpu, curr_cpu, W, H, 0u);
                    if (psnr < cut_min_psnr) cut_min_psnr = psnr;
                }
            }
            printf("\nScene-cut guard (x10 EXTRAPOLATE, bogus MVs): cuts_detected=%llu | "
                   "bypass burst_gpu=%.3f ms | all 9 frames match color_curr min_PSNR=%.2f dB\n",
                   (unsigned long long)cstats.scene_cuts_detected, cut_best_ms, cut_min_psnr);
            printf("Scene-cut guard false triggers across x2..x10 table bursts: %llu\n",
                   (unsigned long long)table_false_cuts);
            metal_mfg_destroy(cctx);
            if (!cut_ok || cstats.scene_cuts_detected < 6u || cut_min_psnr < 55.0) {
                fprintf(stderr, "FAIL: scene-cut guard benchmark check failed\n");
                return 6;
            }
        }

        free(prev_cpu);
        free(curr_cpu);
        free(gt_cpu);
        free(out_cpu);
        free(depth_cpu);
        free(mv_cpu);
        return 0;
    }
}
