#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_mfg.h"
#include "metal_mfg_presenter.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static bool env_flag_enabled(const char *name) {
    const char *v = getenv(name);
    if (!v || !*v) return false;
    return strcmp(v, "0") != 0;
}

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

// High-contrast silhouette scene for the anti-ghosting regression: a near-white
// foreground slab moves +60 px in X per real frame over a static textured background.
// The previous frame therefore shows the occluder in the strip the current frame has
// already vacated, which is exactly where a 50/50 disocclusion blend double-images.
#define SIL_X0 600.0f
#define SIL_Y0 300.0f
#define SIL_BW 240.0f
#define SIL_BH 200.0f
#define SIL_DX 60.0f

static void render_silhouette_scene(
    uint8_t *rgba,
    float *depth,
    float *mv_rg, // only populated when non-NULL (curr -> prev UV delta)
    uint32_t w,
    uint32_t h,
    float t
) {
    float box_x0 = SIL_X0 + t * SIL_DX;
    float box_y0 = SIL_Y0;

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (size_t)y * w + x;
            bool in_box = (x >= box_x0 && x < box_x0 + SIL_BW &&
                           y >= box_y0 && y < box_y0 + SIL_BH);
            float r, g, b, d, mvx, mvy;
            if (in_box) {
                float lx = ((float)x - box_x0) / SIL_BW;
                float ly = ((float)y - box_y0) / SIL_BH;
                // Very bright, low-frequency shading: high contrast against the bg.
                r = 0.94f + 0.04f * sinf(lx * 9.0f);
                g = 0.93f + 0.04f * cosf(ly * 7.0f);
                b = 0.88f + 0.04f * sinf((lx + ly) * 6.0f);
                d = 0.90f; // reversed-Z: closest
                mvx = -SIL_DX / (float)w;
                mvy = 0.0f;
            } else {
                float wave = 0.5f + 0.5f * sinf((float)x * 0.041f) * cosf((float)y * 0.037f);
                r = 0.10f + 0.30f * wave;
                g = 0.14f + 0.34f * (0.5f + 0.5f * sinf((float)y * 0.023f));
                b = 0.22f + 0.30f * wave;
                d = 0.10f; // reversed-Z: far background
                mvx = 0.0f;
                mvy = 0.0f;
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

// Stationary high-contrast foreground character over a 30 px/frame moving
// background (orbit-camera style). Depth is identical in prev/curr because the
// character does not move; only the background translates. Exercises the
// two-frame depth_prev occlusion rejection at BOTH t=0.25 and t=0.75.
#define ORBIT_BG_DX 30.0f

static inline bool orbit_fg_mask(float x, float y, uint32_t w) {
    float cx = 0.5f * (float)w;
    float dx = x - cx;
    // Head (circle) + torso (rounded capsule) + shoulders.
    float hy = y - 310.0f;
    bool head = (dx * dx + hy * hy) <= 92.0f * 92.0f;
    float ty = y - 580.0f;
    bool torso = (dx * dx / (132.0f * 132.0f) + ty * ty / (230.0f * 230.0f)) <= 1.0f;
    float sy = y - 430.0f;
    bool shoulders = (dx * dx / (188.0f * 188.0f) + sy * sy / (95.0f * 95.0f)) <= 1.0f;
    return head || torso || shoulders;
}

static void render_orbit_scene(
    uint8_t *rgba,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    float shift = t * ORBIT_BG_DX;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (size_t)y * w + x;
            bool fg = orbit_fg_mask((float)x + 0.5f, (float)y + 0.5f, w);
            float r, g, b, d, mvx, mvy;
            if (fg) {
                // Bright warm character, subtle internal shading.
                float u = ((float)x - 0.5f * (float)w) / 140.0f;
                float v = ((float)y - 520.0f) / 260.0f;
                r = 0.88f + 0.08f * sinf(u * 5.0f + v * 3.0f);
                g = 0.78f + 0.07f * cosf(v * 5.0f);
                b = 0.62f + 0.06f * sinf(u * 4.0f);
                d = 0.92f; // reversed-Z: foreground character (closest)
                mvx = 0.0f;
                mvy = 0.0f;
            } else {
                float bx = (float)x - shift;
                float by = (float)y;
                float wave = 0.5f + 0.5f * sinf(bx * 0.030f) * cosf(by * 0.034f);
                r = 0.08f + 0.20f * wave;
                g = 0.16f + 0.30f * (0.5f + 0.5f * sinf(by * 0.021f + bx * 0.006f));
                b = 0.30f + 0.35f * wave;
                d = 0.10f; // reversed-Z: far background
                mvx = -ORBIT_BG_DX / (float)w;
                mvy = 0.0f;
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

// ---------------------------------------------------------------------------
// v1.1: 720p depth + 1080p TAA silhouette rim fast orbit (50 px/frame).
// Color is 1920x1080 while depth_prev/depth_curr are 1280x720 (1.5x lower
// resolution). The stationary dark 1080p foreground color extends 2 pixels
// outside the 720p depth mask on every side, simulating TAA / alpha-tested
// hair and anti-aliased outline pixels whose colour is foreground but whose
// lower-resolution depth says background. The bright background orbits
// horizontally at 50 px/frame. Single-tap depth leaks a dark floating 1-2 px
// rim at (1-t)*50 and t*50 px from the silhouette; the closest-depth rim guard
// and two-sided bilateral fill must reject it.
// ---------------------------------------------------------------------------
#define TAA_RIM_BG_DX 50.0f
#define TAA_RIM_FG_X0 808u
#define TAA_RIM_FG_X1 1112u
#define TAA_RIM_FG_Y0 298u
#define TAA_RIM_FG_Y1 902u
// 720p texels [540..740) x [200..600) map through nearest sampling onto the
// exact 1080p full-res rectangle [810..1110) x [300..900).
#define TAA_RIM_DEPTH_X0 540u
#define TAA_RIM_DEPTH_X1 740u
#define TAA_RIM_DEPTH_Y0 200u
#define TAA_RIM_DEPTH_Y1 600u

static inline bool taa_rim_color_fg(uint32_t x, uint32_t y) {
    return x >= TAA_RIM_FG_X0 && x < TAA_RIM_FG_X1 &&
           y >= TAA_RIM_FG_Y0 && y < TAA_RIM_FG_Y1;
}

static void render_taa_rim_color(uint8_t *rgba, uint32_t w, uint32_t h, float t) {
    const float shift = t * TAA_RIM_BG_DX;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            float r, g, b;
            if (taa_rim_color_fg(x, y)) {
                // Stationary dark silhouette with tiny internal variation.
                float u = (float)(x - TAA_RIM_FG_X0) / (float)(TAA_RIM_FG_X1 - TAA_RIM_FG_X0);
                float v = (float)(y - TAA_RIM_FG_Y0) / (float)(TAA_RIM_FG_Y1 - TAA_RIM_FG_Y0);
                r = 0.055f + 0.012f * sinf(u * 7.0f + v * 4.0f);
                g = 0.060f + 0.010f * cosf(v * 6.0f);
                b = 0.070f + 0.012f * sinf(u * 5.0f);
            } else {
                // Bright, smooth textured background orbiting 50 px/frame.
                float bx = (float)x - shift;
                float a = 0.5f + 0.5f * sinf(bx * 0.022f) * cosf((float)y * 0.026f);
                float c = 0.5f + 0.5f * sinf(bx * 0.017f + (float)y * 0.019f);
                r = 0.80f + 0.14f * a;
                g = 0.83f + 0.12f * c;
                b = 0.78f + 0.14f * a;
            }
            rgba[idx + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f));
            rgba[idx + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f));
            rgba[idx + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f));
            rgba[idx + 3] = 255;
        }
    }
}

static void render_taa_rim_depth(float *depth, uint32_t dw, uint32_t dh) {
    for (uint32_t y = 0; y < dh; ++y) {
        for (uint32_t x = 0; x < dw; ++x) {
            bool fg = x >= TAA_RIM_DEPTH_X0 && x < TAA_RIM_DEPTH_X1 &&
                      y >= TAA_RIM_DEPTH_Y0 && y < TAA_RIM_DEPTH_Y1;
            // Reversed-Z 1/z: foreground at z=2 m (0.5), background at z=20 m (0.05).
            depth[(size_t)y * dw + x] = fg ? 0.5f : 0.05f;
        }
    }
}

static void render_taa_rim_mv(float *mv_rg, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = ((size_t)y * w + x) * 2;
            // Color foreground (including the 2 px TAA rim) is stationary;
            // background moves right by 50 px from prev to curr.
            bool fg = taa_rim_color_fg(x, y);
            mv_rg[idx + 0] = fg ? 0.0f : (-TAA_RIM_BG_DX / (float)w);
            mv_rg[idx + 1] = 0.0f;
        }
    }
}

// Accelerating (quadratic) camera pan for v0.8 2nd-order extrapolation testing.
// Frame time t is in real-frame units; content translates by pos(t) and the MV
// supplied at time t is the exact curr(t) -> prev(t-1) UV delta.
#define ACCEL_VX 14.0f
#define ACCEL_AX 10.0f
#define ACCEL_VY -4.0f
#define ACCEL_AY -5.0f

static inline void accel_pan_pos(float t, float *out_x, float *out_y) {
    *out_x = ACCEL_VX * t + 0.5f * ACCEL_AX * t * t;
    *out_y = ACCEL_VY * t + 0.5f * ACCEL_AY * t * t;
}

static void render_accel_scene(
    uint8_t *rgba,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    float px = 0.0f, py = 0.0f;
    float ppx = 0.0f, ppy = 0.0f;
    accel_pan_pos(t, &px, &py);
    accel_pan_pos(t - 1.0f, &ppx, &ppy);
    float mvx = -(px - ppx) / (float)w;
    float mvy = -(py - ppy) / (float)h;

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (size_t)y * w + x;
            float bx = (float)x - px;
            float by = (float)y - py;
            // High-frequency analytically-defined texture so subpixel prediction
            // error from missing acceleration is directly visible in PSNR.
            float wave = 0.5f + 0.5f * sinf(bx * 0.21f) * cosf(by * 0.18f);
            float fine = 0.5f + 0.5f * sinf((bx + by) * 0.14f);
            float r = 0.12f + 0.55f * wave;
            float g = 0.20f + 0.55f * (0.5f + 0.5f * sinf(by * 0.11f + 0.5f * sinf(bx * 0.05f)));
            float b = 0.15f + 0.50f * fine;
            rgba[idx * 4 + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f));
            rgba[idx * 4 + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f));
            rgba[idx * 4 + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f));
            rgba[idx * 4 + 3] = 255;
            if (depth) depth[idx] = 0.10f;
            if (mv_rg) {
                mv_rg[idx * 2 + 0] = mvx;
                mv_rg[idx * 2 + 1] = mvy;
            }
        }
    }
}

// v0.9 scene-cut guard test scenes: completely unrelated frames (high-contrast
// checkerboard vs smooth multi-channel gradient) whose warped and unwarped
// photometric residuals are both far above the 0.28 cut threshold.
static void render_cut_scene_prev(uint8_t *rgba, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            bool white = (((x / 32u) ^ (y / 32u)) & 1u) != 0u;
            uint8_t v = white ? 255u : 0u;
            rgba[idx + 0] = v;
            rgba[idx + 1] = white ? 0u : 255u;
            rgba[idx + 2] = white ? 255u : 0u;
            rgba[idx + 3] = 255u;
        }
    }
}

static void render_cut_scene_curr(uint8_t *rgba, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; ++y) {
        float fy = (float)y / (float)(h > 1 ? h - 1 : 1);
        for (uint32_t x = 0; x < w; ++x) {
            float fx = (float)x / (float)(w > 1 ? w - 1 : 1);
            size_t idx = ((size_t)y * w + x) * 4;
            float r = 0.30f + 0.55f * fx;
            float g = 0.40f + 0.45f * fy;
            float b = 0.35f + 0.40f * (0.5f * (fx + fy));
            rgba[idx + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f));
            rgba[idx + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f));
            rgba[idx + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f));
            rgba[idx + 3] = 255u;
        }
    }
}

// Fast 60 px/frame panning textured background with exact analytic MVs: used to
// verify the scene-cut guard does NOT false-trigger on normal fast motion.
#define FAST_PAN_X 60.0f
#define FAST_PAN_Y 10.0f

static void render_fast_pan_scene(
    uint8_t *rgba,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (size_t)y * w + x;
            float bx = (float)x - t * FAST_PAN_X;
            float by = (float)y - t * FAST_PAN_Y;
            float wave = 0.5f + 0.5f * sinf(bx * 0.045f) * cosf(by * 0.041f);
            float fine = 0.5f + 0.5f * sinf((bx + by) * 0.027f);
            float r = 0.12f + 0.42f * wave;
            float g = 0.18f + 0.46f * (0.5f + 0.5f * sinf(by * 0.031f));
            float b = 0.30f + 0.38f * fine;
            rgba[idx * 4 + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f));
            rgba[idx * 4 + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f));
            rgba[idx * 4 + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f));
            rgba[idx * 4 + 3] = 255u;
            if (depth) depth[idx] = 0.5f;
            if (mv_rg) {
                mv_rg[idx * 2 + 0] = -FAST_PAN_X / (float)w;
                mv_rg[idx * 2 + 1] = -FAST_PAN_Y / (float)h;
            }
        }
    }
}


// ---------------------------------------------------------------------------
// v1.2 regression helpers: fast-moving car across a textured road and a
// driving/stationary car with a dynamic road shadow.
// ---------------------------------------------------------------------------
#define CAR12_CENTER_X0 600.0f
#define CAR12_DX 60.0f
#define CAR12_W 240.0f
#define CAR12_H 120.0f
#define CAR12_Y0 460.0f

static inline void render_car12_scene(
    uint8_t *rgba,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    const float cx = CAR12_CENTER_X0 + t * CAR12_DX;
    const float left = cx - CAR12_W * 0.5f;
    const float top = CAR12_Y0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (size_t)y * w + x;
            const bool in_car = ((float)x >= left && (float)x < left + CAR12_W &&
                                 (float)y >= top && (float)y < top + CAR12_H);
            float r, g, b, d, mvx, mvy;
            if (in_car) {
                const float lx = ((float)x - left) / CAR12_W;
                const float ly = ((float)y - top) / CAR12_H;
                // Bright red/orange body with subtle panel shading.
                r = 0.90f + 0.06f * sinf(lx * 14.0f + ly * 5.0f);
                g = 0.18f + 0.08f * (0.5f + 0.5f * sinf(ly * 9.0f));
                b = 0.04f + 0.03f * lx;
                // Two symmetric white racing stripes.
                bool stripe = ((lx >= 0.26f && lx < 0.31f) ||
                               (lx >= 0.69f && lx < 0.74f));
                if (stripe) {
                    r = 0.94f; g = 0.94f; b = 0.93f;
                }
                // Front headlights (small warm lamps) near the right end.
                bool lamp = (lx >= 0.88f && lx < 0.94f &&
                             ((ly >= 0.20f && ly < 0.32f) ||
                              (ly >= 0.68f && ly < 0.80f)));
                if (lamp) {
                    r = 0.98f; g = 0.88f; b = 0.45f;
                }
                // Dark side windows / wheel arches for internal detail.
                bool window = (lx >= 0.38f && lx < 0.62f &&
                               ly >= 0.18f && ly < 0.42f);
                if (window) {
                    r = 0.10f; g = 0.16f; b = 0.24f;
                }
                bool wheel = (((lx >= 0.14f && lx < 0.24f) ||
                               (lx >= 0.76f && lx < 0.86f)) &&
                              ly >= 0.72f && ly < 0.92f);
                if (wheel) {
                    r = 0.05f; g = 0.05f; b = 0.05f;
                }
                d = 0.85f; // reversed-Z: closer foreground car
                mvx = -CAR12_DX / (float)w;
                mvy = 0.0f;
            } else {
                // Static textured asphalt with subtle noise + dashed lane marking.
                const float fx = (float)x;
                const float fy = (float)y;
                float base = 0.16f + 0.035f * sinf(fx * 0.083f + fy * 0.017f) *
                                        cosf(fy * 0.061f) +
                             0.020f * sinf((fx + fy) * 0.113f) +
                             0.012f * cosf(fx * 0.191f - fy * 0.073f);
                r = base * 0.96f;
                g = base * 0.99f;
                b = base * 1.04f;
                // Dashed white lane marking.
                if (fy >= 748.0f && fy < 758.0f) {
                    float dm = fmodf(fx, 160.0f);
                    if (dm < 0.0f) dm += 160.0f;
                    if (dm < 84.0f) {
                        r = 0.74f; g = 0.75f; b = 0.78f;
                    }
                }
                d = 0.20f; // reversed-Z: far road
                mvx = 0.0f;
                mvy = 0.0f;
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

// Driving road + stationary player car + stationary dynamic shadow cast onto
// the scrolling road (shadow inherits the receiver road's MV, depth and color
// darkening in both prev and curr, exactly like a real engine render).
#define CAR13_SCROLL_DX 60.0f
#define CAR13_SHADOW_X0 780u
#define CAR13_SHADOW_X1 1140u
#define CAR13_SHADOW_Y0 620u
#define CAR13_SHADOW_Y1 700u

static inline float car13_smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = fminf(1.0f, fmaxf(0.0f, t));
    return t * t * (3.0f - 2.0f * t);
}

static inline void car13_road_base(float sx, float y, float *out_r, float *out_g, float *out_b) {
    float n = 0.170f + 0.020f * sinf(sx * 0.007f + y * 0.009f) +
              0.012f * sinf(sx * 0.011f - y * 0.013f) +
              0.007f * cosf(sx * 0.005f + y * 0.021f);
    // Subtle asphalt grain.
    n += 0.002f * sinf(sx * 0.047f + y * 0.083f);
    float r = n * 0.96f;
    float g = n * 0.99f;
    float b = n * 1.04f;
    // Smooth dashed lane marking scrolling with the road.
    float ph = fmodf(sx, 180.0f);
    if (ph < 0.0f) ph += 180.0f;
    float dx = car13_smoothstep(0.0f, 4.0f, ph) *
               (1.0f - car13_smoothstep(86.0f, 90.0f, ph));
    float dy = car13_smoothstep(0.0f, 2.0f, y - 768.0f) *
               (1.0f - car13_smoothstep(8.0f, 10.0f, y - 768.0f));
    float lm = dx * dy * 0.55f;
    r = r * (1.0f - lm) + 0.55f * lm;
    g = g * (1.0f - lm) + 0.56f * lm;
    b = b * (1.0f - lm) + 0.58f * lm;
    *out_r = r; *out_g = g; *out_b = b;
}

static void render_car13_scene(
    uint8_t *rgba,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    const float scroll = t * CAR13_SCROLL_DX;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (size_t)y * w + x;
            const bool in_car = (x >= 800u && x < 1120u && y >= 460u && y < 620u);
            float r, g, b, d, mvx, mvy;
            if (in_car) {
                const float lx = ((float)x - 800.0f) / 320.0f;
                const float ly = ((float)y - 460.0f) / 160.0f;
                // Detailed stationary blue/silver player car.
                r = 0.18f + 0.10f * sinf(lx * 12.0f + ly * 6.0f);
                g = 0.34f + 0.12f * sinf(ly * 8.0f);
                b = 0.72f + 0.12f * cosf(lx * 10.0f);
                bool stripe = (ly >= 0.46f && ly < 0.54f && lx >= 0.08f && lx < 0.92f);
                if (stripe) { r = 0.90f; g = 0.90f; b = 0.92f; }
                bool glass = (lx >= 0.30f && lx < 0.70f && ly >= 0.16f && ly < 0.40f);
                if (glass) { r = 0.08f; g = 0.12f; b = 0.18f; }
                bool lamp_l = (lx >= 0.04f && lx < 0.10f && ly >= 0.26f && ly < 0.38f);
                bool lamp_r = (lx >= 0.90f && lx < 0.96f && ly >= 0.26f && ly < 0.38f);
                if (lamp_l || lamp_r) { r = 0.95f; g = 0.88f; b = 0.55f; }
                d = 0.85f;
                mvx = 0.0f;
                mvy = 0.0f;
            } else {
                float sx = (float)x - scroll;
                float fy = (float)y;
                car13_road_base(sx, fy, &r, &g, &b);
                // Stationary dynamic shadow cast on the road surface.
                if (x >= CAR13_SHADOW_X0 && x < CAR13_SHADOW_X1 &&
                    y >= CAR13_SHADOW_Y0 && y < CAR13_SHADOW_Y1) {
                    r *= 0.22f; g *= 0.22f; b *= 0.22f;
                }
                d = 0.20f; // road/shadow receiver depth
                mvx = -CAR13_SCROLL_DX / (float)w;
                mvy = 0.0f;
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

// ---------------------------------------------------------------------------
// v1.4 Test 14: moving soft traffic shadow crossing a flat continuous-depth
// road (static velocity buffer mv = 0) at 40 px/frame. Because the shadow has
// no MV of its own, the synthesis must not snap between prev/curr at t = 0.5.
// ---------------------------------------------------------------------------
#define SHADOW14_X0 700.0f
#define SHADOW14_DX 40.0f
#define SHADOW14_WIDTH 320.0f
#define SHADOW14_FEATHER 40.0f
#define SHADOW14_Y0 400.0f
#define SHADOW14_Y1 760.0f

static void render_shadow14_scene(
    uint8_t *rgba,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    const float cx = SHADOW14_X0 + t * SHADOW14_DX;
    for (uint32_t y = 0; y < h; ++y) {
        const float fy = (float)y;
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = ((size_t)y * w + x) * 4;
            const float fx = (float)x;
            const float base = 0.162f +
                               0.006f * sinf(fx * 0.021f) * cosf(fy * 0.017f) +
                               0.004f * sinf((fx + fy) * 0.011f);
            float r = base * 0.96f;
            float g = base * 0.99f;
            float b = base * 1.04f;
            const float mx = car13_smoothstep(0.0f, SHADOW14_FEATHER, fx - cx) *
                             (1.0f - car13_smoothstep(SHADOW14_WIDTH - SHADOW14_FEATHER,
                                                      SHADOW14_WIDTH, fx - cx));
            const float my = car13_smoothstep(0.0f, SHADOW14_FEATHER, fy - SHADOW14_Y0) *
                             (1.0f - car13_smoothstep(SHADOW14_Y1 - SHADOW14_FEATHER,
                                                      SHADOW14_Y1, fy));
            const float shade = 1.0f - 0.50f * mx * my;
            r *= shade;
            g *= shade;
            b *= shade;
            rgba[idx + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f));
            rgba[idx + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f));
            rgba[idx + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f));
            rgba[idx + 3] = 255;
            if (depth) depth[(size_t)y * w + x] = 0.20f; // flat continuous road
            if (mv_rg) {
                mv_rg[((size_t)y * w + x) * 2 + 0] = 0.0f; // road MV only
                mv_rg[((size_t)y * w + x) * 2 + 1] = 0.0f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// v1.5 Test 15: 2560x1440 RGBA16Float HDR interpolation gate.
// Panning textured road (0.15..0.55 linear) with bright HDR headlight/specular
// bands (4.0, 3.6, 2.8 linear nits) and a foreground vehicle moving 60 px/frame.
// ---------------------------------------------------------------------------
#define HDR15_BOX_X0 900.0f
#define HDR15_BOX_Y0 520.0f
#define HDR15_BOX_W 360.0f
#define HDR15_BOX_H 260.0f
#define HDR15_BOX_DX 60.0f
#define HDR15_BOX_DY 12.0f
#define HDR15_PAN_X 24.0f
#define HDR15_PAN_Y -8.0f

static inline float hdr15_smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = fminf(1.0f, fmaxf(0.0f, t));
    return t * t * (3.0f - 2.0f * t);
}

static inline uint16_t hdr15_f32_to_f16(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        uint32_t m = (mant | 0x800000u) >> (uint32_t)(1 - e);
        uint32_t m16 = (m + 0x1000u) >> 13;
        return (uint16_t)(sign | m16);
    }
    uint32_t m16 = (mant + 0x1000u) >> 13;
    if (m16 >= 0x400u) {
        m16 = 0;
        e++;
        if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m16);
}

static inline float hdr15_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void render_hdr15_scene(
    uint16_t *rgba16,
    float *depth,
    float *mv_rg,
    uint32_t w,
    uint32_t h,
    float t
) {
    const float box_x0 = HDR15_BOX_X0 + t * HDR15_BOX_DX;
    const float box_y0 = HDR15_BOX_Y0 + t * HDR15_BOX_DY;
    for (uint32_t y = 0; y < h; ++y) {
        const float fy = (float)y;
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (size_t)y * w + x;
            const float fx = (float)x;
            const bool in_box = (fx >= box_x0 && fx < box_x0 + HDR15_BOX_W &&
                                 fy >= box_y0 && fy < box_y0 + HDR15_BOX_H);
            float r, g, b, d, mvx, mvy;
            if (in_box) {
                const float lx = (fx - box_x0) / HDR15_BOX_W;
                const float ly = (fy - box_y0) / HDR15_BOX_H;
                r = 0.52f + 0.16f * sinf(lx * 16.0f + ly * 7.0f);
                g = 0.46f + 0.14f * cosf(ly * 13.0f + lx * 5.0f);
                b = 0.34f + 0.12f * sinf((lx + ly) * 11.0f);
                const bool lamp = (((lx > 0.05f && lx < 0.18f) ||
                                    (lx > 0.82f && lx < 0.95f)) &&
                                   ly > 0.30f && ly < 0.68f);
                const bool roof_glint = (lx > 0.28f && lx < 0.72f &&
                                         ly > 0.10f && ly < 0.18f);
                if (lamp || roof_glint) {
                    r = 4.0f;
                    g = 3.6f;
                    b = 2.8f;
                }
                d = 0.88f;
                mvx = -HDR15_BOX_DX / (float)w;
                mvy = -HDR15_BOX_DY / (float)h;
            } else {
                const float bx = fx - t * HDR15_PAN_X;
                const float by = fy - t * HDR15_PAN_Y;
                const float wave = 0.5f + 0.5f * sinf(bx * 0.028f) * cosf(by * 0.031f);
                r = 0.18f + 0.22f * wave;
                g = 0.20f + 0.24f * (0.5f + 0.5f * sinf(by * 0.017f));
                b = 0.22f + 0.25f * wave;
                // Bright HDR headlight / specular bands carried by the road.
                const float d1 = fabsf(by - 0.10f * bx - 310.0f);
                const float d2 = fabsf(by + 0.06f * bx - 1060.0f);
                const float band = fminf(d1, d2);
                const float a = 1.0f - hdr15_smoothstep(26.0f, 48.0f, band);
                if (a > 0.0f) {
                    r = r + (4.0f - r) * a;
                    g = g + (3.6f - g) * a;
                    b = b + (2.8f - b) * a;
                }
                d = 0.15f;
                mvx = -HDR15_PAN_X / (float)w;
                mvy = -HDR15_PAN_Y / (float)h;
            }
            rgba16[idx * 4 + 0] = hdr15_f32_to_f16(r);
            rgba16[idx * 4 + 1] = hdr15_f32_to_f16(g);
            rgba16[idx * 4 + 2] = hdr15_f32_to_f16(b);
            rgba16[idx * 4 + 3] = hdr15_f32_to_f16(1.0f);
            if (depth) depth[idx] = d;
            if (mv_rg) {
                mv_rg[idx * 2 + 0] = mvx;
                mv_rg[idx * 2 + 1] = mvy;
            }
        }
    }
}

static double compute_hdr15_tonemap_psnr(
    const uint16_t *out,
    const uint16_t *gt,
    uint32_t w,
    uint32_t h,
    uint32_t margin,
    double *out_peak_linear,
    uint64_t *out_bright_px
) {
    double mse = 0.0;
    size_t count = 0;
    double peak = 0.0;
    uint64_t bright = 0;
    for (uint32_t y = margin; y < h - margin; ++y) {
        for (uint32_t x = margin; x < w - margin; ++x) {
            const size_t idx = ((size_t)y * w + x) * 4;
            double a[3], b[3];
            for (int c = 0; c < 3; ++c) {
                a[c] = (double)hdr15_f16_to_f32(out[idx + (size_t)c]);
                b[c] = (double)hdr15_f16_to_f32(gt[idx + (size_t)c]);
            }
            const double px = fmax(a[0], fmax(a[1], a[2]));
            if (px > peak) peak = px;
            if (px > 3.5) bright++;
            for (int c = 0; c < 3; ++c) {
                const double va = 255.0 * a[c] / (1.0 + fmax(a[c], 0.0));
                const double vb = 255.0 * b[c] / (1.0 + fmax(b[c], 0.0));
                const double d = va - vb;
                mse += d * d;
                count++;
            }
        }
    }
    if (out_peak_linear) *out_peak_linear = peak;
    if (out_bright_px) *out_bright_px = bright;
    if (count == 0) return 0.0;
    mse /= (double)count;
    if (mse < 1e-9) return 99.0;
    return 10.0 * log10((255.0 * 255.0) / mse);
}

static double mean_luma_rect(
    const uint8_t *img,
    uint32_t w,
    uint32_t x0,
    uint32_t x1,
    uint32_t y0,
    uint32_t y1
) {
    double sum = 0.0;
    size_t count = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const uint8_t *p = img + ((size_t)y * w + x) * 4;
            sum += 0.299 * (double)p[0] + 0.587 * (double)p[1] + 0.114 * (double)p[2];
            count++;
        }
    }
    return (count > 0) ? (sum / (double)count) : 0.0;
}

static double compute_psnr_mask(
    const uint8_t *a,
    const uint8_t *b,
    uint32_t w,
    uint32_t h,
    const uint8_t *mask
) {
    double mse = 0.0;
    size_t count = 0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            if (!mask[(size_t)y * w + x]) continue;
            size_t idx = ((size_t)y * w + x) * 4;
            for (int c = 0; c < 3; ++c) {
                double d = (double)a[idx + c] - (double)b[idx + c];
                mse += d * d;
                count++;
            }
        }
    }
    if (count == 0) return 0.0;
    mse /= (double)count;
    if (mse < 1e-9) return 99.0;
    return 10.0 * log10((255.0 * 255.0) / mse);
}

static inline double luma_at(const uint8_t *p);

static void compute_psnr_rect(
    const uint8_t *a,
    const uint8_t *b,
    uint32_t w,
    uint32_t x0,
    uint32_t x1,
    uint32_t y0,
    uint32_t y1,
    double *out_psnr,
    double *out_mean_diff
) {
    double mse = 0.0;
    double sum_diff = 0.0;
    size_t count = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            for (int c = 0; c < 3; ++c) {
                double d = (double)a[idx + c] - (double)b[idx + c];
                mse += d * d;
                count++;
            }
            sum_diff += luma_at(a + idx) - luma_at(b + idx);
        }
    }
    double n = (double)((x1 - x0) * (y1 - y0));
    double m = (count > 0) ? (mse / (double)count) : 0.0;
    *out_psnr = (m < 1e-9) ? 99.0 : 10.0 * log10((255.0 * 255.0) / m);
    *out_mean_diff = (n > 0.0) ? (sum_diff / n) : 0.0;
}

static double red_car_centroid_x(
    const uint8_t *out,
    uint32_t w,
    uint32_t y0,
    uint32_t y1
) {
    double sum_x = 0.0;
    uint64_t count = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            int r = out[idx + 0];
            int g = out[idx + 1];
            int b = out[idx + 2];
            bool red_or_lamp = (r > 150 && (r > g + 30 ||
                                            (g > 170 && b > 170) ||
                                            (r > 200 && g > 150 && b < 180)));
            if (!red_or_lamp) continue;
            sum_x += (double)x + 0.5;
            count++;
        }
    }
    return (count > 0) ? (sum_x / (double)count) : -1.0;
}

static double compute_psnr(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h);

typedef void (*MfgSceneFn)(uint8_t *, float *, float *, uint32_t, uint32_t, float);

typedef struct MfgBenchResult {
    double gpu_ms;
    double avg_psnr;
    double min_psnr;
    bool ok;
} MfgBenchResult;

// Warm up once, time 3 bursts, then score every generated frame against the
// analytically rendered ground truth at its exact t.
static MfgBenchResult mfg_bench_burst(
    MetalMfgContext *ctx,
    id<MTLCommandQueue> queue,
    const MetalMfgFrameInputs *inputs,
    uint32_t M,
    MfgSceneFn gt_fn,
    uint32_t w,
    uint32_t h,
    void *const *out_ptrs,
    uint8_t *out_cpu,
    uint8_t *gt_cpu
) {
    MfgBenchResult r = {0};
    uint32_t gen = M - 1;
    id<MTLCommandBuffer> warm = [queue commandBuffer];
    if (!metal_mfg_encode_burst(ctx, (__bridge void *)warm, inputs, out_ptrs, gen)) return r;
    [warm commit];
    [warm waitUntilCompleted];

    r.gpu_ms = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!metal_mfg_encode_burst(ctx, (__bridge void *)cb, inputs, out_ptrs, gen)) return r;
        [cb commit];
        [cb waitUntilCompleted];
        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (ms < r.gpu_ms) r.gpu_ms = ms;
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    r.min_psnr = 999.0;
    for (uint32_t i = 0; i < gen; ++i) {
        float t = (float)(i + 1) / (float)M;
        gt_fn(gt_cpu, NULL, NULL, w, h, t);
        id<MTLTexture> out_tex = (__bridge id<MTLTexture>)out_ptrs[i];
        [out_tex getBytes:out_cpu bytesPerRow:w * 4 fromRegion:region mipmapLevel:0];
        double psnr = compute_psnr(out_cpu, gt_cpu, w, h);
        r.avg_psnr += psnr;
        if (psnr < r.min_psnr) r.min_psnr = psnr;
    }
    r.avg_psnr /= (double)gen;
    r.ok = true;
    return r;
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

static double compute_psnr_margin(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h, uint32_t margin) {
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

// Structural similarity on luma (8x8 non-overlapping windows over interior).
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
                    la[k] = va; lb[k] = vb; k++;
                    ma += va; mb += vb;
                }
            }
            ma /= 64.0; mb /= 64.0;
            double va = 0.0, vb = 0.0, cov = 0.0;
            for (int i = 0; i < 64; ++i) {
                double da = la[i] - ma;
                double db = lb[i] - mb;
                va += da * da;
                vb += db * db;
                cov += da * db;
            }
            va /= 64.0; vb /= 64.0; cov /= 64.0;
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
        printf("metal-mfg %s | GPU: %s\n", METAL_MFG_VERSION_STRING, device.name.UTF8String);

        const uint32_t W = 1920, H = 1080;
        id<MTLCommandQueue> queue = [device newCommandQueue];

        uint8_t *prev_cpu = malloc((size_t)W * H * 4);
        uint8_t *curr_cpu = malloc((size_t)W * H * 4);
        uint8_t *gt_cpu = malloc((size_t)W * H * 4);
        uint8_t *out_cpu = malloc((size_t)W * H * 4);
        float *depth_cpu = malloc((size_t)W * H * sizeof(float));
        float *mv_cpu = malloc((size_t)W * H * 2 * sizeof(float));
        double compute_x4_psnr[3] = {0};
        double compute_x4_ssim[3] = {0};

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

        const bool shared_gpu = env_flag_enabled("MFG_SHARED_GPU");
        const double x6_gpu_limit_ms = shared_gpu ? 1.8 : 0.8;
        if (shared_gpu) {
            printf("  MFG_SHARED_GPU=1: relaxing x6 burst guard from 0.8 ms to %.1f ms\n",
                   x6_gpu_limit_ms);
        }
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

            // Warmup burst, then take the best of 5 timed bursts (steady-state GPU ms).
            id<MTLCommandBuffer> wcb = [queue commandBuffer];
            if (!metal_mfg_encode_burst(ctx, (__bridge void *)wcb, &inputs, out_ptrs, gen_count)) {
                fprintf(stderr, "Burst encode failed for x%u\n", M);
                return 3;
            }
            [wcb commit];
            [wcb waitUntilCompleted];

            double gpu_ms = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(ctx, (__bridge void *)cb, &inputs, out_ptrs, gen_count)) {
                    fprintf(stderr, "Burst encode failed for x%u\n", M);
                    return 3;
                }
                [cb commit];
                [cb waitUntilCompleted];
                double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                if (ms < gpu_ms) gpu_ms = ms;
            }
            double min_psnr = 999.0;
            double avg_psnr = 0.0;
            double min_ssim = 1.0;
            double avg_ssim = 0.0;
            for (uint32_t i = 0; i < gen_count; ++i) {
                float t = (float)(i + 1) / (float)M;
                render_synthetic_frame(gt_cpu, NULL, NULL, W, H, t);
                [outs[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                double psnr = compute_psnr(out_cpu, gt_cpu, W, H);
                double ssim = compute_ssim(out_cpu, gt_cpu, W, H);
                avg_psnr += psnr;
                if (psnr < min_psnr) min_psnr = psnr;
                avg_ssim += ssim;
                if (ssim < min_ssim) min_ssim = ssim;
                if (M == 4) {
                    compute_x4_psnr[i] = psnr;
                    compute_x4_ssim[i] = ssim;
                }
            }
            avg_psnr /= (double)gen_count;
            avg_ssim /= (double)gen_count;
            printf("  x%u (%u gen frames @ 1080p): burst_gpu=%.3f ms (%.3f ms/gen-frame) | avg_PSNR=%.2f dB, min_PSNR=%.2f dB | avg_SSIM=%.4f, min_SSIM=%.4f\n",
                   M, gen_count, gpu_ms, gpu_ms / (double)gen_count, avg_psnr, min_psnr, avg_ssim, min_ssim);

            if (min_psnr < 34.0) {
                fprintf(stderr, "FAIL: PSNR too low for x%u (%.2f dB)\n", M, min_psnr);
                return 4;
            }
            if (M == 6 && gpu_ms >= x6_gpu_limit_ms) {
                fprintf(stderr, "FAIL: x6 burst too slow (%.3f ms >= %.1f ms%s)\n",
                        gpu_ms, x6_gpu_limit_ms, shared_gpu ? " [MFG_SHARED_GPU]" : "");
                return 24;
            }
            metal_mfg_destroy(ctx);
        }

        // ---- Optical-Flow Fallback test (motion_vectors == NULL, no depth) ----
        {
            MetalMfgFrameInputs flow_inputs = {
                .color_prev = (__bridge void *)tex_prev,
                .color_curr = (__bridge void *)tex_curr,
                .depth_curr = NULL,
                .motion_vectors = NULL,
            };
            const uint32_t flow_mults[] = {2, 4};
            for (size_t mi = 0; mi < 2; ++mi) {
                uint32_t M = flow_mults[mi];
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
                    fprintf(stderr, "Failed to create optical-flow context for x%u\n", M);
                    return 15;
                }
                uint32_t gen_count = M - 1;
                id<MTLTexture> outs[5];
                void *out_ptrs[5];
                for (uint32_t i = 0; i < gen_count; ++i) {
                    outs[i] = [device newTextureWithDescriptor:rgba_desc];
                    out_ptrs[i] = (__bridge void *)outs[i];
                }
                // Warmup to populate GPU caches/pipelines.
                id<MTLCommandBuffer> cw = [queue commandBuffer];
                if (!metal_mfg_encode_burst(ctx, (__bridge void *)cw, &flow_inputs, out_ptrs, gen_count)) {
                    fprintf(stderr, "Optical-flow burst encode failed for x%u\n", M);
                    return 16;
                }
                [cw commit];
                [cw waitUntilCompleted];

                double gpu_ms = 1e9;
                for (int rep = 0; rep < 5; ++rep) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    if (!metal_mfg_encode_burst(ctx, (__bridge void *)cb, &flow_inputs, out_ptrs, gen_count)) {
                        fprintf(stderr, "Optical-flow burst encode failed for x%u\n", M);
                        return 17;
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms < gpu_ms) gpu_ms = ms;
                }

                double min_psnr = 999.0, avg_psnr = 0.0, avg_ssim = 0.0;
                double avg_repeat_psnr = 0.0;
                for (uint32_t i = 0; i < gen_count; ++i) {
                    float t = (float)(i + 1) / (float)M;
                    render_synthetic_frame(gt_cpu, NULL, NULL, W, H, t);
                    [outs[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                    double psnr = compute_psnr(out_cpu, gt_cpu, W, H);
                    double ssim = compute_ssim(out_cpu, gt_cpu, W, H);
                    avg_psnr += psnr;
                    avg_ssim += ssim;
                    if (psnr < min_psnr) min_psnr = psnr;
                    // Naive frame-repeat baseline: nearest real frame (prev for t<0.5, curr otherwise).
                    double p_prev = compute_psnr(prev_cpu, gt_cpu, W, H);
                    double p_curr = compute_psnr(curr_cpu, gt_cpu, W, H);
                    avg_repeat_psnr += (t < 0.5f) ? p_prev : p_curr;
                }
                avg_psnr /= (double)gen_count;
                avg_ssim /= (double)gen_count;
                avg_repeat_psnr /= (double)gen_count;
                printf("  optical-flow fallback x%u (mv=NULL, depth=NULL @ 1080p): burst_gpu=%.3f ms | avg_PSNR=%.2f dB (repeat=%.2f dB), min_PSNR=%.2f dB | avg_SSIM=%.4f\n",
                       M, gpu_ms, avg_psnr, avg_repeat_psnr, min_psnr, avg_ssim);
                if (gpu_ms >= 1.5) {
                    fprintf(stderr, "FAIL: optical-flow x%u too slow (%.3f ms >= 1.5 ms)\n", M, gpu_ms);
                    return 18;
                }
                if (avg_psnr < avg_repeat_psnr + 2.0) {
                    fprintf(stderr, "FAIL: optical-flow x%u PSNR not clearly better than repeat (%.2f vs %.2f)\n",
                            M, avg_psnr, avg_repeat_psnr);
                    return 19;
                }
                metal_mfg_destroy(ctx);
            }
        }

        // ---- Hybrid MTLFX backend test (macOS 26+ / MetalFXFrameInterpolator) ----
        {
            if (@available(macOS 26.0, *)) {
                const uint32_t hybrid_mults[] = {2, 4};
                for (size_t mi = 0; mi < 2; ++mi) {
                    uint32_t M = hybrid_mults[mi];
                    MetalMfgConfig cfg = {
                        .width = W,
                        .height = H,
                        .multiplier = M,
                        .backend = METAL_MFG_BACKEND_HYBRID_MTLFX,
                        .mv_scale_x = 1.0f,
                        .mv_scale_y = 1.0f,
                        .reversed_z = true,
                    };
                    MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &cfg);
                    if (!ctx) {
                        fprintf(stderr, "Failed to create hybrid context for x%u\n", M);
                        return 20;
                    }
                    uint32_t gen_count = M - 1;
                    id<MTLTexture> outs[5];
                    void *out_ptrs[5];
                    for (uint32_t i = 0; i < gen_count; ++i) {
                        outs[i] = [device newTextureWithDescriptor:rgba_desc];
                        out_ptrs[i] = (__bridge void *)outs[i];
                    }
                    id<MTLCommandBuffer> cw = [queue commandBuffer];
                    if (!metal_mfg_encode_burst(ctx, (__bridge void *)cw, &inputs, out_ptrs, gen_count)) {
                        fprintf(stderr, "Hybrid burst encode failed for x%u\n", M);
                        return 21;
                    }
                    [cw commit];
                    [cw waitUntilCompleted];
                    MetalMfgStats hstats;
                    metal_mfg_get_stats(ctx, &hstats);
                    if (hstats.active_backend != METAL_MFG_BACKEND_HYBRID_MTLFX) {
                        printf("  hybrid MTLFX x%u: unavailable on this device/format — skipped gracefully (active_backend=COMPUTE_WARP)\n", M);
                        metal_mfg_destroy(ctx);
                        continue;
                    }
                    double gpu_ms = 1e9;
                    for (int rep = 0; rep < 3; ++rep) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        if (!metal_mfg_encode_burst(ctx, (__bridge void *)cb, &inputs, out_ptrs, gen_count)) {
                            fprintf(stderr, "Hybrid timed burst encode failed for x%u\n", M);
                            return 22;
                        }
                        [cb commit];
                        [cb waitUntilCompleted];
                        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                        if (ms < gpu_ms) gpu_ms = ms;
                    }
                    double avg_psnr = 0.0, min_psnr = 999.0, avg_ssim = 0.0;
                    double frame_psnr[5] = {0}, frame_ssim[5] = {0};
                    for (uint32_t i = 0; i < gen_count; ++i) {
                        float t = (float)(i + 1) / (float)M;
                        render_synthetic_frame(gt_cpu, NULL, NULL, W, H, t);
                        [outs[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                        double psnr = compute_psnr(out_cpu, gt_cpu, W, H);
                        double ssim = compute_ssim(out_cpu, gt_cpu, W, H);
                        frame_psnr[i] = psnr;
                        frame_ssim[i] = ssim;
                        avg_psnr += psnr;
                        avg_ssim += ssim;
                        if (psnr < min_psnr) min_psnr = psnr;
                    }
                    avg_psnr /= (double)gen_count;
                    avg_ssim /= (double)gen_count;
                    printf("  hybrid MTLFX x%u (%u gen frames @ 1080p): burst_gpu=%.3f ms | avg_PSNR=%.2f dB, min_PSNR=%.2f dB | avg_SSIM=%.4f | active_backend=HYBRID_MTLFX\n",
                           M, gen_count, gpu_ms, avg_psnr, min_psnr, avg_ssim);
                    if (M == 4) {
                        double early_psnr = 0.5 * (frame_psnr[0] + frame_psnr[2]);
                        double base_psnr = 0.5 * (compute_x4_psnr[0] + compute_x4_psnr[2]);
                        double early_ssim = 0.5 * (frame_ssim[0] + frame_ssim[2]);
                        double base_ssim = 0.5 * (compute_x4_ssim[0] + compute_x4_ssim[2]);
                        printf("    hybrid x4 per-frame: t=0.25 PSNR=%.2f SSIM=%.4f | t=0.50 PSNR=%.2f SSIM=%.4f | t=0.75 PSNR=%.2f SSIM=%.4f\n",
                               frame_psnr[0], frame_ssim[0], frame_psnr[1], frame_ssim[1],
                               frame_psnr[2], frame_ssim[2]);
                        // v0.5 full-displacement hybrid x4 reference (measured on M4 Max):
                        // t=0.25 38.30 dB / 0.99674, t=0.75 38.91 dB / 0.99602, avg 38.60 dB / 0.99638.
                        printf("    hybrid x4 hierarchical t=0.25/0.75 vs full-displacement (same shader): avg_PSNR %.2f -> %.2f dB (%+.2f), avg_SSIM %.4f -> %.4f (%+.4f)\n",
                               base_psnr, early_psnr, early_psnr - base_psnr,
                               base_ssim, early_ssim, early_ssim - base_ssim);
                        printf("    hybrid x4 hierarchical t=0.25/0.75 vs v0.5 full-displacement: avg_PSNR 38.60 -> %.2f dB | min_PSNR 38.30 -> %.2f dB | avg_SSIM 0.9964 -> %.4f\n",
                               early_psnr,
                               fmin(frame_psnr[0], frame_psnr[2]), early_ssim);
                        // v0.8 uses 5-tap Catmull-Rom bicubic on high-consistency
                        // interior samples of color_curr; keep the v0.5 PSNR floor
                        // (38.30 dB) and SSIM floor (0.9950) regression guard.
                        if (!(early_psnr > base_psnr) ||
                            !(fmin(frame_psnr[0], frame_psnr[2]) > 38.30) ||
                            !(early_ssim > 0.9950)) {
                            fprintf(stderr,
                                    "FAIL: hierarchical x4 did not improve t=0.25/0.75 (PSNR %.2f vs %.2f, min %.2f, SSIM %.4f)\n",
                                    early_psnr, base_psnr,
                                    fmin(frame_psnr[0], frame_psnr[2]), early_ssim);
                            return 45;
                        }
                    }
                    if (M == 4 && avg_psnr < 43.5) {
                        fprintf(stderr, "FAIL: hybrid MTLFX x4 avg_PSNR too low (%.2f dB < 43.5 dB)\n",
                                avg_psnr);
                        return 106;
                    }
                    if (min_psnr < 30.0) {
                        fprintf(stderr, "FAIL: hybrid MTLFX x%u PSNR too low (%.2f dB)\n", M, min_psnr);
                        return 23;
                    }
                    metal_mfg_destroy(ctx);
                }
            } else {
                printf("  hybrid MTLFX: skipped (requires macOS 26+)\n");
            }
        }

        // ---- MV convention auto-calibration (inverted sign + pixel units) ----
        {
            // The engine feeds (+dx, -dy) in *pixels*, while the truth used by
            // render_synthetic_frame is (-dx/W, -dy/H) in normalized UV. An
            // uncalibrated context interprets those numbers as UV deltas and warps
            // to the wrong hemisphere.
            float *mv_bad_cpu = malloc((size_t)W * H * 2 * sizeof(float));
            for (size_t i = 0; i < (size_t)W * H; ++i) {
                mv_bad_cpu[i * 2 + 0] = -mv_cpu[i * 2 + 0] * (float)W;
                mv_bad_cpu[i * 2 + 1] = mv_cpu[i * 2 + 1] * (float)H;
            }
            id<MTLTexture> tex_mv_bad = [device newTextureWithDescriptor:mv_desc];
            [tex_mv_bad replaceRegion:region
                          mipmapLevel:0
                            withBytes:mv_bad_cpu
                          bytesPerRow:W * 2 * sizeof(float)];

            MetalMfgFrameInputs bad_inputs = {
                .color_prev = (__bridge void *)tex_prev,
                .color_curr = (__bridge void *)tex_curr,
                .depth_curr = (__bridge void *)tex_depth,
                .motion_vectors = (__bridge void *)tex_mv_bad,
            };

            MetalMfgConfig ccfg = {
                .width = W,
                .height = H,
                .multiplier = 4,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
                .auto_calibrate_mv = false,
            };

            id<MTLTexture> couts[5];
            void *cout_ptrs[5];
            for (uint32_t i = 0; i < 5; ++i) {
                couts[i] = [device newTextureWithDescriptor:rgba_desc];
                cout_ptrs[i] = (__bridge void *)couts[i];
            }

            MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &ccfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: calibration context create failed\n");
                return 25;
            }
            MfgBenchResult uncal = mfg_bench_burst(ctx, queue, &bad_inputs, 4,
                                                   render_synthetic_frame, W, H,
                                                   cout_ptrs, out_cpu, gt_cpu);
            metal_mfg_destroy(ctx);
            if (!uncal.ok || uncal.avg_psnr > 30.0) {
                fprintf(stderr, "FAIL: uncalibrated MVs should be clearly broken (avg_PSNR=%.2f)\n",
                        uncal.avg_psnr);
                return 26;
            }

            // Explicit calibration must recover the exact sign and unit.
            ctx = metal_mfg_create((__bridge void *)device, &ccfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: calibration context create failed\n");
                return 27;
            }
            float sx = 0.0f, sy = 0.0f;
            if (!metal_mfg_calibrate_mv(ctx, (__bridge void *)queue, &bad_inputs, &sx, &sy)) {
                fprintf(stderr, "FAIL: metal_mfg_calibrate_mv returned false\n");
                return 28;
            }
            const float expect_sx = -1.0f / (float)W;
            const float expect_sy = 1.0f / (float)H;
            if (fabsf(sx - expect_sx) > 1e-12f || fabsf(sy - expect_sy) > 1e-12f) {
                fprintf(stderr,
                        "FAIL: MV calibration mismatch: got (%.9g, %.9g) expected (%.9g, %.9g)\n",
                        (double)sx, (double)sy, (double)expect_sx, (double)expect_sy);
                return 29;
            }
            MetalMfgStats cstats;
            metal_mfg_get_stats(ctx, &cstats);
            if (!cstats.mv_calibrated || cstats.mv_calibration_probes != 1 ||
                cstats.mv_scale_x != sx || cstats.mv_scale_y != sy) {
                fprintf(stderr, "FAIL: calibration stats inconsistent\n");
                return 30;
            }
            // The winning candidate must be strictly better than every other one.
            float err_best = cstats.mv_calib_error[6];
            float err_second = 1e30f;
            for (int k = 0; k < 8; ++k) {
                if (k == 6) continue;
                if (cstats.mv_calib_error[k] < err_second) err_second = cstats.mv_calib_error[k];
            }
            if (!(err_second > err_best * 1.5f)) {
                fprintf(stderr, "FAIL: probe did not discriminate (best=%.5f second=%.5f)\n",
                        (double)err_best, (double)err_second);
                return 43;
            }
            MfgBenchResult cal = mfg_bench_burst(ctx, queue, &bad_inputs, 4,
                                                 render_synthetic_frame, W, H,
                                                 cout_ptrs, out_cpu, gt_cpu);
            metal_mfg_destroy(ctx);
            if (!cal.ok || cal.avg_psnr < 36.0) {
                fprintf(stderr, "FAIL: calibrated x4 PSNR too low (%.2f dB < 36 dB)\n", cal.avg_psnr);
                return 31;
            }
            if (cal.avg_psnr < uncal.avg_psnr + 15.0) {
                fprintf(stderr, "FAIL: calibration did not recover quality (%.2f vs %.2f dB)\n",
                        cal.avg_psnr, uncal.avg_psnr);
                return 32;
            }
            printf("  mv auto-calib: uncalibrated x4 avg_PSNR=%.2f dB -> locked sx=%.9g sy=%.9g "
                   "(probe %.3f ms, err best=%.5f vs next=%.5f) -> calibrated x4 avg_PSNR=%.2f dB, min=%.2f dB\n",
                   uncal.avg_psnr, (double)sx, (double)sy, cstats.last_calibration_ms,
                   (double)err_best, (double)err_second, cal.avg_psnr, cal.min_psnr);

            // auto_calibrate_mv: probe once on the first encode, no explicit call.
            MetalMfgConfig acfg = ccfg;
            acfg.auto_calibrate_mv = true;
            ctx = metal_mfg_create((__bridge void *)device, &acfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: auto-calibration context create failed\n");
                return 33;
            }
            MfgBenchResult autocal = mfg_bench_burst(ctx, queue, &bad_inputs, 4,
                                                     render_synthetic_frame, W, H,
                                                     cout_ptrs, out_cpu, gt_cpu);
            metal_mfg_get_stats(ctx, &cstats);
            metal_mfg_destroy(ctx);
            if (!cstats.mv_calibrated || cstats.mv_calibration_probes != 1 ||
                cstats.mv_scale_x != expect_sx || cstats.mv_scale_y != expect_sy) {
                fprintf(stderr, "FAIL: auto_calibrate_mv did not lock the convention on first encode\n");
                return 34;
            }
            if (!autocal.ok || autocal.avg_psnr < 36.0) {
                fprintf(stderr, "FAIL: auto-calibrated x4 PSNR too low (%.2f dB)\n", autocal.avg_psnr);
                return 35;
            }
            printf("  mv auto-calib (auto_calibrate_mv=1, first encode): x4 avg_PSNR=%.2f dB, "
                   "locked sx=%.9g sy=%.9g, probes=%u\n",
                   autocal.avg_psnr, (double)cstats.mv_scale_x, (double)cstats.mv_scale_y,
                   cstats.mv_calibration_probes);

            // ---- Static-frame auto-calibration guard ----
            {
                float *mv_zero_cpu = calloc((size_t)W * H * 2, sizeof(float));
                id<MTLTexture> tex_mv_zero = [device newTextureWithDescriptor:mv_desc];
                [tex_mv_zero replaceRegion:region
                               mipmapLevel:0
                                 withBytes:mv_zero_cpu
                               bytesPerRow:W * 2 * sizeof(float)];
                MetalMfgFrameInputs static_inputs = {
                    .color_prev = (__bridge void *)tex_prev,
                    .color_curr = (__bridge void *)tex_prev,
                    .depth_curr = (__bridge void *)tex_depth,
                    .motion_vectors = (__bridge void *)tex_mv_zero,
                };

                MetalMfgConfig gcfg = ccfg;
                gcfg.auto_calibrate_mv = true;
                ctx = metal_mfg_create((__bridge void *)device, &gcfg);
                if (!ctx) {
                    fprintf(stderr, "FAIL: static-guard context create failed\n");
                    return 44;
                }
                // Frame 1: identical static frame, zero MVs -> all candidates tie.
                id<MTLCommandBuffer> scb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(ctx, (__bridge void *)scb, &static_inputs, cout_ptrs, 3)) {
                    fprintf(stderr, "FAIL: static-guard static burst encode failed\n");
                    return 46;
                }
                [scb commit];
                [scb waitUntilCompleted];
                metal_mfg_get_stats(ctx, &cstats);
                if (cstats.mv_calibrated || cstats.mv_scale_x != 1.0f || cstats.mv_scale_y != 1.0f) {
                    fprintf(stderr,
                            "FAIL: static frame locked a bogus MV scale (calibrated=%d sx=%.9g sy=%.9g)\n",
                            (int)cstats.mv_calibrated, (double)cstats.mv_scale_x, (double)cstats.mv_scale_y);
                    return 47;
                }
                uint32_t probes_static = cstats.mv_calibration_probes;
                // Frame 2: real motion with inverted/pixel MVs -> must retry and lock.
                id<MTLCommandBuffer> mcb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(ctx, (__bridge void *)mcb, &bad_inputs, cout_ptrs, 3)) {
                    fprintf(stderr, "FAIL: static-guard moving burst encode failed\n");
                    return 48;
                }
                [mcb commit];
                [mcb waitUntilCompleted];
                metal_mfg_get_stats(ctx, &cstats);
                metal_mfg_destroy(ctx);
                if (!cstats.mv_calibrated ||
                    cstats.mv_scale_x != expect_sx || cstats.mv_scale_y != expect_sy ||
                    cstats.mv_calibration_probes != probes_static + 1u) {
                    fprintf(stderr,
                            "FAIL: auto-calib did not retry after static frame (calibrated=%d sx=%.9g sy=%.9g probes=%u)\n",
                            (int)cstats.mv_calibrated, (double)cstats.mv_scale_x,
                            (double)cstats.mv_scale_y, cstats.mv_calibration_probes);
                    return 49;
                }
                printf("  static-frame auto-calib guard: static frame left mv_calibrated=false "
                       "(no bogus scale), retry locked sx=%.9g sy=%.9g (probes=%u)\n",
                       (double)cstats.mv_scale_x, (double)cstats.mv_scale_y,
                       cstats.mv_calibration_probes);

                // Explicit calibration on the same static frame also refuses to lock.
                MetalMfgConfig ecfg = ccfg;
                ecfg.auto_calibrate_mv = false;
                ctx = metal_mfg_create((__bridge void *)device, &ecfg);
                if (!ctx) {
                    fprintf(stderr, "FAIL: explicit static-guard context create failed\n");
                    return 50;
                }
                float zsx = 123.0f, zsy = 456.0f;
                if (metal_mfg_calibrate_mv(ctx, (__bridge void *)queue, &static_inputs, &zsx, &zsy)) {
                    fprintf(stderr, "FAIL: explicit calibrate locked on a static frame\n");
                    return 51;
                }
                metal_mfg_get_stats(ctx, &cstats);
                if (cstats.mv_calibrated) {
                    fprintf(stderr, "FAIL: explicit static probe set mv_calibrated\n");
                    return 52;
                }
                if (!metal_mfg_calibrate_mv(ctx, (__bridge void *)queue, &bad_inputs, &zsx, &zsy) ||
                    zsx != expect_sx || zsy != expect_sy) {
                    fprintf(stderr, "FAIL: explicit retry after static frame failed\n");
                    return 53;
                }
                metal_mfg_destroy(ctx);
                free(mv_zero_cpu);
            }
            free(mv_bad_cpu);
        }

        // ---- Fast-silhouette anti-ghosting (60 px/frame, high contrast) ----
        {
            uint8_t *s_prev = malloc((size_t)W * H * 4);
            uint8_t *s_curr = malloc((size_t)W * H * 4);
            uint8_t *s_gt = malloc((size_t)W * H * 4);
            uint8_t *s_out = malloc((size_t)W * H * 4);
            float *s_depth = malloc((size_t)W * H * sizeof(float));
            float *s_mv = malloc((size_t)W * H * 2 * sizeof(float));
            render_silhouette_scene(s_prev, NULL, NULL, W, H, 0.0f);
            render_silhouette_scene(s_curr, s_depth, s_mv, W, H, 1.0f);

            id<MTLTexture> s_tex_prev = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> s_tex_curr = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> s_tex_depth = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> s_tex_mv = [device newTextureWithDescriptor:mv_desc];
            [s_tex_prev replaceRegion:region mipmapLevel:0 withBytes:s_prev bytesPerRow:W * 4];
            [s_tex_curr replaceRegion:region mipmapLevel:0 withBytes:s_curr bytesPerRow:W * 4];
            [s_tex_depth replaceRegion:region mipmapLevel:0 withBytes:s_depth bytesPerRow:W * sizeof(float)];
            [s_tex_mv replaceRegion:region mipmapLevel:0 withBytes:s_mv bytesPerRow:W * 2 * sizeof(float)];

            MetalMfgFrameInputs s_inputs = {
                .color_prev = (__bridge void *)s_tex_prev,
                .color_curr = (__bridge void *)s_tex_curr,
                .depth_curr = (__bridge void *)s_tex_depth,
                .motion_vectors = (__bridge void *)s_tex_mv,
            };
            MetalMfgConfig scfg = {
                .width = W,
                .height = H,
                .multiplier = 4,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
            };
            MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &scfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: anti-ghosting context create failed\n");
                return 36;
            }
            id<MTLTexture> souts[5];
            void *sout_ptrs[5];
            for (uint32_t i = 0; i < 5; ++i) {
                souts[i] = [device newTextureWithDescriptor:rgba_desc];
                sout_ptrs[i] = (__bridge void *)souts[i];
            }
            MfgBenchResult sr = mfg_bench_burst(ctx, queue, &s_inputs, 4,
                                                render_silhouette_scene, W, H,
                                                sout_ptrs, s_out, s_gt);
            if (!sr.ok) {
                fprintf(stderr, "FAIL: anti-ghosting burst encode failed\n");
                return 37;
            }

            // Disocclusion mask is derived from the data itself: pixels where the
            // ground truth equals the *current* frame but the previous frame shows the
            // occluder (distance > 48 of 255 per channel). That is the vacated strip.
            uint64_t ghost_strict = 0;
            uint64_t ghost_naive = 0;
            uint64_t mask_count = 0;
            uint64_t mask_late = 0;
            uint64_t mask_late_mismatch = 0;
            double mse_strict = 0.0;
            double mse_strict_late = 0.0;
            double mse_naive_late = 0.0;
            const double ghost_dist2 = 24.0 * 24.0;
            for (uint32_t i = 0; i < 3; ++i) {
                float t = (float)(i + 1) / 4.0f;
                render_silhouette_scene(s_gt, NULL, NULL, W, H, t);
                [souts[i] getBytes:s_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                const uint32_t scan_x0 = (uint32_t)(SIL_X0 - 16.0f);
                const uint32_t scan_x1 = (uint32_t)(SIL_X0 + SIL_BW + SIL_DX + 16.0f);
                const uint32_t scan_y0 = (uint32_t)(SIL_Y0 - 16.0f);
                const uint32_t scan_y1 = (uint32_t)(SIL_Y0 + SIL_BH + 16.0f);
                for (uint32_t y = scan_y0; y < scan_y1; ++y) {
                    for (uint32_t x = scan_x0; x < scan_x1; ++x) {
                        size_t idx = ((size_t)y * W + x) * 4;
                        double dgt[3], dprev[3];
                        double d_gt_curr = 0.0, d_gt_prev = 0.0;
                        for (int c = 0; c < 3; ++c) {
                            dgt[c] = (double)s_gt[idx + c];
                            dprev[c] = (double)s_prev[idx + c];
                            d_gt_curr += ((double)s_gt[idx + c] - (double)s_curr[idx + c]) *
                                         ((double)s_gt[idx + c] - (double)s_curr[idx + c]);
                            d_gt_prev += (dgt[c] - dprev[c]) * (dgt[c] - dprev[c]);
                        }
                        if (!(d_gt_curr < 16.0 && d_gt_prev > 48.0 * 48.0)) continue;
                        mask_count++;
                        double se_strict = 0.0, se_naive = 0.0;
                        double d_out_prev = 0.0;
                        for (int c = 0; c < 3; ++c) {
                            double out = (double)s_out[idx + c];
                            double naive = 0.5 * ((double)s_prev[idx + c] + (double)s_curr[idx + c]);
                            double e_strict = out - dgt[c];
                            double e_naive = naive - dgt[c];
                            se_strict += e_strict * e_strict;
                            se_naive += e_naive * e_naive;
                            d_out_prev += (out - dprev[c]) * (out - dprev[c]);
                        }
                        mse_strict += se_strict;
                        if (t >= 0.5f) {
                            mask_late++;
                            mse_strict_late += se_strict;
                            mse_naive_late += se_naive;
                            // A non-zero count means a blended (ghosted) sample slipped
                            // through; the assertion below requires exactly zero.
                            if (se_strict > 0.25) mask_late_mismatch++;
                        }
                        if (se_strict > ghost_dist2 && d_out_prev > ghost_dist2) ghost_strict++;
                        if (se_naive > ghost_dist2 && d_out_prev > ghost_dist2) ghost_naive++;
                    }
                }
            }
            metal_mfg_destroy(ctx);
            if (mask_count < 500 || mask_late < 500) {
                fprintf(stderr, "FAIL: disocclusion mask too small (%llu / %llu px)\n",
                        (unsigned long long)mask_count, (unsigned long long)mask_late);
                return 38;
            }
            const double mse_floor = 1e-6;
            double denom = (double)mask_late * 3.0;
            double mse_strict_masked = mse_strict_late / denom;
            double mse_naive_masked = mse_naive_late / denom;
            double psnr_strict = 10.0 * log10((255.0 * 255.0) / fmax(mse_strict_masked, mse_floor));
            double psnr_naive = 10.0 * log10((255.0 * 255.0) / fmax(mse_naive_masked, mse_floor));
            double mse_early = mse_strict / ((double)mask_count * 3.0);
            double psnr_early_strict = 10.0 * log10((255.0 * 255.0) / fmax(mse_early, mse_floor));
            printf("  anti-ghosting (60 px/frame, disocclusion mask=%llu px): "
                   "ghost_pixels=%llu (naive 50/50=%llu) | vacated-region PSNR(t>=0.5)=%.2f dB (MSE %.7f, %llu/%llu px differ; naive %.2f dB, MSE %.1f; t<0.5 hard=%.2f dB) | full avg_PSNR=%.2f dB\n",
                   (unsigned long long)mask_count,
                   (unsigned long long)ghost_strict,
                   (unsigned long long)ghost_naive,
                   psnr_strict, mse_strict_masked,
                   (unsigned long long)mask_late_mismatch, (unsigned long long)mask_late,
                   psnr_naive, mse_naive_masked,
                   psnr_early_strict, sr.avg_psnr);
            if (ghost_strict != 0) {
                fprintf(stderr, "FAIL: %llu double-vision ghost pixels in the vacated region\n",
                        (unsigned long long)ghost_strict);
                return 39;
            }
            if (ghost_naive < mask_count / 4) {
                fprintf(stderr, "FAIL: ghost metric is not sensitive (naive ghost=%llu)\n",
                        (unsigned long long)ghost_naive);
                return 40;
            }
            if (psnr_strict < psnr_naive + 6.0) {
                fprintf(stderr, "FAIL: disocclusion PSNR not clearly improved (%.2f vs %.2f dB)\n",
                        psnr_strict, psnr_naive);
                return 41;
            }
            if (sr.avg_psnr < 27.0) {
                fprintf(stderr, "FAIL: silhouette scene full-frame PSNR too low (%.2f dB)\n",
                        sr.avg_psnr);
                return 42;
            }

            free(s_prev);
            free(s_curr);
            free(s_gt);
            free(s_out);
            free(s_depth);
            free(s_mv);
        }

        // ---- Two-frame depth_prev orbiting-foreground test (t=0.25 & t=0.75) ----
        {
            uint8_t *o_prev = malloc((size_t)W * H * 4);
            uint8_t *o_curr = malloc((size_t)W * H * 4);
            uint8_t *o_gt = malloc((size_t)W * H * 4);
            uint8_t *o_out = malloc((size_t)W * H * 4);
            float *o_depth_prev = malloc((size_t)W * H * sizeof(float));
            float *o_depth_curr = malloc((size_t)W * H * sizeof(float));
            float *o_mv = malloc((size_t)W * H * 2 * sizeof(float));

            render_orbit_scene(o_prev, o_depth_prev, NULL, W, H, 0.0f);
            render_orbit_scene(o_curr, o_depth_curr, o_mv, W, H, 1.0f);

            id<MTLTexture> o_tex_prev = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> o_tex_curr = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> o_tex_depth_prev = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> o_tex_depth_curr = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> o_tex_mv = [device newTextureWithDescriptor:mv_desc];
            [o_tex_prev replaceRegion:region mipmapLevel:0 withBytes:o_prev bytesPerRow:W * 4];
            [o_tex_curr replaceRegion:region mipmapLevel:0 withBytes:o_curr bytesPerRow:W * 4];
            [o_tex_depth_prev replaceRegion:region mipmapLevel:0 withBytes:o_depth_prev bytesPerRow:W * sizeof(float)];
            [o_tex_depth_curr replaceRegion:region mipmapLevel:0 withBytes:o_depth_curr bytesPerRow:W * sizeof(float)];
            [o_tex_mv replaceRegion:region mipmapLevel:0 withBytes:o_mv bytesPerRow:W * 2 * sizeof(float)];

            MetalMfgFrameInputs o_inputs = {
                .color_prev = (__bridge void *)o_tex_prev,
                .color_curr = (__bridge void *)o_tex_curr,
                .depth_curr = (__bridge void *)o_tex_depth_curr,
                .motion_vectors = (__bridge void *)o_tex_mv,
                .depth_prev = (__bridge void *)o_tex_depth_prev,
            };
            MetalMfgConfig ocfg = {
                .width = W,
                .height = H,
                .multiplier = 4,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
            };
            MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &ocfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: orbit depth_prev context create failed\n");
                return 54;
            }
            id<MTLTexture> oouts[5];
            void *oout_ptrs[5];
            for (uint32_t i = 0; i < 3; ++i) {
                oouts[i] = [device newTextureWithDescriptor:rgba_desc];
                oout_ptrs[i] = (__bridge void *)oouts[i];
            }
            MfgBenchResult orr = mfg_bench_burst(ctx, queue, &o_inputs, 4,
                                                 render_orbit_scene, W, H,
                                                 oout_ptrs, o_out, o_gt);
            if (!orr.ok) {
                fprintf(stderr, "FAIL: orbit burst encode failed\n");
                return 55;
            }
            // v0.9: valid 30 px/frame orbit motion must not false-trigger the guard.
            usleep(1000);
            MetalMfgStats orbit_cut_stats;
            metal_mfg_get_stats(ctx, &orbit_cut_stats);
            if (orbit_cut_stats.scene_cuts_detected != 0u) {
                fprintf(stderr, "FAIL: scene-cut guard false-triggered on 30 px/frame orbit\n");
                return 95;
            }
            const uint32_t cs[2] = {0u, 2u}; // t = 0.25 and t = 0.75
            for (int k = 0; k < 2; ++k) {
                uint32_t i = cs[k];
                float t = (float)(i + 1) / 4.0f;
                render_orbit_scene(o_gt, NULL, NULL, W, H, t);
                [oouts[i] getBytes:o_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                uint64_t mask_px = 0, ghost_px = 0, naive_ghost_px = 0;
                double mse = 0.0;
                const double ghost_thresh = 24.0;
                for (uint32_t y = 120; y < 900; ++y) {
                    for (uint32_t x = 700; x < 1220; ++x) {
                        float fx = (float)x + 0.5f;
                        float fy = (float)y + 0.5f;
                        if (orbit_fg_mask(fx, fy, W)) continue;
                        // Exposed background: previous-frame correspondence lands on the
                        // stationary foreground occluder (depth_prev closer than bg).
                        float pxf = fx - t * ORBIT_BG_DX;
                        uint32_t pxi = (uint32_t)floorf(pxf);
                        if (pxi >= W) continue;
                        size_t pidx = (size_t)y * W + pxi;
                        if (!(o_depth_prev[pidx] > 0.5f)) continue;
                        mask_px++;
                        size_t idx = ((size_t)y * W + x) * 4;
                        size_t pidx4 = pidx * 4;
                        double max_diff = 0.0, se = 0.0, naive_max = 0.0;
                        for (int c = 0; c < 3; ++c) {
                            double d = (double)o_out[idx + c] - (double)o_gt[idx + c];
                            double ad = fabs(d);
                            if (ad > max_diff) max_diff = ad;
                            se += d * d;
                            // Naive motion-compensated blend samples prev at uv_prev,
                            // which lands on the stationary foreground occluder and
                            // leaks it into the newly exposed background.
                            double naive = 0.5 * ((double)o_prev[pidx4 + c] + (double)o_curr[idx + c]);
                            double nd = fabs(naive - (double)o_gt[idx + c]);
                            if (nd > naive_max) naive_max = nd;
                        }
                        mse += se;
                        if (max_diff > ghost_thresh) ghost_px++;
                        if (naive_max > ghost_thresh) naive_ghost_px++;
                    }
                }
                double masked_psnr = 10.0 * log10((255.0 * 255.0) /
                                                  fmax(mse / ((double)mask_px * 3.0), 1e-6));
                double frame_psnr = compute_psnr(o_out, o_gt, W, H);
                double frame_ssim = compute_ssim(o_out, o_gt, W, H);
                printf("  orbit depth_prev (30 px/frame bg, stationary fg) t=%.2f: "
                       "exposed_mask=%llu px | ghost_pixels=%llu (naive=%llu) | masked_PSNR=%.2f dB | full_PSNR=%.2f dB, SSIM=%.4f\n",
                       (double)t, (unsigned long long)mask_px,
                       (unsigned long long)ghost_px,
                       (unsigned long long)naive_ghost_px,
                       masked_psnr, frame_psnr, frame_ssim);
                if (mask_px < 500) {
                    fprintf(stderr, "FAIL: orbit exposed mask too small at t=%.2f (%llu px)\n",
                            (double)t, (unsigned long long)mask_px);
                    return 56;
                }
                if (ghost_px != 0) {
                    fprintf(stderr, "FAIL: %llu ghost pixels at t=%.2f in exposed orbit region\n",
                            (unsigned long long)ghost_px, (double)t);
                    return 57;
                }
                if (naive_ghost_px < mask_px / 4) {
                    fprintf(stderr, "FAIL: orbit ghost metric insensitive (naive=%llu/%llu)\n",
                            (unsigned long long)naive_ghost_px, (unsigned long long)mask_px);
                    return 58;
                }
                if (masked_psnr < 40.0) {
                    fprintf(stderr, "FAIL: orbit exposed-region PSNR too low at t=%.2f (%.2f dB)\n",
                            (double)t, masked_psnr);
                    return 59;
                }
            }
            metal_mfg_destroy(ctx);
            free(o_prev);
            free(o_curr);
            free(o_gt);
            free(o_out);
            free(o_depth_prev);
            free(o_depth_curr);
            free(o_mv);
        }

        // ---- v1.1: 720p depth + 1080p TAA silhouette rim fast orbit (50 px/frame) ----
        {
            const uint32_t RW = 1920, RH = 1080;
            const uint32_t RDW = 1280, RDH = 720;
            const uint32_t RM = 4, RGN = 3;
            uint8_t *r_prev = malloc((size_t)RW * RH * 4);
            uint8_t *r_curr = malloc((size_t)RW * RH * 4);
            uint8_t *r_gt = malloc((size_t)RW * RH * 4);
            uint8_t *r_out = malloc((size_t)RW * RH * 4);
            float *r_depth_prev = malloc((size_t)RDW * RDH * sizeof(float));
            float *r_depth_curr = malloc((size_t)RDW * RDH * sizeof(float));
            float *r_mv = malloc((size_t)RW * RH * 2 * sizeof(float));
            render_taa_rim_color(r_prev, RW, RH, 0.0f);
            render_taa_rim_color(r_curr, RW, RH, 1.0f);
            render_taa_rim_depth(r_depth_prev, RDW, RDH);
            render_taa_rim_depth(r_depth_curr, RDW, RDH);
            render_taa_rim_mv(r_mv, RW, RH);

            MTLTextureDescriptor *r_rgba_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:RW height:RH mipmapped:NO];
            r_rgba_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            r_rgba_desc.storageMode = MTLStorageModeShared;
            MTLTextureDescriptor *r_depth_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:RDW height:RDH mipmapped:NO];
            r_depth_desc.usage = MTLTextureUsageShaderRead;
            r_depth_desc.storageMode = MTLStorageModeShared;
            MTLTextureDescriptor *r_mv_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:RW height:RH mipmapped:NO];
            r_mv_desc.usage = MTLTextureUsageShaderRead;
            r_mv_desc.storageMode = MTLStorageModeShared;

            id<MTLTexture> r_tex_prev = [device newTextureWithDescriptor:r_rgba_desc];
            id<MTLTexture> r_tex_curr = [device newTextureWithDescriptor:r_rgba_desc];
            id<MTLTexture> r_tex_depth_prev = [device newTextureWithDescriptor:r_depth_desc];
            id<MTLTexture> r_tex_depth_curr = [device newTextureWithDescriptor:r_depth_desc];
            id<MTLTexture> r_tex_mv = [device newTextureWithDescriptor:r_mv_desc];
            MTLRegion r_region = MTLRegionMake2D(0, 0, RW, RH);
            MTLRegion r_dregion = MTLRegionMake2D(0, 0, RDW, RDH);
            [r_tex_prev replaceRegion:r_region mipmapLevel:0 withBytes:r_prev bytesPerRow:RW * 4];
            [r_tex_curr replaceRegion:r_region mipmapLevel:0 withBytes:r_curr bytesPerRow:RW * 4];
            [r_tex_depth_prev replaceRegion:r_dregion mipmapLevel:0 withBytes:r_depth_prev bytesPerRow:RDW * sizeof(float)];
            [r_tex_depth_curr replaceRegion:r_dregion mipmapLevel:0 withBytes:r_depth_curr bytesPerRow:RDW * sizeof(float)];
            [r_tex_mv replaceRegion:r_region mipmapLevel:0 withBytes:r_mv bytesPerRow:RW * 2 * sizeof(float)];

            MetalMfgFrameInputs r_inputs = {
                .color_prev = (__bridge void *)r_tex_prev,
                .color_curr = (__bridge void *)r_tex_curr,
                .depth_curr = (__bridge void *)r_tex_depth_curr,
                .motion_vectors = (__bridge void *)r_tex_mv,
                .depth_prev = (__bridge void *)r_tex_depth_prev,
            };
            const MetalMfgBackend r_backends[2] = {
                METAL_MFG_BACKEND_COMPUTE_WARP,
                METAL_MFG_BACKEND_HYBRID_MTLFX,
            };
            const char *r_backend_names[2] = {"INTERPOLATE x4", "Hybrid MTLFX x4"};
            for (int rb = 0; rb < 2; ++rb) {
                MetalMfgConfig rcfg = {
                    .width = RW,
                    .height = RH,
                    .multiplier = RM,
                    .backend = r_backends[rb],
                    .mv_scale_x = 1.0f,
                    .mv_scale_y = 1.0f,
                    .reversed_z = true,
                };
                MetalMfgContext *rctx = metal_mfg_create((__bridge void *)device, &rcfg);
                if (!rctx) {
                    fprintf(stderr, "FAIL: 720p-depth TAA rim context create failed (%s)\n",
                            r_backend_names[rb]);
                    return 100;
                }
                id<MTLTexture> routs[5];
                void *rout_ptrs[5];
                for (uint32_t i = 0; i < RGN; ++i) {
                    routs[i] = [device newTextureWithDescriptor:r_rgba_desc];
                    rout_ptrs[i] = (__bridge void *)routs[i];
                }
                id<MTLCommandBuffer> rcb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(rctx, (__bridge void *)rcb, &r_inputs,
                                            rout_ptrs, RGN)) {
                    fprintf(stderr, "FAIL: 720p-depth TAA rim burst encode failed (%s)\n",
                            r_backend_names[rb]);
                    return 101;
                }
                [rcb commit];
                [rcb waitUntilCompleted];
                MetalMfgStats rstats;
                metal_mfg_get_stats(rctx, &rstats);
                if (rb == 1 && rstats.active_backend != METAL_MFG_BACKEND_HYBRID_MTLFX) {
                    printf("  %s (720p depth, 1080p TAA rim, 50 px/frame): unavailable on this device/format — skipped gracefully\n",
                           r_backend_names[rb]);
                    metal_mfg_destroy(rctx);
                    continue;
                }
                for (uint32_t i = 0; i < RGN; ++i) {
                    float t = (float)(i + 1u) / (float)RM;
                    render_taa_rim_color(r_gt, RW, RH, t);
                    [routs[i] getBytes:r_out bytesPerRow:RW * 4
                           fromRegion:r_region mipmapLevel:0];
                    uint64_t zone_px = 0, ghost_px = 0, naive_px = 0;
                    double mse = 0.0;
                    const double shift = t * TAA_RIM_BG_DX;
                    for (uint32_t y = 320; y < 880; ++y) {
                        for (int zone = 0; zone < 2; ++zone) {
                            uint32_t x0 = (zone == 0)
                                ? (TAA_RIM_FG_X0 - 40u) : (TAA_RIM_FG_X1 + 4u);
                            uint32_t x1 = (zone == 0)
                                ? (TAA_RIM_FG_X0 - 4u) : (TAA_RIM_FG_X1 + 40u);
                            for (uint32_t x = x0; x <= x1; ++x) {
                                size_t idx = ((size_t)y * RW + x) * 4;
                                double se = 0.0;
                                for (int c = 0; c < 3; ++c) {
                                    double d = (double)r_out[idx + c] - (double)r_gt[idx + c];
                                    se += d * d;
                                }
                                mse += se;
                                zone_px++;
                                double luma_out = 0.299 * r_out[idx + 0] +
                                                  0.587 * r_out[idx + 1] +
                                                  0.114 * r_out[idx + 2];
                                if (luma_out < 128.0) ghost_px++;
                                // Sensitivity check: does any single-side warp
                                // (prev at x - t*50 or curr at x + (1-t)*50)
                                // land on the stationary dark foreground rim?
                                int xp = (int)lroundf((float)x - (float)shift);
                                int xc = (int)lroundf((float)x + (float)(TAA_RIM_BG_DX - shift));
                                bool hit_prev = (xp >= 0 && xp < (int)RW && taa_rim_color_fg((uint32_t)xp, y));
                                bool hit_curr = (xc >= 0 && xc < (int)RW && taa_rim_color_fg((uint32_t)xc, y));
                                if (hit_prev || hit_curr) naive_px++;
                            }
                        }
                    }
                    double zone_psnr = 10.0 * log10((255.0 * 255.0) /
                                                    fmax(mse / ((double)zone_px * 3.0), 1e-6));
                    printf("  %s (720p depth, 1080p TAA rim, 50 px/frame) t=%.2f: "
                           "zone_px=%llu | floating_rim_ghost_pixels=%llu (naive_rim_candidates=%llu) | zone_PSNR=%.2f dB\n",
                           r_backend_names[rb], (double)t,
                           (unsigned long long)zone_px,
                           (unsigned long long)ghost_px,
                           (unsigned long long)naive_px,
                           zone_psnr);
                    if (zone_px < 500) {
                        fprintf(stderr, "FAIL: TAA rim zone mask too small (%llu px)\n",
                                (unsigned long long)zone_px);
                        return 102;
                    }
                    if (naive_px == 0) {
                        fprintf(stderr, "FAIL: TAA rim ghost metric insensitive (naive candidates=0)\n");
                        return 103;
                    }
                    if (ghost_px != 0) {
                        fprintf(stderr, "FAIL: %llu floating rim ghost pixels at t=%.2f (%s)\n",
                                (unsigned long long)ghost_px, (double)t, r_backend_names[rb]);
                        return 104;
                    }
                    if (zone_psnr < 45.0) {
                        fprintf(stderr, "FAIL: TAA rim zone PSNR too low at t=%.2f (%s): %.2f dB\n",
                                (double)t, r_backend_names[rb], zone_psnr);
                        return 105;
                    }
                }
                metal_mfg_destroy(rctx);
            }
            free(r_prev);
            free(r_curr);
            free(r_gt);
            free(r_out);
            free(r_depth_prev);
            free(r_depth_curr);
            free(r_mv);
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

            // v0.7: x10 Zero-Holdback Extrapolation presenter test (real FIRST + 9 extrap frames).
            MetalMfgConfig ex_pcfg = pcfg;
            ex_pcfg.multiplier = 10;
            ex_pcfg.mode = METAL_MFG_MODE_EXTRAPOLATE;
            MetalMfgPresenter *pex =
                metal_mfg_presenter_create((__bridge void *)device, (__bridge void *)queue, NULL, &ex_pcfg);
            if (!pex) {
                fprintf(stderr, "FAIL: x10 extrapolate presenter create failed\n");
                return 60;
            }
            if (!metal_mfg_presenter_submit(pex, &p_inputs, NULL, 0.02)) {
                fprintf(stderr, "FAIL: x10 extrapolate presenter submit failed\n");
                return 61;
            }
            wait_s = 0.0;
            do {
                metal_mfg_presenter_get_stats(pex, &st);
                if (st.frames_presented >= 10) break;
                usleep(500);
                wait_s += 0.0005;
            } while (wait_s < 1.0);
            if (st.frames_presented != 10 || st.real_frames_presented != 1 ||
                st.intermediates_presented != 9 || st.monotonic_violations != 0 ||
                st.active_multiplier != 10) {
                fprintf(stderr, "FAIL: x10 extrapolate presenter stats invalid (pres=%llu real=%llu inter=%llu viol=%llu)\n",
                        (unsigned long long)st.frames_presented,
                        (unsigned long long)st.real_frames_presented,
                        (unsigned long long)st.intermediates_presented,
                        (unsigned long long)st.monotonic_violations);
                return 62;
            }
            printf("  presenter x10 zero-holdback extrap: 1 real (t=0) + 9 extrap frames, monotonic_violations=0, burst_gpu=%.3f ms\n",
                   st.last_gpu_ms);
            metal_mfg_presenter_destroy(pex);

            free(p_prev_cpu);
            free(p_curr_cpu);
            free(p_ui_cpu);
            free(p_depth_cpu);
            free(p_mv_cpu);
        }

        // ---- v0.7: x8 & x10 high-multiplier interpolation + x4 & x10 zero-holdback extrapolation @ 1080p ----
        {
            id<MTLTexture> hi_outs[9];
            void *hi_ptrs[9];
            for (int i = 0; i < 9; ++i) {
                hi_outs[i] = [device newTextureWithDescriptor:rgba_desc];
                hi_ptrs[i] = (__bridge void *)hi_outs[i];
            }

            // 1) x8 and x10 classic interpolation @ 1080p.
            const uint32_t hi_mults[2] = { 8u, 10u };
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t mult = hi_mults[mi];
                MetalMfgConfig hcfg = {
                    .width = W, .height = H, .multiplier = mult,
                    .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                    .mv_scale_x = 1.0f, .mv_scale_y = 1.0f,
                    .reversed_z = true,
                    .mode = METAL_MFG_MODE_INTERPOLATE,
                };
                MetalMfgContext *hctx = metal_mfg_create((__bridge void *)device, &hcfg);
                if (!hctx) {
                    fprintf(stderr, "FAIL: x%u context create failed\n", mult);
                    return 63;
                }
                MfgBenchResult hr = mfg_bench_burst(hctx, queue, &inputs, mult,
                                                    render_synthetic_frame, W, H,
                                                    hi_ptrs, out_cpu, gt_cpu);
                metal_mfg_destroy(hctx);
                if (!hr.ok || hr.avg_psnr < 35.0 || hr.gpu_ms > 2.5) {
                    fprintf(stderr, "FAIL: x%u interp failed (psnr=%.2f gpu=%.3f ms)\n",
                            mult, hr.avg_psnr, hr.gpu_ms);
                    return 64;
                }
                printf("  x%u (%u gen frames @ 1080p): burst_gpu=%.3f ms (%.3f ms/gen-frame) | avg_PSNR=%.2f dB, min_PSNR=%.2f dB\n",
                       mult, mult - 1, hr.gpu_ms, hr.gpu_ms / (double)(mult - 1),
                       hr.avg_psnr, hr.min_psnr);
            }

            // 2) x4 and x10 zero-holdback forward extrapolation @ 1080p against future ground truth t = 1 + alpha!
            const uint32_t ex_mults[2] = { 4u, 10u };
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t mult = ex_mults[mi];
                uint32_t gen = mult - 1u;
                MetalMfgConfig ecfg = {
                    .width = W, .height = H, .multiplier = mult,
                    .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                    .mv_scale_x = 1.0f, .mv_scale_y = 1.0f,
                    .reversed_z = true,
                    .mode = METAL_MFG_MODE_EXTRAPOLATE,
                };
                MetalMfgContext *ectx = metal_mfg_create((__bridge void *)device, &ecfg);
                if (!ectx) {
                    fprintf(stderr, "FAIL: x%u extrapolate context create failed\n", mult);
                    return 65;
                }
                // Warmup + best-of-5 timing.
                double best_gpu_ms = 1e9;
                for (int r = 0; r < 5; ++r) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    if (!metal_mfg_encode_burst(ectx, (__bridge void *)cb, &inputs, hi_ptrs, gen)) {
                        fprintf(stderr, "FAIL: x%u extrapolate burst encode failed\n", mult);
                        metal_mfg_destroy(ectx);
                        return 66;
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms > 0.0 && ms < best_gpu_ms) best_gpu_ms = ms;
                }
                // Compare each extrapolated frame against true future synthetic scene at t = 1.0 + alpha!
                double psnr_sum = 0.0, min_psnr = 1e9, ssim_sum = 0.0;
                for (uint32_t k = 0; k < gen; ++k) {
                    float t_future = 1.0f + (float)(k + 1) / (float)mult;
                    render_synthetic_frame(gt_cpu, NULL, NULL, W, H, t_future);
                    [hi_outs[k] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                    // Evaluate interior (avoiding 48 px future-exposed screen border where scene wasn't in prev/curr)
                    double mse = 0.0;
                    size_t cnt = 0;
                    for (uint32_t y = 48; y < H - 48; ++y) {
                        for (uint32_t x = 48; x < W - 48; ++x) {
                            size_t idx = ((size_t)y * W + x) * 4;
                            for (int c = 0; c < 3; ++c) {
                                double d = (double)out_cpu[idx + c] - (double)gt_cpu[idx + c];
                                mse += d * d;
                                cnt++;
                            }
                        }
                    }
                    mse /= (double)cnt;
                    double psnr = (mse < 1e-9) ? 99.0 : 10.0 * log10((255.0 * 255.0) / mse);
                    double ssim = compute_ssim(out_cpu, gt_cpu, W, H);
                    psnr_sum += psnr;
                    ssim_sum += ssim;
                    if (psnr < min_psnr) min_psnr = psnr;
                }
                double avg_psnr = psnr_sum / (double)gen;
                double avg_ssim = ssim_sum / (double)gen;
                metal_mfg_destroy(ectx);
                printf("  zero-holdback extrap x%u (%u future frames @ 1080p): burst_gpu=%.3f ms (%.3f ms/frame) | interior_PSNR=%.2f dB (min %.2f dB) | SSIM=%.4f | holdback=0.0 ms\n",
                       mult, gen, best_gpu_ms, best_gpu_ms / (double)gen, avg_psnr, min_psnr, avg_ssim);
                if (avg_psnr < 28.0 || best_gpu_ms > 2.5) {
                    fprintf(stderr, "FAIL: x%u extrap quality/perf out of range (psnr=%.2f gpu=%.3f ms)\n",
                            mult, avg_psnr, best_gpu_ms);
                    return 67;
                }
                if (mult == 4 && avg_psnr < 38.8) {
                    fprintf(stderr, "FAIL: v0.9 depth-gated bicubic did not recover x4 extrap PSNR (%.2f < 38.8 dB)\n",
                            avg_psnr);
                    return 82;
                }
            }
        }

        // ---- v0.8: accelerating/curved camera pan x10 extrapolation, 2nd-order vs 1st-order ----
        {
            uint8_t *acc_a = malloc((size_t)W * H * 4);
            uint8_t *acc_b = malloc((size_t)W * H * 4);
            uint8_t *acc_c = malloc((size_t)W * H * 4);
            uint8_t *acc_gt = malloc((size_t)W * H * 4);
            uint8_t *acc_out = malloc((size_t)W * H * 4);
            float *acc_mv_b = malloc((size_t)W * H * 2 * sizeof(float));
            float *acc_mv_c = malloc((size_t)W * H * 2 * sizeof(float));
            render_accel_scene(acc_a, NULL, NULL, W, H, 0.0f);
            render_accel_scene(acc_b, NULL, acc_mv_b, W, H, 1.0f);
            render_accel_scene(acc_c, NULL, acc_mv_c, W, H, 2.0f);

            id<MTLTexture> acc_tex_a = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> acc_tex_b = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> acc_tex_c = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> acc_tex_mv_b = [device newTextureWithDescriptor:mv_desc];
            id<MTLTexture> acc_tex_mv_c = [device newTextureWithDescriptor:mv_desc];
            [acc_tex_a replaceRegion:region mipmapLevel:0 withBytes:acc_a bytesPerRow:W * 4];
            [acc_tex_b replaceRegion:region mipmapLevel:0 withBytes:acc_b bytesPerRow:W * 4];
            [acc_tex_c replaceRegion:region mipmapLevel:0 withBytes:acc_c bytesPerRow:W * 4];
            [acc_tex_mv_b replaceRegion:region mipmapLevel:0 withBytes:acc_mv_b bytesPerRow:W * 2 * sizeof(float)];
            [acc_tex_mv_c replaceRegion:region mipmapLevel:0 withBytes:acc_mv_c bytesPerRow:W * 2 * sizeof(float)];

            id<MTLTexture> acc_outs[9];
            void *acc_ptrs[9];
            for (int i = 0; i < 9; ++i) {
                acc_outs[i] = [device newTextureWithDescriptor:rgba_desc];
                acc_ptrs[i] = (__bridge void *)acc_outs[i];
            }
            MetalMfgConfig acccfg = {
                .width = W, .height = H, .multiplier = 10,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f, .mv_scale_y = 1.0f,
                .reversed_z = true,
                .mode = METAL_MFG_MODE_EXTRAPOLATE,
            };
            MetalMfgFrameInputs acc_inputs = {
                .color_prev = (__bridge void *)acc_tex_b,
                .color_curr = (__bridge void *)acc_tex_c,
                .depth_curr = NULL,
                .motion_vectors = (__bridge void *)acc_tex_mv_c,
            };

            // Baseline 1st-order: fresh context, first burst has no previous MV history.
            MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &acccfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: accel 1st-order context create failed\n");
                return 68;
            }
            id<MTLCommandBuffer> acb1 = [queue commandBuffer];
            if (!metal_mfg_encode_burst(ctx, (__bridge void *)acb1, &acc_inputs, acc_ptrs, 9)) {
                fprintf(stderr, "FAIL: accel 1st-order burst encode failed\n");
                return 69;
            }
            [acb1 commit];
            [acb1 waitUntilCompleted];
            double acc_avg1 = 0.0, acc_ssim1 = 0.0;
            for (uint32_t k = 0; k < 9; ++k) {
                float alpha = (float)(k + 1) / 10.0f;
                render_accel_scene(acc_gt, NULL, NULL, W, H, 2.0f + alpha);
                [acc_outs[k] getBytes:acc_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                acc_avg1 += compute_psnr_margin(acc_out, acc_gt, W, H, 64);
                acc_ssim1 += compute_ssim(acc_out, acc_gt, W, H);
            }
            acc_avg1 /= 9.0;
            acc_ssim1 /= 9.0;
            metal_mfg_destroy(ctx);

            // 2nd-order: fresh context seeded with the previous frame's prepared MV
            // field (A->B), then encode the target burst (B->C) with history.
            ctx = metal_mfg_create((__bridge void *)device, &acccfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: accel 2nd-order context create failed\n");
                return 70;
            }
            MetalMfgFrameInputs acc_seed_inputs = {
                .color_prev = (__bridge void *)acc_tex_a,
                .color_curr = (__bridge void *)acc_tex_b,
                .depth_curr = NULL,
                .motion_vectors = (__bridge void *)acc_tex_mv_b,
            };
            id<MTLCommandBuffer> acbs = [queue commandBuffer];
            if (!metal_mfg_encode_burst(ctx, (__bridge void *)acbs, &acc_seed_inputs, acc_ptrs, 9)) {
                fprintf(stderr, "FAIL: accel seed burst encode failed\n");
                return 71;
            }
            [acbs commit];
            [acbs waitUntilCompleted];
            id<MTLCommandBuffer> acb2 = [queue commandBuffer];
            if (!metal_mfg_encode_burst(ctx, (__bridge void *)acb2, &acc_inputs, acc_ptrs, 9)) {
                fprintf(stderr, "FAIL: accel 2nd-order burst encode failed\n");
                return 72;
            }
            [acb2 commit];
            [acb2 waitUntilCompleted];
            double acc_avg2 = 0.0, acc_ssim2 = 0.0, acc_min2 = 999.0;
            for (uint32_t k = 0; k < 9; ++k) {
                float alpha = (float)(k + 1) / 10.0f;
                render_accel_scene(acc_gt, NULL, NULL, W, H, 2.0f + alpha);
                [acc_outs[k] getBytes:acc_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                double psnr = compute_psnr_margin(acc_out, acc_gt, W, H, 64);
                acc_avg2 += psnr;
                if (psnr < acc_min2) acc_min2 = psnr;
                acc_ssim2 += compute_ssim(acc_out, acc_gt, W, H);
            }
            acc_avg2 /= 9.0;
            acc_ssim2 /= 9.0;
            metal_mfg_destroy(ctx);

            // Explicit optional motion_vectors_prev path: a fresh context with no
            // internal history but caller-supplied previous MVs must match 2nd-order.
            MetalMfgFrameInputs acc_prev_inputs = acc_inputs;
            acc_prev_inputs.motion_vectors_prev = (__bridge void *)acc_tex_mv_b;
            ctx = metal_mfg_create((__bridge void *)device, &acccfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: accel mv_prev context create failed\n");
                return 79;
            }
            id<MTLCommandBuffer> acb3 = [queue commandBuffer];
            if (!metal_mfg_encode_burst(ctx, (__bridge void *)acb3, &acc_prev_inputs, acc_ptrs, 9)) {
                fprintf(stderr, "FAIL: accel mv_prev burst encode failed\n");
                return 80;
            }
            [acb3 commit];
            [acb3 waitUntilCompleted];
            double acc_avg_ext = 0.0;
            for (uint32_t k = 0; k < 9; ++k) {
                float alpha = (float)(k + 1) / 10.0f;
                render_accel_scene(acc_gt, NULL, NULL, W, H, 2.0f + alpha);
                [acc_outs[k] getBytes:acc_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                acc_avg_ext += compute_psnr_margin(acc_out, acc_gt, W, H, 64);
            }
            acc_avg_ext /= 9.0;
            metal_mfg_destroy(ctx);

            printf("  accelerating-pan x10 extrap: 1st-order avg_PSNR=%.2f dB (SSIM=%.4f) -> 2nd-order avg_PSNR=%.2f dB (min %.2f dB, SSIM=%.4f; supplied mv_prev=%.2f dB) | delta=%+.2f dB\n",
                   acc_avg1, acc_ssim1, acc_avg2, acc_min2, acc_ssim2, acc_avg_ext,
                   acc_avg2 - acc_avg1);
            if (!(acc_avg2 > acc_avg1 + 0.50)) {
                fprintf(stderr, "FAIL: 2nd-order extrapolation did not improve accelerating-pan PSNR (%.2f vs %.2f dB)\n",
                        acc_avg2, acc_avg1);
                return 73;
            }
            if (!(acc_avg_ext > acc_avg1 + 0.50) || fabs(acc_avg_ext - acc_avg2) > 1e-6) {
                fprintf(stderr, "FAIL: supplied motion_vectors_prev matched neither 2nd-order path (%.3f vs %.3f dB)\n",
                        acc_avg_ext, acc_avg2);
                return 81;
            }
            free(acc_a);
            free(acc_b);
            free(acc_c);
            free(acc_gt);
            free(acc_out);
            free(acc_mv_b);
            free(acc_mv_c);
        }

        // ---- v0.8: wide-hole (60 px/frame) x10 extrapolation disocclusion ----
        {
            uint8_t *wh_prev = malloc((size_t)W * H * 4);
            uint8_t *wh_curr = malloc((size_t)W * H * 4);
            uint8_t *wh_gt = malloc((size_t)W * H * 4);
            uint8_t *wh_out = malloc((size_t)W * H * 4);
            float *wh_depth = malloc((size_t)W * H * sizeof(float));
            float *wh_mv = malloc((size_t)W * H * 2 * sizeof(float));
            render_silhouette_scene(wh_prev, NULL, NULL, W, H, 0.0f);
            render_silhouette_scene(wh_curr, wh_depth, wh_mv, W, H, 1.0f);

            id<MTLTexture> wh_tex_prev = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> wh_tex_curr = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> wh_tex_depth = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> wh_tex_mv = [device newTextureWithDescriptor:mv_desc];
            [wh_tex_prev replaceRegion:region mipmapLevel:0 withBytes:wh_prev bytesPerRow:W * 4];
            [wh_tex_curr replaceRegion:region mipmapLevel:0 withBytes:wh_curr bytesPerRow:W * 4];
            [wh_tex_depth replaceRegion:region mipmapLevel:0 withBytes:wh_depth bytesPerRow:W * sizeof(float)];
            [wh_tex_mv replaceRegion:region mipmapLevel:0 withBytes:wh_mv bytesPerRow:W * 2 * sizeof(float)];

            MetalMfgFrameInputs wh_inputs = {
                .color_prev = (__bridge void *)wh_tex_prev,
                .color_curr = (__bridge void *)wh_tex_curr,
                .depth_curr = (__bridge void *)wh_tex_depth,
                .motion_vectors = (__bridge void *)wh_tex_mv,
            };
            MetalMfgConfig whcfg = {
                .width = W, .height = H, .multiplier = 10,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f, .mv_scale_y = 1.0f,
                .reversed_z = true,
                .mode = METAL_MFG_MODE_EXTRAPOLATE,
            };
            MetalMfgContext *ctx = metal_mfg_create((__bridge void *)device, &whcfg);
            if (!ctx) {
                fprintf(stderr, "FAIL: wide-hole context create failed\n");
                return 74;
            }
            id<MTLTexture> wh_outs[9];
            void *wh_ptrs[9];
            for (int i = 0; i < 9; ++i) {
                wh_outs[i] = [device newTextureWithDescriptor:rgba_desc];
                wh_ptrs[i] = (__bridge void *)wh_outs[i];
            }
            id<MTLCommandBuffer> whcb = [queue commandBuffer];
            if (!metal_mfg_encode_burst(ctx, (__bridge void *)whcb, &wh_inputs, wh_ptrs, 9)) {
                fprintf(stderr, "FAIL: wide-hole extrapolate burst encode failed\n");
                return 75;
            }
            [whcb commit];
            [whcb waitUntilCompleted];
            metal_mfg_destroy(ctx);

            uint64_t wh_mask = 0, wh_leak = 0, wh_raw_leak = 0;
            double wh_max_luma = 0.0;
            double wh_mse = 0.0;
            const float curr_x0 = SIL_X0 + 1.0f * SIL_DX;
            for (uint32_t k = 0; k < 9; ++k) {
                float alpha = (float)(k + 1) / 10.0f;
                render_silhouette_scene(wh_gt, NULL, NULL, W, H, 1.0f + alpha);
                [wh_outs[k] getBytes:wh_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                const float fut_x0 = SIL_X0 + (1.0f + alpha) * SIL_DX;
                // Vacated background strip behind the moving foreground: future bg,
                // current foreground. Exclude 3 px at the moving boundary.
                int x_start = (int)ceilf(curr_x0) + 3;
                int x_end = (int)floorf(fut_x0) - 3;
                if (x_end <= x_start) continue;
                for (uint32_t y = (uint32_t)(SIL_Y0 + 3.0f); y < (uint32_t)(SIL_Y0 + SIL_BH - 3.0f); ++y) {
                    for (int x = x_start; x < x_end; ++x) {
                        size_t idx = ((size_t)y * W + (uint32_t)x) * 4;
                        wh_mask++;
                        double lo = luma_at(wh_out + idx);
                        if (lo > wh_max_luma) wh_max_luma = lo;
                        if (lo > 160.0) wh_leak++;
                        for (int c = 0; c < 3; ++c) {
                            double d = (double)wh_out[idx + c] - (double)wh_gt[idx + c];
                            wh_mse += d * d;
                        }
                    }
                }
                // Raw full-width strip leak count (including 1 px boundary) for reporting.
                int raw_end = (int)floorf(fut_x0);
                for (uint32_t y = (uint32_t)SIL_Y0; y < (uint32_t)(SIL_Y0 + SIL_BH); ++y) {
                    for (int x = (int)ceilf(curr_x0); x < raw_end; ++x) {
                        size_t idx = ((size_t)y * W + (uint32_t)x) * 4;
                        if (luma_at(wh_out + idx) > 160.0) wh_raw_leak++;
                    }
                }
            }
            double wh_strip_psnr = 10.0 * log10((255.0 * 255.0) /
                                                fmax(wh_mse / ((double)wh_mask * 3.0), 1e-6));
            printf("  wide-hole x10 extrap (60 px/frame, vacated strip mask=%llu px): "
                   "foreground_stretch_leaks=%llu (raw boundary=%llu) | max_luma=%.1f | strip_PSNR=%.2f dB\n",
                   (unsigned long long)wh_mask, (unsigned long long)wh_leak,
                   (unsigned long long)wh_raw_leak, wh_max_luma, wh_strip_psnr);
            if (wh_mask < 30000) {
                fprintf(stderr, "FAIL: wide-hole vacated mask too small (%llu px)\n",
                        (unsigned long long)wh_mask);
                return 76;
            }
            if (wh_leak != 0) {
                fprintf(stderr, "FAIL: %llu foreground stretch leak pixels in wide vacated background strip\n",
                        (unsigned long long)wh_leak);
                return 77;
            }
            if (wh_max_luma > 160.0) {
                fprintf(stderr, "FAIL: wide-hole strip brightness indicates foreground leak (max luma %.1f)\n",
                        wh_max_luma);
                return 78;
            }
            free(wh_prev);
            free(wh_curr);
            free(wh_gt);
            free(wh_out);
            free(wh_depth);
            free(wh_mv);
        }

        // ---- v0.9: GPU scene-cut / camera-teleport guard ----
        {
            uint8_t *cut_prev = malloc((size_t)W * H * 4);
            uint8_t *cut_curr = malloc((size_t)W * H * 4);
            uint8_t *cut_out = malloc((size_t)W * H * 4);
            float *cut_depth = malloc((size_t)W * H * sizeof(float));
            float *cut_mv = malloc((size_t)W * H * 2 * sizeof(float));
            if (!cut_prev || !cut_curr || !cut_out || !cut_depth || !cut_mv) {
                fprintf(stderr, "FAIL: scene-cut test allocation failed\n");
                return 83;
            }
            render_cut_scene_prev(cut_prev, W, H);
            render_cut_scene_curr(cut_curr, W, H);
            for (size_t i = 0; i < (size_t)W * H; ++i) {
                cut_depth[i] = 0.5f;
                // Bogus giant normalized-UV motion vectors across the cut.
                cut_mv[i * 2 + 0] = 2.75f;
                cut_mv[i * 2 + 1] = -1.50f;
            }
            id<MTLTexture> cut_tex_prev = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> cut_tex_curr = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> cut_tex_depth = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> cut_tex_mv = [device newTextureWithDescriptor:mv_desc];
            [cut_tex_prev replaceRegion:region mipmapLevel:0 withBytes:cut_prev bytesPerRow:W * 4];
            [cut_tex_curr replaceRegion:region mipmapLevel:0 withBytes:cut_curr bytesPerRow:W * 4];
            [cut_tex_depth replaceRegion:region mipmapLevel:0 withBytes:cut_depth bytesPerRow:W * sizeof(float)];
            [cut_tex_mv replaceRegion:region mipmapLevel:0 withBytes:cut_mv bytesPerRow:W * 2 * sizeof(float)];

            MetalMfgFrameInputs cut_inputs = {
                .color_prev = (__bridge void *)cut_tex_prev,
                .color_curr = (__bridge void *)cut_tex_curr,
                .depth_curr = (__bridge void *)cut_tex_depth,
                .motion_vectors = (__bridge void *)cut_tex_mv,
            };
            const uint32_t cut_mults[2] = {4u, 10u};
            const MetalMfgMode cut_modes[2] = {METAL_MFG_MODE_INTERPOLATE, METAL_MFG_MODE_EXTRAPOLATE};
            const char *cut_mode_names[2] = {"INTERPOLATE", "EXTRAPOLATE"};
            for (int ci = 0; ci < 2; ++ci) {
                const uint32_t M = cut_mults[ci];
                const uint32_t gen = M - 1u;
                // Zero-initialized guard field => scene-cut protection ON by default.
                MetalMfgConfig ccfg = {
                    .width = W,
                    .height = H,
                    .multiplier = M,
                    .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                    .mv_scale_x = 1.0f,
                    .mv_scale_y = 1.0f,
                    .reversed_z = true,
                    .mode = cut_modes[ci],
                };
                MetalMfgContext *cctx = metal_mfg_create((__bridge void *)device, &ccfg);
                if (!cctx) {
                    fprintf(stderr, "FAIL: scene-cut context create failed\n");
                    return 84;
                }
                id<MTLTexture> couts[9];
                void *cout_ptrs[9];
                for (uint32_t i = 0; i < gen; ++i) {
                    couts[i] = [device newTextureWithDescriptor:rgba_desc];
                    cout_ptrs[i] = (__bridge void *)couts[i];
                }
                id<MTLCommandBuffer> ccb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(cctx, (__bridge void *)ccb, &cut_inputs, cout_ptrs, gen)) {
                    fprintf(stderr, "FAIL: scene-cut burst encode failed\n");
                    return 85;
                }
                [ccb commit];
                [ccb waitUntilCompleted];
                MetalMfgStats cs;
                double wait_ms = 0.0;
                do {
                    metal_mfg_get_stats(cctx, &cs);
                    if (cs.scene_cuts_detected >= 1u) break;
                    usleep(1000);
                    wait_ms += 1.0;
                } while (wait_ms < 500.0);
                if (cs.scene_cuts_detected < 1u) {
                    fprintf(stderr, "FAIL: scene cut not detected for x%u %s (scene_cuts_detected=%llu)\n",
                            M, cut_mode_names[ci], (unsigned long long)cs.scene_cuts_detected);
                    return 86;
                }
                double cut_min_psnr = 999.0;
                for (uint32_t i = 0; i < gen; ++i) {
                    [couts[i] getBytes:cut_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                    double psnr = compute_psnr_margin(cut_out, cut_curr, W, H, 0u);
                    if (psnr < cut_min_psnr) cut_min_psnr = psnr;
                }
                printf("  scene-cut guard x%u %s: scene_cuts_detected=%llu | all %u frames match color_curr (min_PSNR=%.2f dB)\n",
                       M, cut_mode_names[ci], (unsigned long long)cs.scene_cuts_detected,
                       gen, cut_min_psnr);
                if (cut_min_psnr < 55.0) {
                    fprintf(stderr, "FAIL: scene-cut bypass frames smeared for x%u %s (min_PSNR=%.2f dB)\n",
                            M, cut_mode_names[ci], cut_min_psnr);
                    return 87;
                }
                metal_mfg_destroy(cctx);
            }

            // Disabled guard must skip detection and produce smeared output.
            {
                MetalMfgConfig dcfg = {
                    .width = W,
                    .height = H,
                    .multiplier = 4,
                    .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                    .mv_scale_x = 1.0f,
                    .mv_scale_y = 1.0f,
                    .reversed_z = true,
                    .mode = METAL_MFG_MODE_INTERPOLATE,
                    .disable_scene_cut_guard = true,
                };
                MetalMfgContext *dctx = metal_mfg_create((__bridge void *)device, &dcfg);
                if (!dctx) {
                    fprintf(stderr, "FAIL: disabled scene-cut context create failed\n");
                    return 88;
                }
                id<MTLTexture> douts[3];
                void *dout_ptrs[3];
                for (uint32_t i = 0; i < 3; ++i) {
                    douts[i] = [device newTextureWithDescriptor:rgba_desc];
                    dout_ptrs[i] = (__bridge void *)douts[i];
                }
                id<MTLCommandBuffer> dcb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(dctx, (__bridge void *)dcb, &cut_inputs, dout_ptrs, 3)) {
                    fprintf(stderr, "FAIL: disabled scene-cut burst encode failed\n");
                    return 89;
                }
                [dcb commit];
                [dcb waitUntilCompleted];
                usleep(5000);
                MetalMfgStats ds;
                metal_mfg_get_stats(dctx, &ds);
                [douts[1] getBytes:cut_out bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                double smeared_psnr = compute_psnr_margin(cut_out, cut_curr, W, H, 0u);
                printf("  scene-cut guard disabled (x4 INTERPOLATE): scene_cuts_detected=%llu | smeared frame PSNR=%.2f dB\n",
                       (unsigned long long)ds.scene_cuts_detected, smeared_psnr);
                if (ds.scene_cuts_detected != 0u) {
                    fprintf(stderr, "FAIL: disabled scene-cut guard still reported a cut\n");
                    return 90;
                }
                metal_mfg_destroy(dctx);
            }

            // Normal fast 60 px/frame pan with valid MVs must NOT false-trigger.
            {
                uint8_t *fp_prev = malloc((size_t)W * H * 4);
                uint8_t *fp_curr = malloc((size_t)W * H * 4);
                float *fp_depth = malloc((size_t)W * H * sizeof(float));
                float *fp_mv = malloc((size_t)W * H * 2 * sizeof(float));
                if (!fp_prev || !fp_curr || !fp_depth || !fp_mv) {
                    fprintf(stderr, "FAIL: fast-pan test allocation failed\n");
                    return 91;
                }
                render_fast_pan_scene(fp_prev, NULL, NULL, W, H, 0.0f);
                render_fast_pan_scene(fp_curr, fp_depth, fp_mv, W, H, 1.0f);
                id<MTLTexture> fp_tex_prev = [device newTextureWithDescriptor:rgba_desc];
                id<MTLTexture> fp_tex_curr = [device newTextureWithDescriptor:rgba_desc];
                id<MTLTexture> fp_tex_depth = [device newTextureWithDescriptor:depth_desc];
                id<MTLTexture> fp_tex_mv = [device newTextureWithDescriptor:mv_desc];
                [fp_tex_prev replaceRegion:region mipmapLevel:0 withBytes:fp_prev bytesPerRow:W * 4];
                [fp_tex_curr replaceRegion:region mipmapLevel:0 withBytes:fp_curr bytesPerRow:W * 4];
                [fp_tex_depth replaceRegion:region mipmapLevel:0 withBytes:fp_depth bytesPerRow:W * sizeof(float)];
                [fp_tex_mv replaceRegion:region mipmapLevel:0 withBytes:fp_mv bytesPerRow:W * 2 * sizeof(float)];
                MetalMfgFrameInputs fp_inputs = {
                    .color_prev = (__bridge void *)fp_tex_prev,
                    .color_curr = (__bridge void *)fp_tex_curr,
                    .depth_curr = (__bridge void *)fp_tex_depth,
                    .motion_vectors = (__bridge void *)fp_tex_mv,
                };
                const uint32_t fp_mults[2] = {4u, 10u};
                const MetalMfgMode fp_modes[2] = {METAL_MFG_MODE_INTERPOLATE, METAL_MFG_MODE_EXTRAPOLATE};
                const char *fp_mode_names[2] = {"INTERPOLATE", "EXTRAPOLATE"};
                for (int fi = 0; fi < 2; ++fi) {
                    const uint32_t M = fp_mults[fi];
                    const uint32_t gen = M - 1u;
                    MetalMfgConfig fcfg = {
                        .width = W,
                        .height = H,
                        .multiplier = M,
                        .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                        .mv_scale_x = 1.0f,
                        .mv_scale_y = 1.0f,
                        .reversed_z = true,
                        .mode = fp_modes[fi],
                    };
                    MetalMfgContext *fctx = metal_mfg_create((__bridge void *)device, &fcfg);
                    if (!fctx) {
                        fprintf(stderr, "FAIL: fast-pan context create failed\n");
                        return 92;
                    }
                    id<MTLTexture> fouts[9];
                    void *fout_ptrs[9];
                    for (uint32_t i = 0; i < gen; ++i) {
                        fouts[i] = [device newTextureWithDescriptor:rgba_desc];
                        fout_ptrs[i] = (__bridge void *)fouts[i];
                    }
                    id<MTLCommandBuffer> fcb = [queue commandBuffer];
                    if (!metal_mfg_encode_burst(fctx, (__bridge void *)fcb, &fp_inputs, fout_ptrs, gen)) {
                        fprintf(stderr, "FAIL: fast-pan burst encode failed\n");
                        return 93;
                    }
                    [fcb commit];
                    [fcb waitUntilCompleted];
                    usleep(5000);
                    MetalMfgStats fs;
                    metal_mfg_get_stats(fctx, &fs);
                    printf("  scene-cut guard false-positive check (60 px/frame pan, x%u %s): scene_cuts_detected=%llu\n",
                           M, fp_mode_names[fi], (unsigned long long)fs.scene_cuts_detected);
                    if (fs.scene_cuts_detected != 0u) {
                        fprintf(stderr, "FAIL: scene-cut guard false-triggered on valid 60 px/frame pan (x%u %s)\n",
                                M, fp_mode_names[fi]);
                        return 94;
                    }
                    metal_mfg_destroy(fctx);
                }
                free(fp_prev);
                free(fp_curr);
                free(fp_depth);
                free(fp_mv);
            }

            free(cut_prev);
            free(cut_curr);
            free(cut_out);
            free(cut_depth);
            free(cut_mv);
        }


        // ---- v1.2 Test 12: fast-moving car across static textured road ----
        {
            render_car12_scene(prev_cpu, NULL, NULL, W, H, 0.0f);
            render_car12_scene(curr_cpu, depth_cpu, mv_cpu, W, H, 1.0f);
            id<MTLTexture> car_tex_prev = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> car_tex_curr = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> car_tex_depth = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> car_tex_mv = [device newTextureWithDescriptor:mv_desc];
            [car_tex_prev replaceRegion:region mipmapLevel:0 withBytes:prev_cpu bytesPerRow:W * 4];
            [car_tex_curr replaceRegion:region mipmapLevel:0 withBytes:curr_cpu bytesPerRow:W * 4];
            [car_tex_depth replaceRegion:region mipmapLevel:0 withBytes:depth_cpu bytesPerRow:W * sizeof(float)];
            [car_tex_mv replaceRegion:region mipmapLevel:0 withBytes:mv_cpu bytesPerRow:W * 2 * sizeof(float)];
            MetalMfgFrameInputs car_inputs = {
                .color_prev = (__bridge void *)car_tex_prev,
                .color_curr = (__bridge void *)car_tex_curr,
                .depth_curr = (__bridge void *)car_tex_depth,
                .motion_vectors = (__bridge void *)car_tex_mv,
            };
            const uint32_t car_mults[3] = {4u, 10u, 10u};
            const MetalMfgMode car_modes[3] = {
                METAL_MFG_MODE_INTERPOLATE,
                METAL_MFG_MODE_INTERPOLATE,
                METAL_MFG_MODE_EXTRAPOLATE,
            };
            const char *car_names[3] = {"x4 INTERP", "x10 INTERP", "x10 EXTRAP"};
            double car12_min_psnr[3] = {999.0, 999.0, 999.0};
            double car12_max_centroid_err[3] = {0.0, 0.0, 0.0};
            for (int ci = 0; ci < 3; ++ci) {
                const uint32_t M = car_mults[ci];
                const uint32_t gen = M - 1u;
                MetalMfgConfig ccfg = {
                    .width = W,
                    .height = H,
                    .multiplier = M,
                    .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                    .mv_scale_x = 1.0f,
                    .mv_scale_y = 1.0f,
                    .reversed_z = true,
                    .mode = car_modes[ci],
                };
                MetalMfgContext *cctx = metal_mfg_create((__bridge void *)device, &ccfg);
                if (!cctx) {
                    fprintf(stderr, "FAIL: fast-car context create failed (%s)\n", car_names[ci]);
                    return 95;
                }
                id<MTLTexture> couts[9];
                void *cout_ptrs[9];
                for (uint32_t i = 0; i < gen; ++i) {
                    couts[i] = [device newTextureWithDescriptor:rgba_desc];
                    cout_ptrs[i] = (__bridge void *)couts[i];
                }
                id<MTLCommandBuffer> ccb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(cctx, (__bridge void *)ccb, &car_inputs,
                                            cout_ptrs, gen)) {
                    fprintf(stderr, "FAIL: fast-car burst encode failed (%s)\n", car_names[ci]);
                    return 96;
                }
                [ccb commit];
                [ccb waitUntilCompleted];
                for (uint32_t i = 0; i < gen; ++i) {
                    const float frac = (float)(i + 1u) / (float)M;
                    const bool is_extrap = (car_modes[ci] == METAL_MFG_MODE_EXTRAPOLATE);
                    const float t_gt = is_extrap ? (1.0f + frac) : frac;
                    render_car12_scene(gt_cpu, NULL, NULL, W, H, t_gt);
                    [couts[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                    const float expected_cx = CAR12_CENTER_X0 + t_gt * CAR12_DX;
                    double centroid = red_car_centroid_x(out_cpu, W,
                                                          (uint32_t)CAR12_Y0,
                                                          (uint32_t)(CAR12_Y0 + CAR12_H));
                    double cent_err = fabs(centroid - (double)expected_cx);
                    if (cent_err > car12_max_centroid_err[ci]) {
                        car12_max_centroid_err[ci] = cent_err;
                    }
                    // Car-body masked PSNR using an eroded geometric mask buffer.
                    static uint8_t car_mask[1920 * 1080];
                    memset(car_mask, 0, (size_t)W * H);
                    const uint32_t mx0 = (uint32_t)fmaxf(0.0f, expected_cx - 0.5f * CAR12_W + 4.0f);
                    const uint32_t mx1 = (uint32_t)fminf((float)W, expected_cx + 0.5f * CAR12_W - 4.0f);
                    const uint32_t my0 = (uint32_t)(CAR12_Y0 + 4.0f);
                    const uint32_t my1 = (uint32_t)(CAR12_Y0 + CAR12_H - 4.0f);
                    for (uint32_t y = my0; y < my1; ++y) {
                        for (uint32_t x = mx0; x < mx1; ++x) {
                            car_mask[(size_t)y * W + x] = 1u;
                        }
                    }
                    double psnr = compute_psnr_mask(out_cpu, gt_cpu, W, H, car_mask);
                    if (psnr < car12_min_psnr[ci]) car12_min_psnr[ci] = psnr;
                    if (is_extrap) {
                        printf("  v1.2 fast-car %s alpha=%.2f: centroid=%.2f expected=%.2f err=%.2f px | body_PSNR=%.2f dB\n",
                               car_names[ci], frac, centroid, expected_cx, cent_err, psnr);
                    }
                }
                printf("  v1.2 fast-car %s (60 px/frame): min_body_PSNR=%.2f dB | max_centroid_err=%.2f px\n",
                       car_names[ci], car12_min_psnr[ci], car12_max_centroid_err[ci]);
                if (car_modes[ci] == METAL_MFG_MODE_INTERPOLATE) {
                    const double psnr_gate = (M == 4u) ? 34.0 : 32.0;
                    if (car12_min_psnr[ci] < psnr_gate) {
                        fprintf(stderr, "FAIL: fast-car %s body PSNR %.2f dB < %.1f dB\n",
                                car_names[ci], car12_min_psnr[ci], psnr_gate);
                        return 97;
                    }
                    if (car12_max_centroid_err[ci] > 1.5) {
                        fprintf(stderr, "FAIL: fast-car %s centroid error %.2f px > 1.5 px\n",
                                car_names[ci], car12_max_centroid_err[ci]);
                        return 98;
                    }
                } else {
                    if (car12_max_centroid_err[ci] > 2.5) {
                        fprintf(stderr, "FAIL: fast-car %s centroid error %.2f px > 2.5 px\n",
                                car_names[ci], car12_max_centroid_err[ci]);
                        return 99;
                    }
                }
                metal_mfg_destroy(cctx);
            }
        }

        // ---- v1.2 Test 13: driving car + dynamic stationary road shadow ----
        {
            render_car13_scene(prev_cpu, NULL, NULL, W, H, 0.0f);
            render_car13_scene(curr_cpu, depth_cpu, mv_cpu, W, H, 1.0f);
            id<MTLTexture> sh_tex_prev = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> sh_tex_curr = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> sh_tex_depth = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> sh_tex_mv = [device newTextureWithDescriptor:mv_desc];
            [sh_tex_prev replaceRegion:region mipmapLevel:0 withBytes:prev_cpu bytesPerRow:W * 4];
            [sh_tex_curr replaceRegion:region mipmapLevel:0 withBytes:curr_cpu bytesPerRow:W * 4];
            [sh_tex_depth replaceRegion:region mipmapLevel:0 withBytes:depth_cpu bytesPerRow:W * sizeof(float)];
            [sh_tex_mv replaceRegion:region mipmapLevel:0 withBytes:mv_cpu bytesPerRow:W * 2 * sizeof(float)];
            MetalMfgFrameInputs sh_inputs = {
                .color_prev = (__bridge void *)sh_tex_prev,
                .color_curr = (__bridge void *)sh_tex_curr,
                .depth_curr = (__bridge void *)sh_tex_depth,
                .motion_vectors = (__bridge void *)sh_tex_mv,
            };
            MetalMfgConfig shcfg = {
                .width = W,
                .height = H,
                .multiplier = 4,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
                .mode = METAL_MFG_MODE_INTERPOLATE,
            };
            MetalMfgContext *shctx = metal_mfg_create((__bridge void *)device, &shcfg);
            if (!shctx) {
                fprintf(stderr, "FAIL: shadow test context create failed\n");
                return 100;
            }
            id<MTLTexture> shouts[3];
            void *shout_ptrs[3];
            for (uint32_t i = 0; i < 3; ++i) {
                shouts[i] = [device newTextureWithDescriptor:rgba_desc];
                shout_ptrs[i] = (__bridge void *)shouts[i];
            }
            id<MTLCommandBuffer> shcb = [queue commandBuffer];
            if (!metal_mfg_encode_burst(shctx, (__bridge void *)shcb, &sh_inputs, shout_ptrs, 3)) {
                fprintf(stderr, "FAIL: shadow test burst encode failed\n");
                return 101;
            }
            [shcb commit];
            [shcb waitUntilCompleted];
            double shadow_min_psnr = 999.0;
            double out_min_psnr = 999.0;
            double out_max_mean_diff = 0.0;
            for (uint32_t i = 0; i < 3; ++i) {
                const float t = (float)(i + 1) / 4.0f;
                render_car13_scene(gt_cpu, NULL, NULL, W, H, t);
                [shouts[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                double sh_psnr = 0.0, sh_mdiff = 0.0;
                compute_psnr_rect(out_cpu, gt_cpu, W,
                                  CAR13_SHADOW_X0, CAR13_SHADOW_X1,
                                  CAR13_SHADOW_Y0, CAR13_SHADOW_Y1,
                                  &sh_psnr, &sh_mdiff);
                double l_psnr = 0.0, l_mdiff = 0.0;
                compute_psnr_rect(out_cpu, gt_cpu, W, 700u, 770u,
                                  CAR13_SHADOW_Y0, CAR13_SHADOW_Y1,
                                  &l_psnr, &l_mdiff);
                double r_psnr = 0.0, r_mdiff = 0.0;
                compute_psnr_rect(out_cpu, gt_cpu, W, 1150u, 1220u,
                                  CAR13_SHADOW_Y0, CAR13_SHADOW_Y1,
                                  &r_psnr, &r_mdiff);
                if (sh_psnr < shadow_min_psnr) shadow_min_psnr = sh_psnr;
                if (l_psnr < out_min_psnr) out_min_psnr = l_psnr;
                if (r_psnr < out_min_psnr) out_min_psnr = r_psnr;
                if (fabs(l_mdiff) > out_max_mean_diff) out_max_mean_diff = fabs(l_mdiff);
                if (fabs(r_mdiff) > out_max_mean_diff) out_max_mean_diff = fabs(r_mdiff);
                printf("  v1.2 dynamic-shadow x4 t=%.2f: shadow_PSNR=%.2f dB | left_zone PSNR=%.2f dB meanDelta=%.2f | right_zone PSNR=%.2f dB meanDelta=%.2f\n",
                       t, sh_psnr, l_psnr, l_mdiff, r_psnr, r_mdiff);
                if (sh_psnr < 28.0) {
                    fprintf(stderr, "FAIL: dynamic-shadow footprint PSNR %.2f dB < 28.0 dB at t=%.2f\n",
                            sh_psnr, t);
                    return 102;
                }
                if (l_psnr < 30.0 || r_psnr < 30.0 ||
                    fabs(l_mdiff) >= 8.0 || fabs(r_mdiff) >= 8.0) {
                    fprintf(stderr, "FAIL: dynamic-shadow ghost outside footprint at t=%.2f "
                                    "(leftPSNR=%.2f rightPSNR=%.2f leftDelta=%.2f rightDelta=%.2f)\n",
                            t, l_psnr, r_psnr, l_mdiff, r_mdiff);
                    return 103;
                }
            }
            printf("  v1.2 dynamic-shadow x4 summary: min_shadow_PSNR=%.2f dB | min_outside_PSNR=%.2f dB | max_outside_meanDelta=%.2f\n",
                   shadow_min_psnr, out_min_psnr, out_max_mean_diff);
            metal_mfg_destroy(shctx);
        }

        // ---- v1.4 Test 14: moving traffic shadow on continuous frozen-MV road ----
        {
            render_shadow14_scene(prev_cpu, NULL, NULL, W, H, 0.0f);
            render_shadow14_scene(curr_cpu, depth_cpu, mv_cpu, W, H, 1.0f);
            id<MTLTexture> ms_tex_prev = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> ms_tex_curr = [device newTextureWithDescriptor:rgba_desc];
            id<MTLTexture> ms_tex_depth = [device newTextureWithDescriptor:depth_desc];
            id<MTLTexture> ms_tex_mv = [device newTextureWithDescriptor:mv_desc];
            [ms_tex_prev replaceRegion:region mipmapLevel:0 withBytes:prev_cpu bytesPerRow:W * 4];
            [ms_tex_curr replaceRegion:region mipmapLevel:0 withBytes:curr_cpu bytesPerRow:W * 4];
            [ms_tex_depth replaceRegion:region mipmapLevel:0 withBytes:depth_cpu bytesPerRow:W * sizeof(float)];
            [ms_tex_mv replaceRegion:region mipmapLevel:0 withBytes:mv_cpu bytesPerRow:W * 2 * sizeof(float)];
            MetalMfgFrameInputs ms_inputs = {
                .color_prev = (__bridge void *)ms_tex_prev,
                .color_curr = (__bridge void *)ms_tex_curr,
                .depth_curr = (__bridge void *)ms_tex_depth,
                .motion_vectors = (__bridge void *)ms_tex_mv,
            };
            MetalMfgConfig mscfg = {
                .width = W,
                .height = H,
                .multiplier = 4,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
                .mode = METAL_MFG_MODE_INTERPOLATE,
            };
            MetalMfgContext *msctx = metal_mfg_create((__bridge void *)device, &mscfg);
            if (!msctx) {
                fprintf(stderr, "FAIL: moving-shadow test context create failed\n");
                return 104;
            }
            id<MTLTexture> msouts[3];
            void *msout_ptrs[3];
            for (uint32_t i = 0; i < 3; ++i) {
                msouts[i] = [device newTextureWithDescriptor:rgba_desc];
                msout_ptrs[i] = (__bridge void *)msouts[i];
            }
            id<MTLCommandBuffer> mscb = [queue commandBuffer];
            if (!metal_mfg_encode_burst(msctx, (__bridge void *)mscb, &ms_inputs, msout_ptrs, 3)) {
                fprintf(stderr, "FAIL: moving-shadow test burst encode failed\n");
                return 105;
            }
            [mscb commit];
            [mscb waitUntilCompleted];

            const uint32_t probe_x0 = 738u, probe_x1 = 743u;
            const uint32_t probe_y0 = 520u, probe_y1 = 600u;
            const double prev_l = mean_luma_rect(prev_cpu, W, probe_x0, probe_x1, probe_y0, probe_y1);
            const double curr_l = mean_luma_rect(curr_cpu, W, probe_x0, probe_x1, probe_y0, probe_y1);
            const double span = curr_l - prev_l; // shadow leaves -> luma rises with t
            if (span < 4.0) {
                fprintf(stderr, "FAIL: moving-shadow probe contrast too small (%.2f)\n", span);
                return 106;
            }
            double smooth_psnr_sum = 0.0, hard_psnr_sum = 0.0;
            double w_est[3] = {0.0, 0.0, 0.0};
            double out_l[3] = {0.0, 0.0, 0.0};
            for (uint32_t i = 0; i < 3; ++i) {
                const float t = (float)(i + 1) / 4.0f;
                render_shadow14_scene(gt_cpu, NULL, NULL, W, H, t);
                [msouts[i] getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
                double smooth_psnr = 0.0, smooth_mdiff = 0.0;
                compute_psnr_rect(out_cpu, gt_cpu, W, 680u, 1080u, 400u, 740u,
                                  &smooth_psnr, &smooth_mdiff);
                const uint8_t *hard_px = (t < 0.5f) ? prev_cpu : curr_cpu;
                double hard_psnr = 0.0, hard_mdiff = 0.0;
                compute_psnr_rect(hard_px, gt_cpu, W, 680u, 1080u, 400u, 740u,
                                  &hard_psnr, &hard_mdiff);
                smooth_psnr_sum += smooth_psnr;
                hard_psnr_sum += hard_psnr;
                out_l[i] = mean_luma_rect(out_cpu, W, probe_x0, probe_x1, probe_y0, probe_y1);
                w_est[i] = (out_l[i] - prev_l) / span;
                printf("  v1.4 moving-shadow x4 t=%.2f: smooth_PSNR=%.2f dB vs hard_snap=%.2f dB | probe_luma=%.2f (prev=%.2f curr=%.2f) blend_curr=%.3f\n",
                       t, smooth_psnr, hard_psnr, out_l[i], prev_l, curr_l, w_est[i]);
                if (smooth_psnr < hard_psnr + 0.5) {
                    fprintf(stderr, "FAIL: moving-shadow smooth PSNR %.2f dB not better than hard snap %.2f dB at t=%.2f\n",
                            smooth_psnr, hard_psnr, t);
                    return 107;
                }
                if (smooth_psnr < 35.0) {
                    fprintf(stderr, "FAIL: moving-shadow PSNR %.2f dB < 35.0 dB at t=%.2f\n",
                            smooth_psnr, t);
                    return 108;
                }
            }
            // Smooth monotonic brightness evolution (no t=0.25 -> t=0.50 binary snap):
            // a hard binary snap gives weights {0, 1, 1} (100% jump then flat).
            if (!(out_l[0] < out_l[1] && out_l[1] < out_l[2])) {
                fprintf(stderr, "FAIL: moving-shadow brightness not monotonic (%.2f, %.2f, %.2f)\n",
                        out_l[0], out_l[1], out_l[2]);
                return 109;
            }
            if (!(w_est[0] > 0.03 && w_est[0] < 0.40 &&
                  w_est[1] > 0.35 && w_est[1] < 0.95 &&
                  w_est[2] > w_est[1] + 0.03 && w_est[2] < 0.98 &&
                  fabs(w_est[1] - w_est[0]) < 0.85)) {
                fprintf(stderr, "FAIL: moving-shadow blend weights snap (w=%.3f, %.3f, %.3f)\n",
                        w_est[0], w_est[1], w_est[2]);
                return 110;
            }
            printf("  v1.4 moving-shadow x4 summary: avg smooth_PSNR=%.2f dB vs hard_snap=%.2f dB (gain=%.2f dB) | blend_curr=%.3f -> %.3f -> %.3f monotonic=%s\n",
                   smooth_psnr_sum / 3.0, hard_psnr_sum / 3.0,
                   (smooth_psnr_sum - hard_psnr_sum) / 3.0,
                   w_est[0], w_est[1], w_est[2], "yes");
            metal_mfg_destroy(msctx);
        }

        // ---- v1.5 Test 15: 2560x1440 RGBA16Float HDR interpolation gate ----
        {
            const uint32_t HW = 2560, HH = 1440;
            const size_t hpix = (size_t)HW * (size_t)HH;
            uint16_t *h_prev = malloc(hpix * 4 * sizeof(uint16_t));
            uint16_t *h_curr = malloc(hpix * 4 * sizeof(uint16_t));
            uint16_t *h_gt = malloc(hpix * 4 * sizeof(uint16_t));
            uint16_t *h_out = malloc(hpix * 4 * sizeof(uint16_t));
            float *h_depth = malloc(hpix * sizeof(float));
            float *h_mv = malloc(hpix * 2 * sizeof(float));
            if (!h_prev || !h_curr || !h_gt || !h_out || !h_depth || !h_mv) {
                fprintf(stderr, "FAIL: HDR test allocation failed\n");
                return 111;
            }
            render_hdr15_scene(h_prev, NULL, NULL, HW, HH, 0.0f);
            render_hdr15_scene(h_curr, h_depth, h_mv, HW, HH, 1.0f);

            MTLTextureDescriptor *hdr_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                   width:HW height:HH mipmapped:NO];
            hdr_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            hdr_desc.storageMode = MTLStorageModeShared;
            MTLTextureDescriptor *hdr_depth_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:HW height:HH mipmapped:NO];
            hdr_depth_desc.usage = MTLTextureUsageShaderRead;
            hdr_depth_desc.storageMode = MTLStorageModeShared;
            MTLTextureDescriptor *hdr_mv_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:HW height:HH mipmapped:NO];
            hdr_mv_desc.usage = MTLTextureUsageShaderRead;
            hdr_mv_desc.storageMode = MTLStorageModeShared;

            id<MTLTexture> h_tex_prev = [device newTextureWithDescriptor:hdr_desc];
            id<MTLTexture> h_tex_curr = [device newTextureWithDescriptor:hdr_desc];
            id<MTLTexture> h_tex_depth = [device newTextureWithDescriptor:hdr_depth_desc];
            id<MTLTexture> h_tex_mv = [device newTextureWithDescriptor:hdr_mv_desc];
            MTLRegion hregion = MTLRegionMake2D(0, 0, HW, HH);
            [h_tex_prev replaceRegion:hregion mipmapLevel:0 withBytes:h_prev bytesPerRow:HW * 4 * sizeof(uint16_t)];
            [h_tex_curr replaceRegion:hregion mipmapLevel:0 withBytes:h_curr bytesPerRow:HW * 4 * sizeof(uint16_t)];
            [h_tex_depth replaceRegion:hregion mipmapLevel:0 withBytes:h_depth bytesPerRow:HW * sizeof(float)];
            [h_tex_mv replaceRegion:hregion mipmapLevel:0 withBytes:h_mv bytesPerRow:HW * 2 * sizeof(float)];

            MetalMfgFrameInputs h_inputs = {
                .color_prev = (__bridge void *)h_tex_prev,
                .color_curr = (__bridge void *)h_tex_curr,
                .depth_curr = (__bridge void *)h_tex_depth,
                .motion_vectors = (__bridge void *)h_tex_mv,
            };
            MetalMfgConfig h_cfg = {
                .width = HW,
                .height = HH,
                .multiplier = 4,
                .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
                .mv_scale_x = 1.0f,
                .mv_scale_y = 1.0f,
                .reversed_z = true,
                .mode = METAL_MFG_MODE_INTERPOLATE,
            };
            MetalMfgContext *h_ctx = metal_mfg_create((__bridge void *)device, &h_cfg);
            if (!h_ctx) {
                fprintf(stderr, "FAIL: HDR test context create failed\n");
                return 112;
            }
            id<MTLTexture> h_outs[3];
            void *h_out_ptrs[3];
            for (uint32_t i = 0; i < 3; ++i) {
                h_outs[i] = [device newTextureWithDescriptor:hdr_desc];
                h_out_ptrs[i] = (__bridge void *)h_outs[i];
            }
            // Warmup then measure the exact 2560x1440 RGBA16Float x4 GPU burst.
            id<MTLCommandBuffer> hwcb = [queue commandBuffer];
            if (!metal_mfg_encode_burst(h_ctx, (__bridge void *)hwcb, &h_inputs, h_out_ptrs, 3)) {
                fprintf(stderr, "FAIL: HDR test burst encode failed\n");
                return 113;
            }
            [hwcb commit];
            [hwcb waitUntilCompleted];
            double hdr_burst_ms = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                id<MTLCommandBuffer> hcb = [queue commandBuffer];
                if (!metal_mfg_encode_burst(h_ctx, (__bridge void *)hcb, &h_inputs, h_out_ptrs, 3)) {
                    fprintf(stderr, "FAIL: HDR test timed burst encode failed\n");
                    return 114;
                }
                [hcb commit];
                [hcb waitUntilCompleted];
                double ms = (hcb.GPUEndTime - hcb.GPUStartTime) * 1000.0;
                if (ms > 0.0 && ms < hdr_burst_ms) hdr_burst_ms = ms;
            }

            double min_tm_psnr = 999.0;
            double min_peak = 999.0;
            uint64_t min_bright = UINT64_MAX;
            for (uint32_t i = 0; i < 3; ++i) {
                const float t = (float)(i + 1u) / 4.0f;
                render_hdr15_scene(h_gt, NULL, NULL, HW, HH, t);
                [h_outs[i] getBytes:h_out bytesPerRow:HW * 4 * sizeof(uint16_t) fromRegion:hregion mipmapLevel:0];
                double peak = 0.0;
                uint64_t bright = 0;
                double psnr = compute_hdr15_tonemap_psnr(h_out, h_gt, HW, HH, 48u, &peak, &bright);
                if (psnr < min_tm_psnr) min_tm_psnr = psnr;
                if (peak < min_peak) min_peak = peak;
                if (bright < min_bright) min_bright = bright;
                printf("  v1.5 Test 15 HDR 2560x1440 RGBA16Float x4 INTERP t=%.2f: tone_map_PSNR=%.2f dB | peak=%.3f linear | bright_px(>3.5)=%llu\n",
                       (double)t, psnr, peak, (unsigned long long)bright);
                if (psnr < 42.0) {
                    fprintf(stderr, "FAIL: HDR tone-mapped PSNR %.2f dB < 42.0 dB at t=%.2f\n",
                            psnr, (double)t);
                    return 115;
                }
                if (peak < 3.8) {
                    fprintf(stderr, "FAIL: HDR highlights clamped/lost (peak %.3f < 3.8 linear) at t=%.2f\n",
                            peak, (double)t);
                    return 116;
                }
                if (bright == 0) {
                    fprintf(stderr, "FAIL: HDR bright peaks (>3.5 linear) missing at t=%.2f\n",
                            (double)t);
                    return 117;
                }
            }
            printf("  v1.5 Test 15 HDR 2560x1440 RGBA16Float x4 INTERP summary: burst_gpu=%.3f ms | min_tone_map_PSNR=%.2f dB | min_peak=%.3f linear | min_bright_px(>3.5)=%llu | zero [0,1] clamping\n",
                   hdr_burst_ms, min_tm_psnr, min_peak, (unsigned long long)min_bright);
            metal_mfg_destroy(h_ctx);
            free(h_prev);
            free(h_curr);
            free(h_gt);
            free(h_out);
            free(h_depth);
            free(h_mv);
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
