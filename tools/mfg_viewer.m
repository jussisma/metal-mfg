#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <CoreText/CoreText.h>
#include "metal_mfg.h"
#include "metal_mfg_presenter.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t kSceneW = 960;
static const uint32_t kSceneH = 540;
static const double kSourceFps = 30.0;

typedef struct SceneParams {
    uint32_t width;
    uint32_t height;
    float time;
    float prev_time;
} SceneParams;

// Embedded MSL 3.2 procedural 3D scene kernel (exact analytical motion vectors).
static const char kSceneKernel[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct SceneParams {\n"
    "    uint width;\n"
    "    uint height;\n"
    "    float time;\n"
    "    float prev_time;\n"
    "};\n"
    "static inline float3 rot_x(float a, float3 p) {\n"
    "    float c = cos(a), s = sin(a);\n"
    "    return float3(p.x, c * p.y - s * p.z, s * p.y + c * p.z);\n"
    "}\n"
    "static inline float3 rot_y(float a, float3 p) {\n"
    "    float c = cos(a), s = sin(a);\n"
    "    return float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);\n"
    "}\n"
    "static inline float3 cube_center(float t) {\n"
    "    return float3(0.35f * sin(t * 1.3f), 0.18f * cos(t * 1.7f), 0.0f);\n"
    "}\n"
    "static inline float3 sphere_center(float t) {\n"
    "    return float3(-0.78f + 0.24f * cos(t * 1.15f), 0.38f * sin(t * 1.35f),\n"
    "                  0.32f + 0.16f * sin(t * 0.9f));\n"
    "}\n"
    "static inline float3 cube_rot(float t, float3 p) {\n"
    "    float ax = 0.40f + 0.55f * t;\n"
    "    float ay = 0.22f + 0.72f * t;\n"
    "    return rot_y(ay, rot_x(ax, p));\n"
    "}\n"
    "static inline float3 cube_rot_inv(float t, float3 p) {\n"
    "    float ax = 0.40f + 0.55f * t;\n"
    "    float ay = 0.22f + 0.72f * t;\n"
    "    return rot_x(-ax, rot_y(-ay, p));\n"
    "}\n"
    "static inline bool intersect_box(float3 ro, float3 rd, float s,\n"
    "                                 thread float &t_hit, thread int &axis,\n"
    "                                 thread float &sign) {\n"
    "    float tmin = -1e9f, tmax = 1e9f;\n"
    "    int hit_axis = -1; float hit_sign = 0.0f;\n"
    "    for (int i = 0; i < 3; ++i) {\n"
    "        float o = ro[i], d = rd[i];\n"
    "        if (abs(d) < 1e-6f) {\n"
    "            if (abs(o) > s) return false;\n"
    "        } else {\n"
    "            float t1 = (-s - o) / d;\n"
    "            float t2 = ( s - o) / d;\n"
    "            float lo = min(t1, t2);\n"
    "            float hi = max(t1, t2);\n"
    "            if (lo > tmin) { tmin = lo; hit_axis = i; hit_sign = (d > 0.0f) ? -1.0f : 1.0f; }\n"
    "            tmax = min(tmax, hi);\n"
    "            if (tmin > tmax) return false;\n"
    "        }\n"
    "    }\n"
    "    float th = (tmin > 0.0f) ? tmin : tmax;\n"
    "    if (th <= 0.0f) return false;\n"
    "    t_hit = th; axis = hit_axis; sign = hit_sign;\n"
    "    return true;\n"
    "}\n"
    "static inline bool intersect_sphere(float3 ro, float3 rd, float3 c, float r,\n"
    "                                    thread float &t_hit) {\n"
    "    float3 oc = ro - c;\n"
    "    float b = dot(oc, rd);\n"
    "    float cc = dot(oc, oc) - r * r;\n"
    "    float disc = b * b - cc;\n"
    "    if (disc < 0.0f) return false;\n"
    "    float sd = sqrt(disc);\n"
    "    float t = -b - sd;\n"
    "    if (t <= 0.0f) t = -b + sd;\n"
    "    if (t <= 0.0f) return false;\n"
    "    t_hit = t;\n"
    "    return true;\n"
    "}\n"
    "kernel void mfg_scene(\n"
    "    texture2d<float, access::write> out_color [[texture(0)]],\n"
    "    texture2d<float, access::write> out_depth [[texture(1)]],\n"
    "    texture2d<float, access::write> out_mv [[texture(2)]],\n"
    "    constant SceneParams &sp [[buffer(0)]],\n"
    "    uint2 gid [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (gid.x >= sp.width || gid.y >= sp.height) return;\n"
    "    float t = sp.time;\n"
    "    float tp = sp.prev_time;\n"
    "    float2 res = float2(float(sp.width), float(sp.height));\n"
    "    float aspect = res.x / res.y;\n"
    "    float2 pix = float2(gid) + 0.5f;\n"
    "    float ndc_x = (pix.x / res.x) * 2.0f - 1.0f;\n"
    "    float ndc_y = 1.0f - (pix.y / res.y) * 2.0f;\n"
    "    const float3 cam = float3(0.0f, 0.0f, 3.0f);\n"
    "    const float fov = 0.55f;\n"
    "    float3 rd = normalize(float3(ndc_x * aspect * fov, ndc_y * fov, -1.0f));\n"
    "\n"
    "    // Background: parallax wave grid translating right/down over time.\n"
    "    float pan_x = 72.0f * t;\n"
    "    float pan_y = 20.0f * t;\n"
    "    float bx = pix.x - pan_x;\n"
    "    float by = pix.y - pan_y;\n"
    "    float wave = 0.5f + 0.5f * sin(bx * 0.022f) * cos(by * 0.030f);\n"
    "    float grid_x = smoothstep(0.96f, 1.0f, abs(fract(bx / 96.0f) - 0.5f) * 2.0f);\n"
    "    float grid_y = smoothstep(0.96f, 1.0f, abs(fract(by / 96.0f) - 0.5f) * 2.0f);\n"
    "    float3 bg = mix(float3(0.035f, 0.055f, 0.11f), float3(0.10f, 0.18f, 0.34f), wave);\n"
    "    bg += float3(0.28f, 0.36f, 0.55f) * max(grid_x, grid_y) * 0.55f;\n"
    "    float bg_fade = 0.65f + 0.35f * (1.0f - pix.y / res.y);\n"
    "    bg *= bg_fade;\n"
    "\n"
    "    float3 color = bg;\n"
    "    float depth = 0.12f;\n"
    "    float2 mv = float2(-(72.0f * (t - tp)) / res.x, -(20.0f * (t - tp)) / res.y);\n"
    "\n"
    "    // Foreground rotating 3D cube (OBB ray intersection, exact rigid motion vector).\n"
    "    const float cube_half = 0.46f;\n"
    "    float3 cc = cube_center(t);\n"
    "    float3 ro_l = cube_rot_inv(t, cam - cc);\n"
    "    float3 rd_l = cube_rot_inv(t, rd);\n"
    "    float t_cube; int cube_axis = 0; float cube_sign = 0.0f;\n"
    "    bool hit_cube = intersect_box(ro_l, rd_l, cube_half, t_cube, cube_axis, cube_sign);\n"
    "    float3 cube_world = float3(0.0f);\n"
    "    float3 cube_local = float3(0.0f);\n"
    "    if (hit_cube) {\n"
    "        cube_local = ro_l + t_cube * rd_l;\n"
    "        cube_world = cc + cube_rot(t, cube_local);\n"
    "    }\n"
    "\n"
    "    // Orbiting sphere (pure 3D translation, exact motion vector).\n"
    "    const float sphere_r = 0.27f;\n"
    "    float3 sc = sphere_center(t);\n"
    "    float t_sphere;\n"
    "    bool hit_sphere = intersect_sphere(cam, rd, sc, sphere_r, t_sphere);\n"
    "    float3 sphere_world = hit_sphere ? cam + t_sphere * rd : float3(0.0f);\n"
    "\n"
    "    bool use_cube = hit_cube && (!hit_sphere || t_cube <= t_sphere);\n"
    "    bool use_sphere = hit_sphere && !use_cube;\n"
    "    if (use_cube) {\n"
    "        float3 ln = float3(0.0f);\n"
    "        if (cube_axis == 0) ln.x = cube_sign;\n"
    "        else if (cube_axis == 1) ln.y = cube_sign;\n"
    "        else ln.z = cube_sign;\n"
    "        float3 n = normalize(cube_rot(t, ln));\n"
    "        float3 l = normalize(float3(-0.45f, 0.65f, 0.6f));\n"
    "        float ndl = saturate(dot(n, l));\n"
    "        float3 base = float3(0.95f, 0.52f, 0.18f);\n"
    "        if (cube_axis == 1) base = float3(0.90f, 0.32f, 0.20f);\n"
    "        else if (cube_axis == 2) base = float3(0.98f, 0.72f, 0.30f);\n"
    "        float2 face_uv = (cube_axis == 0) ? cube_local.yz : (cube_axis == 1 ? cube_local.xz : cube_local.xy);\n"
    "        float checker = step(0.0f, sin(face_uv.x * 19.0f) * sin(face_uv.y * 19.0f));\n"
    "        float3 surface = base * (0.70f + 0.30f * checker);\n"
    "        color = surface * (0.30f + 0.70f * ndl) + float3(0.12f) * pow(ndl, 8.0f);\n"
    "        depth = clamp(1.15f - 0.27f * length(cube_world - cam), 0.25f, 1.0f);\n"
    "        float3 wp = cube_center(tp) + cube_rot(tp, cube_local);\n"
    "        float3 vp = wp - cam;\n"
    "        float invz = 1.0f / max(-vp.z, 1e-4f);\n"
    "        float nx = (vp.x * invz) / (aspect * fov);\n"
    "        float ny = (vp.y * invz) / fov;\n"
    "        float2 prev_pix = float2((nx * 0.5f + 0.5f) * res.x, (0.5f - ny * 0.5f) * res.y);\n"
    "        mv = (prev_pix - pix) / res;\n"
    "    } else if (use_sphere) {\n"
    "        float3 n = normalize(sphere_world - sc);\n"
    "        float3 l = normalize(float3(0.5f, 0.6f, 0.55f));\n"
    "        float ndl = saturate(dot(n, l));\n"
    "        float3 base = mix(float3(0.12f, 0.62f, 0.78f), float3(0.62f, 0.92f, 0.98f), 0.5f + 0.5f * n.y);\n"
    "        float3 h = normalize(l + normalize(cam - sphere_world));\n"
    "        float spec = pow(saturate(dot(n, h)), 24.0f);\n"
    "        color = base * (0.28f + 0.72f * ndl) + float3(0.85f) * spec;\n"
    "        depth = clamp(1.12f - 0.27f * t_sphere, 0.25f, 1.0f);\n"
    "        float3 wp = sphere_world + (sphere_center(tp) - sphere_center(t));\n"
    "        float3 vp = wp - cam;\n"
    "        float invz = 1.0f / max(-vp.z, 1e-4f);\n"
    "        float nx = (vp.x * invz) / (aspect * fov);\n"
    "        float ny = (vp.y * invz) / fov;\n"
    "        float2 prev_pix = float2((nx * 0.5f + 0.5f) * res.x, (0.5f - ny * 0.5f) * res.y);\n"
    "        mv = (prev_pix - pix) / res;\n"
    "    }\n"
    "    color = saturate(color);\n"
    "    out_color.write(float4(color, 1.0f), gid);\n"
    "    out_depth.write(float4(depth, 0.0f, 0.0f, 1.0f), gid);\n"
    "    out_mv.write(float4(mv.x, mv.y, 0.0f, 0.0f), gid);\n"
    "}\n";

@class ViewerState;

@interface MfgView : NSView
@property (nonatomic, weak) ViewerState *state;
@end

@interface ViewerState : NSObject
{
@public
    NSWindow *window;
    MfgView *view;
    CAMetalLayer *metalLayer;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> scenePSO;
    id<MTLTexture> sceneTex[2];
    id<MTLTexture> depthTex;
    id<MTLTexture> mvTex;
    id<MTLTexture> hudTex;
    uint8_t *hudPixels;
    MetalMfgPresenter *presenter;
    MetalMfgConfig cfg;
    uint32_t multiplier;
    int sceneIndex;
    uint64_t frameIndex;
    double lastHudUpdate;
    double fpsWindowStart;
    uint64_t fpsWindowFrames;
    double measuredFps;
    NSTimer *timer;
}
- (void)tick;
- (void)setMultiplier:(uint32_t)m;
@end

@implementation MfgView
- (CALayer *)makeBackingLayer {
    return [CAMetalLayer layer];
}
- (BOOL)acceptsFirstResponder {
    return YES;
}
- (BOOL)becomeFirstResponder {
    return YES;
}
- (void)keyDown:(NSEvent *)event {
    NSString *chars = event.charactersIgnoringModifiers;
    if (chars.length > 0) {
        unichar c = [chars characterAtIndex:0];
        if (c >= '1' && c <= '6') {
            [self.state setMultiplier:(uint32_t)(c - '0')];
            return;
        }
        if (c == 27) {
            [NSApp terminate:nil];
            return;
        }
    }
    [super keyDown:event];
}
@end


static id<MTLTexture> make_viewer_texture(id<MTLDevice> device, uint32_t w, uint32_t h,
                                          MTLPixelFormat fmt, MTLTextureUsage usage) {
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.usage = usage;
    desc.storageMode = MTLStorageModeShared;
    return [device newTextureWithDescriptor:desc];
}

@implementation ViewerState

- (void)drawHudWithStats:(const MetalMfgPresenterStats *)st {
    if (!hudPixels) hudPixels = (uint8_t *)calloc((size_t)kSceneW * kSceneH * 4, 1);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(hudPixels, kSceneW, kSceneH, 8, kSceneW * 4,
                                             cs, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) return;
    CGContextClearRect(ctx, CGRectMake(0, 0, kSceneW, kSceneH));

    float panel_x = 18.0f;
    float panel_y = (float)kSceneH - 146.0f;
    float panel_w = 720.0f;
    float panel_h = 126.0f;
    CGContextSetRGBFillColor(ctx, 0.02f, 0.03f, 0.05f, 0.72f);
    CGPathRef panelPath = CGPathCreateWithRoundedRect(CGRectMake(panel_x, panel_y, panel_w, panel_h),
                                                      10.0, 10.0, NULL);
    CGContextAddPath(ctx, panelPath);
    CGContextFillPath(ctx);
    CGPathRelease(panelPath);

    char line0[256], line1[256], line2[256], line3[256];
    double out_hz = kSourceFps * (double)(multiplier > 0 ? multiplier : 1);
    snprintf(line0, sizeof(line0),
             "METAL-MFG 144 Hz MONOTONIC PRESENTER  |  mode x%u   (keys 1-6: x1..x6, ESC quit)",
             multiplier);
    snprintf(line1, sizeof(line1),
             "source 30.0 FPS  ->  output %.1f Hz   |   measured scene %.1f FPS",
             out_hz, measuredFps);
    snprintf(line2, sizeof(line2),
             "frames presented %llu   |   stale drops %llu   |   monotonic violations %llu",
             (unsigned long long)st->frames_presented,
             (unsigned long long)st->stale_drops,
             (unsigned long long)st->monotonic_violations);
    snprintf(line3, sizeof(line3),
             "burst GPU %.3f ms   |   submit CPU %.3f ms   |   multiplier x%u",
             st->last_gpu_ms, st->last_submit_cpu_ms, st->active_multiplier);

    const char *lines[4] = { line0, line1, line2, line3 };
    CGColorRef colors[4];
    colors[0] = CGColorCreateSRGB(1.0f, 0.78f, 0.28f, 1.0f);
    colors[1] = CGColorCreateSRGB(0.82f, 0.92f, 1.0f, 1.0f);
    colors[2] = CGColorCreateSRGB(0.82f, 0.92f, 1.0f, 1.0f);
    colors[3] = CGColorCreateSRGB(0.65f, 0.95f, 0.75f, 1.0f);
    CTFontRef font = CTFontCreateWithName(CFSTR("Menlo-Bold"), 16.0, NULL);
    for (int i = 0; i < 4; ++i) {
        CFStringRef str = CFStringCreateWithCString(NULL, lines[i], kCFStringEncodingUTF8);
        if (!str) continue;
        const void *keys[] = { kCTFontAttributeName, kCTForegroundColorAttributeName };
        const void *vals[] = { font, colors[i] };
        CFDictionaryRef attrs = CFDictionaryCreate(NULL, keys, vals, 2,
                                                   &kCFTypeDictionaryKeyCallBacks,
                                                   &kCFTypeDictionaryValueCallBacks);
        CFAttributedStringRef astr = CFAttributedStringCreate(NULL, str, attrs);
        CTLineRef line = CTLineCreateWithAttributedString(astr);
        CGContextSetTextMatrix(ctx, CGAffineTransformIdentity);
        CGContextSetTextPosition(ctx, panel_x + 14.0f, panel_y + panel_h - 25.0f - (float)i * 27.0f);
        CTLineDraw(line, ctx);
        CFRelease(line);
        CFRelease(astr);
        CFRelease(attrs);
        CFRelease(str);
    }
    CFRelease(font);
    for (int i = 0; i < 4; ++i) CGColorRelease(colors[i]);
    CGContextRelease(ctx);

    MTLRegion region = MTLRegionMake2D(0, 0, kSceneW, kSceneH);
    [hudTex replaceRegion:region mipmapLevel:0 withBytes:hudPixels bytesPerRow:kSceneW * 4];
}

- (void)renderSceneAtTime:(float)t into:(id<MTLTexture>)colorTex {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:scenePSO];
    [enc setTexture:colorTex atIndex:0];
    [enc setTexture:depthTex atIndex:1];
    [enc setTexture:mvTex atIndex:2];
    SceneParams sp = {
        .width = kSceneW,
        .height = kSceneH,
        .time = t,
        .prev_time = t - (float)(1.0 / kSourceFps),
    };
    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
    MTLSize grid = MTLSizeMake(kSceneW, kSceneH, 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

- (void)createPresenterWithMultiplier:(uint32_t)m {
    if (presenter) {
        metal_mfg_presenter_destroy(presenter);
        presenter = NULL;
    }
    multiplier = m;
    cfg = (MetalMfgConfig){
        .width = kSceneW,
        .height = kSceneH,
        .multiplier = m,
        .backend = METAL_MFG_BACKEND_COMPUTE_WARP,
        .mv_scale_x = 1.0f,
        .mv_scale_y = 1.0f,
        .reversed_z = true,
    };
    presenter = metal_mfg_presenter_create((__bridge void *)device,
                                           (__bridge void *)queue,
                                           (__bridge void *)metalLayer,
                                           &cfg);
    if (!presenter) {
        fprintf(stderr, "[mfg_viewer] failed to create presenter for x%u\n", m);
    }
    MetalMfgPresenterStats st;
    if (presenter) metal_mfg_presenter_get_stats(presenter, &st);
    else memset(&st, 0, sizeof(st));
    [self drawHudWithStats:&st];
}

- (void)setMultiplier:(uint32_t)m {
    if (m < 1 || m > 6) return;
    [self createPresenterWithMultiplier:m];
}

- (void)tick {
    if (!presenter) return;
    double now = CACurrentMediaTime();
    if (now - lastHudUpdate >= 0.10) {
        lastHudUpdate = now;
        if (now - fpsWindowStart >= 0.5) {
            measuredFps = (double)fpsWindowFrames / (now - fpsWindowStart);
            fpsWindowStart = now;
            fpsWindowFrames = 0;
        }
        MetalMfgPresenterStats st;
        metal_mfg_presenter_get_stats(presenter, &st);
        if (st.frames_presented > 0) [self drawHudWithStats:&st];
    }

    float t = (float)((double)frameIndex / kSourceFps);
    float prev_t = t - (float)(1.0 / kSourceFps);
    id<MTLTexture> curr = sceneTex[sceneIndex];
    id<MTLTexture> prev = sceneTex[1 - sceneIndex];

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:scenePSO];
    [enc setTexture:curr atIndex:0];
    [enc setTexture:depthTex atIndex:1];
    [enc setTexture:mvTex atIndex:2];
    SceneParams sp = {
        .width = kSceneW,
        .height = kSceneH,
        .time = t,
        .prev_time = prev_t,
    };
    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(kSceneW, kSceneH, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    [cb commit];

    MetalMfgFrameInputs inputs = {
        .color_prev = (__bridge void *)prev,
        .color_curr = (__bridge void *)curr,
        .depth_curr = (__bridge void *)depthTex,
        .motion_vectors = (__bridge void *)mvTex,
    };
    if (!metal_mfg_presenter_submit(presenter, &inputs, (__bridge void *)hudTex, 1.0 / kSourceFps)) {
        fprintf(stderr, "[mfg_viewer] presenter submit failed\n");
    }
    sceneIndex = 1 - sceneIndex;
    frameIndex += 1;
    fpsWindowFrames += 1;
}

- (void)start {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "[mfg_viewer] no Metal device available\n");
            exit(1);
        }
        queue = [device newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *copt = [[MTLCompileOptions alloc] init];
        copt.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kSceneKernel]
                                                  options:copt
                                                    error:&err];
        if (!lib) {
            fprintf(stderr, "[mfg_viewer] scene shader compile failed: %s\n",
                    err.localizedDescription.UTF8String);
            exit(1);
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"mfg_scene"];
        scenePSO = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!scenePSO) {
            fprintf(stderr, "[mfg_viewer] scene pipeline failed: %s\n",
                    err.localizedDescription.UTF8String);
            exit(1);
        }

        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        for (int i = 0; i < 2; ++i) {
            sceneTex[i] = make_viewer_texture(device, kSceneW, kSceneH, MTLPixelFormatBGRA8Unorm, usage);
        }
        depthTex = make_viewer_texture(device, kSceneW, kSceneH, MTLPixelFormatR32Float, usage);
        mvTex = make_viewer_texture(device, kSceneW, kSceneH, MTLPixelFormatRG32Float, usage);
        hudTex = make_viewer_texture(device, kSceneW, kSceneH, MTLPixelFormatRGBA8Unorm,
                                     MTLTextureUsageShaderRead);
        hudPixels = (uint8_t *)calloc((size_t)kSceneW * kSceneH * 4, 1);

        NSRect content = NSMakeRect(0, 0, kSceneW, kSceneH);
        window = [[NSWindow alloc] initWithContentRect:content
                                             styleMask:(NSWindowStyleMaskTitled |
                                                        NSWindowStyleMaskClosable |
                                                        NSWindowStyleMaskMiniaturizable)
                                               backing:NSBackingStoreBuffered
                                                 defer:NO];
        window.title = @"metal-mfg 144 Hz Presenter Viewer";
        view = [[MfgView alloc] initWithFrame:content];
        view.state = self;
        view.wantsLayer = YES;
        metalLayer = (CAMetalLayer *)view.layer;
        metalLayer.device = device;
        metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        metalLayer.drawableSize = CGSizeMake(kSceneW, kSceneH);
        metalLayer.contentsScale = 1.0;
        window.contentView = view;
        [window makeFirstResponder:view];
        [window makeKeyAndOrderFront:nil];

        [self renderSceneAtTime:(float)(-1.0 / kSourceFps) into:sceneTex[1]];
        [self renderSceneAtTime:0.0f into:sceneTex[0]];
        sceneIndex = 1; // next tick renders t=1/30 into sceneTex[1], submits prev=sceneTex[0]
        frameIndex = 1;
        fpsWindowStart = CACurrentMediaTime();
        fpsWindowFrames = 0;
        measuredFps = 0.0;
        lastHudUpdate = 0.0;

        [self createPresenterWithMultiplier:4];

        timer = [NSTimer timerWithTimeInterval:1.0 / kSourceFps
                                        target:self
                                      selector:@selector(tick)
                                      userInfo:nil
                                       repeats:YES];
        timer.tolerance = 0.001;
        [[NSRunLoop mainRunLoop] addTimer:timer forMode:NSRunLoopCommonModes];
    }
}

- (void)shutdown {
    [timer invalidate];
    timer = nil;
    if (presenter) {
        metal_mfg_presenter_destroy(presenter);
        presenter = NULL;
    }
    free(hudPixels);
    hudPixels = NULL;
}

@end

@interface ViewerAppDelegate : NSObject <NSApplicationDelegate>
@property (nonatomic, strong) ViewerState *state;
@end

@implementation ViewerAppDelegate
- (void)applicationDidFinishLaunching:(NSNotification *)note {
    (void)note;
    self.state = [[ViewerState alloc] init];
    [self.state start];
    [NSApp activateIgnoringOtherApps:YES];
}
- (void)applicationWillTerminate:(NSNotification *)note {
    (void)note;
    [self.state shutdown];
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    (void)sender;
    return YES;
}
@end

int main(int argc, const char *argv[]) {
    (void)argc;
    (void)argv;
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        ViewerAppDelegate *delegate = [[ViewerAppDelegate alloc] init];
        app.delegate = delegate;
        NSMenu *menuBar = [[NSMenu alloc] init];
        NSMenuItem *appItem = [[NSMenuItem alloc] init];
        [menuBar addItem:appItem];
        NSMenu *appMenu = [[NSMenu alloc] init];
        [appMenu addItemWithTitle:@"Quit metal-mfg viewer"
                           action:@selector(terminate:)
                    keyEquivalent:@"q"];
        appItem.submenu = appMenu;
        app.mainMenu = menuBar;
        [app run];
    }
    return 0;
}
