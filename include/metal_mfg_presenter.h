#ifndef METAL_MFG_PRESENTER_H
#define METAL_MFG_PRESENTER_H

#include "metal_mfg.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalMfgPresenter MetalMfgPresenter;

typedef struct MetalMfgPresenterStats {
    uint64_t frames_presented;       // total drawables presented (intermediates + real)
    uint64_t frames_submitted;       // total successful submit() calls
    uint64_t stale_drops;            // intermediate frames skipped due to a newer real frame
    uint64_t monotonic_violations;   // must stay 0
    uint64_t intermediates_presented;
    uint64_t real_frames_presented;
    double last_gpu_ms;              // GPU time of the most recent interpolation burst
    double last_submit_cpu_ms;       // CPU time spent in the most recent submit()
    uint32_t active_multiplier;      // 1..6 (1 = pass-through real frames)
} MetalMfgPresenterStats;

// Create a single-owner presenter bound to an existing id<MTLDevice>, id<MTLCommandQueue>
// and CAMetalLayer. The presenter takes exclusive ownership of drawable presentation on the
// layer (maximumDrawableCount = 3) and drives all work on one dedicated serial GCD queue.
//
// Passing ca_metal_layer == NULL creates a headless presenter: interpolation bursts and the
// monotonic presentation state machine still run (pacing simulated with the requested frame
// interval), but no drawable is acquired or rendered. This is intended for deterministic tests.
//
// cfg->multiplier may be 1..6; 1 is a real-frame pass-through (no interpolated frames).
MetalMfgPresenter *metal_mfg_presenter_create(
    void *mtl_device,
    void *mtl_queue,
    void *ca_metal_layer,
    const MetalMfgConfig *cfg
);

// Stops the presenter queue (draining/skipping in-flight work) and releases all resources.
void metal_mfg_presenter_destroy(MetalMfgPresenter *p);

// Snapshot the frame inputs into a private ring slot and enqueue the burst + ordered
// presentation on the presenter's serial queue. Returns immediately (non-blocking).
// optional_ui_tex is composited un-warped on top of every presented frame.
// frame_interval_s is the real input frame interval (e.g. 1/30); output frames are spaced
// by frame_interval_s / multiplier via presentDrawable:afterMinimumDuration:.
bool metal_mfg_presenter_submit(
    MetalMfgPresenter *p,
    const MetalMfgFrameInputs *inputs,
    void *optional_ui_tex,
    double frame_interval_s
);

void metal_mfg_presenter_get_stats(const MetalMfgPresenter *p, MetalMfgPresenterStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif // METAL_MFG_PRESENTER_H
