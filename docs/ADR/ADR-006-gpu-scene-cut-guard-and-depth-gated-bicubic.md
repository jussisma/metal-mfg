# ADR-006: GPU Scene-Cut Guard, Depth-Gated Bicubic & Adaptive High-Alpha Damping (`v0.9.0`)

- **Status:** Accepted (implemented in v0.9.0)
- **Date:** 2026-12-15

## Context

v0.8.0 shipped 5-tap Catmull-Rom bicubic resampling plus second-order x10
extrapolation. Three issues remained for production playback and high
multipliers:

1. **Bicubic bandwidth and edge reach.** `mfg_extrapolate_frame` ran the 5-tap
   bicubic unconditionally, including on sharp depth/MV silhouettes and on
   zero/near-integer texel offsets where a single hardware bilinear tap is
   exact. On the synthetic x4 extrapolation benchmark this dropped quality
   from the v0.7 `39.05 dB` to `38.15 dB` and added texture bandwidth to
   `x8`/`x10` bursts.
2. **Camera cuts / teleports.** Real scenes occasionally feed unrelated
   `color_prev` and `color_curr` frames with giant or zero motion vectors.
   Warping across that discontinuity produces one smeared/melted transition
   frame in both interpolation and extrapolation.
3. **High-alpha silhouettes.** At `x8`/`x10` (`alpha = 0.7..0.9`), a pixel on
   a high-divergence silhouette can ring or tear when extrapolated at full
   alpha.

## Decision

1. **Depth-edge-gated bicubic + sub-pixel fast path.**
   - In `mfg_extrapolate_frame`, the 5-tap bicubic is used only when
     `!hole_disoccluded && depth_edge < 0.05f && mv_div_px < 1.5f` **and** the
     fractional texel offset exceeds `0.06 px` in either axis; otherwise the
     kernel takes the fast single hardware bilinear tap.
   - `mfg_sample_bicubic5` and the mirrored-blur OOB path accumulate in
     `half3` / `half` intermediates to reduce register pressure and improve
     ALU occupancy.
   - The 2nd-order acceleration correction is restricted to smooth low-
     divergence pixels (`!hole_disoccluded && depth_edge < 0.05 &&
     mv_div_px < 1.5`) so previous-frame MV sampling across a silhouette does
     not corrupt edges during constant-velocity motion.
2. **Automatic GPU scene-cut / camera-teleport guard.**
   - Added `kernel void mfg_scene_cut_probe`: one threadgroup of `32×18 = 576`
     threads, parallel reduction in threadgroup memory, 16-byte
     `MfgCutState { uint is_cut; float mean_residual; float mean_luma_diff;
     uint pad; }`. It computes the motion-compensated photometric residual and
     the unwarped residual from 576 hash-scattered frame samples and triggers
     only when both exceed `0.28f`. In isolation the probe dispatch measures
     `0.021 ms` best-of-50 at 1080p.
   - `MfgCutState` is written to a shared device buffer consumed directly on
     the GPU by both `mfg_interpolate_frame` and `mfg_extrapolate_frame`
     (`constant MfgCutState *cut_state [[buffer(1)]]`), so there is **no CPU
     readback stall**. When `is_cut != 0`, both kernels output crisp
     `color_curr` at the current pixel with zero smear.
   - `MetalMfgConfig` gains `bool disable_scene_cut_guard;` (default `false`,
     so zero-initialized configs are protected automatically).
     `MetalMfgStats` gains `uint64_t scene_cuts_detected;`, updated
     asynchronously in a command-buffer completion handler.
   - The guard uses prepared MVs (including the optical-flow fallback) via
     `mv_prepared`, and the threshold requires both warped and unwrapped
     residuals to be high so a fast 60 px/frame pan with valid MVs (low
     warped residual) never false-triggers.
3. **Adaptive confidence damping for high-alpha silhouettes.**
   - In `mfg_extrapolate_frame`, when `!hole_disoccluded && alpha > 0.5 &&
     mv_div_px > 4.0`, an edge confidence `smoothstep(4.0, 48.0, mv_div_px)`
     drives `alpha_eff = mix(alpha, alpha * 0.85f, edge_conf)` so high-alpha
     silhouettes damp slightly instead of tearing.
   - The damped sample is clamped to the 3×3 `color_curr` neighbourhood
     gamut at the source location to suppress ringing.
4. **Version, tests, benchmark and documentation.**
   - Bumped `METAL_MFG_VERSION_MINOR` to `9`, string to `"0.9.0"`.
   - `tests/test_mfg_gpu.m` adds:
     - scene-cut guard tests for `x4 INTERPOLATE` and `x10 EXTRAPOLATE` with
       unrelated checkerboard/gradient frames and bogus huge MVs, asserting
       detection, default-on behavior, and `min_PSNR = 99.00 dB` vs
       `color_curr` (threshold `> 55 dB`);
     - a disabled-guard control asserting no detection and a smeared frame
       (`12.64 dB`);
     - a normal fast `60 px/frame` pan false-positive check for both modes
       (`0` cuts);
     - an `x4` extrapolation interior PSNR recovery assertion
       (`>= 38.8 dB`).
   - `tools/mfg_bench.m` adds a scene-cut guard sanity block (cut detection +
     bypass frame equality) and tracks false triggers across the full
     `x2..x10` table.

## Verification

Command: `make clean && MFG_SHARED_GPU=1 make test && make bench`
(Apple M4 Max, 1080p, universal `arm64 + x86_64` dylib, 0 warnings/0 errors
under `-Wall -Wextra -Werror`).

Key measured results:

- `EXTRAPOLATE x4`: interior PSNR `38.15 -> 38.86 dB` (`+0.71 dB`, above the
  `38.8 dB` recovery floor).
- `EXTRAPOLATE x10`: interior PSNR `38.17 -> 38.68 dB`; burst GPU time
  `1.482 -> 1.341 ms` (`0.165 -> 0.149 ms/frame`) in the benchmark table.
- Scene-cut guard `x4 INTERPOLATE`: `scene_cuts_detected=1`, all 3 frames
  match `color_curr` at `min_PSNR=99.00 dB`.
- Scene-cut guard `x10 EXTRAPOLATE`: `scene_cuts_detected=1`, all 9 frames
  match `color_curr` at `min_PSNR=99.00 dB`.
- Guard disabled control: `scene_cuts_detected=0`, smeared frame
  `PSNR=12.64 dB`.
- Fast `60 px/frame` pan false-positive check: `0` cuts for both `x4
  INTERPOLATE` and `x10 EXTRAPOLATE`; `0` false triggers across the benchmark
  table.
- Isolated `mfg_scene_cut_probe` dispatch at 1080p: `0.021 ms` best of 50
  (`< 0.03 ms`).
- `wide-hole x10 extrap`: `foreground_stretch_leaks=0` over the `41 904 px`
  masked vacated strip; `max_luma=116.9`; `strip_PSNR=23.94 dB` (raw 1-pixel
  boundary count `1636`, informational).
- `accelerating-pan x10 extrap`: 2nd-order remains `+1.14 dB` over 1st-order.

Full exact test and benchmark output is recorded in
[`docs/CHRONICLE.md`](../CHRONICLE.md) under `v0.9.0`.

## Consequences

- Smooth-interior high-frequency textures keep 5-tap Catmull-Rom sharpness,
  while silhouettes and near-integer/zero offsets use one bilinear tap and
  avoid bicubic ringing/bandwidth; `x10` extrapolation burst GPU time improves
  from `1.482 ms` to `1.341 ms` in the benchmark.
- Scene cuts / teleports are handled entirely on the GPU without CPU readback;
  zero-initialized configs get protection automatically and can opt out with
  `disable_scene_cut_guard`.
- High-alpha silhouettes are slightly damped and gamut-clamped; threshold
  ordering (`<0.08` fast motion vs `>0.28` cut) leaves >3x headroom.
- `scene_cuts_detected` is eventually visible after command buffer completion;
  callers polling stats immediately after commit should wait for completion.
