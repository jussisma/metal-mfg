# ADR-009: Half-Res Atomic Forward MV Splatting & Dynamic Shadow Anchor (v1.2.0)

- **Status:** Accepted & Implemented (`v1.2.0`)
- **Date:** 2026-12-16
- **Related:** `ADR-002`, `ADR-003`, `ADR-007`, `ADR-008`

## Context

Even with `v1.1.0`'s two-frame `depth_prev` occlusion rejection, `±2.5 px` TAA rim guard,
and velocity-gated MV dilation (which eliminated stationary 3rd-person silhouette halos),
two real-world failure modes remained visible on fast-moving scenes (e.g. high-speed
vehicles and moving traffic):

1. **Fast-moving object stutter / half-frame teleport (`t = 0.5` snap):**
   The input motion-vector field lives at `t = 1.0` (`color_curr` screen space). When a
   foreground object moves across the screen by `25–80 px/frame`, at an intermediate pixel
   `uv` where the object belongs at time `t ∈ (0, 1)`, the object has already left `uv` by
   `t = 1.0`. Backward gather from `mv_field(uv)` reads the background/road MV instead of
   the object's MV, hits a photometric mismatch, and falls back to `w_hard = (t < 0.5 ? 0 : 1)`.
   The moving object stays frozen at its `t = 0` location for `t < 0.5` and teleports to
   its `t = 1` location at `t = 0.5` (30 Hz stop-motion stutter on top of a 120–300 FPS
   background). The exact same problem affects forward extrapolation (`t = 1 + α`) when a
   fast foreground object enters pixels occupied by static background at `t = 1.0`.
2. **Dynamic shadow detachment and ghosting on fast-moving surfaces:**
   A shadow cast by a camera-attached object (vehicle or character) onto a fast-scrolling
   road moves at screen-space velocity `~0 px/frame`, while the receiver road geometry writes
   `mv_road ≈ 40–100 px/frame` into the velocity buffer. Warping the shadow pixels with
   `mv_road` stretches/doubles the shadow backward along the road and snaps it back every
   real frame.

## Decision

### 1. Half-Res Atomic Closest-Depth Forward MV Splatting (`t = 1 → t` / `t = 1 → 1 + α`)
Inside the **same** `MTLDispatchTypeConcurrent` compute encoder (zero extra command
encoders, zero per-frame allocations):

- Pre-allocate one private `MTLBuffer` (`splat_buf`) holding up to 9 half-resolution slices
  (`splat_w × splat_h`, halved until both `≤ 1023`, e.g. `960 × 540` at 1080p = `~18.6 MB`).
- Dispatch `mfg_splat_clear` to zero only the active `out_count` slices, followed by
  `mfg_splat_mv_burst` (one thread per `(sx, sy)` reading `mv_prepared` and `depth_curr`
  once, looping over `u = 0..out_count-1`).
- Pack a 32-bit monotonic closer-is-larger priority key + exact 10-bit source cell coordinates:
  ```
  packed = (depth_key_12bit << 20) | ((sy & 0x3FF) << 10) | (sx & 0x3FF)
  ```
  where `depth_key_12bit ∈ [1..4095]` (`0` = empty) uses `sqrt(d_norm)` for monotonic
  reversed-Z / normal-Z precision (or clamped `|mv_px|` when depth is absent).
- For each slice `u`, project `dst_uv = uv_src + shift_u * mv_full` (`shift_u = 1 - t_u`
  for interpolation, `-alpha_u` for extrapolation) and write with hardware-native
  `atomic_fetch_max_explicit(&splat_buf[slice_off + dy * splat_w + dx], packed)`.
- Because stationary foreground objects (`mv = 0`, near depth) ALSO splat at `dst_uv = uv_src`
  with closer depth than fast-moving background behind them, the single `atomic_fetch_max`
  rule handles both stationary foreground over fast background AND fast-moving foreground
  over static/moving background.
- **Zero-halo acceptance gate in `mfg_interpolate_pixel` / `mfg_extrapolate_pixel`:**
  - Read center cell (falling back to the 4 cardinal neighbors only on empty/crack cells)
    and fetch full-precision `mv_fwd` from `mv_prepared` at `src_uv` (zero MV quantization).
  - Hot-path fast exit: only consider `mv_fwd` when BOTH `|mv_fwd_px| > 1.5 px` AND
    `|mv_fwd - mv_back| > 1.5 px`. Stationary 3rd-person silhouettes (`|mv_fwd| ≈ 0`) never
    trigger splat overrides onto fast-orbiting background, preserving `0` floating rim ghosts.
  - Accept `mv_fwd` when in-bounds and either photometrically superior
    (`err_f < 0.70 * err_back && err_f < hi`) OR closer in depth and photometrically
    self-consistent (`splat_closer && err_f < lo * 1.5`), so a fast moving object still wins
    over a flat-colored road where both background and foreground have low photometric error.

### 2. Dynamic Shadow / Reflection Anchor
On continuous-depth, non-occluded surfaces (`!prev_is_occluder && !curr_is_occluder &&
depth_edge < 0.15`) where the warped residual is high (`residual > lo`) and motion is
significant (`|mv_px| > 3.0 px`):

- Sample unwarped `color_prev(uv)` and `color_curr(uv)` and measure `err0`.
- When `err0 << residual` (the shadow/reflection/highlight is stationary at `uv` while the
  underlying road texture slides past), compute a smooth bilateral anchor weight
  `shadow_w = smoothstep(0.55 * residual, 0.20 * residual, err0) * smoothstep(lo, hi, residual) * (1 - saturate(depth_edge * 6))`
  and blend toward `mix(color_prev(uv), color_curr(uv), t)`, attenuating warped-side
  bilateral hole-fill and neighborhood clamping by `(1 - shadow_w)`.
- On normal moving road textures outside shadows, `residual < lo`, so `shadow_w = 0` with
  zero extra texture taps and zero blur.

## Verified Results (`v1.2.0`, Apple M4 Max, `1920×1080`, `MFG_SHARED_GPU=1`)

- **Overall suite quality gains (same synthetic scenes as `v1.1.0`):**
  - `INTERPOLATE x2`: `37.09 → 53.06 dB` (`+15.97 dB`, `SSIM 0.9997`)
  - `INTERPOLATE x3`: `38.43 → 48.19 dB` (`+9.76 dB`, `SSIM 0.9991`)
  - `INTERPOLATE x4`: `39.25 → 47.97 dB` (`+8.72 dB`, `SSIM 0.9986`)
  - `INTERPOLATE x6`: `39.97 → 50.20 dB` (`+10.23 dB`, `SSIM 0.9992`)
  - `INTERPOLATE x8 / x10`: `40.81 / 41.14 → 45.93 / 45.80 dB` (`+5.12 / +4.66 dB`)
  - `Hybrid MTLFX x4`: `43.55 → 49.10 dB` (`+5.55 dB`, `t=0.25: 39.54 → 48.37 dB`)
  - `EXTRAPOLATE x4 / x10`: `38.92 / 38.73 → 42.48 / 41.82 dB` (`+3.56 / +3.09 dB`)
  - `60 px/frame anti-ghosting`: `full avg_PSNR 31.43 → 51.26 dB` (`+19.83 dB`), `t < 0.5` vacated region `13.22 → 63.74 dB` (`+50.52 dB`), `0` ghost pixels.
- **New Test 12 — Fast-moving vehicle (`60 px/frame`) across textured road:**
  - `x4 INTERP`: `min_body_PSNR = 99.00 dB`, `max_centroid_err = 0.05 px`
  - `x10 INTERP`: `min_body_PSNR = 99.00 dB`, `max_centroid_err = 0.05 px` (all 9 subframes)
  - `x10 EXTRAP`: `min_body_PSNR = 31.82 dB`, `max_centroid_err = 1.22 px` (`alpha = 0.10..0.90`)
- **New Test 13 — Driving car + stationary-relative shadow on `60 px/frame` road (`x4 INTERP`):**
  - `min_shadow_PSNR = 48.31 dB` (`51.32 / 48.31 / 64.38 dB` across `t = 0.25 / 0.50 / 0.75`)
  - Outside road zones: `min_outside_PSNR = 44.06 dB`, `max_outside_meanDelta = 0.16 / 255` (zero detached shadow ghosts).
- **Zero regressions on stationary 3rd-person gates:**
  - `orbit depth_prev`: `0` ghosts, `61.03 / 61.11 dB` masked, `56.55 dB` full.
  - `720p depth + 1080p TAA rim (50 px/frame)`: `0` floating rim ghosts (`24,080` naive candidates), `60.10 / 108.13 / 60.01 dB`.

## Trade-offs & Notes
- Adds one `~18.6 MB` private GPU buffer at 1080p (allocated once at context creation) and
  `mfg_splat_clear` + `mfg_splat_mv_burst` inside the existing concurrent compute encoder.
- `Makefile` now supports `BUILD_DIR ?= build` so new builds can be compiled and tested
  in isolation without overwriting a live `build/libmetal_mfg.dylib` mapped by another process.
- Idle strict (`make bench`) timings for `v1.2.0` will be logged alongside the shared-GPU
  timings once the workstation GPU is idle.
