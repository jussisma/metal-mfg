# ADR-004: Zero-Holdback Multi-Frame Extrapolation & Up to x10 Generation (`v0.7.0`)

- **Status:** Accepted (implemented in v0.7.0)
- **Date:** 2026-12-15

## Context

Classic frame interpolation (`t ∈ (0, 1)` between real frames `N-1` and `N`) achieves high visual quality (`39–48 dB` PSNR), but imposes an irreducible **+1 real-frame holdback latency**: real frame `N` cannot be presented until all `(M - 1)` intermediate frames finish displaying (`+25 ms` at 30 FPS x4; `+30 ms` at 30 FPS x10).

To scale toward **x8 / x10 generation** (e.g., 30 → 300 FPS or 24 → 240 FPS) with **near-native input latency**, real frame `N` must hit the display **immediately** when rendering completes (`0.0 ms` holdback), with synthesized frames predicting forward in time (`t = 1 + α`, `α ∈ (0, 1)`).

## Decision

1. **Extend `METAL_MFG_MAX_MULTIPLIER` from `6` to `10`** (`2..10`, up to 9 synthesized frames per real frame) across `MetalMfgContext` and `MetalMfgPresenter` (`MFG_PRESENTER_MAX_INTERP = 9`, `MFG_PRESENTER_ORDER_STRIDE = 16`).
2. **Add `MetalMfgMode` (`METAL_MFG_MODE_INTERPOLATE = 0`, `METAL_MFG_MODE_EXTRAPOLATE = 1`)** at the end of `MetalMfgConfig` (zero-init preserves v0.6 interpolation ABI), plus explicit `metal_mfg_encode_extrapolate_at()` and `metal_mfg_encode_extrapolate_burst()` entry points.
3. **MSL 3.2 `mfg_extrapolate_frame` kernel (`shaders/mfg_interpolate.metal`):**
   - Uses 2-step fixed-point backward lookup `uv_curr = uv + α * mv` against the 13-tap 5×5 closest-depth dilated MV field (`mv_prepared`, prepared once per real frame).
   - **Depth-aware foreground-hole rejection:** When backward lookup lands on a closer foreground surface while `uv` sits on a motion discontinuity (`|mv_s2 - mv_s0| > 2 px`), recovers the farthest-depth background MV from a 5×5 cross and refines with background-biased depth bilateral fill — preventing foreground silhouettes from stretching across newly vacated background.
   - **Zero-streak mirrored-blur border guard:** Out-of-bounds future edges use `address::mirrored_repeat` + 7-tap OOB-distance-scaled directional blur + mild feathering (never `clamp_to_edge`).
   - **Temporal stabilization:** Optional 12% low-residual stabilization against `color_prev` when `depth_prev` confirms surface consistency.
4. **Zero-holdback presentation ordering in `MetalMfgPresenter`:** In `METAL_MFG_MODE_EXTRAPOLATE`, real frame `N` is presented **first (`idx = 0`, `0.0 ms` holdback)**, followed by extrapolated frames `0..M-2`, dropping remaining future frames immediately when real frame `N+1` arrives.

## Verification (Apple M4 Max, 1080p, `-Wall -Wextra -Werror`, universal `x86_64 arm64`)

| Mode / Multiplier | Generated frames | Burst GPU (ms) | Per-frame GPU (ms) | PSNR (dB) | SSIM | Real-frame holdback |
|---|---:|---:|---:|---:|---:|---:|
| Interp `x8` | 7 | `2.078` (under load) | `0.297` | `40.81` (min `36.47`) | — | ~29 ms @ 30 FPS |
| Interp `x10` | 9 | `1.486` | `0.165` | `41.14` (min `36.25`) | — | ~30 ms @ 30 FPS |
| **Extrap `x4` (zero-holdback)** | 3 | **`0.794`** | `0.265` | **`39.05`** (min `36.12`) | **`0.9962`** | **`0.0 ms`** |
| **Extrap `x10` (zero-holdback)** | 9 | **`1.482`** | **`0.165`** | **`38.89`** (min `34.77`) | **`0.9963`** | **`0.0 ms`** |
| Presenter `x10` extrap (headless) | 1 real + 9 extrap | `0.679` | `0.075` | — | — | **`0.0 ms`**, `0` monotonic violations |
