# ADR-003 — Hierarchical midpoint chaining, edge ghosting elimination, and static-frame calibration guard

* Status: Accepted
* Date: 2026-12-15
* Context: `metal-mfg` v0.6
* Affects: `shaders/mfg_interpolate.metal`, `src/metal_mfg.m`,
  `include/metal_mfg.h`, `tests/test_mfg_gpu.m`

---

## 1. Problem

v0.5 removed the large double-face disocclusion halo around orbiting foreground
characters, but three residual issues remained:

1. **Hybrid x4 disocclusion band was still full-width at `t = 0.25 / 0.75`.**
   `METAL_MFG_BACKEND_HYBRID_MTLFX` used `MTLFXFrameInterpolator` only for the
   `t = 0.50` midpoint, while `t = 0.25` and `t = 0.75` were synthesized
   directly from `(color_prev, color_curr)` across the full 100% frame
   displacement. The exposed background band was therefore twice as wide as it
   needed to be on each half-step.
2. **Residual edge ghosting.** Thick silhouette edges could leak background
   motion vectors through the 3×3 closest-depth dilation; a single MV
   refinement step left warp error under curved/fast camera pans; and a phantom
   colour outside the local surface gamut could survive the temporal blend near
   disocclusions.
3. **Static-frame auto-calibration trap.** On an identical loading/static frame
   with zero motion vectors, all eight calibration candidates tie. The probe
   picked an arbitrary convention (typically UV scale `1.0`), locked it, and
   left horizontal edge-clamp streaks once real motion began. v0.5 described the
   issue; the lock path itself still needed the guard.

## 2. Decision 1 — Hierarchical midpoint chaining for Hybrid x4

For `METAL_MFG_BACKEND_HYBRID_MTLFX` with `multiplier == 4`:

1. Generate `mid = out_textures[1]` (`t = 0.50`) with MetalFX.
2. Synthesize `out_textures[0]` (`t = 0.25`) by interpolating
   `(color_prev, mid)` at local `t = 0.50` with `mv * 0.5`.
3. Synthesize `out_textures[2]` (`t = 0.75`) by interpolating
   `(mid, color_curr)` at local `t = 0.50` with `mv * 0.5`.

Each half-step displaces by half the frame motion, halving the disocclusion
band. The prepared MV texture already holds normalized UV deltas; a new internal
`mv_gain` kernel parameter scales them by `0.5` without a second MV-preparation
pass.

`ctx->mtlfx_scratch` has already been created with
`interp.outputTextureUsage | MTLTextureUsageShaderRead`, so the compute kernels
read the midpoint directly from the scratch texture. The caller's
`out_textures[1]` keeps the existing `ShaderWrite` contract with no extra usage
flags, and the MetalFX result is still blitted into it for the caller.

If MetalFX initialization or encoding fails, the whole burst falls back to the
compute path (all three frames from `(color_prev, color_curr)` with the full
displacement), exactly as before.

## 3. Decision 2 — Residual edge ghosting elimination

### 3.1 5×5 cross/star closest-depth foreground dilation

`mfg_prepare_mv` now tests a 13-tap 5×5 cross/star for the closest-depth
foreground motion vector: the full 3×3 neighbourhood plus the four `±2`
cardinal taps. Thick silhouette edges (2–3 px in depth) no longer let
background MVs leak into the foreground edge. The cached 3×3 MV divergence
(`.w`) remains 3×3 so the per-real-frame cost stays bounded.

### 3.2 Two-step fixed-point MV refinement

`mfg_interpolate_frame` re-indexes the prepared MV field at the estimated
current-frame surface position twice:

```
mv0 = MV(uv)                                   // scaled by mv_gain
mv1 = MV(uv - (1 - t) · mv0)                   // step 1
mv2 = MV(uv - (1 - t) · mv1)                   // step 2, skipped when MV is
                                               // locally constant (converged)
```

The second sample is skipped when `mv1 == mv0` within `1e-5`, which preserves
the two-step accuracy where the field actually varies (curved/fast pans, motion
boundaries) while keeping interior constant-flow pixels fast. Divergence is
scaled by `mv_gain` for the hierarchical half-step.

### 3.3 TAA-style 3×3 neighbourhood min/max colour clamping

After the temporal blend and hole fill, a gate
`clamp_gate = saturate(max(2 · inconsistency, guard))` arms a 3×3 per-channel
min/max gamut clamp only near edges / disocclusions (and only when `soft <
0.999`). The gamut is measured from the temporally closer / non-occluded source
side (`color_curr` when `w_curr >= 0.5`, otherwise `color_prev`) around its
warped sample position. `result_rgb = mix(result_rgb, clamp(result_rgb, nmin,
nmax), clamp_gate)`.

This prevents a phantom colour from the other surface from surviving across a
silhouette without touching consistent interior pixels, where the plain
temporal blend is already optimal.

## 4. Decision 3 — Static-frame auto-calibration guard

In `metal_mfg_calibrate_mv`, after normalizing the eight candidate errors:

```c
float min_err, max_err; // over err[0..7]
if (max_err - min_err < 0.002f) {
    ctx->mv_calibrated = false;
    ctx->mv_calibration_attempted = false;
    ctx->stats.mv_calibrated = false;
    return false;
}
```

The probe dispatch and its telemetry (`mv_calibration_probes`,
`last_calibration_ms`, `mv_calib_error[8]`) are still recorded, but no scale is
locked and `MetalMfgConfig.mv_scale_x/y` are left untouched. Because
`maybe_auto_calibrate_mv` no longer pre-sets `mv_calibration_attempted`, the
next `encode_*` call retries automatically on the first frame with real motion.
An explicit `metal_mfg_calibrate_mv` call on a static frame returns `false` and
also leaves the flags unset.

## 5. Measurements (Apple M4 Max, 40-core GPU, macOS 27.0, 1080p)

### 5.1 Compute path (`make test`)

```
x2 (1 gen frame) : burst 0.381 ms (0.381 ms/frame) | avg_PSNR 37.09 dB, min 37.09 | avg_SSIM 0.9976, min 0.9976
x3 (2 gen frames): burst 0.542 ms (0.271 ms/frame) | avg_PSNR 38.43 dB, min 37.16 | avg_SSIM 0.9978, min 0.9970
x4 (3 gen frames): burst 0.584 ms (0.195 ms/frame) | avg_PSNR 39.25 dB, min 37.09 | avg_SSIM 0.9974, min 0.9966
x6 (5 gen frames): burst 0.772 ms (0.154 ms/frame) | avg_PSNR 39.97 dB, min 37.09 | avg_SSIM 0.9979, min 0.9970
```

v0.5 → v0.6 quality/timing:

| Metric | v0.5 | v0.6 | Delta |
|---|---|---|---|
| x2 avg PSNR | 34.85 dB | **37.09 dB** | +2.24 dB |
| x4 avg PSNR | 37.35 dB | **39.25 dB** | +1.90 dB |
| x6 avg PSNR | 38.22 dB | **39.97 dB** | +1.75 dB |
| x6 avg SSIM | 0.9970 | **0.9979** | +0.0009 |
| x6 burst GPU | 0.638–0.644 ms | **0.772 ms** (0.691–0.772 ms across runs) | under 0.85 ms budget |

### 5.2 Hybrid MTLFX x4 hierarchical chaining

| Frame | v0.5 full displacement | v0.6 hierarchical | Delta |
|---|---|---|---|
| `t = 0.25` PSNR | 38.30 dB | **39.46 dB** | +1.16 dB |
| `t = 0.25` SSIM | 0.99674 | 0.9962 | −0.0005 |
| `t = 0.50` PSNR / SSIM | 48.70 dB / 0.99949 | 48.70 dB / 0.9995 | unchanged (MetalFX) |
| `t = 0.75` PSNR | 38.91 dB | **42.40 dB** | +3.49 dB |
| `t = 0.75` SSIM | 0.99602 | **0.9980** | +0.0020 |
| `t = 0.25/0.75` avg PSNR | 38.60 dB | **40.93 dB** | +2.33 dB |
| `t = 0.25/0.75` min PSNR | 38.30 dB | **39.46 dB** | +1.16 dB |
| `t = 0.25/0.75` avg SSIM | 0.99638 | **0.9971** | +0.0007 |
| whole hybrid x4 avg PSNR / min | 41.97 / 38.30 dB | **43.52 / 39.46 dB** | +1.55 / +1.16 dB |
| whole hybrid x4 avg SSIM | 0.9974 | **0.9979** | +0.0005 |
| hybrid x4 burst GPU | 2.84–3.12 ms | **2.866 ms** | — |

### 5.3 Ghosting metrics

* Existing 60 px/frame silhouette regression: **0 ghost pixels** in the
  disocclusion mask (24 263 px; naive 50/50 = 21 263), vacated-region PSNR
  108.13 dB (MSE 0.0000000, 0/20 837 px differ), full-frame avg PSNR 31.43 dB
  (up from 29.30 dB in v0.4/v0.5).
* New two-frame `depth_prev` orbiting-foreground regression (stationary
  character over a 30 px/frame moving background):
  * `t = 0.25`: exposed mask 4 144 px, **ghost_pixels = 0** (naive 4 144),
    masked PSNR 41.41 dB, full PSNR 46.81 dB, SSIM 0.9973.
  * `t = 0.75`: exposed mask 13 018 px, **ghost_pixels = 0** (naive 13 018),
    masked PSNR 46.92 dB, full PSNR 56.04 dB, SSIM 0.9995.
* Static-frame auto-calibration guard: identical static frame with zero MVs
  leaves `mv_calibrated = false` and scale untouched; the next moving frame
  retries and locks `sx = −1/1920`, `sy = +1/1080` exactly (2 probes total).

## 6. Consequences

**Positive**

* Hybrid x4 `t = 0.25 / 0.75` quality improves by +2.33 dB avg PSNR and
  +0.0007 avg SSIM while keeping the MetalFX midpoint unchanged; no caller-side
  texture usage changes are required.
* The shader-side fixes improve every compute multiplier (+1.75…+2.24 dB) at a
  modest x6 cost that remains under the 0.85 ms budget.
* Auto-calibration no longer locks a bogus scale on static/loading frames and
  self-heals on the first real-motion frame.

**Negative / accepted**

* x6 burst GPU rises from ~0.64 ms to ~0.69–0.77 ms (extra MV refinement tap,
  5×5 depth taps in the once-per-burst preparation, and gated 3×3 clamp taps).
* The second MV refinement step is skipped on locally constant motion fields
  (converged fixed-point); curved/fast fields still pay the extra sample.
* `t = 0.25` SSIM at x4 is marginally lower than v0.5 (−0.0005) while its PSNR
  and `t = 0.75` quality improve; the combined early-frame average improves on
  both PSNR and SSIM.

## 7. Verification

`tests/test_mfg_gpu.m` covers all existing regressions plus:

1. two-frame `depth_prev` orbiting-foreground test asserting zero ghost pixels
   at both `t = 0.25` and `t = 0.75`,
2. static-frame auto-calibration guard (auto + explicit paths) asserting no
   bogus lock and exact convention recovery on the following moving frame,
3. Hybrid x4 hierarchical chaining comparison against the v0.5 full-displacement
   per-frame baseline for `t = 0.25 / 0.75`.

Final verification on Apple M4 Max:

```
make clean && make test && make viewer
make test binary wall: 1.00 s
lipo -info build/libmetal_mfg.dylib
→ Architectures in the fat file: build/libmetal_mfg.dylib are: x86_64 arm64
```

0 warnings, 0 errors under `-Wall -Wextra -Werror`; `make test` is headless.
