# ADR-012: Burst `MTLFunctionConstantValues` Specialization, HDR-Safe Photometric Residuals & 1440p FP16 HDR Regression Gate

- **Status:** Accepted
- **Date:** 2026-12-16
- **Version:** `metal-mfg v1.5.0`
- **Supersedes:** none (extends ADR-010 and ADR-011)

---

## Context

`v1.4.0` brought 1080p `INTERPOLATE x6` below `0.80 ms` (`0.794 ms`) and `EXTRAPOLATE x10` down to `0.742 ms` uncontended, while keeping `0` ghosts across all 14 SDR regression tests. Three architectural opportunities remained:

1. **Dynamic burst loops & 9-way output switches:** `mfg_interpolate_burst` and `mfg_extrapolate_burst` iterated `for (uint u = 0; u < p.out_count; ++u)` and dispatched every write through `mfg_write_outputs9` (a 9-way runtime `switch`). For `x4` (`out_count = 3`) or `x6` (`out_count = 5`), the compiler still had to keep all 9 output texture handles live and branch on `p.has_depth` / `p.has_depth_prev` at runtime.
2. **HDR (`RGBA16Float` / `RG11B10Float`) photometric residual distortion:** The photometric residual `dot(abs(c_prev - c_curr), luma) + 0.5 * max_chan` assumed `[0, 1]` SDR ranges (`ghosting_strictness = 0.08`). On linear HDR textures where emissive headlights, streetlights, or sun speculars reach `2.8–4.0+`, even a `3 %` sub-pixel bilinear filtering mismatch produced `0.12+` linear error — falsely exceeding the `0.08` threshold and triggering unnecessary slow-path fallbacks or hard snaps.
3. **1440p FP16 HDR test coverage:** All 14 prior tests operated on `1920×1080` `RGBA8Unorm` textures. Real-world Apple Silicon workflows increasingly use `2560×1440` `RGBA16Float` linear HDR swapchains.

---

## Decision

1. **3-constant burst PSO specialization (`FC_BURST_COUNT`, `FC_HAS_DEPTH`, `FC_HAS_DEPTH_PREV`):**
   - Declared `constant uint FC_BURST_COUNT [[function_constant(0)]]`, `constant bool FC_HAS_DEPTH [[function_constant(1)]]`, and `constant bool FC_HAS_DEPTH_PREV [[function_constant(2)]]` in `shaders/mfg_interpolate.metal`.
   - When `FC_BURST_COUNT > 0`, the burst loop is `#pragma unroll`-ed to the exact output count and `MFG_WRITE_OUTPUT_INDEX` folds at compile time to direct `outK.write(...)` instructions, stripping unused output textures and dead `has_depth` / `has_depth_prev` branches. `FC_BURST_COUNT == 0` preserves the dynamic runtime fallback.
   - `src/metal_mfg.m` caches specialized pipelines lazily in `burst_spec_psos[80]` keyed by `(is_extrap, out_count, has_depth, has_depth_prev)`, eagerly precompiles hot combinations (`x4 / x6 / x10` with single-frame depth) in `metal_mfg_create()`, and releases all PSOs plus `shader_library` in `metal_mfg_destroy()`.
   - *Compiler scheduling note:* for the common `FC_HAS_DEPTH_PREV == false` case, keeping the runtime `p.has_depth_prev` boundary around the fast-path guard prevents the Metal register allocator from over-inlining and inflating VGPR pressure, preserving the fastest scheduling on Apple M4 Max.

2. **HDR-safe peak-normalized photometric residual (`mfg_hdr_scale` / `mfg_hdr_scale_half`):**
   - Defined `scale = (peak > 1.0) ? (1.0 / peak) : 1.0` where `peak = max(max(a.r, a.g, a.b), max(b.r, b.g, b.b))`.
   - For SDR pixels (`peak <= 1.0`), `scale == 1.0` exactly — **bit-identical** to `v1.4.0` across all 14 SDR regression tests.
   - For HDR highlights (`peak > 1.0`), photometric residuals (`residual`, splat `err_f`, shadow-anchor `err0`, and extrapolation consistency check) scale proportionally to peak brightness, while linear RGB output values pass through completely unclamped (`> 1.0` preserved without `[0, 1]` saturation).

3. **Test 15 — `2560×1440` `RGBA16Float` HDR interpolation gate (`tests/test_mfg_gpu.m`):**
   - Renders a `2560×1440` `RGBA16Float` linear HDR scene with `4.0 / 3.6 / 2.8` linear emitter bands, textured scrolling road, and a `60 px/frame` moving foreground vehicle.
   - Verifies all 3 `x4 INTERP` subframes (`t = 0.25, 0.50, 0.75`) preserve `peak >= 3.8` linear (`4.000` measured), preserve `> 318,000` bright pixels `> 3.5` linear, and achieve Reinhard tone-mapped PSNR `>= 42.0 dB` (`50.07 / 58.16 / 68.87 dB` measured).

---

## Verified Measurements (Apple M4 Max, 40-core GPU, universal `x86_64 arm64`)

Recorded with `make clean && make all && MFG_SHARED_GPU=1 ./build/test_mfg_gpu && make bench`
(with an unrelated Unity Editor process concurrently using ~53% host CPU/GPU; quality metrics are deterministic):

- **Test 15 (`2560×1440` `RGBA16Float` HDR `x4 INTERP`):**
  - Burst GPU time: **`0.964–1.079 ms`** (`0.321–0.360 ms/frame` at `1440p` FP16 HDR)
  - Tone-mapped PSNR: **`50.07 dB` (`t=0.25`) / `58.16 dB` (`t=0.50`) / `68.87 dB` (`t=0.75`)**
  - Peak linear preserved: **`4.000 linear`** across all subframes (`318,350+` pixels `> 3.5` linear, zero `[0, 1]` clamping)
- **1080p `make bench` (`v1.5.0`):**
  - `INTERPOLATE x2`: `0.350 ms` (`54.01 dB`, `SSIM 0.9997`)
  - `INTERPOLATE x4`: `0.602 ms` (`48.25 dB`, `SSIM 0.9984`)
  - `INTERPOLATE x6`: **`0.798 ms`** (`< 0.80 ms` strict gate, `52.25 dB`, `SSIM 0.9994`)
  - `INTERPOLATE x8`: `0.999 ms` (`46.50 dB`, `SSIM 0.9983`)
  - `INTERPOLATE x10`: **`1.183 ms`** (`0.131 ms/frame`, `45.59 dB`, `SSIM 0.9982`)
  - `EXTRAPOLATE x10`: **`0.799 ms`** (**`0.089 ms/frame`**, `42.34 dB`, `SSIM 0.9973`, `0.00 ms` holdback)
  - Scene-cut guard bypass (`x10`): **`0.497 ms`** (`99.00 dB`, `0` false triggers)
  - Optical-flow fallback (`mv=NULL, depth=NULL`): `x2 = 0.901 ms` (`42.44 dB`), `x4 = 0.884 ms` (`43.72 dB`)
- **All 15 GPU tests PASS** (Hybrid MTLFX 720p-depth mixed-resolution sub-test skipped gracefully as unsupported by `MTLFXFrameInterpolator`).

---

## Consequences

- **Positive:** Public ABI (`include/metal_mfg.h`) remains 100% binary compatible (`1.5.0`); SDR results are bit-exact with `v1.4.0`; `1440p` `RGBA16Float` HDR scenes now interpolate at `~1.0 ms` with `50–69 dB` tone-mapped fidelity and zero highlight clipping; `x10` extrapolation runs at `< 0.09 ms/frame` even under shared GPU load.
- **Trade-off:** Retaining `shader_library` on `MetalMfgContext` adds negligible memory overhead so newly requested `(is_extrap, out_count, has_depth, has_depth_prev)` specializations compile lazily once and stay cached for the context lifetime.
