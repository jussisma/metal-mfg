# metal-mfg — Multi-Frame Generation (x1–x10) + Zero-Holdback Extrapolation + Monotonic Presenter

Engine-agnostic, zero-dependency **Multi-Frame Generation (`x2–x10`)** library with
both **bidirectional interpolation** and **zero-holdback predictive extrapolation**
(`0.0 ms` real-frame holdback), paired with a single-owner **monotonic presenter**
for Apple Silicon Macs, written in C11 / Objective-C / MSL 3.2.

> Pairs with [`metal-reflex`](https://github.com/jussisma/metal-reflex) for
> sub-frame input latency (`30 → 300 FPS` at `x10` with coupled residual Frame Warp
> and `0.0 ms` frame holdback).

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — pipeline diagrams, C ABI,
  memory/residency budget, kernel inventory, Compute vs Optical-Flow vs Hybrid
  MTLFX vs Monotonic Presenter, invariants.
- [`docs/ADR/ADR-001-monotonic-144hz-presenter.md`](docs/ADR/ADR-001-monotonic-144hz-presenter.md)
  — why presentation ordering, not interpolation, caused display flicker.
- [`docs/ADR/ADR-002-anti-ghosting-and-mv-autocalib.md`](docs/ADR/ADR-002-anti-ghosting-and-mv-autocalib.md)
  — double-silhouette root cause, hard disocclusion selection, photometric MV
  auto-calibration, accepted trade-offs.
- [`docs/ADR/ADR-003-hierarchical-midpoint-and-clamping.md`](docs/ADR/ADR-003-hierarchical-midpoint-and-clamping.md)
  — v0.6 hierarchical Hybrid x4 midpoint chaining, 5×5 star MV dilation,
  2-step refinement, TAA 3×3 colour clamp, static-frame calibration guard.
- [`docs/ADR/ADR-004-zero-holdback-extrapolation-and-x10.md`](docs/ADR/ADR-004-zero-holdback-extrapolation-and-x10.md)
  — v0.7 `x2–x10` multiplier support and `METAL_MFG_MODE_EXTRAPOLATE` (`0.0 ms`
  real-frame holdback, presenting real frame `N` first at `t = 0`).
- [`docs/ADR/ADR-005-second-order-bicubic-x10-extrapolation.md`](docs/ADR/ADR-005-second-order-bicubic-x10-extrapolation.md)
  — v0.8 Jimenez 5-tap Catmull-Rom bicubic, damped 2nd-order quadratic velocity
  extrapolation (`+1.14 dB` on accelerating `x10` pans), and multi-scale
  directional ray-march wide-hole inpainting (`0` foreground-stretch leaks).
- [`docs/ADR/ADR-006-gpu-scene-cut-guard-and-depth-gated-bicubic.md`](docs/ADR/ADR-006-gpu-scene-cut-guard-and-depth-gated-bicubic.md)
  — v0.9 zero-stall GPU scene-cut probe (`0.021 ms` isolated), depth-edge-gated
  sampling and adaptive high-alpha edge damping.
- [`docs/ADR/ADR-007-v1-concurrent-burst-and-tiled-mv-prep.md`](docs/ADR/ADR-007-v1-concurrent-burst-and-tiled-mv-prep.md)
  — v1.0.0 threadgroup-tiled MV preparation (`16×16` / `20×20` SRAM tile),
  zero-allocation cut-state ring, single concurrent compute encoder burst,
  multi-output burst kernels, and zero-acceleration fast path.
- [`docs/ADR/ADR-008-halfres-depth-rim-guard-and-hybrid-alignment.md`](docs/ADR/ADR-008-halfres-depth-rim-guard-and-hybrid-alignment.md)
  — v1.1.0 two-sided depth-aware bilateral hole fill, exact `t=0.25 / 0.75`
  depth alignment for Hybrid MTLFX x4, exact `t=1` refinement depth
  coordinates, and the 720p-depth + 1080p TAA-rim 50 px/frame regression gate.
- [`docs/ADR/ADR-009-forward-mv-splat-and-dynamic-shadow-anchor.md`](docs/ADR/ADR-009-forward-mv-splat-and-dynamic-shadow-anchor.md)
  — v1.2.0 half-res atomic closest-depth forward MV splatting (`t=1 → t` and
  `t=1 → 1+α`) for zero-stutter fast-moving objects (`0.05 px` centroid error at
  `60 px/frame`), plus Dynamic Shadow Anchor for receiver-MV road shadows.
- [`docs/ADR/ADR-010-quarter-res-sram-splat-and-fastpath.md`](docs/ADR/ADR-010-quarter-res-sram-splat-and-fastpath.md)
  — v1.3.0 quarter-res L2-resident `splat_buf` (`480×270`), cooperative `6×6`
  SRAM splat cache with `tile_max_key` fast skip, read-before-atomic filter, and
  `noinline` slow-path split (`-18%` to `-33%` GPU burst cost vs `v1.2.0`).
- [`docs/ADR/ADR-011-simd-splat-reduction-half-flow-and-moving-shadows.md`](docs/ADR/ADR-011-simd-splat-reduction-half-flow-and-moving-shadows.md)
  — v1.4.0 SIMD-parallel splat-tile reduction, direct `mv_read.read(gid)`,
  `half2` MV prep SRAM, sub-1 ms `half` optical-flow fallback, and smooth
  moving-shadow cross-fade (`+3.21 dB`, `INTERP x6 = 0.794 ms`, `EXTRAP x10 = 0.742 ms`).
- [`docs/ADR/ADR-012-burst-pso-specialization-hdr-residual-and-1440p.md`](docs/ADR/ADR-012-burst-pso-specialization-hdr-residual-and-1440p.md)
  — v1.5.0 `MTLFunctionConstantValues` unrolled burst specialization, HDR-safe
  peak-normalized photometric residuals (zero `[0, 1]` clamping), and Test 15
  (`2560×1440` `RGBA16Float` HDR `x4` in `0.964–1.079 ms`, `50.07–68.87 dB`).
- [`docs/CHRONICLE.md`](docs/CHRONICLE.md) — dated engineering log `v0.1 → v1.5`
  with verified Apple M4 Max GPU benchmarks, PSNR/SSIM tables and lessons learned.

## Design

- **Decoupled C ABI (`include/metal_mfg.h` → `libmetal_mfg.dylib`):** accepts standard `(color_prev, color_curr, depth_curr, motion_vectors)` (plus optional `depth_prev`, `motion_vectors_prev`) `MTLTexture` handles from any renderer (native Metal, Unity, Godot, translation bridges, or offline benchmarks).
- **Threadgroup-Tiled MV Preparation (v1.0):** `mfg_prepare_mv` cooperatively loads a `20×20` MV+depth tile (2-pixel apron) per `16×16` threadgroup into SRAM (`~4.8 KB`), evaluating the exact 12-tap 5×5 star closest-depth dilation and 3×3 divergence from threadgroup memory. Native-resolution inputs use integer `read(clamp(c))`; lower-resolution MV/depth inputs (e.g. 720p feeding 1080p) map through the same tile via nearest `clamp(floor(uv * tex_size))` sampling.
- **Single Concurrent Compute Encoder Burst (v1.0):** one `MTLDispatchTypeConcurrent` compute encoder per burst with texture/buffer barriers around optical flow, MV preparation, scene-cut probe, and acceleration probe. Multi-output `mfg_interpolate_burst` / `mfg_extrapolate_burst` kernels compute up to 9 outputs per thread in one dispatch, reusing common `mv_s0` and `d_here` fetches across output frames. The scene-cut state uses a pre-allocated 8-slot ring buffer (zero per-burst allocation).
- **Arbitrary Multiplier (`x2` through `x10`, up to 9 synthesized frames per real frame):** prepares the depth-aware dilated motion-vector field once per real frame, then synthesizes all `M - 1` subframes in a single GPU burst. Supports dynamic per-frame adaptive burst counts (`1 .. multiplier - 1`) without recreating the context.
- **Half-Res Atomic Closest-Depth Forward MV Splatting (v1.2):** `mfg_splat_clear` + `mfg_splat_mv_burst` project `mv_prepared` forward from `t=1.0` to every output timestamp (`t` for interpolation, `1 + α` for extrapolation) inside the same concurrent compute encoder using packed `uint32_t` `(12-bit depth | 10-bit src_y | 10-bit src_x)` hardware `atomic_fetch_max`. Eliminates half-frame teleporting/stutter on fast-moving objects (`99.00 dB` body PSNR and `0.05 px` centroid error on `60 px/frame` vehicles in `x4`/`x10`) while preserving `0` floating rim ghosts on stationary 3rd-person silhouettes.
- **Dynamic Shadow / Reflection Anchor (v1.2):** on continuous-depth, non-occluded surfaces where warped photometric residual is high (e.g. a camera-attached vehicle shadow painted onto a `60 px/frame` road), smoothly anchors to stationary `mix(prev(uv), curr(uv), t)` when unwarped frames agree (`48.31–64.38 dB` shadow PSNR, `0` detached shadow ghosts, `0` extra taps on normal road pixels).
- **Two Temporal Modes:**
  - **`METAL_MFG_MODE_INTERPOLATE`:** bidirectional motion-compensated warping with forward MV splatting between `color_prev` and `color_curr` at `t = 1/M … (M-1)/M` for maximum visual fidelity (**47.97 dB** @ `x4`, **50.20 dB** @ `x6`, **45.80 dB** @ `x10`).
  - **`METAL_MFG_MODE_EXTRAPOLATE` (Zero-Holdback, v0.7–v1.2):** presents real frame `N` **immediately at `t = 0.0 ms`** (eliminating the `16.7–30.0 ms` real-frame holdback of classical interpolation), then predicts future subframes `t = 1 + 1/M … 1 + (M-1)/M` forward using forward MV splatting, damped 2nd-order quadratic velocity (`disp = α·mv + 0.5·α²·acc·damping`), adaptive high-alpha edge damping, early-out disocclusion depth checks, and multi-scale directional ray-march disocclusion inpainting (**42.48 dB** @ `x4`, **41.82 dB** @ `x10`, `0` foreground-stretch leaks on `60 px/frame` wide holes). A GPU acceleration probe skips second-order work entirely on steady/constant-velocity scenes.
- **Zero-Stall GPU Scene-Cut Guard (`mfg_scene_cut_probe`, v0.9):** a single `32×18` threadgroup probe detects hard camera cuts and teleports directly on the GPU with zero CPU readback stall, cleanly bypassing synthesis to crisp `color_curr` (**99.00 dB** vs `12.64 dB` smear without guard) with **0 false triggers** across `x2–x10`, `60 px/frame` pans, and `30 px/frame` orbits.
- **Hard Anti-Ghosting & MV Auto-Calibration:** 13-tap 5×5 cross/star closest-depth MV dilation with velocity-gated dilation and refinement, two-frame `depth_prev` occlusion rejection with a `±2.5 px` closest-depth rim guard, two-sided depth-aware bilateral hole fill (both `color_curr` and `color_prev` sides reject foreground bleed), gated 3×3 neighbourhood colour clamp (**0 ghost pixels** on `60 px/frame` silhouette, `30 px/frame` orbit, and **720p-depth + 1080p TAA-rim `50 px/frame`** regressions), plus an **~0.07 ms** strided GPU probe (`auto_calibrate_mv`) that automatically locks MV sign and unit conventions with a static-frame guard.
- **Exact Hybrid x4 Depth Alignment (v1.1):** `MfgParams.t_full` maps `depth_prev` (`t=0.0`) and `depth_curr` (`t=1.0`) through the full-interval MV for hierarchical MTLFX half-steps (`c0 t=0.25` -> `uv + 0.25/0.75 * mv_full`; `c2 t=0.75` -> `uv + 0.75/0.25 * mv_full`), and aligns refinement depth lookups to exact `t=1.0` coordinates. Mixed-resolution depth/MV inputs that MTLFX cannot describe fall back cleanly to the compute-warp backend.
- **Optical-Flow Fallback & Hybrid MetalFX Backend:** falls back to a 2-level coarse-to-fine GPU block-matching optical-flow pipeline when `motion_vectors == NULL` (`42.12 dB` @ `x4`, `40.04 dB` @ `x2`), and optionally pairs with macOS 26+ `MTLFXFrameInterpolator` (`METAL_MFG_BACKEND_HYBRID_MTLFX`, weak-linked) for hierarchical midpoint chaining (`48.70 dB` @ `x2`, `43.52 dB` @ `x4`).
- **Single-Owner Monotonic Presenter (`include/metal_mfg_presenter.h`):** snapshots frame inputs into a private ring, paces subframes monotonically on a dedicated serial queue (dropping stale intermediates whenever a new real frame arrives), and composites crisp un-warped UI textures on every frame (`monotonic_violations == 0`).
- **Universal Binary:** `libmetal_mfg.dylib` builds cleanly for both `arm64` and `x86_64` with the MSL 3.2 shaders embedded and zero warnings under `-Wall -Wextra -Werror`.

## Performance & Quality (v1.5.0 — Apple M4 Max, 40-core GPU, 1920×1080 & 2560×1440 HDR)

Measured via `make bench` and `test_mfg_gpu` (best of 5 bursts; recorded concurrently with
an active editor workload on the GPU — PSNR/SSIM/ghost counts are deterministic and exact):

| Mode | Mult | Gen Frames | Burst GPU (`v1.5.0`) | Speedup vs `v1.2.0` | PSNR avg (`v1.5.0`) | Delta vs `v1.1.0` | SSIM | Holdback (@ 30 FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `INTERPOLATE` | `4x` | 3 | **0.602 ms** | **−27.3 %** | **48.25 dB** | **+9.00 dB** | **0.9984** | 25.00 ms |
| `INTERPOLATE` | `6x` | 5 | **0.798 ms** | **−32.0 %** | **52.25 dB** | **+12.28 dB** | **0.9994** | 27.78 ms |
| `INTERPOLATE` | `8x` | 7 | **0.999 ms** | **−6.4 %** | **46.50 dB** | **+5.69 dB** | **0.9983** | 29.17 ms |
| `INTERPOLATE` | `10x` | 9 | **1.183 ms** (`0.131 ms/f`) | **−3.5 %** | **45.59 dB** | **+4.45 dB** | **0.9982** | 30.00 ms |
| `EXTRAPOLATE` | `4x` | 3 | **0.613 ms** | **−13.9 %** | **43.47 dB** | **+4.55 dB** | **0.9973** | **0.00 ms** |
| `EXTRAPOLATE` | `6x` | 5 | **0.811 ms** | **−17.6 %** | **44.25 dB** | **+4.71 dB** | **0.9983** | **0.00 ms** |
| `EXTRAPOLATE` | `10x` | 9 | **0.799 ms** (`0.089 ms/f`) | **−20.4 %** | **42.34 dB** | **+3.61 dB** | **0.9973** | **0.00 ms** |

Additional `v1.5.0` highlights (`ALL 15 GPU TESTS PASSED`; Hybrid MTLFX 720p-depth sub-test skipped gracefully as unsupported by `MTLFXFrameInterpolator`):
- **Test 15 — `2560×1440` `RGBA16Float` HDR (`x4 INTERP`):** burst GPU **`0.964–1.079 ms`**, tone-mapped PSNR **`50.07 / 58.16 / 68.87 dB`**, `min_peak = 4.000 linear`, `318,350` bright pixels `> 3.5 linear`, **zero `[0, 1]` clamping**.
- **Optical-flow fallback (`mv=NULL, depth=NULL @ 1080p`):** `x4` **`0.884 ms`** (**sub-1 ms!**, `43.72 dB`), `x2` **`0.901 ms`** (`42.44 dB`).
- **Scene-cut guard bypass (`x10 EXTRAPOLATE`):** **`0.497 ms`** (`99.00 dB`, `0` false triggers).
- **Test 14 — Moving Traffic Shadow on Fast Road (`x4`):** **`42.07 dB`** vs `38.86 dB` hard binary snap (**`+3.21 dB`**), smooth monotonic blend `0.144 → 0.726 → 0.856`.

Additional verified `v1.2.0` regression gates (`test_mfg_gpu` — ALL PASS):
- **Fast-moving vehicle (`60 px/frame`, Test 12):** `x4 INTERP` & `x10 INTERP` **`99.00 dB`** masked body PSNR with **`0.05 px`** max centroid error across all subframes (zero `t=0.5` teleporting); `x10 EXTRAP` **`1.22 px`** max centroid error across `α = 0.10..0.90` (`min_body_PSNR = 31.82 dB`).
- **Dynamic road shadow (`60 px/frame` road + stationary car shadow, Test 13):** **`48.31 / 51.32 / 64.38 dB`** shadow PSNR across `t = 0.25 / 0.50 / 0.75`, outside road zones **`>= 44.06 dB`** (`max_outside_meanDelta = 0.16 / 255`, zero detached shadow ghosts).
- **60 px/frame anti-ghosting:** **`0`** ghost pixels (`24,263` naive), full avg PSNR **`51.26 dB`** (`+19.83 dB` over `v1.1.0`), `t < 0.5` vacated region **`63.74 dB`** (up from `13.22 dB`).
- **Hybrid MetalFX (`MTLFXFrameInterpolator`):** `x2` **48.70 dB** (`SSIM 0.9995`), `x4` **49.10 dB** (`+5.55 dB` over `v1.1.0`, `t=0.25 / 0.50 / 0.75` = `48.37 / 48.70 / 50.22 dB`, `SSIM 0.9988`).
- **Optical-flow fallback (no MVs/depth):** `x4` **43.32 dB**, `x2` **41.91 dB** (`SSIM 0.9975`).
- **720p-depth + 1080p TAA-rim `50 px/frame` orbit (`INTERPOLATE x4`):** **`0`** floating rim ghost pixels (`24,080` naive candidates), zone PSNR **60.10 / 108.13 / 60.01 dB**; `orbit depth_prev`: **`0`** ghosts (`61.03 / 61.11 dB` masked).
- **Accelerating pan `x10` extrapolation:** 1st-order `24.56 dB` → 2nd-order **`25.69 dB`** (`+1.13 dB`); wide-hole `60 px/frame` `x10` extrap: **`0`** foreground-stretch leaks (`41,904 px` mask).
- **Scene-cut guard (`x4 INTERP` & `x10 EXTRAP`):** **`99.00 dB`** bit-exact bypass, **`0`** false triggers across all bursts, `60 px/frame` pans, and `30 px/frame` orbits.

## Build, Test & Benchmark (Apple Silicon)

```sh
make test      # Full headless GPU regression suite (x2..x10 interp & extrap,
               # 2nd-order accel, wide-hole inpainting, scene-cut guard,
               # optical-flow fallback, hybrid MTLFX, MV auto-calib, presenter)
make bench     # Full x2..x10 INTERPOLATE vs EXTRAPOLATE benchmark table + scene-cut check
make viewer    # Interactive AppKit + CAMetalLayer 144 Hz demo (keys 1-6 switch x1..x6)
lipo -info build/libmetal_mfg.dylib
```

Set `MFG_SHARED_GPU=1` when running `make test` concurrently with other heavy GPU apps
(relaxes only the wall-clock `x6` burst assertion from `0.8 ms` to `1.8 ms`; quality and
correctness assertions remain unchanged).
