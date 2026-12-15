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
- [`docs/CHRONICLE.md`](docs/CHRONICLE.md) — dated engineering log `v0.1 → v1.0`
  with verified Apple M4 Max GPU benchmarks, PSNR/SSIM tables and lessons learned.

## Design

- **Decoupled C ABI (`include/metal_mfg.h` → `libmetal_mfg.dylib`):** accepts standard `(color_prev, color_curr, depth_curr, motion_vectors)` (plus optional `depth_prev`, `motion_vectors_prev`) `MTLTexture` handles from any renderer (native Metal, Unity, Godot, translation bridges, or offline benchmarks).
- **Threadgroup-Tiled MV Preparation (v1.0):** `mfg_prepare_mv` cooperatively loads a `20×20` MV+depth tile (2-pixel apron) per `16×16` threadgroup into SRAM (`~4.8 KB`), evaluating the exact 12-tap 5×5 star closest-depth dilation and 3×3 divergence from threadgroup memory. Native-resolution inputs use integer `read(clamp(c))`; lower-resolution MV/depth inputs (e.g. 720p feeding 1080p) map through the same tile via nearest `clamp(floor(uv * tex_size))` sampling.
- **Single Concurrent Compute Encoder Burst (v1.0):** one `MTLDispatchTypeConcurrent` compute encoder per burst with texture/buffer barriers around optical flow, MV preparation, scene-cut probe, and acceleration probe. Multi-output `mfg_interpolate_burst` / `mfg_extrapolate_burst` kernels compute up to 9 outputs per thread in one dispatch, reusing common `mv_s0` and `d_here` fetches across output frames. The scene-cut state uses a pre-allocated 8-slot ring buffer (zero per-burst allocation).
- **Arbitrary Multiplier (`x2` through `x10`, up to 9 synthesized frames per real frame):** prepares the depth-aware dilated motion-vector field once per real frame, then synthesizes all `M - 1` subframes in a single GPU burst. Supports dynamic per-frame adaptive burst counts (`1 .. multiplier - 1`) without recreating the context.
- **Two Temporal Modes:**
  - **`METAL_MFG_MODE_INTERPOLATE`:** bidirectional motion-compensated warping between `color_prev` and `color_curr` at `t = 1/M … (M-1)/M` for maximum visual fidelity (**41.14 dB** at `x10` in **1.029 ms**).
  - **`METAL_MFG_MODE_EXTRAPOLATE` (Zero-Holdback, v0.7–v1.0):** presents real frame `N` **immediately at `t = 0.0 ms`** (eliminating the `16.7–30.0 ms` real-frame holdback of classical interpolation), then predicts future subframes `t = 1 + 1/M … 1 + (M-1)/M` forward using damped 2nd-order quadratic velocity (`disp = α·mv + 0.5·α²·acc·damping`), adaptive high-alpha edge damping, early-out disocclusion depth checks, and multi-scale directional ray-march disocclusion inpainting (`0` foreground-stretch leaks on `60 px/frame` wide holes). A GPU acceleration probe skips second-order work entirely on steady/constant-velocity scenes.
- **Zero-Stall GPU Scene-Cut Guard (`mfg_scene_cut_probe`, v0.9):** a single `32×18` threadgroup probe detects hard camera cuts and teleports directly on the GPU with zero CPU readback stall, cleanly bypassing synthesis to crisp `color_curr` (**99.00 dB** vs `12.64 dB` smear without guard) with **0 false triggers** across `x2–x10`, `60 px/frame` pans, and `30 px/frame` orbits.
- **Hard Anti-Ghosting & MV Auto-Calibration:** 13-tap 5×5 cross/star closest-depth MV dilation, two-frame `depth_prev` occlusion rejection, 2-step MV refinement, gated 3×3 neighbourhood colour clamp (**0 ghost pixels** on `60 px/frame` silhouette and `30 px/frame` orbit regressions), plus an **~0.07 ms** strided GPU probe (`auto_calibrate_mv`) that automatically locks MV sign and unit conventions with a static-frame guard.
- **Optical-Flow Fallback & Hybrid MetalFX Backend:** falls back to a 2-level coarse-to-fine GPU block-matching optical-flow pipeline when `motion_vectors == NULL` (`42.12 dB` @ `x4`, `40.04 dB` @ `x2`), and optionally pairs with macOS 26+ `MTLFXFrameInterpolator` (`METAL_MFG_BACKEND_HYBRID_MTLFX`, weak-linked) for hierarchical midpoint chaining (`48.70 dB` @ `x2`, `43.52 dB` @ `x4`).
- **Single-Owner Monotonic Presenter (`include/metal_mfg_presenter.h`):** snapshots frame inputs into a private ring, paces subframes monotonically on a dedicated serial queue (dropping stale intermediates whenever a new real frame arrives), and composites crisp un-warped UI textures on every frame (`monotonic_violations == 0`).
- **Universal Binary:** `libmetal_mfg.dylib` builds cleanly for both `arm64` and `x86_64` with the MSL 3.2 shaders embedded and zero warnings under `-Wall -Wextra -Werror`.

## Performance (v1.0.0 — Apple M4 Max, 40-core GPU, 1920×1080)

Measured via `make bench` (best of 5 bursts, strict — no `MFG_SHARED_GPU`):

| Mode | Mult | Gen Frames | Burst GPU | Per Frame | PSNR avg | PSNR min | SSIM | Holdback (@ 30 FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `INTERPOLATE` | `2x` | 1 | 0.327 ms | 0.327 ms | 37.09 dB | 37.09 dB | 0.9976 | 16.67 ms |
| `INTERPOLATE` | `3x` | 2 | 0.386 ms | 0.193 ms | 38.43 dB | 37.16 dB | 0.9978 | 22.22 ms |
| `INTERPOLATE` | `4x` | 3 | 0.520 ms | 0.173 ms | 39.25 dB | 37.09 dB | 0.9974 | 25.00 ms |
| `INTERPOLATE` | `6x` | 5 | 0.690 ms | 0.138 ms | 39.97 dB | 37.09 dB | 0.9979 | 27.78 ms |
| `INTERPOLATE` | `8x` | 7 | 0.827 ms | 0.118 ms | 40.81 dB | 36.47 dB | 0.9973 | 29.17 ms |
| `INTERPOLATE` | `10x` | 9 | **1.029 ms** | **0.114 ms** | **41.14 dB** | 36.25 dB | 0.9972 | 30.00 ms |
| `EXTRAPOLATE` | `2x` | 1 | 0.345 ms | 0.345 ms | 38.81 dB | 38.81 dB | 0.9967 | **0.00 ms** |
| `EXTRAPOLATE` | `3x` | 2 | 0.406 ms | 0.203 ms | 38.94 dB | 36.52 dB | 0.9968 | **0.00 ms** |
| `EXTRAPOLATE` | `4x` | 3 | 0.498 ms | 0.166 ms | **38.92 dB** | 35.68 dB | 0.9962 | **0.00 ms** |
| `EXTRAPOLATE` | `6x` | 5 | 0.645 ms | 0.129 ms | **39.54 dB** | 35.12 dB | 0.9969 | **0.00 ms** |
| `EXTRAPOLATE` | `8x` | 7 | 0.817 ms | 0.117 ms | 38.88 dB | 34.58 dB | 0.9960 | **0.00 ms** |
| `EXTRAPOLATE` | `10x` | 9 | **0.958 ms** | **0.106 ms** | **38.73 dB** | 34.44 dB | **0.9962** | **0.00 ms** |

Additional verified highlights (`make test`, strict):
- **Strict `x6` burst:** **0.677 ms** (`< 0.80 ms` guard); `x2/x3/x4/x6` avg PSNR `37.09 / 38.43 / 39.25 / 39.97 dB`.
- **Zero-holdback extrapolation `x4/x10`:** interior PSNR `38.92 / 38.73 dB`, SSIM `0.9962 / 0.9962`, `0.0 ms` holdback.
- **Optical-flow fallback (no MVs/depth):** `x4` **42.12 dB** (`0.990 ms`), `x2` **40.04 dB** (`0.821 ms`).
- **Hybrid MetalFX (`MTLFXFrameInterpolator`):** `x2` **48.70 dB** (`SSIM 0.9995`), `x4` **43.52 dB** (`SSIM 0.9979`).
- **Accelerating pan `x10` extrapolation:** 1st-order `24.56 dB` → 2nd-order **`25.69 dB`** (`+1.13 dB`, `SSIM 0.8137 → 0.8566`), with supplied `motion_vectors_prev` matching exactly.
- **Wide-hole `60 px/frame` `x10` extrapolation:** **`0`** foreground-stretch leak pixels (`41,904 px` disocclusion mask).
- **Scene-cut guard (`x10 EXTRAPOLATE`):** `0.411 ms` bypass burst, **`99.00 dB`** bit-exact bypass, **`0`** false triggers across all bursts, `60 px/frame` pans, and `30 px/frame` orbits.
- **Low-resolution MV/depth inputs:** `960×540` MV/depth feeding `1920×1080` color verified through the tiled prepare path (`99.00 dB` on the constant-MV/depth check).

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
