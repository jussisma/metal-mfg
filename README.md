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
  — v0.9 depth-edge-gated bicubic + `half3` fast path, zero-stall GPU scene-cut
  probe (`0.021 ms`), and adaptive high-alpha edge damping.
- [`docs/CHRONICLE.md`](docs/CHRONICLE.md) — dated engineering log `v0.1 → v0.9`
  with verified Apple M4 Max GPU benchmarks, PSNR/SSIM tables and lessons learned.

## Design

- **Decoupled C ABI (`include/metal_mfg.h` → `libmetal_mfg.dylib`):** accepts standard `(color_prev, color_curr, depth_curr, motion_vectors)` (plus optional `depth_prev`, `motion_vectors_prev`) `MTLTexture` handles from any renderer (native Metal, Unity, Godot, translation bridges, or offline benchmarks).
- **Arbitrary Multiplier (`x2` through `x10`, up to 9 synthesized frames per real frame):** prepares the depth-aware dilated motion-vector field once per real frame, then synthesizes all `M - 1` subframes in a single GPU burst. Supports dynamic per-frame adaptive burst counts (`1 .. multiplier - 1`) without recreating the context.
- **Two Temporal Modes:**
  - **`METAL_MFG_MODE_INTERPOLATE`:** bidirectional motion-compensated warping between `color_prev` and `color_curr` at `t = 1/M … (M-1)/M` for maximum visual fidelity (**41.06 dB** at `x10` in **1.127 ms**).
  - **`METAL_MFG_MODE_EXTRAPOLATE` (Zero-Holdback, v0.7–v0.9):** presents real frame `N` **immediately at `t = 0.0 ms`** (eliminating the `16.7–30.0 ms` real-frame holdback of classical interpolation), then predicts future subframes `t = 1 + 1/M … 1 + (M-1)/M` forward using damped 2nd-order quadratic velocity (`disp = α·mv + 0.5·α²·acc·damping`), depth-edge-gated 5-tap Catmull-Rom bicubic sampling, adaptive high-alpha edge damping, and multi-scale directional ray-march disocclusion inpainting (`0` foreground-stretch leaks on `60 px/frame` wide holes).
- **Zero-Stall GPU Scene-Cut Guard (`mfg_scene_cut_probe`, v0.9):** a single `32×18` threadgroup probe (**0.021 ms** @ 1080p) detects hard camera cuts and teleports directly on the GPU with zero CPU readback stall, cleanly bypassing synthesis to crisp `color_curr` (**99.00 dB** vs `12.64 dB` smear without guard) with **0 false triggers** across `x2–x10`, `60 px/frame` pans, and `30 px/frame` orbits.
- **Hard Anti-Ghosting & MV Auto-Calibration:** 13-tap 5×5 cross/star closest-depth MV dilation, two-frame `depth_prev` occlusion rejection, 2-step MV refinement, gated 3×3 neighbourhood colour clamp (**0 ghost pixels** on `60 px/frame` silhouette and `30 px/frame` orbit regressions), plus an **~0.07 ms** strided GPU probe (`auto_calibrate_mv`) that automatically locks MV sign and unit conventions with a static-frame guard.
- **Optical-Flow Fallback & Hybrid MetalFX Backend:** falls back to a 2-level coarse-to-fine GPU block-matching optical-flow pipeline when `motion_vectors == NULL` (`42.09 dB` @ `x4` in `0.703 ms`), and optionally pairs with macOS 26+ `MTLFXFrameInterpolator` (`METAL_MFG_BACKEND_HYBRID_MTLFX`, weak-linked) for hierarchical midpoint chaining (`48.70 dB` @ `x2`, `43.48 dB` @ `x4`).
- **Single-Owner Monotonic Presenter (`include/metal_mfg_presenter.h`):** snapshots frame inputs into a private ring, paces subframes monotonically on a dedicated serial queue (dropping stale intermediates whenever a new real frame arrives), and composites crisp un-warped UI textures on every frame (`monotonic_violations == 0`).
- **Universal Binary:** `libmetal_mfg.dylib` builds cleanly for both `arm64` and `x86_64` with the MSL 3.2 shaders embedded and zero warnings under `-Wall -Wextra -Werror`.

## Performance (v0.9.0 — Apple M4 Max, 40-core GPU, 1920×1080)

Measured via `make bench` (best of 5 bursts, shared-GPU desktop workload):

| Mode | Mult | Gen Frames | Burst GPU | Per Frame | PSNR avg | PSNR min | SSIM | Holdback (@ 30 FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `INTERPOLATE` | `2x` | 1 | 0.456 ms | 0.456 ms | 37.09 dB | 37.09 dB | 0.9976 | 16.67 ms |
| `INTERPOLATE` | `3x` | 2 | 0.599 ms | 0.299 ms | 38.43 dB | 37.16 dB | 0.9978 | 22.22 ms |
| `INTERPOLATE` | `4x` | 3 | 0.749 ms | 0.250 ms | 39.21 dB | 37.09 dB | 0.9967 | 25.00 ms |
| `INTERPOLATE` | `6x` | 5 | 0.831 ms | 0.166 ms | 39.97 dB | 37.09 dB | 0.9979 | 27.78 ms |
| `INTERPOLATE` | `8x` | 7 | 1.311 ms | 0.187 ms | 40.75 dB | 36.46 dB | 0.9969 | 29.17 ms |
| `INTERPOLATE` | `10x` | 9 | **1.127 ms** | **0.125 ms** | **41.06 dB** | 36.25 dB | 0.9971 | 30.00 ms |
| `EXTRAPOLATE` | `2x` | 1 | 0.436 ms | 0.436 ms | 38.79 dB | 38.79 dB | 0.9967 | **0.00 ms** |
| `EXTRAPOLATE` | `3x` | 2 | 0.579 ms | 0.289 ms | 38.92 dB | 36.49 dB | 0.9968 | **0.00 ms** |
| `EXTRAPOLATE` | `4x` | 3 | 0.794 ms | 0.265 ms | **38.86 dB** | 35.62 dB | 0.9955 | **0.00 ms** |
| `EXTRAPOLATE` | `6x` | 5 | 0.978 ms | 0.196 ms | **39.51 dB** | 35.04 dB | 0.9968 | **0.00 ms** |
| `EXTRAPOLATE` | `8x` | 7 | 1.071 ms | 0.153 ms | 38.83 dB | 34.50 dB | 0.9956 | **0.00 ms** |
| `EXTRAPOLATE` | `10x` | 9 | **1.313 ms** | **0.146 ms** | **38.68 dB** | 34.33 dB | **0.9959** | **0.00 ms** |

Additional verified highlights (`make test`):
- **Optical-flow fallback (no MVs/depth):** `x4` **42.09 dB** (`0.703 ms`), `x2` **40.03 dB** (`0.445 ms`).
- **Hybrid MetalFX (`MTLFXFrameInterpolator`):** `x2` **48.70 dB** (`SSIM 0.9995`), `x4` **43.48 dB** (`SSIM 0.9972`).
- **Accelerating pan `x10` extrapolation:** 1st-order `24.52 dB` → 2nd-order **`25.66 dB`** (`+1.14 dB`, `SSIM 0.8130 → 0.8561`).
- **Wide-hole `60 px/frame` `x10` extrapolation:** **`0`** foreground-stretch leak pixels (`41,904 px` disocclusion mask).
- **Scene-cut guard (`x10 EXTRAPOLATE`):** `0.021 ms` probe, **`99.00 dB`** bit-exact bypass (`0.547 ms` for 9 frames), **`0`** false triggers.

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
