# metal-mfg — Multi-Frame Generation (x1–x6) + Monotonic 144 Hz Presenter

Engine-agnostic, zero-dependency **Multi-Frame Generation (x2–x6)** library and
single-owner **monotonic presenter** for Apple Silicon Macs, written in C11 /
Objective-C / MSL 3.2.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — pipeline diagrams, C ABI,
  memory/residency budget, kernel inventory, Compute vs Optical-Flow vs Hybrid
  MTLFX vs Monotonic Presenter, invariants.
- [`docs/ADR/ADR-001-monotonic-144hz-presenter.md`](docs/ADR/ADR-001-monotonic-144hz-presenter.md)
  — why presentation ordering, not interpolation, caused the flicker.
- [`docs/ADR/ADR-002-anti-ghosting-and-mv-autocalib.md`](docs/ADR/ADR-002-anti-ghosting-and-mv-autocalib.md)
  — double-silhouette root cause, hard disocclusion selection, photometric MV
  auto-calibration, accepted trade-offs.
- [`docs/ADR/ADR-003-hierarchical-midpoint-and-clamping.md`](docs/ADR/ADR-003-hierarchical-midpoint-and-clamping.md)
  — v0.6 hierarchical Hybrid x4 midpoint chaining, 5×5 star MV dilation,
  2-step refinement, TAA 3×3 colour clamp, static-frame calibration guard.
- [`docs/CHRONICLE.md`](docs/CHRONICLE.md) — dated engineering log v0.1 → v0.6
  with all real M4 Max GPU benchmarks, PSNR/SSIM tables and lessons learned.

## Design
- **Decoupled C ABI (`include/metal_mfg.h` → `libmetal_mfg.dylib`):** accepts standard `(color_prev, color_curr, depth_curr, motion_vectors)` `MTLTexture` handles from any renderer (native Metal, Unity, Godot, Wine/Metal bridges, or offline benchmarks).
- **Arbitrary Multiplier (`x2`, `x3`, `x4`, `x5`, `x6`):** prepares the depth-aware dilated motion-vector field once per real frame, then synthesizes all `M - 1` intermediate frames at `t = 1/M … (M-1)/M` with bidirectional motion-compensated warping and photometric disocclusion handling.
- **Hard anti-ghosting + edge hardening (`shaders/mfg_interpolate.metal`, v0.6):** the temporal blend is gated by a photometric consistency confidence multiplied by a silhouette guard (3×3 motion-vector divergence + depth-edge mask), so a 50/50 blend can never survive in an inconsistent region. Disoccluded pixels hard-select a single sample using depth occlusion order and temporal proximity, then get an 8-tap bilateral fill from that side only. v0.6 adds a 13-tap 5×5 cross/star closest-depth MV dilation (thick silhouette edges), 2-step fixed-point MV refinement (second tap skipped when converged), and a gated TAA-style 3×3 neighbourhood min/max colour clamp from the selected/non-occluded source. Result: **0 ghost pixels** on the 60 px/frame silhouette regression (naive 50/50: 21 263) and **0 ghost pixels at both `t = 0.25` and `t = 0.75`** on the stationary-foreground / 30 px/frame background two-frame `depth_prev` orbit regression.
- **MV convention auto-calibrator (`auto_calibrate_mv` / `metal_mfg_calibrate_mv`, v0.6):** probes the 8 candidate conventions — `(±1, ±1)` signs × `(UV 1.0, pixels 1/W, 1/H)` units — with a strided GPU reduction in **~0.07 ms**, picks the lowest photometric warp error and locks `mv_scale_x/y`. A deliberately wrong feed (`+dx, -dy` in pixels instead of `-dx/W, -dy/H` in UV) recovers the exact sign/unit and goes from 15.48 dB to 39.25 dB at x4. A static/loading frame whose 8 candidate errors all fall within 0.002 does **not** lock a bogus scale; calibration stays unlocked and retries automatically on the first frame with motion.
- **Optical-flow fallback (`shaders/mfg_interpolate.metal`):** when `motion_vectors == NULL`, a GPU 2-level coarse-to-fine block-matching pipeline (1/4-res RGB coarse search ±48 px → 1/2-res refinement → joint-bilateral full-res upsample) estimates a dense screen-space motion field directly from `(color_prev, color_curr)` in under 0.9 ms @ 1080p (0.825 ms measured for x4). Works even when the engine/video source exposes no motion vectors or depth.
- **Improved disocclusion (`shaders/mfg_interpolate.metal`):** `mfg_prepare_mv` compares center depth against a 13-tap 5×5 cross/star to detect silhouettes and dilate the closest foreground MVs across edges, and caches per-pixel 3×3 MV divergence; `mfg_interpolate_frame` adds two-frame `depth_prev` occlusion rejection, foreground/background depth disocclusion classification, an edge-preserving hole fill, and the gated local-gamut colour clamp.
- **Hybrid MetalFX backend (`METAL_MFG_BACKEND_HYBRID_MTLFX`):** on macOS 26+ with `<MetalFX/MTLFXFrameInterpolator.h>` (weak-linked `-weak_framework MetalFX`), uses `MTLFXFrameInterpolator` for `t = 0.5` (x2, and the midpoint of x4). For x4, hierarchical midpoint chaining synthesizes `t = 0.25` from `(prev, mid)` and `t = 0.75` from `(mid, curr)` at local `t = 0.5` with `mv * 0.5`, halving the disocclusion band while reading the midpoint directly from the MetalFX scratch texture; gracefully falls back to `COMPUTE_WARP` when unavailable.
- **Single-owner monotonic presenter (`include/metal_mfg_presenter.h` → `libmetal_mfg.dylib`):** snapshots frame inputs into a private 3-slot ring, runs one interpolation burst per real frame, and presents all intermediates + the real frame strictly in monotonic time order on one dedicated serial GCD queue. UI textures are composited crisp and un-warped on every frame via `presentDrawable:afterMinimumDuration:`; newer real frames skip stale intermediates and jump forward. Tracks `frames_presented`, `stale_drops`, and `monotonic_violations` (always 0).
- **Universal binary:** `libmetal_mfg.dylib` is built for both `arm64` and `x86_64` (dlopen-compatible from native and Rosetta processes) with the MSL 3.2 shader embedded.
- **Target use case:** 30 FPS → 120 FPS (`x4`) or 24–30 FPS → 144 FPS (`x5`/`x6`) on 144 Hz monitors, pairable with `metal-reflex` to minimize input latency.

## Performance (Apple M4 Max, 40-core GPU, 1080p)

| Path | Burst | Per generated frame | Quality |
|---|---|---|---|
| compute x2 | 0.381 ms | 0.381 ms | 37.09 dB, SSIM 0.9976 |
| compute x4 | 0.584 ms | 0.195 ms | 39.25 dB avg, min 37.09 dB, SSIM 0.9974 |
| compute x6 | 0.772 ms | 0.154 ms | 39.97 dB avg, min 37.09 dB, SSIM 0.9979 |
| optical flow x4 (no MVs) | 0.825 ms | 0.206 ms | 42.12 dB (frame-repeat 29.85 dB), SSIM 0.9971 |
| hybrid MTLFX x2 | 2.490 ms | 2.490 ms | 48.70 dB, SSIM 0.9995 |
| hybrid MTLFX x4 | 2.866 ms | 0.955 ms | 43.52 dB avg, min 39.46 dB, SSIM 0.9979 (t=0.25/0.75 hierarchical: 40.93 dB avg / 0.9971) |
| MV convention probe | 0.069 ms warm (0.1–0.3 ms first dispatch) | — (one-shot) | recovers sign + unit exactly |

Burst times vary by ±0.05 ms run to run; quality figures are deterministic.
`make test` prints the numbers for the machine it runs on.

## Build & GPU Verification (Apple Silicon)
```sh
make test      # PSNR+SSIM for x2/x3/x4/x6, optical-flow fallback, hybrid MTLFX
               # (incl. hierarchical x4), MV auto-calibration + static-frame
               # guard, anti-ghosting, orbit depth_prev ghosting, headless presenter
make viewer    # builds build/mfg_viewer (AppKit + CAMetalLayer demo, keys 1-6 switch x1..x6)
lipo -info build/libmetal_mfg.dylib
```
`make test` is headless and never launches a GUI window (~1 s test wall time,
2.5 s including a clean build). Run `./build/mfg_viewer` manually for the
interactive 144 Hz demo.
