# metal-mfg — Multi-Frame Generation (x1–x6) + Monotonic 144 Hz Presenter

Engine-agnostic, zero-dependency **Multi-Frame Generation (x2–x6)** library and
single-owner **monotonic presenter** for Apple Silicon Macs, written in C11 /
Objective-C / MSL 3.2.

## Design
- **Decoupled C ABI (`include/metal_mfg.h` → `libmetal_mfg.dylib`):** accepts standard `(color_prev, color_curr, depth_curr, motion_vectors)` `MTLTexture` handles from any renderer (native Metal, Unity, Godot, Wine/Metal bridges, or offline benchmarks).
- **Arbitrary Multiplier (`x2`, `x3`, `x4`, `x5`, `x6`):** prepares the depth-aware dilated motion-vector field once per real frame, then synthesizes all `M - 1` intermediate frames at `t = 1/M … (M-1)/M` with bidirectional motion-compensated warping and photometric disocclusion handling.
- **Optical-flow fallback (`shaders/mfg_interpolate.metal`):** when `motion_vectors == NULL`, a GPU 2-level coarse-to-fine block-matching pipeline (1/4-res RGB coarse search ±48 px → 1/2-res refinement → joint-bilateral full-res upsample) estimates a dense screen-space motion field directly from `(color_prev, color_curr)` in under 1 ms @ 1080p. Works even when the engine/video source exposes no motion vectors or depth.
- **Improved disocclusion (`shaders/mfg_interpolate.metal`):** `mfg_prepare_mv` compares center depth against a 3x3 neighborhood to detect silhouettes and dilates foreground MVs across edges; `mfg_interpolate_frame` adds a bidirectional motion-consistency check, foreground/background depth disocclusion classification, and an 8-tap joint-bilateral (spatial + photometric + depth) edge-preserving hole fill to minimize haloing/ghosting around fast silhouettes.
- **Hybrid MetalFX backend (`METAL_MFG_BACKEND_HYBRID_MTLFX`):** on macOS 26+ with `<MetalFX/MTLFXFrameInterpolator.h>` (weak-linked `-weak_framework MetalFX`), uses `MTLFXFrameInterpolator` for `t = 0.5` (x2, and the midpoint of x4) while compute synthesis fills t=0.25/0.75 for x4; gracefully falls back to `COMPUTE_WARP` when unavailable.
- **Single-owner monotonic presenter (`include/metal_mfg_presenter.h` → `libmetal_mfg.dylib`):** snapshots frame inputs into a private 3-slot ring, runs one interpolation burst per real frame, and presents all intermediates + the real frame strictly in monotonic time order on one dedicated serial GCD queue. UI textures are composited crisp and un-warped on every frame via `presentDrawable:afterMinimumDuration:`; newer real frames skip stale intermediates and jump forward. Tracks `frames_presented`, `stale_drops`, and `monotonic_violations` (always 0).
- **Universal binary:** `libmetal_mfg.dylib` is built for both `arm64` and `x86_64` (dlopen-compatible from native and Rosetta processes) with the MSL 3.2 shader embedded.
- **Target use case:** 30 FPS → 120 FPS (`x4`) or 24–30 FPS → 144 FPS (`x5`/`x6`) on 144 Hz monitors, pairable with `metal-reflex` to minimize input latency.

## Build & GPU Verification (Apple Silicon)
```sh
make test      # PSNR+SSIM for x2/x3/x4/x6, optical-flow fallback, hybrid MTLFX, headless presenter checks
make viewer    # builds build/mfg_viewer (AppKit + CAMetalLayer demo, keys 1-6 switch x1..x6)
lipo -info build/libmetal_mfg.dylib
```
`make test` is headless and never launches a GUI window. Run `./build/mfg_viewer` manually for the interactive 144 Hz demo.

