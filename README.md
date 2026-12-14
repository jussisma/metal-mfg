# metal-mfg — Multi-Frame Generation (x2 / x3 / x4 / x6) for Apple Metal

Engine-agnostic, zero-dependency **Multi-Frame Generation (x2–x6)** library for Apple Silicon Macs written in C11 / Objective-C / MSL 3.2.

## Design
- **Decoupled C ABI (`include/metal_mfg.h` → `libmetal_mfg.dylib`):** accepts standard `(color_prev, color_curr, depth_curr, motion_vectors)` `MTLTexture` handles from any renderer (native Metal, Unity, Godot, Wine/Metal bridges, or offline benchmarks).
- **Arbitrary Multiplier (`x2`, `x3`, `x4`, `x5`, `x6`):** prepares the depth-aware dilated motion-vector field once per real frame, then synthesizes all `M - 1` intermediate frames at `t = 1/M … (M-1)/M` with bidirectional motion-compensated warping and photometric disocclusion handling.
- **Target use case:** 30 FPS → 120 FPS (`x4`) or 24–30 FPS → 144 FPS (`x5`/`x6`) on 144 Hz monitors, pairable with `metal-reflex` to minimize input latency.

## Build & GPU Verification (Apple Silicon)
```sh
make test
```
