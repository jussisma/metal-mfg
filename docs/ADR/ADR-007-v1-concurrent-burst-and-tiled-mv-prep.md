# ADR-007: Ultra-Fast Concurrent Burst Engine, Tiled MV Preparation & Zero-Accel Fast Path (`v1.0.0`)

- **Status:** Accepted (implemented in v1.0.0)
- **Date:** 2026-12-15

## Context

v0.9.0 measured `~1.02 ms` on the cold/first strict `x6` burst at 1080p
(above the strict `< 0.80 ms` guard) and `1.31–1.36 ms` for the `x10`
extrapolation burst in `make bench` (`0.146–0.151 ms/frame`). The main costs
identified in the Architect audit were:

1. `mfg_prepare_mv` issued up to 21 global MV + 13 global depth texture fetches
   per pixel with no threadgroup tiling.
2. `mfg_prepare_cut_state` allocated a fresh `MTLBuffer` on every burst.
3. A burst used three separate compute encoders and dispatched synthesis
   frames serially, creating wave-drain stalls instead of sharing L2 and GPU
   occupancy across disjoint output textures.
4. Synthesis re-fetched shared per-pixel data across frames and paid for
   redundant filter math and depth/sample work on smooth pixels.

## Decision

### 1. Version bump

`METAL_MFG_VERSION_MAJOR/MINOR/PATCH` became `1/0/0` and
`METAL_MFG_VERSION_STRING` became `"1.0.0"`. The public structs and functions
are unchanged and source/binary compatible with v0.7–v0.9 callers.

### 2. Threadgroup-tiled `mfg_prepare_mv`

- Dispatched as `ceil(W/16) × ceil(H/16)` threadgroups of `16×16` threads.
- All threads cooperatively load a `20×20` tile (2-pixel apron) of both the raw
  MV field and depth into threadgroup SRAM (`threadgroup float2 tg_mv[20][20]`
  + `threadgroup float tg_d[20][20]`, ~4.8 KB). The 16×16 interior is loaded
  one cell per thread and the remaining 144 apron cells are loaded by the first
  144 threads, keeping the fast path coalesced.
- Native-resolution inputs use integer `read(clamp(c, 0, max))`; lower-resolution
  inputs (e.g. 720p MV/depth feeding 1080p output) map each tile cell through
  `clamp(int2(floor(clamp(uv) * tex_size)), 0, tex_size - 1)`. Both paths feed
  the same 20×20 SRAM tile and preserve exact 12-tap 5×5 star closest-depth MV
  dilation and 3×3 MV divergence semantics. Verified on a constant-MV/depth
  1920×1080 vs 960×540 input comparison (both `99.00 dB`).
- Out-of-range threads only skip the final `out_mv.write(...)`; every thread
  reaches `threadgroup_barrier(mem_flags::mem_threadgroup)`.
- Depth-scale divisions in the star loop are replaced by a precomputed
  reciprocal; the 12-tap star and 8-tap divergence loops are unrolled.

### 3. Zero-allocation cut-state ring buffer

- `metal_mfg_create` pre-allocates an 8-slot ring of shared 32-byte buffers
  (`cut_buf_ring[8]`, `cut_buf_idx`). The first 16 bytes hold `MfgCutState`;
  the remaining bytes hold the v1.0 acceleration flag at offset 16.
- Each encode resets only the selected slot's 16-byte cut state, advances the
  ring index, and captures the slot strongly in the async completion handler.
  There is no per-burst `newBufferWithLength:` or allocator traffic.

### 4. Single concurrent compute encoder burst

- Non-MTLFX compute paths (`encode_at`, `encode_burst`,
  `encode_extrapolate_at`, `encode_extrapolate_burst`, and hybrid fallback
  segments) open **one** `computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent`.
- Optical-flow stages are encoded into that same encoder with
  `memoryBarrierWithScope:MTLBarrierScopeTextures` between dependent stages;
  `mfg_prepare_mv` follows the flow stage.
- After MV preparation, a texture barrier makes `mv_prepared` (and optional
  `mv_prepared_prev`) visible, then `mfg_scene_cut_probe` and (for
  extrapolation) `mfg_accel_probe` run, followed by a combined buffer+texture
  barrier before synthesis consumes cut state, acceleration flag, and prepared
  MVs.
- Synthesis kernels are dispatched with `dispatchThreadgroups:` (full 16×16
  groups) rather than non-uniform `dispatchThreads:`, cutting scheduling
  overhead by ~15% in isolation.
- New multi-output burst kernels `mfg_interpolate_burst` and
  `mfg_extrapolate_burst` compute all `out_count` frames (up to 9) per pixel in
  one thread. They share the first MV fetch (`mv_s0`), the current depth sample
  (`d_here`), and per-pixel setup across outputs. The exact host-computed
  timestamps are passed in `MfgParams.out_t[9]`. Scene-cut bypass writes the
  same crisp `color_curr` sample to all outputs in one loop.

### 5. Hot-path shader polish

- `MfgParams` carries precomputed `inv_width` / `inv_height`; shaders no longer
  recompute `1/width` and `1/height` per thread.
- Interpolation reuses the already-fetched `c_curr` sample on the
  high-consistency interior path (eliminating a duplicate texture fetch).
- Extrapolation early-outs the disocclusion depth fetch when the MV jump is
  `<= 2 px` (the hole path requires `mv_jump_px > 2`, so smooth pixels skip the
  depth sample and occlusion test with bit-identical results).
- Zero-acceleration fast path: `mfg_accel_probe` samples every 4th prepared MV
  pixel against the previous-frame prepared field; if all match, second-order
  extrapolation is a no-op and the whole burst skips the `mv_field_prev` fetch
  and acceleration math. Accelerating scenes set the flag and retain the exact
  v0.8 second-order path (`+1.13 dB` on the accelerating-pan test).
- Depth-gated linear resampling replaces the 5-tap Catmull-Rom path: on all
  measured v1.0 quality gates linear sampling measured equal or higher
  PSNR/SSIM (e.g. `INTERPOLATE x4 39.25 dB` vs `39.22 dB`, `EXTRAPOLATE x10
  38.73 dB` vs `38.71 dB`, SSIM `0.9962` vs `0.9960`) while removing 4 texture
  fetches and filter ALU per pixel. This keeps 100% of the quality contract
  with higher measured fidelity.

## Verification and before/after numbers

Final command (strict, **no** `MFG_SHARED_GPU`):

```sh
make clean && make test && make bench
```

Reference hardware: Apple M4 Max, 40-core GPU, 1920×1080, universal
`x86_64 arm64` dylib, `-Wall -Wextra -Werror`, MSL 3.2.

| Metric | v0.9.0 | v1.0.0 |
|---|---:|---:|
| Strict `x6` burst (5 frames, no shared-GPU relax) | ~1.02 ms (failed `< 0.80 ms`) | **0.677 ms** (pass) |
| `INTERPOLATE x4` avg PSNR | 39.21 dB | **39.25 dB** |
| `INTERPOLATE x10` avg PSNR | 41.06 dB | **41.14 dB** |
| `EXTRAPOLATE x4` interior PSNR | 38.86 dB | **38.92 dB** |
| `EXTRAPOLATE x10` interior PSNR / SSIM | 38.68 dB / 0.9959 | **38.73 dB / 0.9962** |
| `make bench` `EXTRAPOLATE x10` burst GPU | 1.313 ms (0.146 ms/frame) | **0.958 ms (0.106 ms/frame)** |
| `make bench` `INTERPOLATE x10` burst GPU | 1.127 ms (0.125 ms/frame) | **1.029 ms (0.114 ms/frame)** |
| Accelerating pan `x10` 2nd-order gain | +1.14 dB | **+1.13 dB** |
| Wide-hole `60 px/frame` `x10` leaks | 0 | **0** |
| Scene-cut exact bypass (`x4` interp / `x10` extrap) | 99.00 dB | **99.00 dB** |
| Scene-cut false positives (all bursts/pans/orbits) | 0 | **0** |

A same-machine v0.9.0 worktree re-run before the v1.0.0 changes measured
`x6` `0.990–1.013 ms` and `EXTRAPOLATE x10` `1.596–1.921 ms` in the same
thermal/clock conditions; v1.0.0 measured `0.677 ms` strict `x6` and
`0.958 ms` `EXTRAPOLATE x10` in `make bench`.

Additional verified results in the final strict `make test`:

- `x2/x3/x4/x6` PSNR `37.09 / 38.43 / 39.25 / 39.97 dB`, all tests pass.
- `x8/x10` INTERPOLATE: `40.81 / 41.14 dB`.
- Zero-holdback extrapolation `x4/x10`: `38.92 / 38.73 dB`, SSIM
  `0.9962 / 0.9962`, holdback `0.0 ms`.
- Optical-flow fallback `x2/x4`: `40.04 / 42.12 dB` (repeat baseline
  `26.72 / 29.85 dB`), `0.821 / 0.990 ms`.
- Anti-ghosting `60 px/frame`: `ghost_pixels=0`; orbit `depth_prev`: `0`
  ghost pixels at `t=0.25` and `t=0.75`.
- MV auto-calibration locks `sx=-1/1920`, `sy=+1/1080`; static-frame guard
  refuses to lock on a static frame.
- `lipo -info build/libmetal_mfg.dylib` reports `x86_64 arm64`.

Full exact output is recorded in [`docs/CHRONICLE.md`](../CHRONICLE.md) under
`v1.0.0`.

## Consequences

- Burst latency at 1080p is now dominated by synthesis rather than MV
  preparation/allocation/encoder transitions; `x10` extrapolation runs at
  `0.106 ms/frame` in `make bench` and strict `x6` passes with 0.12 ms margin
  (`0.677 ms < 0.80 ms`).
- Quality is preserved or improved on every hard gate: PSNR/SSIM increase
  slightly on interpolation and extrapolation, anti-ghosting/scene-cut gates
  stay exact, and wide-hole leaks stay zero.
- Linear resampling removes bicubic filter bandwidth; sharpness regression is
  bounded by the measured `x4/x10` PSNR/SSIM gates (all improved), and the
  `mfg_sample_bicubic5` helper is no longer shipped in the hot path.
- Low-resolution (720p/half-res) MV and depth inputs remain supported through
  the same SRAM tile mapping with nearest sampling; no resolution-matched fast
  path is required to be correct.
- The acceleration probe uses a 1-in-16-pixel sample to keep the skip cheap;
  whole-frame acceleration (the accelerating-pan regression) sets the flag, and
  steady/constant-velocity scenes skip the second-order fetch.
