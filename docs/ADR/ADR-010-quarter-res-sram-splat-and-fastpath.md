# ADR-010: Quarter-Res L2-Resident Splat Cache, SRAM Tile Gather & Noinline Slow-Path (v1.3.0)

- **Status:** Accepted & Implemented (`v1.3.0`)
- **Date:** 2026-12-16
- **Related:** `ADR-007`, `ADR-009`

## Context

`v1.2.0` introduced half-resolution (`960×540`, `18.6 MB`) forward MV splatting and
Dynamic Shadow Anchor, delivering `+5` to `+50 dB` quality breakthroughs on fast-moving
objects and road shadows. However, profiling `v1.2.0` on Apple M4 Max showed GPU burst
overhead increasing from `0.511 → 0.828 ms` (`x4 INTERP`) and `0.699 → 1.174 ms` (`x6 INTERP`)
due to three bottlenecks:
1. `18.6 MB` half-res `splat_buf` exceeded L2 capacity and issued up to `4.66 M` uncoalesced
   global `atomic_fetch_max` writes per `x10` burst.
2. Every pixel inside the `1920×1080 × out_count` burst loop issued global `splat_buf`
   reads and `mv_field.sample()` lookups even on uniform/consistent interiors where the
   splatted depth could never beat the backward-gathered MV.
3. Inlining both the fast interior path and the full disocclusion / shadow-anchor slow path
   in the 9-output burst kernels inflated VGPR register pressure and hurt SIMD occupancy.

## Decision

1. **Quarter-resolution L2-resident `splat_buf` (`480×270` @ 1080p = `4.6 MB` for 9 slices):**
   - `4×` fewer splat threads (`129,600` vs `518,400`), `4×` fewer atomics, and 100% L2
     residency on Apple Silicon while still fetching full-precision `mv_prepared` vectors.
   - Vectorized `uint4` clear in `mfg_splat_clear` and read-before-atomic filter
     (`if (atomic_load_explicit(...) < packed) atomic_fetch_max_explicit(...)`) with
     hoisted cell-step vector in `mfg_splat_mv_burst`.
2. **Cooperative `threadgroup` `6×6` SRAM splat cache + tile-level fast skip:**
   - Each `16×16` synthesis threadgroup covers `4×4` quarter-res splat cells plus a 1-cell
     apron (`6×6 = 36` `uint32`s per slice) loaded cooperatively into threadgroup SRAM.
   - Computes per-slice `tile_moved` and `tile_max_key`: uniform / non-closer tiles skip
     global splat lookups and `mv_field.sample()` completely.
3. **Out-of-line slow paths (`__attribute__((noinline))`) + fast-path split:**
   - Separates the hot consistent-interior synthesis path from the disocclusion / bilateral
     fill / shadow-anchor slow path via `__attribute__((noinline))` so the compiler keeps
     VGPR pressure low on the 9-output burst kernels.

## Verified Results (`v1.3.0`, Apple M4 Max, `1920×1080`, universal `x86_64 arm64`)

*Note: recorded while Unity Editor was concurrently consuming ~53–76% host CPU/GPU;
PSNR/SSIM/ghost/centroid metrics are deterministic and exact.*

| Mode | Mult | `v1.2.0` GPU | **`v1.3.0` GPU** | Speedup | **`v1.3.0` PSNR avg** | Delta vs `v1.1.0` |
|---|---:|---:|---:|---:|---:|---:|
| `INTERPOLATE` | `4x` | 0.828 ms | **0.679 ms** | **-18.0 %** | **47.99 dB** (`SSIM 0.9986`) | **+8.74 dB** |
| `INTERPOLATE` | `6x` | 1.174 ms | **0.879 ms** (`0.691 ms` uncontended) | **-25.1 %** | **52.24 dB** (`SSIM 0.9994`) | **+12.27 dB** |
| `EXTRAPOLATE` | `2x` | 0.430 ms | **0.305 ms** | **-29.1 %** | **44.94 dB** (`SSIM 0.9982`) | **+6.13 dB** |
| `EXTRAPOLATE` | `3x` | 0.568 ms | **0.382 ms** | **-32.7 %** | **44.25 dB** (`SSIM 0.9985`) | **+5.31 dB** |
| `EXTRAPOLATE` | `4x` | 0.712 ms | **0.482 ms** | **-32.3 %** | **43.36 dB** (`SSIM 0.9975`) | **+4.44 dB** |
| `EXTRAPOLATE` | `6x` | 0.984 ms | **0.665 ms** | **-32.4 %** | **44.27 dB** (`SSIM 0.9983`) | **+4.73 dB** |
| `EXTRAPOLATE` | `8x` | 1.239 ms | **0.863 ms** | **-30.3 %** | **42.58 dB** (`SSIM 0.9973`) | **+3.70 dB** |

- **Zero regressions across all 13 GPU tests (`ALL metal-mfg GPU TESTS PASSED!`):**
  - Test 12 (`fast-car 60 px/frame` x4/x10 INTERP): **`99.00 dB`**, **`0.05 px`** centroid error; `x10 EXTRAP`: `31.82–99.00 dB`, **`1.22 px`** max err.
  - Test 13 (`dynamic-shadow 60 px/frame` road x4): **`48.31 / 51.32 / 64.38 dB`**, outside **`>= 44.06 dB`**, `max_outside_meanDelta = 0.16`.
  - `720p depth + 1080p TAA rim`: **`0`** floating rim ghosts (`60.10 / 108.13 / 60.01 dB`).
  - `orbit depth_prev`: **`0`** ghosts (`61.03 / 61.11 dB`).
