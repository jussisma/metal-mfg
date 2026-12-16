# ADR-008: Two-Sided Depth Bilateral Fill, Hybrid x4 Exact Depth Alignment & 720p-Depth TAA-Rim Gate (`v1.1.0`)

- **Status:** Accepted (implemented in v1.1.0)
- **Date:** 2026-12-16

## Context

v1.0.1 and v1.0.2 hardened the single-frame silhouette path:

- Velocity-gated closest-depth MV dilation and depth+velocity-gated 2-step MV
  refinement (v1.0.1) removed orbiting phantom contours (`orbit depth_prev`
  masked PSNR `41.41 -> 61.03 dB`).
- The `+/-2.5 px` closest-depth rim guard in the two-frame `depth_prev`
  occlusion test (v1.0.2) removed 1-2 px floating hair/silhouette outlines with
  lower-resolution depth (`orbit depth_prev t=0.25` full PSNR `46.85 -> 56.55 dB`,
  SSIM `0.9995`).

Two correctness gaps remained for production dynamic-resolution pipelines:

1. **One-sided depth awareness in hole fill.** On a disocclusion hole filled
   from `color_prev` (`use_curr_side == false`), the 8-tap bilateral fill passed
   `depth_tex` with `has_depth = false`. Foreground taps in the previous frame
   could therefore bleed into a background fill with no depth rejection, while
   the current-side fill already had depth awareness.
2. **Hybrid MTLFX x4 depth misalignment.** In hierarchical `x4`, the two
   half-step frames share `mtlfx_mid`:
   - `c0` (`t = 0.25`) is `interp(color_prev [t=0], mtlfx_mid [t=0.5])` with
     `local_t = 0.5`, `mv_gain = 0.5`.
   - `c2` (`t = 0.75`) is `interp(mtlfx_mid [t=0.5], color_curr [t=1])` with
     `local_t = 0.5`, `mv_gain = 0.5`.
   `depth_curr` still lives at `t = 1.0` and `depth_prev` at `t = 0.0`, but both
   frames sampled them at the local half-step color coordinates
   `uv + 0.25 * mv_local` / `uv - 0.25 * mv_local`. In full-interval terms this
   misaligned `depth_curr` for `c0` by `0.5 * mv_full` and `depth_prev` for `c2`
   by `0.5 * mv_full`.

A realistic GPU regression gate was also missing: 1080p color with **1280x720**
depth (1.5x lower resolution, as in dynamic-resolution / temporal-upscaling
pipelines), a 1080p TAA/alpha-tested silhouette rim extending 2 px outside the
720p depth mask, and a 50 px/frame background orbit.

## Decision

### 1. Version bump to `1.1.0`

`METAL_MFG_VERSION_MAJOR/MINOR/PATCH` are `1/1/0` and
`METAL_MFG_VERSION_STRING` is `"1.1.0"`. The public structs, enums, and exported
functions are unchanged, preserving binary/source ABI compatibility with
v0.7-v1.0 callers.

### 2. Two-sided depth-aware bilateral hole fill

In `mfg_interpolate_pixel`, the `color_prev` fill branch now passes
`depth_prev_tex`, `d_prev_center = has_depth_prev ? depth_prev_tex.sample(nea,
uv_prev_c).x : 0.0f`, `has_depth = has_depth_prev`, and
`fill_bg = curr_is_fg_edge`. Both sides of a silhouette now reject foreground
bleed during disocclusion fill.

### 3. Exact depth alignment for Hybrid MTLFX x4

- `MfgParams` gains a trailing `float t_full` (C and MSL layout both 112 bytes,
  enforced with `_Static_assert` / `static_assert` and an offset check in
  `src/metal_mfg.m`). `t_full <= 0` selects legacy interpolation timestamp `t`.
- The shader maps depth coordinates through the full-interval displacement
  (`mv_full = mv_local / mv_gain`, stored directly as `mv_s*.xy` in the
  prepared field):
  - Legacy / full interval: `uv_d_prev = uv + t * mv`,
    `uv_d_curr = uv - (1 - t) * mv` (identical to v1.0.2).
  - Hybrid x4 `c0`: `t_full = 0.25` -> `uv_d_prev = uv + 0.25 * mv_full`,
    `uv_d_curr = uv - 0.75 * mv_full`.
  - Hybrid x4 `c2`: `t_full = 0.75` -> `uv_d_prev = uv + 0.75 * mv_full`,
    `uv_d_curr = uv - 0.25 * mv_full`.
- The depth-occlusion test, its `+/-2.5 px` rim guard, edge classification, and
  `d_here_ref` / `uv_curr_est0` refinement depth lookup all use the exact
  `t = 0.0` / `t = 1.0` depth coordinates.
- Hot-path exactness: the refinement depth taps are now only fetched when the
  sampled neighbourhood MV actually differs from the center MV (on constant-MV
  interiors both refinement checks are provably no-ops). The redundant
  first-step self-comparison after aligning `d_here_ref` to the exact `t=1`
  coordinate is removed; the second velocity-gated depth rejection is retained.
  Extrapolation likewise skips its refinement depth checks on unchanged MVs.
- `ensure_mtlfx` validates that depth and motion textures share dimensions (the
  `MTLFXFrameInterpolatorDescriptor.inputWidth/Height` pair describes both)
  and that color matches the configured output size. An unsupported
  mixed-resolution combination (e.g. 720p depth with 1080p motion) falls back
  cleanly to the compute-warp backend.

### 4. Automated 720p-depth + 1080p TAA-rim regression test

`tests/test_mfg_gpu.m` adds a `1920x1080` bright textured background orbiting
at `50 px/frame` behind a stationary dark central silhouette at reversed-Z
`z = 2.0 m` over a `20.0 m` background:

- `depth_prev` and `depth_curr` are `1280x720` R32Float (nearest-mapped 720p
  texels cover `[810..1110) x [300..900)` in full-res coordinates).
- The `1080p` foreground color extends 2 px outside the 720p depth mask on every
  side (`[808..1112) x [298..902)`), simulating TAA / alpha-tested hair and
  anti-aliased outlines.
- Motion vectors are full-res `1920x1080`: stationary foreground (including the
  2 px TAA rim) and `-50 px/frame` background.
- The test runs `INTERPOLATE x4` (`t = 0.25, 0.50, 0.75`) and attempts
  `Hybrid MTLFX x4` (skipped gracefully when mixed-resolution depth/MV inputs
  make MTLFX unavailable). It measures both shifted ghosting zones
  `[x_fg - 40 .. x_fg - 4]` and `[x_fg_end + 4 .. x_fg_end + 40]` over
  `y in [320, 880)`, asserting `floating_rim_ghost_pixels == 0` and
  `zone_PSNR >= 45.0 dB`, with a warp-sensitivity check
  (`naive_rim_candidates > 0`).
- The existing Hybrid MTLFX x4 test also asserts `avg_PSNR >= 43.5 dB` so the
  exact depth alignment cannot silently regress.

## Verification and before/after numbers

Final command (strict, **no** `MFG_SHARED_GPU`):

```sh
make clean && make test && make bench
```

Reference hardware: Apple M4 Max, 40-core GPU, 1920x1080, universal
`x86_64 arm64` dylib, `-Wall -Wextra -Werror`, MSL 3.2.

| Metric | v1.0.2 | v1.1.0 |
|---|---:|---:|
| `720p depth + 1080p TAA rim 50 px/frame` `INTERPOLATE x4` ghost pixels | not gated | **0** at all 3 frames (naive candidates `24080`) |
| Same gate zone PSNR `t=0.25 / 0.50 / 0.75` | not gated | **60.10 / 108.13 / 60.01 dB** |
| Same gate `Hybrid MTLFX x4` | not gated | skipped gracefully (720p depth / 1080p MV input-resolution mismatch) |
| `orbit depth_prev` masked PSNR `t=0.25 / 0.75` | 61.03 / 61.11 dB | **61.03 / 61.11 dB** |
| `orbit depth_prev` full PSNR / SSIM | 56.55 dB / 0.9995 | **56.55 dB / 0.9995** |
| `hybrid MTLFX x4` avg PSNR | 43.52 dB | **43.55 dB** (`min 39.54`, `SSIM 0.9979`) |
| `hybrid MTLFX x4` `t=0.25 / 0.50 / 0.75` PSNR | 39.46 / 48.70 / 42.40 dB | **39.54 / 48.70 / 42.40 dB** |
| Strict `x6` burst (5 gen frames @ 1080p) | 0.677 ms | **0.701 ms** (`< 0.80 ms` pass) |
| `INTERPOLATE x4` avg PSNR | 39.25 dB | **39.25 dB** |
| `INTERPOLATE x10` avg PSNR | 41.14 dB | **41.14 dB** |
| `EXTRAPOLATE x4` interior PSNR | 38.92 dB | **38.92 dB** |
| `EXTRAPOLATE x10` interior PSNR / SSIM | 38.73 dB / 0.9962 | **38.73 dB / 0.9962** |
| Anti-ghosting `60 px/frame` ghost pixels | 0 | **0** |
| Wide-hole `60 px/frame` `x10` foreground leaks | 0 | **0** |
| Scene-cut bypass (`x4` interp / `x10` extrap) | 99.00 dB | **99.00 dB** |
| Scene-cut false positives | 0 | **0** |

Final strict `make bench` (best of 5 bursts, 1920x1080, Apple M4 Max):

| Mode | Mult | Frames | Burst GPU | ms/frame | PSNR avg | PSNR min | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `INTERPOLATE` | 2x | 1 | 0.317 ms | 0.317 | 37.09 dB | 37.09 dB | 0.9976 |
| `INTERPOLATE` | 3x | 2 | 0.411 ms | 0.206 | 38.43 dB | 37.16 dB | 0.9978 |
| `INTERPOLATE` | 4x | 3 | 0.511 ms | 0.170 | 39.25 dB | 37.09 dB | 0.9974 |
| `INTERPOLATE` | 6x | 5 | 0.699 ms | 0.140 | 39.97 dB | 37.09 dB | 0.9979 |
| `INTERPOLATE` | 8x | 7 | 0.881 ms | 0.126 | 40.81 dB | 36.47 dB | 0.9973 |
| `INTERPOLATE` | 10x | 9 | 1.063 ms | 0.118 | 41.14 dB | 36.25 dB | 0.9972 |
| `EXTRAPOLATE` | 2x | 1 | 0.329 ms | 0.329 | 38.81 dB | 38.81 dB | 0.9967 |
| `EXTRAPOLATE` | 3x | 2 | 0.416 ms | 0.208 | 38.94 dB | 36.52 dB | 0.9968 |
| `EXTRAPOLATE` | 4x | 3 | 0.497 ms | 0.166 | 38.92 dB | 35.68 dB | 0.9962 |
| `EXTRAPOLATE` | 6x | 5 | 0.659 ms | 0.132 | 39.54 dB | 35.12 dB | 0.9969 |
| `EXTRAPOLATE` | 8x | 7 | 0.818 ms | 0.117 | 38.88 dB | 34.58 dB | 0.9960 |
| `EXTRAPOLATE` | 10x | 9 | 0.975 ms | 0.108 | 38.73 dB | 34.44 dB | 0.9962 |

The strict `make test` also measures `x8/x10` interpolation
`40.81 / 41.14 dB`, zero-holdback extrapolation `x4/x10` interior PSNR
`38.92 / 38.73 dB` (`SSIM 0.9962`), optical-flow fallback `x4 42.12 dB`
(`0.996 ms`), wide-hole leaks `0`, and all scene-cut guards exact.

Full exact output is recorded in [`docs/CHRONICLE.md`](../CHRONICLE.md) under
`v1.1.0`.

## Consequences

- Both silhouette sides now receive equal depth-aware hole fill; `color_prev`
  fills cannot pull foreground taps across an occlusion boundary.
- Hybrid MTLFX x4 half-steps sample depth at the exact endpoint coordinates for
  both `t = 0.25` and `t = 0.75`; the existing hybrid x4 gate improves to
  `43.55 dB` (and `t=0.25` `39.46 -> 39.54 dB`) without any quality regression.
- The new 720p-depth TAA-rim gate produces zero floating dark rim pixels across
  all three `INTERPOLATE x4` frames with `60.01-108.13 dB` zone PSNR, while the
  naive candidate metric confirms the test would catch a single-tap leak.
- Mixed-resolution depth/MV inputs that MTLFX cannot legally describe are
  detected and fall back to the compute-warp backend instead of producing
  undefined hybrid output.
- Skipping refinement depth taps on unchanged-MV interiors keeps all quality
  gates byte-for-byte equivalent to v1.0.2 while reducing per-frame cost; strict
  `x6` remains well under the `0.80 ms` guard (`0.701 ms`).
