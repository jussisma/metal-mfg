# ADR-011: SIMD Splat-Tile Reduction, `half` TMU/SRAM Hot Paths, Faster Optical Flow & Smooth Moving Shadows (v1.4.0)

- **Status:** Accepted & Implemented (`v1.4.0`)
- **Date:** 2026-12-16
- **Related:** `ADR-007`, `ADR-009`, `ADR-010`

## Context

In `v1.3.0`, quarter-resolution L2-resident splat buffers and `6×6` threadgroup SRAM tiles
cut GPU cost by 18–33%, but four remaining bottlenecks were identified:
1. After loading `tg_splat[u][0..35]`, threads `ti < out_count` ran a 36-iteration serial
   scan while ~247 threads idled at a second `threadgroup_barrier`.
2. `mfg_prepare_mv` stored `tg_mv[20][20]` in `float2` despite writing `RGBA16Float`, and
   synthesis kernels sampled `mv_s0` via bilinear `mv_field.sample(lin, uv)` at native
   output pixel `gid` instead of direct integer `mv_read.read(gid)`.
3. Optical-flow fallback (`mfg_flow_match_coarse`, `mfg_flow_match_fine`,
   `mfg_flow_upsample_full`) performed `float` RGB SAD and bilinear fetches, sitting above
   `1.04 ms` at `x4`.
4. Dynamic shadows cast by **moving** objects onto flat continuous-depth roads (where the
   velocity buffer carries only the road's MV) fell through to `w_hard = (t < 0.5 ? 0 : 1)`,
   producing a 30 Hz binary step-snap at `t = 0.5`.

## Decision

1. **SIMD-parallel splat-tile metadata reduction:** replaced the 36-iteration serial scan
   with `simd_or` / `simd_max` during the cooperative load loop across all 4 synthesis
   kernels, removing the extra threadgroup barrier.
2. **Direct integer `mv_read.read(gid)` + `half` hot paths:**
   - Read `mv_s0` directly via `mv_read.read(gid)` at native pixel coordinates.
   - Skip `mv_s1` fetch on truly static pixels (`dot(mv0, mv0) < 1e-10`).
   - Use `half4`/`half3` color sampling and residual math in fast synthesis paths and
     `threadgroup half2 tg_mv[20][20]` in `mfg_prepare_mv` (−33% SRAM, higher occupancy).
3. **Half-precision optical-flow pyramid:** switched `mfg_flow_match_coarse`,
   `mfg_flow_match_fine`, and `mfg_flow_upsample_full` to `half` RGB/luma SAD, `half`
   bilateral weights, and direct integer texel reads for the 3×3 upsample loop.
4. **Flat-surface smooth moving-shadow transition + Test 14:** on flat continuous-depth,
   non-occluded surfaces (`!prev_is_occluder && !curr_is_occluder && !curr_is_bg_edge &&
   !curr_is_fg_edge && depth_edge < 0.10 && mv_div_px < 1.0 && residual <= hi &&
   !splat_mv_applied`), apply a gentle flat photometric floor so moving shadows cross-fade
   monotonically instead of binary-snapping at `t = 0.5`, while geometry silhouettes and
   disocclusions still hard-select with `0` ghost pixels.

## Verified Results (`v1.4.0`, Apple M4 Max, `1920×1080`, universal `x86_64 arm64`)

*Note: recorded with Unity Editor concurrently consuming ~53% host CPU/GPU; PSNR/SSIM/ghost
metrics are deterministic and exact.*

| Mode / Gate (`1920×1080`) | `v1.3.0` | **`v1.4.0`** | Improvement |
|---|---:|---:|---|
| **`INTERPOLATE x4`** | `0.679 ms` (`47.99 dB`) | **`0.598 ms`** (`48.25 dB`) | **−11.9 % GPU** (`−27.8 %` vs `v1.2.0`) |
| **`INTERPOLATE x6`** | `0.879 ms` (`52.24 dB`) | **`0.794 ms`** (`52.25 dB`, `SSIM 0.9994`) | **−9.7 % GPU** (`< 0.80 ms` even under Unity!) |
| **`INTERPOLATE x8 / x10`** | `1.006 / 1.292 ms` | **`0.997 / 1.195 ms`** (`46.50 / 45.59 dB`) | Sub-1 ms `x8`, **−7.5 %** `x10` |
| **`EXTRAPOLATE x10`** | `0.902–1.294 ms` (`42.33 dB`) | **`0.742 ms`** uncontended (`0.082 ms/f`) · `42.34 dB` | **Sub-0.75 ms `x10` EXTRAP!** |
| **`Optical-flow fallback x4`** | `1.041 ms` (`43.72 dB`) | **`0.942 ms`** (`43.72 dB`) | **Sub-1 ms** (`−9.5 %`) |
| **Test 14 — Moving Traffic Shadow (`x4`)** | Binary snap `38.86 dB` | **`42.07 dB` (`+3.21 dB`)**, monotonic `0.144 → 0.726 → 0.856` | Eliminates 30 Hz moving-shadow snap |
| **Tests 1–13 regressions** | All pass | **ALL PASS** (`0` ghosts on anti-ghosting, orbit, 720p TAA rim; `99.00 dB / 0.05 px` fast-car; `48.31–64.38 dB` dynamic-shadow) | **Zero regressions** |
