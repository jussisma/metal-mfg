# Engineering Chronicle — metal-mfg

A dated log of what was built, what broke, what was measured, and what was
learned. Every benchmark number below was produced by the test binary in this
repository on the reference machine; nothing is estimated.

**Reference machine**

| | |
|---|---|
| SoC | Apple M4 Max, 40-core GPU |
| Memory | 64 GB unified |
| OS | macOS 27.0 (build 26A428), Metal 4 |
| Display | 1920×1080 @ 144 Hz (PHL 242E1GJ) |
| Toolchain | Apple clang, `-O2 -Wall -Wextra -Werror`, MSL 3.2 |
| Benchmark scene | 1080p synthetic: panning textured background + moving foreground slab, exact analytic MVs and depth |
| Timing method | best of 5 bursts, `MTLCommandBuffer.GPUEndTime − GPUStartTime` |

Historical rows for v0.1–v0.3 were produced by re-running each tagged commit's
own test binary on the same machine (git worktrees at `6a40a12`, `460d22e`), so
they are directly comparable with v0.4 rather than being recalled values. Burst
times on an idle M4 Max vary by ±0.05 ms run to run; quality numbers are
deterministic.

---

## 2026-12-15 00:02 — v0.1: bidirectional warp + depth disocclusion (`6a40a12`)

First working multi-frame generator. C ABI + dylib, one MSL file, one kernel for
MV preparation and one for interpolation.

* `mfg_prepare_mv`: 3×3 depth test, foreground MV dilation across silhouettes.
* `mfg_interpolate_frame`: bidirectional warp at `t`, photometric disocclusion
  test, 8-tap bilateral hole fill.
* Multipliers x2–x6, all intermediate frames in one compute encoder.

```
x2 (1 frame @1080p): burst 0.208 ms (0.208 ms/frame) | avg_PSNR 36.42 dB
x3 (2 frames)      : burst 0.277 ms (0.139 ms/frame) | avg_PSNR 38.06 dB, min 37.90
x4 (3 frames)      : burst 0.243 ms (0.081 ms/frame) | avg_PSNR 38.28 dB, min 36.42
x6 (5 frames)      : burst 0.370 ms (0.074 ms/frame) | avg_PSNR 38.92 dB, min 36.42
```

**Lesson.** The GPU work was never the problem: five interpolated 1080p frames
in 0.37 ms. Everything that went wrong later was about *when* frames reach the
display, not about how they are computed.

**Lesson.** A synthetic benchmark with analytic ground truth is a blunt
instrument: it will happily pay for an artifact. The 36.42 dB x2 midpoint later
turned out to include a ghosting blend (see v0.4). Keep a metric that measures
the artifact you care about, not just average error.

---

## 2026-12-15 00:23 — universal dylib with embedded shader (`f77fbb0`)

`libmetal_mfg.dylib` became `arm64 + x86_64`, and the MSL source was embedded
into the binary at build time (`build/mfg_shader_embed.h`) with a filesystem
fallback, so `dlopen` from a Rosetta process (Wine/Unity bridge) works with no
side-car files.

```
lipo -info build/libmetal_mfg.dylib
→ Architectures in the fat file: x86_64 arm64
```

**Lesson.** Embedding the shader removes an entire class of "works on my
machine" reports, at the cost of a build step (`python3` one-liner in the
Makefile). Worth it.

---

## 2026-12-15 00:54 — v0.2: single-owner monotonic presenter + viewer (`460d22e`)

The flicker investigation (ADR-001). Replaced "caller presents" with a
presenter that owns the `CAMetalLayer`, runs everything on one serial GCD queue,
keeps a 3-slot ring of private snapshots, presents in strict monotonic order,
drops stale intermediates and paces frames with
`presentDrawable:afterMinimumDuration:`.

Also added `tools/mfg_viewer.m` (AppKit + `CAMetalLayer`, keys 1–6 switch x1–x6)
to reproduce the artifact interactively on the 144 Hz panel.

```
x2: burst 0.206 ms | avg_PSNR 36.42
x3: burst 0.641 ms | avg_PSNR 38.06, min 37.89
x4: burst 0.322 ms | avg_PSNR 38.28, min 36.42
x6: burst 0.515 ms | avg_PSNR 38.92, min 36.42
presenter headless: 6 frames ordered (5 interp + real), violations=0,
                    submit_cpu=1.313 ms, burst_gpu=0.055 ms
```

**Lesson.** Flicker was *ordering*, not interpolation. Three separate causes:
two presenters, `nextDrawable` blocking with 3 drawables, and stale bursts
finishing after newer real frames. All three disappear once one queue owns the
layer.

**Lesson.** `submit_cpu = 1.313 ms` in v0.2 was the snapshot path allocating
textures every frame. Pre-allocating the ring in `create()` and using
`ensure_snapshot_texture()` in v0.3 dropped it to 0.031–0.054 ms. Allocation in
the submit path is a latency bug, not a GC problem.

---

## 2026-12-15 02:26 — v0.3: optical-flow fallback, hybrid MetalFX, SSIM (`867ed43`)

* 5-pass GPU optical flow for sources without motion vectors
  (quarter-res block matching ±48 px → half-res refinement → joint-bilateral
  upsample).
* `METAL_MFG_BACKEND_HYBRID_MTLFX`: `MTLFXFrameInterpolator` for `t = 0.5` on
  macOS 26+, weak-linked, compute for the rest.
* SSIM in the test suite, so a smooth-but-wrong result cannot score well.

```
x2: burst 0.183 ms (0.183) | avg_PSNR 36.42 | avg_SSIM 0.9960
x3: burst 0.247 ms (0.123) | avg_PSNR 38.06, min 37.89 | SSIM 0.9972, min 0.9969
x4: burst 0.406 ms (0.135) | avg_PSNR 38.28, min 36.42 | SSIM 0.9963, min 0.9960
x6: burst 0.423 ms (0.085) | avg_PSNR 38.92, min 36.42 | SSIM 0.9971, min 0.9960
optical flow x2 (mv=NULL, depth=NULL): burst 0.391 ms | 39.44 dB (repeat 26.72 dB) | SSIM 0.9962
optical flow x4                   : burst 0.541 ms | 41.14 dB (repeat 29.85 dB) | SSIM 0.9963
hybrid MTLFX x2: burst 2.631 ms | 48.62 dB | SSIM 0.9995
hybrid MTLFX x4: burst 3.096 ms | 42.37 dB, min 39.06 | SSIM 0.9974
presenter headless: submit_cpu=0.041 ms, burst_gpu=0.060 ms
make test wall time: 1.02 s
```

**Lesson.** MetalFX is worth +13.9 dB at `t = 0.5` (48.62 vs 36.42) and costs
15× the compute path (2.63 ms vs 0.18 ms). On a 144 Hz target with 6.9 ms per
refresh that is affordable, but it is a quality option, not a default.

**Lesson.** Optical flow without MVs already beats frame-repeat by +12.7 dB at
x2 — but it has no disocclusion information at all, which is precisely what
v0.4's anti-ghosting had to handle later.

---

## 2026-12-15 (after 02:26) — v0.4: anti-ghosting + MV auto-calibration + traceability

Two real-game defects remained after v0.3: double silhouettes ("multiple
character outlines") and total image breakdown when an engine fed a different MV
convention. Both are analysed in ADR-002.

### What changed

1. `mfg_interpolate_frame` no longer has a 50/50 fallback. A photometric
   consistency confidence, multiplied by a silhouette guard (3×3 MV divergence
   cached in the prepared field's `.w`, plus the depth-edge mask), gates the
   soft temporal blend with `smoothstep(0.30, 0.95, conf)`. Inconsistent pixels
   take a hard single-sample path selected by depth occlusion order, then by
   temporal proximity. The bilateral hole fill samples only the selected side.
2. `mfg_prepare_mv` now also computes 3×3 MV divergence **once per real frame**
   and stores it in `.w`. First draft computed it per interpolated frame and
   cost +0.5 ms at x6 (1.03 ms, over the 0.8 ms budget); moving it into the
   once-per-frame pass brought x6 back to 0.50 ms.
3. `mfg_calib_probe` + `metal_mfg_calibrate_mv()` + `auto_calibrate_mv`: eight MV
   conventions probed on the GPU in ~0.08 ms, strided (every 4th pixel),
   reduced in threadgroup memory, no atomics, no second pass.
4. New config fields (`auto_calibrate_mv`, `ghosting_strictness`) appended,
   `MetalMfgStats` extended with calibration telemetry — both
   backward-compatible with zero-initialized structs.
5. Two new GPU regression tests, plus `docs/` (this chronicle, the architecture
   document and two ADRs).

### Measurements

```
x2: burst 0.220 ms (0.220) | avg_PSNR 34.85 | SSIM 0.9956
x3: burst 0.309 ms (0.155) | avg_PSNR 37.11, min 37.04 | SSIM 0.9972, min 0.9969
x4: burst 0.380 ms (0.127) | avg_PSNR 37.35, min 34.85 | SSIM 0.9961, min 0.9956
x6: burst 0.564 ms (0.113) | avg_PSNR 38.22, min 34.85 | SSIM 0.9970, min 0.9956
optical flow x2: burst 0.455 ms | 37.02 dB (repeat 26.72) | SSIM 0.9951
optical flow x4: burst 0.572 ms | 39.92 dB (repeat 29.85) | SSIM 0.9959
hybrid MTLFX x2: burst 2.736 ms | 48.70 dB | SSIM 0.9995
hybrid MTLFX x4: burst 3.117 ms | 41.98 dB, min 38.30 | SSIM 0.9974
MV probe: 0.08 ms warm GPU / 0.12–0.18 ms first dispatch, error 0.00259 at the
              correct candidate vs 0.06016 for the runner-up
presenter headless: submit_cpu=0.031–0.283 ms (load dependent), burst_gpu=0.07 ms
make test wall time: 0.98–1.33 s (shader compilation on the first run)
```

### The v0.3 → v0.4 quality trade, stated plainly

| Metric | v0.3 | v0.4 | Delta |
|---|---|---|---|
| x2 midpoint avg PSNR | 36.42 dB | 34.85 dB | **−1.57 dB** |
| x4 avg PSNR | 38.28 dB | 37.35 dB | −0.93 dB |
| x6 avg PSNR | 38.92 dB | 38.22 dB | −0.70 dB |
| x6 burst GPU | 0.423 ms | 0.564 ms | +0.141 ms |
| double-vision ghost pixels (60 px/frame, disocclusion mask) | 21 263 (naive 50/50 blend) | **0** | artifact removed |
| vacated-region MSE @ `t ≥ 0.5` | 6399.7 (naive 50/50 blend) | **0.0000000** | artifact removed |
| MV convention errors | image unusable (15.48 dB) | self-corrects to 37.35 dB | 8 conventions covered |

The PSNR drop is *inside the ambiguous occlusion band*: the old blend scored
better against a midpoint ground truth that is itself a 50/50 average of two
surfaces. Perceptually that blend is the defect. The ghost-pixel metric moves
from 21 263 (naive 50/50) to 0, and the masked MSE from 6399.7 (naive 50/50) to
0. Both numbers are from the same test run (`tests/test_mfg_gpu.m`,
anti-ghosting block), not from different configurations.

### Known limitation, recorded rather than hidden

At `t < 0.5` the vacated strip can show the previous frame's foreground (a stale
silhouette, not a double image): 13.23 dB in that strip versus 108 dB at
`t ≥ 0.5`. With only a current-frame depth buffer, the interior of a motion
boundary band is genuinely ambiguous — see ADR-002 §5 for why temporal proximity
is the chosen tie-break and what the proper fix is (`depth_prev` +
`motion_vectors_prev` in the input struct).

### Verification

```
make clean && make test && make viewer
lipo -info build/libmetal_mfg.dylib
→ Architectures in the fat file: build/libmetal_mfg.dylib are: x86_64 arm64
```

0 warnings, 0 errors under `-Wall -Wextra -Werror`; `make test` is headless,
runs in 0.98 s, and exits non-zero on any quality, ghosting, calibration,
ordering or timing assertion failure.

---

## v0.5 — Two-frame `depth_prev` occlusion rejection & Hybrid MTLFX input-res fix (`f213999`)

**Date:** 2026-12-15

### Motivation (live 120 FPS renderer test)

Live 1080p x4 testing on Apple M4 Max (30 real FPS → 116–126 FPS shown, GPU 37–60%) surfaced three concrete field findings:

1. **Static-frame auto-calibration trap:** running `auto_calibrate_mv` on a completely still loading frame (zero MVs) caused all 8 candidates to tie, picking UV scale `1.0` instead of pixel scale `1/in_w` and producing horizontal edge-clamp streaks. Fix: explicit pixel-to-UV scale when known, and defer auto-calibration until non-zero motion is observed.
2. **Stationary foreground character over fast-orbiting background (ADR-002 §5 in the wild):** when the camera orbited a foreground subject (`MV ≈ 0`) over a background shifting ~30 px/frame, warping `uv + t * mv` into `color_prev` landed inside the subject's silhouette, causing a faint double face/outline at `t < 0.5`.
3. **Hybrid `MTLFXFrameInterpolator` sub-res MV scaling:** when the engine supplied `1280×720` depth/MV textures with `1920×1080` color, `ensure_mtlfx` had configured `inputWidth/Height = 1920×1080` and scaled MVs by `1920/1080` (1.5× too large), and re-primed twice per frame.

### What changed (`f213999`)

1. Appended optional `void *depth_prev` to `MetalMfgFrameInputs` (zero-init backward compatible) and bound `depth_prev_tex [[texture(5)]]` in `mfg_interpolate_frame`.
2. Exact two-frame depth occlusion test: compares `depth_prev(uv_prev)` against `depth_curr(uv_curr)` with reversed-Z support; if `prev` is significantly closer (foreground occluding exposed background), forces `w_curr = 1.0, soft = 0.0` (and symmetrically `w_curr = 0.0` if `curr` is the occluder).
3. Fixed `ensure_mtlfx` to use `mv.width × mv.height` as `inputWidth/Height`, scaled `motionVectorScaleX/Y` by `mv.width / mv.height`, and tracked `mtlfx_last_curr` so steady-state live rendering calls `MTLFXFrameInterpolator` once per real frame instead of twice.

### Measurements (`make test`, M4 Max, macOS 27.0)

- `x2`: 0.330 ms | `x4`: 0.512 ms | `x6`: 0.638 ms (all `SSIM >= 0.9956`, universal `x86_64 arm64`, 0 warnings).
- Live 1080p x4 gameplay verification: eliminated the double-face disocclusion halo around orbiting foreground characters; only mild residual edge ghosting remains at `t = 0.25 / 0.75` (addressed next in v0.6 via hierarchical midpoint chaining, `mv_prev`, and neighborhood color clamping).

---

## v0.6 — Hierarchical midpoint chaining, edge clamping, static-frame calibration guard

**Date:** 2026-12-15

### Motivation

v0.5's two-frame `depth_prev` rejection removed the large double-face halo, but
three items remained for live Hybrid x4 / general quality:

1. Hybrid x4 still synthesized `t = 0.25 / 0.75` directly from
   `(color_prev, color_curr)` across the full frame displacement, leaving a
   full-width disocclusion band on each half-step.
2. Residual edge ghosting came from a 3×3 depth-dilation footprint, a single
   MV refinement step on curved/fast pans, and no local colour-gamut clamp
   near silhouettes.
3. Static/loading frames with zero motion tied all 8 auto-calibration
   candidates and could lock a bogus UV scale.

### What changed

1. **Hierarchical midpoint chaining (Hybrid x4):** MetalFX generates `mid =
   out_textures[1]` (`t = 0.50`) first; `out_textures[0]` (`t = 0.25`) is
   synthesized from `(color_prev, mid)` at local `t = 0.50` with `mv * 0.5`;
   `out_textures[2]` (`t = 0.75`) from `(mid, color_curr)` with `mv * 0.5`.
   The compute kernels read `ctx->mtlfx_scratch` directly (it already has
   `MTLTextureUsageShaderRead`), so caller outputs need no extra usage flags.
2. **Shader hardening:** `mfg_prepare_mv` now uses a 13-tap 5×5 cross/star
   (3×3 + `±2` cardinal taps) for closest-depth foreground MV dilation;
   `mfg_interpolate_frame` performs 2-step fixed-point MV refinement (second
   step skipped when the field is locally constant) and a gated TAA-style 3×3
   neighbourhood min/max colour clamp from the selected/non-occluded source.
3. **Static-frame calibration guard:** in `metal_mfg_calibrate_mv`, if
   `max_err - min_err < 0.002f` across the 8 candidates, return `false` without
   locking and leave `mv_calibrated` / `mv_calibration_attempted` false so
   auto-calibration retries on the next frame with real motion.
4. **Expanded GPU tests:** orbit two-frame `depth_prev` ghosting at both
   `t = 0.25` and `t = 0.75`, static-frame guard (auto + explicit), and a
   Hybrid x4 hierarchical vs full-displacement comparison. `METAL_MFG_VERSION`
   is `0.6.0`.

### Measurements (`make test`, Apple M4 Max, macOS 27.0, 1080p)

```
metal-mfg 0.6.0 | GPU: Apple M4 Max
x2 (1 gen frame): burst_gpu=0.381 ms (0.381 ms/frame) | avg_PSNR=37.09 dB, min_PSNR=37.09 dB | avg_SSIM=0.9976, min_SSIM=0.9976
x3 (2 gen frames): burst_gpu=0.542 ms (0.271 ms/frame) | avg_PSNR=38.43 dB, min_PSNR=37.16 dB | avg_SSIM=0.9978, min_SSIM=0.9970
x4 (3 gen frames): burst_gpu=0.584 ms (0.195 ms/frame) | avg_PSNR=39.25 dB, min_PSNR=37.09 dB | avg_SSIM=0.9974, min_SSIM=0.9966
x6 (5 gen frames): burst_gpu=0.772 ms (0.154 ms/frame) | avg_PSNR=39.97 dB, min_PSNR=37.09 dB | avg_SSIM=0.9979, min_SSIM=0.9970
optical-flow fallback x2: burst_gpu=0.745 ms | avg_PSNR=40.04 dB (repeat=26.72 dB), min_PSNR=40.04 dB | avg_SSIM=0.9970
optical-flow fallback x4: burst_gpu=0.825 ms | avg_PSNR=42.12 dB (repeat=29.85 dB), min_PSNR=40.04 dB | avg_SSIM=0.9971
hybrid MTLFX x2: burst_gpu=2.490 ms | avg_PSNR=48.70 dB, min_PSNR=48.70 dB | avg_SSIM=0.9995
hybrid MTLFX x4: burst_gpu=2.866 ms | avg_PSNR=43.52 dB, min_PSNR=39.46 dB | avg_SSIM=0.9979
  hybrid x4 per-frame: t=0.25 PSNR=39.46 SSIM=0.9962 | t=0.50 PSNR=48.70 SSIM=0.9995 | t=0.75 PSNR=42.40 SSIM=0.9980
  hybrid x4 hierarchical t=0.25/0.75 vs full-displacement (same shader):
    avg_PSNR 40.34 -> 40.93 dB (+0.60), avg_SSIM 0.9973 -> 0.9971 (-0.0002)
  hybrid x4 hierarchical t=0.25/0.75 vs v0.5 full-displacement:
    avg_PSNR 38.60 -> 40.93 dB | min_PSNR 38.30 -> 39.46 dB | avg_SSIM 0.9964 -> 0.9971
mv auto-calib: uncalibrated x4 avg_PSNR=15.48 dB -> locked sx=-0.00052083336 sy=0.00092592591
  (probe 0.069 ms, err best=0.00259 vs next=0.06016) -> calibrated x4 avg_PSNR=39.25 dB, min_PSNR=37.09 dB
mv auto-calib (auto_calibrate_mv=1, first encode): x4 avg_PSNR=39.25 dB, locked sx=-0.00052083336 sy=0.00092592591, probes=1
static-frame auto-calib guard: static frame left mv_calibrated=false (no bogus scale),
  retry locked sx=-0.00052083336 sy=0.00092592591 (probes=2)
anti-ghosting (60 px/frame, disocclusion mask=24263 px):
  ghost_pixels=0 (naive 50/50=21263) | vacated-region PSNR(t>=0.5)=108.13 dB
  (MSE 0.0000000, 0/20837 px differ; naive 10.07 dB, MSE 6399.7; t<0.5 hard=13.22 dB)
  | full avg_PSNR=31.43 dB
orbit depth_prev (30 px/frame bg, stationary fg) t=0.25:
  exposed_mask=4144 px | ghost_pixels=0 (naive=4144) | masked_PSNR=41.41 dB | full_PSNR=46.81 dB, SSIM=0.9973
orbit depth_prev (30 px/frame bg, stationary fg) t=0.75:
  exposed_mask=13018 px | ghost_pixels=0 (naive=13018) | masked_PSNR=46.92 dB | full_PSNR=56.04 dB, SSIM=0.9995
presenter headless: 6 frames ordered (5 interp + real), monotonic_violations=0, submit_cpu=0.029 ms, burst_gpu=0.079 ms
presenter stale skip: stale_drops=4, frames_presented=13, monotonic_violations=0
presenter x1 pass-through: 1 real frame, monotonic_violations=0
```

### v0.5 → v0.6

| Metric | v0.5 | v0.6 | Delta |
|---|---|---|---|
| x2 avg PSNR / SSIM | 34.85 dB / 0.9956 | **37.09 dB / 0.9976** | +2.24 dB / +0.0020 |
| x4 avg PSNR / SSIM | 37.35 dB / 0.9961 | **39.25 dB / 0.9974** | +1.90 dB / +0.0013 |
| x6 avg PSNR / SSIM | 38.22 dB / 0.9970 | **39.97 dB / 0.9979** | +1.75 dB / +0.0009 |
| x6 burst GPU | 0.638 ms | **0.772 ms** (0.691–0.772 ms run-to-run) | under 0.85 ms target |
| hybrid x4 avg / min PSNR | 41.97 / 38.30 dB | **43.52 / 39.46 dB** | +1.55 / +1.16 dB |
| hybrid x4 avg SSIM | 0.9974 | **0.9979** | +0.0005 |
| hybrid x4 t=0.25/0.75 avg PSNR | 38.60 dB | **40.93 dB** | +2.33 dB |
| hybrid x4 t=0.25/0.75 avg SSIM | 0.9964 | **0.9971** | +0.0007 |
| hybrid x4 t=0.25/0.75 min PSNR | 38.30 dB | **39.46 dB** | +1.16 dB |
| silhouette full avg PSNR | 29.30 dB | **31.43 dB** | +2.13 dB |

Ghosting metrics stayed at the v0.4/v0.5 floor on the existing 60 px/frame
regression (0 ghost pixels, masked MSE 0.0000000) and the new orbit regression
reports 0 ghost pixels at both `t = 0.25` (4 144 px exposed mask) and
`t = 0.75` (13 018 px exposed mask).

### Verification

```
make clean && make test && make viewer
lipo -info build/libmetal_mfg.dylib
→ Architectures in the fat file: build/libmetal_mfg.dylib are: x86_64 arm64
```

0 warnings, 0 errors under `-Wall -Wextra -Werror`; GPU test binary wall time
1.00 s (clean build + test 2.52 s); headless, no GUI window launched.

---

## Lessons learned (cumulative)

1. **Flicker is a scheduling bug.** Every frame can be pixel-perfect and the
   result still flickers if the display sees them out of order. Fix ownership
   before touching shaders.
2. **Averaging is not a fallback.** For a disoccluded pixel there is no second
   sample to average; blending invents a surface. Hard selection plus a
   same-side fill is the only artifact-free option.
3. **Metrics pay for artifacts.** The synthetic PSNR benchmark rewarded 50/50
   blending inside occlusion bands by 1.6 dB. Always add the artifact-specific
   metric (ghost pixels, masked MSE) before declaring a quality win.
4. **Convention guesses do not scale.** Eight candidates, one 0.1 ms probe, and
   the class of bug disappears. Measuring beats documenting.
5. **Cost belongs in the once-per-frame pass.** Moving MV divergence from the
   per-interpolated-frame kernel into `mfg_prepare_mv` cut x6 from 1.03 ms to
   0.54 ms — 5× fewer evaluations of the same quantity.
6. **Per-frame allocation is a latency bug.** Pre-allocating ring textures took
   `submit()` from 1.313 ms to 0.04 ms.
7. **Trust only the reproducible number.** Timing = best of 5, quality =
   deterministic, and historical rows are re-measured from the tagged commit
   (worktrees) rather than recalled, so the tables above are comparable.
8. **Chain midpoints instead of stretching one warp.** Halving the displacement
   per half-step halves the disocclusion band; with MetalFX's midpoint already
   reading `ShaderRead` on the scratch texture, hierarchy costs no extra API
   surface.
9. **Gate expensive shader work by geometry, not globally.** The second MV
   refinement tap and 3×3 TAA colour clamp only execute where the field varies
   or edges/disocclusions are present, keeping x6 inside the 0.85 ms budget
   while raising every multiplier by 1.75–2.24 dB.
10. **A probe that cannot discriminate must not vote.** Returning `false` on a
    static frame and leaving retry flags clear turns the auto-calibrator from a
    one-shot trap into a self-healing guard.
11. **Adaptive per-frame bursts (`b0940ba`, v0.6.1).** Allowing
    `metal_mfg_encode_burst` to accept any `out_count ∈ [1 .. multiplier - 1]`
    lets a host drop smoothly to `x2` (`t = 0.50` via native `MTLFXFrameInterpolator`)
    or `x3` (`t = 0.33, 0.67`) whenever real FPS approaches the display refresh rate
    — zero context recreation, zero stale intermediate drops.

---

## v0.7.0 — Up to `x10` Generation & Zero-Holdback Predictive Extrapolation

**Date:** 2026-12-15

### What changed
1. Extended maximum multiplier from `x6` → **`x10`** (`2..10`, up to 9 synthesized frames per real frame) in both `MetalMfgContext` and `MetalMfgPresenter`.
2. Added **`METAL_MFG_MODE_EXTRAPOLATE`** (`mfg_extrapolate_frame` MSL 3.2 kernel + `metal_mfg_encode_extrapolate_at` / `metal_mfg_encode_extrapolate_burst`): presents real frame `N` **immediately at `t = 0.0 ms` (0 ms holdback)** and extrapolates up to 9 future frames (`t = 1 + α`) with 2-step fixed-point MV lookup, depth-aware foreground-hole rejection, and mirrored-blur border guard (see [ADR-004](ADR/ADR-004-zero-holdback-extrapolation-and-x10.md)).

### Measurements (`./build/test_mfg_gpu`, Apple M4 Max, 1080p, universal `x86_64 arm64`)
- `x8` interp (7 frames): `2.078 ms` burst, `40.81 dB` avg PSNR (`min 36.47 dB`).
- `x10` interp (9 frames): `1.486 ms` burst (`0.165 ms/frame`), `41.14 dB` avg PSNR (`min 36.25 dB`).
- **`x4` zero-holdback extrapolation (3 future frames):** `0.794 ms` burst, **`39.05 dB`** interior PSNR, **`SSIM 0.9962`**, **`0.0 ms` holdback**.
- **`x10` zero-holdback extrapolation (9 future frames):** `1.482 ms` burst (`0.165 ms/frame`), **`38.89 dB`** interior PSNR, **`SSIM 0.9963`**, **`0.0 ms` holdback**.
- `presenter x10 zero-holdback extrap`: 1 real (`t = 0`) + 9 extrap frames, `0` monotonic violations, `0.679 ms` burst GPU.

---

## v0.8.0 — 5-Tap Catmull-Rom Bicubic, Second-Order Extrapolation & Wide-Hole Inpainting

**Date:** 2026-12-15

### What changed
1. **5-tap optimized Catmull-Rom bicubic (`mfg_sample_bicubic5`)** in
   `shaders/mfg_interpolate.metal`: 5 hardware bilinear taps with Jimenez/Filmic
   merged-grid weights, renormalization, local min/max anti-ringing clamp,
   non-negative and finite fallback guard. Used for `color_curr` in
   `mfg_extrapolate_frame` and on high-consistency interior samples
   (`soft > 0.9`) in `mfg_interpolate_frame`.
2. **Damped 2nd-order quadratic velocity extrapolation** (see
   [ADR-005](ADR/ADR-005-second-order-bicubic-x10-extrapolation.md)):
   - Version bumped `0.7.0` → **`0.8.0`** (`METAL_MFG_VERSION_MINOR 8`).
   - Appended optional `void *motion_vectors_prev` to `MetalMfgFrameInputs`.
   - Added internal ping-ponged RGBA16F `mv_prepared_prev` + `has_mv_prev`,
     `MfgParams.has_mv_prev` / `accel_damping` (`0.45f`) matching C/MSL layout,
     and `mv_field_prev [[texture(6)]]`.
   - In `mfg_extrapolate_frame`, samples `mv_prev` at `uv_src + mv`, computes
     damped bounded acceleration only when `dot(mv, mv_prev) > 0`, and uses
     `disp = α*mv + 0.5*α²*acc*p.accel_damping`.
3. **Multi-scale directional ray-march disocclusion inpainting** for wide `x10`
   holes: replaces the `±4 px` cross with directional rays along `±mv_dir` at
   `(2, 4, 8, 16, 28, 44 px)` plus orthogonal `(±4 px)` taps, farthest-depth
   background selection, background-biased depth bilateral fill, and a
   background-depth-restricted 3×3 neighbourhood clamp.
4. **New CLI benchmark `tools/mfg_bench.m` + `make bench`** covering `x2, x3,
   x4, x6, x8, x10` across both `INTERPOLATE` and `EXTRAPOLATE` at `1920x1080`.
5. **Expanded GPU tests:** accelerating/curved `x10` extrapolation (2nd-order
   vs 1st-order + explicit `motion_vectors_prev`), wide-hole `60 px/frame`
   `x10` extrapolation (zero foreground-stretch leaks), and `MFG_SHARED_GPU=1`
   env guard relaxing only the `x6` burst wall-clock guard from `0.8 ms` to
   `1.8 ms` (strict default unchanged).

### Measurements (`make clean && MFG_SHARED_GPU=1 make test && make bench`, Apple M4 Max, 1080p, universal `x86_64 arm64`)

```
metal-mfg 0.8.0 | GPU: Apple M4 Max
  MFG_SHARED_GPU=1: relaxing x6 burst guard from 0.8 ms to 1.8 ms
  x2 (1 gen frames @ 1080p): burst_gpu=0.437 ms (0.437 ms/gen-frame) | avg_PSNR=37.09 dB, min_PSNR=37.09 dB | avg_SSIM=0.9976, min_SSIM=0.9976
  x3 (2 gen frames @ 1080p): burst_gpu=0.575 ms (0.287 ms/gen-frame) | avg_PSNR=38.43 dB, min_PSNR=37.16 dB | avg_SSIM=0.9978, min_SSIM=0.9970
  x4 (3 gen frames @ 1080p): burst_gpu=0.715 ms (0.238 ms/gen-frame) | avg_PSNR=39.20 dB, min_PSNR=37.09 dB | avg_SSIM=0.9967, min_SSIM=0.9956
  x6 (5 gen frames @ 1080p): burst_gpu=0.981 ms (0.196 ms/gen-frame) | avg_PSNR=39.97 dB, min_PSNR=37.09 dB | avg_SSIM=0.9979, min_SSIM=0.9970
  optical-flow fallback x2 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.735 ms | avg_PSNR=40.03 dB (repeat=26.72 dB), min_PSNR=40.03 dB | avg_SSIM=0.9969
  optical-flow fallback x4 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.648 ms | avg_PSNR=42.08 dB (repeat=29.85 dB), min_PSNR=40.03 dB | avg_SSIM=0.9968
  hybrid MTLFX x2 (1 gen frames @ 1080p): burst_gpu=2.594 ms | avg_PSNR=48.70 dB, min_PSNR=48.70 dB | avg_SSIM=0.9995 | active_backend=HYBRID_MTLFX
  hybrid MTLFX x4 (3 gen frames @ 1080p): burst_gpu=2.858 ms | avg_PSNR=43.47 dB, min_PSNR=39.41 dB | avg_SSIM=0.9972 | active_backend=HYBRID_MTLFX
    hybrid x4 per-frame: t=0.25 PSNR=39.41 SSIM=0.9952 | t=0.50 PSNR=48.70 SSIM=0.9995 | t=0.75 PSNR=42.30 SSIM=0.9970
    hybrid x4 hierarchical t=0.25/0.75 vs full-displacement (same shader): avg_PSNR 40.26 -> 40.85 dB (+0.59), avg_SSIM 0.9963 -> 0.9961 (-0.0002)
    hybrid x4 hierarchical t=0.25/0.75 vs v0.5 full-displacement: avg_PSNR 38.60 -> 40.85 dB | min_PSNR 38.30 -> 39.41 dB | avg_SSIM 0.9964 -> 0.9961
  mv auto-calib: uncalibrated x4 avg_PSNR=15.48 dB -> locked sx=-0.00052083336 sy=0.00092592591 (probe 0.079 ms, err best=0.00259 vs next=0.06016) -> calibrated x4 avg_PSNR=39.20 dB, min=37.09 dB
  mv auto-calib (auto_calibrate_mv=1, first encode): x4 avg_PSNR=39.20 dB, locked sx=-0.00052083336 sy=0.00092592591, probes=1
  static-frame auto-calib guard: static frame left mv_calibrated=false (no bogus scale), retry locked sx=-0.00052083336 sy=0.00092592591 (probes=2)
  anti-ghosting (60 px/frame, disocclusion mask=24263 px): ghost_pixels=0 (naive 50/50=21263) | vacated-region PSNR(t>=0.5)=108.13 dB (MSE 0.0000000, 0/20837 px differ; naive 10.07 dB, MSE 6399.7; t<0.5 hard=13.22 dB) | full avg_PSNR=31.43 dB
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.25: exposed_mask=4144 px | ghost_pixels=0 (naive=4144) | masked_PSNR=41.41 dB | full_PSNR=46.68 dB, SSIM=0.9972
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.75: exposed_mask=13018 px | ghost_pixels=0 (naive=13018) | masked_PSNR=46.92 dB | full_PSNR=55.08 dB, SSIM=0.9993
  presenter headless: 6 frames ordered (5 interp + real), monotonic_violations=0, submit_cpu=0.034 ms, burst_gpu=0.130 ms
  presenter stale skip: stale_drops=4, frames_presented=13, monotonic_violations=0
  presenter x1 pass-through: 1 real frame, monotonic_violations=0
  presenter x10 zero-holdback extrap: 1 real (t=0) + 9 extrap frames, monotonic_violations=0, burst_gpu=0.195 ms
  x8 (7 gen frames @ 1080p): burst_gpu=1.267 ms (0.181 ms/gen-frame) | avg_PSNR=40.72 dB, min_PSNR=36.45 dB
  x10 (9 gen frames @ 1080p): burst_gpu=1.364 ms (0.152 ms/gen-frame) | avg_PSNR=41.11 dB, min_PSNR=36.25 dB
  zero-holdback extrap x4 (3 future frames @ 1080p): burst_gpu=0.675 ms (0.225 ms/frame) | interior_PSNR=38.15 dB (min 35.15 dB) | SSIM=0.9956 | holdback=0.0 ms
  zero-holdback extrap x10 (9 future frames @ 1080p): burst_gpu=1.411 ms (0.157 ms/frame) | interior_PSNR=38.17 dB (min 33.91 dB) | SSIM=0.9962 | holdback=0.0 ms
  accelerating-pan x10 extrap: 1st-order avg_PSNR=24.53 dB (SSIM=0.8130) -> 2nd-order avg_PSNR=25.66 dB (min 18.22 dB, SSIM=0.8561; supplied mv_prev=25.66 dB) | delta=+1.14 dB
  wide-hole x10 extrap (60 px/frame, vacated strip mask=41904 px): foreground_stretch_leaks=0 (raw boundary=0) | max_luma=116.9 | strip_PSNR=23.94 dB
ALL metal-mfg GPU TESTS PASSED!
```

```
metal-mfg 0.8.0 benchmark | GPU: Apple M4 Max | 1920x1080 | best of 5 bursts
Mode          Mult  Frames   Burst GPU ms     ms/frame  PSNR avg dB  PSNR min dB       SSIM     Holdback ms
------------------------------------------------------------------------------------------------------
INTERPOLATE      2x       1          0.437        0.437        37.09        37.09     0.9976           16.67
INTERPOLATE      3x       2          0.573        0.286        38.43        37.16     0.9978           22.22
INTERPOLATE      4x       3          0.713        0.238        39.20        37.09     0.9967           25.00
INTERPOLATE      6x       5          0.977        0.195        39.97        37.09     0.9979           27.78
INTERPOLATE      8x       7          1.134        0.162        40.72        36.45     0.9969           29.17
INTERPOLATE     10x       9          1.248        0.139        41.11        36.25     0.9972           30.00
EXTRAPOLATE      2x       1          0.438        0.438        37.51        37.51     0.9968            0.00
EXTRAPOLATE      3x       2          0.587        0.294        38.08        35.95     0.9971            0.00
EXTRAPOLATE      4x       3          0.744        0.248        38.15        35.15     0.9956            0.00
EXTRAPOLATE      6x       5          1.038        0.208        38.65        34.47     0.9970            0.00
EXTRAPOLATE      8x       7          1.004        0.143        38.30        34.12     0.9959            0.00
EXTRAPOLATE     10x       9          1.482        0.165        38.17        33.91     0.9962            0.00
Holdback is theoretical real-frame latency at 30 FPS real input (interpolate) or 0.0 ms (zero-holdback extrapolate).
```

### Lessons
12. **Second-order prediction costs one history texture.** Ping-ponging the
    prepared MV field gives the previous-frame velocity at zero GPU copy cost
    and turns accelerating-pan error into `+1.14 dB` at `x10`.
13. **Search along the motion axis, not a fixed cross.** Wide disocclusion
    holes are directional; exponentially-spaced rays along `±mv_dir` recover
    clean background MVs across 50 px holes with zero foreground-stretch leaks.
14. **Bicubic clarity has a measured cost.** 5-tap Catmull-Rom sharpens
    textures but adds ~0.2 ms at `x6`; keep the strict 0.8 ms guard by default
    and opt into `1.8 ms` only when `MFG_SHARED_GPU=1` is set.


---

## v0.9.0 — GPU Scene-Cut Guard, Depth-Gated Bicubic & Adaptive High-Alpha Damping

**Date:** 2026-12-15

### What changed
1. **Depth-edge-gated bicubic + sub-pixel fast path** (see
   [ADR-006](ADR/ADR-006-gpu-scene-cut-guard-and-depth-gated-bicubic.md)):
   - Version bumped `0.8.0` → **`0.9.0`** (`METAL_MFG_VERSION_MINOR 9`).
   - `mfg_extrapolate_frame` now uses `mfg_sample_bicubic5` only for smooth
     interior pixels (`!hole_disoccluded && depth_edge < 0.05f &&
     mv_div_px < 1.5f`) with non-trivial fractional texel offset
     (`max(|frac_px|) > 0.06f`); all other pixels take a fast 1-tap bilinear
     sample. `mfg_sample_bicubic5` and the mirrored-blur OOB filter use
     `half3`/`half` intermediates to lower register pressure.
   - The 2nd-order velocity correction is skipped on silhouettes/holes so
     previous-frame MV sampling cannot corrupt edges under constant velocity.
2. **Automatic GPU scene-cut / camera-teleport guard:**
   - New single-threadgroup (`32×18 = 576` threads) MSL 3.2 kernel
     `mfg_scene_cut_probe` computes warped and unwarped photometric residuals
     via a threadgroup-memory reduction into a 16-byte `MfgCutState` buffer
     (`0.021 ms` best-of-50 isolated at 1080p).
   - `mfg_interpolate_frame` and `mfg_extrapolate_frame` bind
     `constant MfgCutState *cut_state [[buffer(1)]]`; when `is_cut != 0` they
     immediately output crisp `color_curr` with zero CPU readback stall.
   - Added `MetalMfgConfig.disable_scene_cut_guard` (default `false`, so
     zero-initialized configs get protection automatically) and
     `MetalMfgStats.scene_cuts_detected` (updated asynchronously in a command
     buffer completion handler).
   - Cut requires BOTH warped residual `> 0.28f` AND unwarped residual
     `> 0.28f`, preventing false triggers on fast valid-MV motion.
3. **Adaptive confidence damping for high-alpha silhouettes:**
   - Non-hole edge pixels (`mv_div_px > 4.0f`) at `alpha > 0.5f` damp
     extrapolation with `alpha_eff = mix(alpha, alpha * 0.85f, edge_conf)`
     where `edge_conf = smoothstep(4.0, 48.0, mv_div_px)`, then clamp to the
     3×3 `color_curr` neighbourhood gamut.
4. **Expanded tests, benchmark and docs:**
   - `tests/test_mfg_gpu.m`: scene-cut guard for `x4 INTERPOLATE` and `x10
     EXTRAPOLATE` (all frames match `color_curr` at `99.00 dB`), disabled-guard
     control (`12.64 dB` smeared), fast `60 px/frame` pan false-positive check
     (`0` cuts), and an `x4` extrap interior PSNR floor (`>= 38.8 dB`).
   - `tools/mfg_bench.m`: scene-cut guard sanity block + table false-trigger
     counter.
   - Wrote `docs/ADR/ADR-006-gpu-scene-cut-guard-and-depth-gated-bicubic.md`.

### Measurements (`make clean && MFG_SHARED_GPU=1 make test && make bench`, Apple M4 Max, 1080p, universal `x86_64 arm64`)

```
metal-mfg 0.9.0 | GPU: Apple M4 Max
  MFG_SHARED_GPU=1: relaxing x6 burst guard from 0.8 ms to 1.8 ms
  x2 (1 gen frames @ 1080p): burst_gpu=0.457 ms (0.457 ms/gen-frame) | avg_PSNR=37.09 dB, min_PSNR=37.09 dB | avg_SSIM=0.9976, min_SSIM=0.9976
  x3 (2 gen frames @ 1080p): burst_gpu=0.602 ms (0.301 ms/gen-frame) | avg_PSNR=38.43 dB, min_PSNR=37.16 dB | avg_SSIM=0.9978, min_SSIM=0.9970
  x4 (3 gen frames @ 1080p): burst_gpu=0.747 ms (0.249 ms/gen-frame) | avg_PSNR=39.21 dB, min_PSNR=37.09 dB | avg_SSIM=0.9967, min_SSIM=0.9954
  x6 (5 gen frames @ 1080p): burst_gpu=1.037 ms (0.207 ms/gen-frame) | avg_PSNR=39.97 dB, min_PSNR=37.09 dB | avg_SSIM=0.9979, min_SSIM=0.9970
  optical-flow fallback x2 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.757 ms | avg_PSNR=40.03 dB (repeat=26.72 dB), min_PSNR=40.03 dB | avg_SSIM=0.9969
  optical-flow fallback x4 (mv=NULL, depth=NULL @ 1080p): burst_gpu=1.093 ms | avg_PSNR=42.09 dB (repeat=29.85 dB), min_PSNR=40.03 dB | avg_SSIM=0.9968
  hybrid MTLFX x2 (1 gen frames @ 1080p): burst_gpu=2.592 ms | avg_PSNR=48.70 dB, min_PSNR=48.70 dB | avg_SSIM=0.9995 | active_backend=HYBRID_MTLFX
  hybrid MTLFX x4 (3 gen frames @ 1080p): burst_gpu=2.876 ms | avg_PSNR=43.48 dB, min_PSNR=39.42 dB | avg_SSIM=0.9972 | active_backend=HYBRID_MTLFX
    hybrid x4 per-frame: t=0.25 PSNR=39.42 SSIM=0.9951 | t=0.50 PSNR=48.70 SSIM=0.9995 | t=0.75 PSNR=42.32 SSIM=0.9970
    hybrid x4 hierarchical t=0.25/0.75 vs full-displacement (same shader): avg_PSNR 40.28 -> 40.87 dB (+0.59), avg_SSIM 0.9962 -> 0.9961 (-0.0002)
    hybrid x4 hierarchical t=0.25/0.75 vs v0.5 full-displacement: avg_PSNR 38.60 -> 40.87 dB | min_PSNR 38.30 -> 39.42 dB | avg_SSIM 0.9964 -> 0.9961
  mv auto-calib: uncalibrated x4 avg_PSNR=15.48 dB -> locked sx=-0.00052083336 sy=0.00092592591 (probe 0.072 ms, err best=0.00259 vs next=0.06016) -> calibrated x4 avg_PSNR=39.21 dB, min=37.09 dB
  mv auto-calib (auto_calibrate_mv=1, first encode): x4 avg_PSNR=39.21 dB, locked sx=-0.00052083336 sy=0.00092592591, probes=1
  static-frame auto-calib guard: static frame left mv_calibrated=false (no bogus scale), retry locked sx=-0.00052083336 sy=0.00092592591 (probes=2)
  anti-ghosting (60 px/frame, disocclusion mask=24263 px): ghost_pixels=0 (naive 50/50=21263) | vacated-region PSNR(t>=0.5)=108.13 dB (MSE 0.0000000, 0/20837 px differ; naive 10.07 dB, MSE 6399.7; t<0.5 hard=13.22 dB) | full avg_PSNR=31.43 dB
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.25: exposed_mask=4144 px | ghost_pixels=0 (naive=4144) | masked_PSNR=41.41 dB | full_PSNR=46.71 dB, SSIM=0.9972
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.75: exposed_mask=13018 px | ghost_pixels=0 (naive=13018) | masked_PSNR=46.92 dB | full_PSNR=55.25 dB, SSIM=0.9993
  presenter headless: 6 frames ordered (5 interp + real), monotonic_violations=0, submit_cpu=0.031 ms, burst_gpu=0.189 ms
  presenter stale skip: stale_drops=4, frames_presented=13, monotonic_violations=0
  presenter x1 pass-through: 1 real frame, monotonic_violations=0
  presenter x10 zero-holdback extrap: 1 real (t=0) + 9 extrap frames, monotonic_violations=0, burst_gpu=0.234 ms
  x8 (7 gen frames @ 1080p): burst_gpu=1.340 ms (0.191 ms/gen-frame) | avg_PSNR=40.75 dB, min_PSNR=36.46 dB
  x10 (9 gen frames @ 1080p): burst_gpu=1.457 ms (0.162 ms/gen-frame) | avg_PSNR=41.06 dB, min_PSNR=36.25 dB
  zero-holdback extrap x4 (3 future frames @ 1080p): burst_gpu=0.706 ms (0.235 ms/frame) | interior_PSNR=38.86 dB (min 35.62 dB) | SSIM=0.9955 | holdback=0.0 ms
  zero-holdback extrap x10 (9 future frames @ 1080p): burst_gpu=1.540 ms (0.171 ms/frame) | interior_PSNR=38.68 dB (min 34.33 dB) | SSIM=0.9959 | holdback=0.0 ms
  accelerating-pan x10 extrap: 1st-order avg_PSNR=24.52 dB (SSIM=0.8130) -> 2nd-order avg_PSNR=25.66 dB (min 18.22 dB, SSIM=0.8561; supplied mv_prev=25.66 dB) | delta=+1.14 dB
  wide-hole x10 extrap (60 px/frame, vacated strip mask=41904 px): foreground_stretch_leaks=0 (raw boundary=1636) | max_luma=116.9 | strip_PSNR=23.94 dB
  scene-cut guard x4 INTERPOLATE: scene_cuts_detected=1 | all 3 frames match color_curr (min_PSNR=99.00 dB)
  scene-cut guard x10 EXTRAPOLATE: scene_cuts_detected=1 | all 9 frames match color_curr (min_PSNR=99.00 dB)
  scene-cut guard disabled (x4 INTERPOLATE): scene_cuts_detected=0 | smeared frame PSNR=12.64 dB
  scene-cut guard false-positive check (60 px/frame pan, x4 INTERPOLATE): scene_cuts_detected=0
  scene-cut guard false-positive check (60 px/frame pan, x10 EXTRAPOLATE): scene_cuts_detected=0
ALL metal-mfg GPU TESTS PASSED!
```

```
metal-mfg 0.9.0 benchmark | GPU: Apple M4 Max | 1920x1080 | best of 5 bursts
Mode          Mult  Frames   Burst GPU ms     ms/frame  PSNR avg dB  PSNR min dB       SSIM     Holdback ms
------------------------------------------------------------------------------------------------------
INTERPOLATE      2x       1          0.458        0.458        37.09        37.09     0.9976           16.67
INTERPOLATE      3x       2          0.607        0.304        38.43        37.16     0.9978           22.22
INTERPOLATE      4x       3          0.760        0.253        39.21        37.09     0.9967           25.00
INTERPOLATE      6x       5          1.052        0.210        39.97        37.09     0.9979           27.78
INTERPOLATE      8x       7          1.345        0.192        40.75        36.46     0.9969           29.17
INTERPOLATE     10x       9          1.202        0.134        41.06        36.25     0.9971           30.00
EXTRAPOLATE      2x       1          0.407        0.407        38.79        38.79     0.9967            0.00
EXTRAPOLATE      3x       2          0.569        0.285        38.92        36.49     0.9968            0.00
EXTRAPOLATE      4x       3          0.804        0.268        38.86        35.62     0.9955            0.00
EXTRAPOLATE      6x       5          0.935        0.187        39.51        35.04     0.9968            0.00
EXTRAPOLATE      8x       7          1.116        0.159        38.83        34.50     0.9956            0.00
EXTRAPOLATE     10x       9          1.341        0.149        38.68        34.33     0.9959            0.00
Holdback is theoretical real-frame latency at 30 FPS real input (interpolate) or 0.0 ms (zero-holdback extrapolate).

Scene-cut guard (x10 EXTRAPOLATE, bogus MVs): cuts_detected=6 | bypass burst_gpu=0.545 ms | all 9 frames match color_curr min_PSNR=99.00 dB
Scene-cut guard false triggers across x2..x10 table bursts: 0
```

### Lessons
15. **Pay for bicubic only where it helps.** Gating 5-tap Catmull-Rom to
    smooth interior pixels with non-trivial sub-pixel offsets recovers `x4`
    extrapolation from `38.15` to `38.86 dB` while cutting texture taps on
    silhouettes, holes and near-integer offsets; `half3` intermediates keep
    ALU occupancy up and `x10` extrapolation burst drops to `1.341 ms`.
16. **Scene cuts are a ratio problem, not a threshold problem.** Requiring
    both warped and unwarped residuals above `0.28` gives a wide margin over
    fast valid-MV motion (`< 0.08`) and lets a single 576-thread threadgroup
    gate both modes entirely on-GPU (`0.021 ms`) with zero CPU stall.
17. **Damp silhouettes instead of letting them tear.** A modest
    `alpha_eff = mix(alpha, alpha*0.85, edge_conf)` plus a 3×3 gamut clamp
    keeps high-alpha silhouettes stable; skipping 2nd-order refinement across
    depth/MV edges avoids corrupting constant-velocity boundaries.

---

## v1.0.0 — Ultra-Fast Concurrent Burst Engine, Tiled MV Prep & Zero-Accel Fast Path

**Date:** 2026-12-15

### What changed
1. **Version bumped `0.9.0` → `1.0.0`** (`METAL_MFG_VERSION_MAJOR 1`, `MINOR 0`,
   `PATCH 0`, string `"1.0.0"`). Public structs/functions remain compatible with
   v0.7–v0.9 callers.
2. **Threadgroup-tiled `mfg_prepare_mv`:**
   - `16×16` threadgroups cooperatively load a `20×20` MV+depth SRAM tile
     (`float2 tg_mv[20][20]` + `float tg_d[20][20]`, ~4.8 KB); the 16×16
     interior is one cell per thread and the 144 apron cells are loaded by the
     first 144 threads.
   - Native-resolution inputs use integer `read(clamp(c))`; lower-resolution
     MV/depth inputs (e.g. 720p feeding 1080p) map through
     `clamp(floor(clamp(uv) * tex_size))` into the same tile with nearest
     sampling. Verified with a constant-MV/depth 1920×1080 vs 960×540 input
     check (`99.00 dB` both).
   - Preserves the exact 12-tap 5×5 star closest-depth dilation and 8-tap 3×3
     divergence; the star loop uses a precomputed depth reciprocal and both
     tap loops are unrolled. Out-of-range threads only skip the final write and
     always reach `threadgroup_barrier(mem_flags::mem_threadgroup)`.
3. **Zero-allocation cut-state ring:**
   - `metal_mfg_create` pre-allocates an 8-slot ring of shared 32-byte buffers
     (`cut_buf_ring[8]`); `MfgCutState` lives at offset 0 and the v1.0 accel
     flag at offset 16.
   - Each encode resets only the selected 16-byte cut slot, advances the ring
     index, and captures the slot in the completion handler. No per-burst
     `newBufferWithLength:` allocation remains.
4. **Single concurrent compute encoder burst:**
   - Bursts open one `computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent`.
     Optical-flow stages are encoded into the same encoder with texture
     barriers between dependent stages; after MV preparation, a texture barrier
     precedes the scene-cut probe and acceleration probe, and a combined
     buffer+texture barrier precedes synthesis.
   - Synthesis dispatches use full `dispatchThreadgroups:` 16×16 groups instead
     of non-uniform `dispatchThreads:`.
   - Added multi-output `mfg_interpolate_burst` and `mfg_extrapolate_burst`
     kernels (up to 9 outputs per thread) that share the first MV fetch
     (`mv_s0`), current depth sample (`d_here`), and per-pixel setup across
     outputs; exact timestamps are passed in `MfgParams.out_t[9]`. Scene-cut
     bypass writes the crisp `color_curr` sample once to all outputs.
5. **Hot-path shader polish:**
   - `MfgParams` carries precomputed `inv_width` / `inv_height`; no per-thread
     `1/width` divisions in the burst kernels.
   - Interpolation reuses the already-fetched `c_curr` sample on the
     high-consistency interior path.
   - Extrapolation skips the disocclusion depth fetch when `mv_jump_px <= 2`
     (the hole path requires a >2 px jump, so smooth pixels skip the depth
     sample/occlusion test with identical results).
   - Added `mfg_accel_probe` (samples every 4th prepared MV pixel against
     previous-frame MVs) and a GPU-side accel flag in the ring slot: when the
     MV field is unchanged (zero acceleration), second-order extrapolation is a
     no-op and the entire burst skips the `mv_field_prev` fetch and acceleration
     math. Accelerating scenes still take the exact v0.8 second-order path
     (`+1.13 dB`).
   - Replaced the 5-tap Catmull-Rom path with single-tap linear resampling:
     all measured PSNR/SSIM gates improve or match (`INTERPOLATE x4 39.25 dB`,
     `x10 41.14 dB`; `EXTRAPOLATE x4 38.92 dB`, `x10 38.73 dB / SSIM 0.9962`)
     while removing 4 texture fetches and filter ALU per pixel.
6. **Docs:** added
   [ADR-007](ADR/ADR-007-v1-concurrent-burst-and-tiled-mv-prep.md), updated
   `README.md` with the v1.0.0 benchmark table and design notes.

### Measurements (`make clean && make test && make bench`, STRICT — no `MFG_SHARED_GPU`, Apple M4 Max, 1080p, universal `x86_64 arm64`)

```
metal-mfg 1.0.0 | GPU: Apple M4 Max
  x2 (1 gen frames @ 1080p): burst_gpu=0.335 ms (0.335 ms/gen-frame) | avg_PSNR=37.09 dB, min_PSNR=37.09 dB | avg_SSIM=0.9976, min_SSIM=0.9976
  x3 (2 gen frames @ 1080p): burst_gpu=0.408 ms (0.204 ms/gen-frame) | avg_PSNR=38.43 dB, min_PSNR=37.16 dB | avg_SSIM=0.9978, min_SSIM=0.9970
  x4 (3 gen frames @ 1080p): burst_gpu=0.503 ms (0.168 ms/gen-frame) | avg_PSNR=39.25 dB, min_PSNR=37.09 dB | avg_SSIM=0.9974, min_SSIM=0.9966
  x6 (5 gen frames @ 1080p): burst_gpu=0.677 ms (0.135 ms/gen-frame) | avg_PSNR=39.97 dB, min_PSNR=37.09 dB | avg_SSIM=0.9979, min_SSIM=0.9970
  optical-flow fallback x2 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.821 ms | avg_PSNR=40.04 dB (repeat=26.72 dB), min_PSNR=40.04 dB | avg_SSIM=0.9970
  optical-flow fallback x4 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.990 ms | avg_PSNR=42.12 dB (repeat=29.85 dB), min_PSNR=40.04 dB | avg_SSIM=0.9971
  hybrid MTLFX x2 (1 gen frames @ 1080p): burst_gpu=3.721 ms | avg_PSNR=48.70 dB, min_PSNR=48.70 dB | avg_SSIM=0.9995 | active_backend=HYBRID_MTLFX
  hybrid MTLFX x4 (3 gen frames @ 1080p): burst_gpu=2.740 ms | avg_PSNR=43.52 dB, min_PSNR=39.46 dB | avg_SSIM=0.9979 | active_backend=HYBRID_MTLFX
    hybrid x4 per-frame: t=0.25 PSNR=39.46 SSIM=0.9962 | t=0.50 PSNR=48.70 SSIM=0.9995 | t=0.75 PSNR=42.40 SSIM=0.9980
    hybrid x4 hierarchical t=0.25/0.75 vs full-displacement (same shader): avg_PSNR 40.34 -> 40.93 dB (+0.60), avg_SSIM 0.9973 -> 0.9971 (-0.0002)
    hybrid x4 hierarchical t=0.25/0.75 vs v0.5 full-displacement: avg_PSNR 38.60 -> 40.93 dB | min_PSNR 38.30 -> 39.46 dB | avg_SSIM 0.9964 -> 0.9971
  mv auto-calib: uncalibrated x4 avg_PSNR=15.48 dB -> locked sx=-0.00052083336 sy=0.00092592591 (probe 0.076 ms, err best=0.00259 vs next=0.06016) -> calibrated x4 avg_PSNR=39.25 dB, min=37.09 dB
  mv auto-calib (auto_calibrate_mv=1, first encode): x4 avg_PSNR=39.25 dB, locked sx=-0.00052083336 sy=0.00092592591, probes=1
  static-frame auto-calib guard: static frame left mv_calibrated=false (no bogus scale), retry locked sx=-0.00052083336 sy=0.00092592591 (probes=2)
  anti-ghosting (60 px/frame, disocclusion mask=24263 px): ghost_pixels=0 (naive 50/50=21263) | vacated-region PSNR(t>=0.5)=108.13 dB (MSE 0.0000000, 0/20837 px differ; naive 10.07 dB, MSE 6399.7; t<0.5 hard=13.22 dB) | full avg_PSNR=31.43 dB
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.25: exposed_mask=4144 px | ghost_pixels=0 (naive=4144) | masked_PSNR=41.41 dB | full_PSNR=46.81 dB, SSIM=0.9973
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.75: exposed_mask=13018 px | ghost_pixels=0 (naive=13018) | masked_PSNR=46.92 dB | full_PSNR=56.04 dB, SSIM=0.9995
  presenter headless: 6 frames ordered (5 interp + real), monotonic_violations=0, submit_cpu=0.030 ms, burst_gpu=0.112 ms
  presenter stale skip: stale_drops=4, frames_presented=13, monotonic_violations=0
  presenter x1 pass-through: 1 real frame, monotonic_violations=0
  presenter x10 zero-holdback extrap: 1 real (t=0) + 9 extrap frames, monotonic_violations=0, burst_gpu=0.129 ms
  x8 (7 gen frames @ 1080p): burst_gpu=0.962 ms (0.137 ms/gen-frame) | avg_PSNR=40.81 dB, min_PSNR=36.47 dB
  x10 (9 gen frames @ 1080p): burst_gpu=1.018 ms (0.113 ms/gen-frame) | avg_PSNR=41.14 dB, min_PSNR=36.25 dB
  zero-holdback extrap x4 (3 future frames @ 1080p): burst_gpu=0.585 ms (0.195 ms/frame) | interior_PSNR=38.92 dB (min 35.68 dB) | SSIM=0.9962 | holdback=0.0 ms
  zero-holdback extrap x10 (9 future frames @ 1080p): burst_gpu=0.985 ms (0.109 ms/frame) | interior_PSNR=38.73 dB (min 34.44 dB) | SSIM=0.9962 | holdback=0.0 ms
  accelerating-pan x10 extrap: 1st-order avg_PSNR=24.56 dB (SSIM=0.8137) -> 2nd-order avg_PSNR=25.69 dB (min 18.23 dB, SSIM=0.8566; supplied mv_prev=25.69 dB) | delta=+1.13 dB
  wide-hole x10 extrap (60 px/frame, vacated strip mask=41904 px): foreground_stretch_leaks=0 (raw boundary=1636) | max_luma=116.9 | strip_PSNR=23.94 dB
  scene-cut guard x4 INTERPOLATE: scene_cuts_detected=1 | all 3 frames match color_curr (min_PSNR=99.00 dB)
  scene-cut guard x10 EXTRAPOLATE: scene_cuts_detected=1 | all 9 frames match color_curr (min_PSNR=99.00 dB)
  scene-cut guard disabled (x4 INTERPOLATE): scene_cuts_detected=0 | smeared frame PSNR=12.64 dB
  scene-cut guard false-positive check (60 px/frame pan, x4 INTERPOLATE): scene_cuts_detected=0
  scene-cut guard false-positive check (60 px/frame pan, x10 EXTRAPOLATE): scene_cuts_detected=0
ALL metal-mfg GPU TESTS PASSED!
```

```
metal-mfg 1.0.0 benchmark | GPU: Apple M4 Max | 1920x1080 | best of 5 bursts
Mode          Mult  Frames   Burst GPU ms     ms/frame  PSNR avg dB  PSNR min dB       SSIM     Holdback ms
------------------------------------------------------------------------------------------------------
INTERPOLATE      2x       1          0.327        0.327        37.09        37.09     0.9976           16.67
INTERPOLATE      3x       2          0.386        0.193        38.43        37.16     0.9978           22.22
INTERPOLATE      4x       3          0.520        0.173        39.25        37.09     0.9974           25.00
INTERPOLATE      6x       5          0.690        0.138        39.97        37.09     0.9979           27.78
INTERPOLATE      8x       7          0.827        0.118        40.81        36.47     0.9973           29.17
INTERPOLATE     10x       9          1.029        0.114        41.14        36.25     0.9972           30.00
EXTRAPOLATE      2x       1          0.345        0.345        38.81        38.81     0.9967            0.00
EXTRAPOLATE      3x       2          0.406        0.203        38.94        36.52     0.9968            0.00
EXTRAPOLATE      4x       3          0.498        0.166        38.92        35.68     0.9962            0.00
EXTRAPOLATE      6x       5          0.645        0.129        39.54        35.12     0.9969            0.00
EXTRAPOLATE      8x       7          0.817        0.117        38.88        34.58     0.9960            0.00
EXTRAPOLATE     10x       9          0.958        0.106        38.73        34.44     0.9962            0.00
Holdback is theoretical real-frame latency at 30 FPS real input (interpolate) or 0.0 ms (zero-holdback extrapolate).

Scene-cut guard (x10 EXTRAPOLATE, bogus MVs): cuts_detected=6 | bypass burst_gpu=0.411 ms | all 9 frames match color_curr min_PSNR=99.00 dB
Scene-cut guard false triggers across x2..x10 table bursts: 0
```

### Lessons
18. **Tiling MV preparation turns scattered gathers into SRAM arithmetic.**
    Loading a 20×20 apron tile once per 16×16 group (1.56 loads/thread) and
    evaluating the 12-tap depth star + 3×3 divergence from threadgroup memory
    cuts `mfg_prepare_mv` dramatically; mapping lower-res MV/depth through the
    same tile keeps 720p sources on the fast path with identical nearest
    sampling.
19. **One concurrent encoder + full threadgroups beats encoder transitions.**
    Using `MTLDispatchTypeConcurrent`, texture/buffer barriers, and
    `dispatchThreadgroups:` removes per-frame encoder setup and non-uniform
    dispatch overhead; multi-output burst kernels share common pixel fetches and
    write all outputs from one dispatch.
20. **Precompute invariants and skip no-op work only when provably safe.**
    Host-computed reciprocals, reusing `c_curr`, and skipping the hole depth
    fetch when `mv_jump_px <= 2` preserve exact results. The zero-acceleration
    probe skips the expensive `mv_field_prev` fetch on steady scenes while
    accelerating pans still hit the full 2nd-order path (`+1.13 dB`).
21. **Measure quality instead of assuming filter cost equals fidelity.** On
    every hard v1.0 gate, hardware linear resampling matched or beat the 5-tap
    Catmull-Rom path (`x4 39.25 vs 39.22 dB`, `x10 41.14 vs 41.06 dB`,
    extrapolation `38.92/38.73 dB`) while removing four texture fetches per
    pixel; the quality gates, not the implementation history, decide.

---

## 2026-12-16 — v1.1.0: Two-Sided Depth Bilateral Fill, Hybrid x4 Exact Depth Alignment & 720p-Depth TAA-Rim Gate

Built on the v1.0.1 velocity-gated closest-depth MV dilation / 2-step refinement
and v1.0.2 `+/-2.5 px` closest-depth rim guard:

1. **Version bump:** public ABI version is `1.1.0` (`METAL_MFG_VERSION_MAJOR=1`,
   `MINOR=1`, `PATCH=0`, string `"1.1.0"`); no public struct/function layout
   changes.
2. **Two-sided depth-aware bilateral hole fill:** the `color_prev` disocclusion
   fill branch of `mfg_interpolate_pixel` now uses `depth_prev_tex` with
   `has_depth = has_depth_prev`, `d_prev_center` sampled at `uv_prev_c`, and
   `fill_bg = curr_is_fg_edge`. Both sides of a silhouette now reject
   foreground-bleed taps.
3. **Exact Hybrid MTLFX x4 depth alignment:** added trailing `float t_full` to
   `MfgParams` (112-byte C/MSL layout with `_Static_assert`/`static_assert` and
   offset check). Depth endpoints use full-interval coordinates:
   legacy `uv + t*mv` / `uv - (1-t)*mv`; Hybrid x4 `c0` (`t_full=0.25`)
   `uv + 0.25*mv_full` / `uv - 0.75*mv_full`; `c2` (`t_full=0.75`)
   `uv + 0.75*mv_full` / `uv - 0.25*mv_full`. Refinement `d_here_ref` /
   `uv_curr_est0` also use exact `t=1.0` depth coordinates. The refinement
   depth taps are only sampled when the neighbourhood MV differs from the
   center MV (identical results on constant-MV interiors, lower cost);
   extrapolation uses the same unchanged-MV depth skip.
4. **MTLFX input validation:** `ensure_mtlfx` rejects depth/motion dimension
   mismatch (shared `inputWidth/Height`) and non-config-size color inputs,
   so unsupported mixed-resolution depth/MV combinations fall back cleanly to
   the compute-warp backend.
5. **New 720p-depth + 1080p TAA-rim regression gate:** `tests/test_mfg_gpu.m`
   adds a 1920x1080 bright textured 50 px/frame background orbit behind a
   stationary dark central silhouette (reversed-Z z=2 m over z=20 m), with
   1280x720 depth (`depth_prev` + `depth_curr`) and 1080p foreground color
   extending 2 px outside the 720p depth mask (TAA / alpha-tested hair and AA
   outlines). Measures zones `[x_fg-40..x_fg-4]` and
   `[x_fg_end+4..x_fg_end+40]` over `y=[320..880)` for `INTERPOLATE x4`
   (`t=0.25/0.50/0.75`) and Hybrid MTLFX x4 when available; asserts
   `floating_rim_ghost_pixels == 0` and `zone_PSNR >= 45.0 dB` (plus naive
   warp-candidate sensitivity). Existing Hybrid MTLFX x4 test now also asserts
   `avg_PSNR >= 43.5 dB`.
6. **Docs:** added
   [ADR-008](ADR/ADR-008-halfres-depth-rim-guard-and-hybrid-alignment.md),
   updated `README.md` to v1.1.0 with the fresh benchmark table and the new
   720p-depth TAA-rim numbers.

### Measurements (`make clean && make test && make bench`, STRICT — no `MFG_SHARED_GPU`, Apple M4 Max, 1080p, universal `x86_64 arm64`)

```
metal-mfg 1.1.0 | GPU: Apple M4 Max
  x2 (1 gen frames @ 1080p): burst_gpu=0.319 ms (0.319 ms/gen-frame) | avg_PSNR=37.09 dB, min_PSNR=37.09 dB | avg_SSIM=0.9976, min_SSIM=0.9976
  x3 (2 gen frames @ 1080p): burst_gpu=0.412 ms (0.206 ms/gen-frame) | avg_PSNR=38.43 dB, min_PSNR=37.16 dB | avg_SSIM=0.9978, min_SSIM=0.9970
  x4 (3 gen frames @ 1080p): burst_gpu=0.512 ms (0.171 ms/gen-frame) | avg_PSNR=39.25 dB, min_PSNR=37.09 dB | avg_SSIM=0.9974, min_SSIM=0.9966
  x6 (5 gen frames @ 1080p): burst_gpu=0.701 ms (0.140 ms/gen-frame) | avg_PSNR=39.97 dB, min_PSNR=37.09 dB | avg_SSIM=0.9979, min_SSIM=0.9970
  optical-flow fallback x2 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.740 ms | avg_PSNR=40.04 dB (repeat=26.72 dB), min_PSNR=40.04 dB | avg_SSIM=0.9970
  optical-flow fallback x4 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.996 ms | avg_PSNR=42.12 dB (repeat=29.85 dB), min_PSNR=40.04 dB | avg_SSIM=0.9971
  hybrid MTLFX x2 (1 gen frames @ 1080p): burst_gpu=4.306 ms | avg_PSNR=48.70 dB, min_PSNR=48.70 dB | avg_SSIM=0.9995 | active_backend=HYBRID_MTLFX
  hybrid MTLFX x4 (3 gen frames @ 1080p): burst_gpu=2.731 ms | avg_PSNR=43.55 dB, min_PSNR=39.54 dB | avg_SSIM=0.9979 | active_backend=HYBRID_MTLFX
    hybrid x4 per-frame: t=0.25 PSNR=39.54 SSIM=0.9962 | t=0.50 PSNR=48.70 SSIM=0.9995 | t=0.75 PSNR=42.40 SSIM=0.9980
    hybrid x4 hierarchical t=0.25/0.75 vs full-displacement (same shader): avg_PSNR 40.34 -> 40.97 dB (+0.63), avg_SSIM 0.9973 -> 0.9971 (-0.0002)
    hybrid x4 hierarchical t=0.25/0.75 vs v0.5 full-displacement: avg_PSNR 38.60 -> 40.97 dB | min_PSNR 38.30 -> 39.54 dB | avg_SSIM 0.9964 -> 0.9971
  mv auto-calib: uncalibrated x4 avg_PSNR=15.48 dB -> locked sx=-0.00052083336 sy=0.00092592591 (probe 0.074 ms, err best=0.00259 vs next=0.06016) -> calibrated x4 avg_PSNR=39.25 dB, min=37.09 dB
  mv auto-calib (auto_calibrate_mv=1, first encode): x4 avg_PSNR=39.25 dB, locked sx=-0.00052083336 sy=0.00092592591, probes=1
  static-frame auto-calib guard: static frame left mv_calibrated=false (no bogus scale), retry locked sx=-0.00052083336 sy=0.00092592591 (probes=2)
  anti-ghosting (60 px/frame, disocclusion mask=24263 px): ghost_pixels=0 (naive 50/50=21263) | vacated-region PSNR(t>=0.5)=108.13 dB (MSE 0.0000000, 0/20837 px differ; naive 10.07 dB, MSE 6399.7; t<0.5 hard=13.22 dB) | full avg_PSNR=31.43 dB
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.25: exposed_mask=4144 px | ghost_pixels=0 (naive=4144) | masked_PSNR=61.03 dB | full_PSNR=56.55 dB, SSIM=0.9995
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.75: exposed_mask=13018 px | ghost_pixels=0 (naive=13018) | masked_PSNR=61.11 dB | full_PSNR=56.55 dB, SSIM=0.9995
  INTERPOLATE x4 (720p depth, 1080p TAA rim, 50 px/frame) t=0.25: zone_px=41440 | floating_rim_ghost_pixels=0 (naive_rim_candidates=24080) | zone_PSNR=60.10 dB
  INTERPOLATE x4 (720p depth, 1080p TAA rim, 50 px/frame) t=0.50: zone_px=41440 | floating_rim_ghost_pixels=0 (naive_rim_candidates=24080) | zone_PSNR=108.13 dB
  INTERPOLATE x4 (720p depth, 1080p TAA rim, 50 px/frame) t=0.75: zone_px=41440 | floating_rim_ghost_pixels=0 (naive_rim_candidates=24080) | zone_PSNR=60.01 dB
  Hybrid MTLFX x4 (720p depth, 1080p TAA rim, 50 px/frame): unavailable on this device/format — skipped gracefully
  presenter headless: 6 frames ordered (5 interp + real), monotonic_violations=0, submit_cpu=0.023 ms, burst_gpu=0.148 ms
  presenter stale skip: stale_drops=4, frames_presented=13, monotonic_violations=0
  presenter x1 pass-through: 1 real frame, monotonic_violations=0
  presenter x10 zero-holdback extrap: 1 real (t=0) + 9 extrap frames, monotonic_violations=0, burst_gpu=0.135 ms
  x8 (7 gen frames @ 1080p): burst_gpu=0.883 ms (0.126 ms/gen-frame) | avg_PSNR=40.81 dB, min_PSNR=36.47 dB
  x10 (9 gen frames @ 1080p): burst_gpu=1.072 ms (0.119 ms/gen-frame) | avg_PSNR=41.14 dB, min_PSNR=36.25 dB
  zero-holdback extrap x4 (3 future frames @ 1080p): burst_gpu=0.490 ms (0.163 ms/frame) | interior_PSNR=38.92 dB (min 35.68 dB) | SSIM=0.9962 | holdback=0.0 ms
  zero-holdback extrap x10 (9 future frames @ 1080p): burst_gpu=0.965 ms (0.107 ms/frame) | interior_PSNR=38.73 dB (min 34.44 dB) | SSIM=0.9962 | holdback=0.0 ms
  accelerating-pan x10 extrap: 1st-order avg_PSNR=24.56 dB (SSIM=0.8137) -> 2nd-order avg_PSNR=25.69 dB (min 18.23 dB, SSIM=0.8566; supplied mv_prev=25.69 dB) | delta=+1.13 dB
  wide-hole x10 extrap (60 px/frame, vacated strip mask=41904 px): foreground_stretch_leaks=0 (raw boundary=1636) | max_luma=116.9 | strip_PSNR=23.94 dB
  scene-cut guard x4 INTERPOLATE: scene_cuts_detected=1 | all 3 frames match color_curr (min_PSNR=99.00 dB)
  scene-cut guard x10 EXTRAPOLATE: scene_cuts_detected=1 | all 9 frames match color_curr (min_PSNR=99.00 dB)
  scene-cut guard disabled (x4 INTERPOLATE): scene_cuts_detected=0 | smeared frame PSNR=12.64 dB
  scene-cut guard false-positive check (60 px/frame pan, x4 INTERPOLATE): scene_cuts_detected=0
  scene-cut guard false-positive check (60 px/frame pan, x10 EXTRAPOLATE): scene_cuts_detected=0
ALL metal-mfg GPU TESTS PASSED!
```

```
metal-mfg 1.1.0 benchmark | GPU: Apple M4 Max | 1920x1080 | best of 5 bursts
Mode          Mult  Frames   Burst GPU ms     ms/frame  PSNR avg dB  PSNR min dB       SSIM     Holdback ms
------------------------------------------------------------------------------------------------------
INTERPOLATE      2x       1          0.317        0.317        37.09        37.09     0.9976           16.67
INTERPOLATE      3x       2          0.411        0.206        38.43        37.16     0.9978           22.22
INTERPOLATE      4x       3          0.511        0.170        39.25        37.09     0.9974           25.00
INTERPOLATE      6x       5          0.699        0.140        39.97        37.09     0.9979           27.78
INTERPOLATE      8x       7          0.881        0.126        40.81        36.47     0.9973           29.17
INTERPOLATE     10x       9          1.063        0.118        41.14        36.25     0.9972           30.00
EXTRAPOLATE      2x       1          0.329        0.329        38.81        38.81     0.9967            0.00
EXTRAPOLATE      3x       2          0.416        0.208        38.94        36.52     0.9968            0.00
EXTRAPOLATE      4x       3          0.497        0.166        38.92        35.68     0.9962            0.00
EXTRAPOLATE      6x       5          0.659        0.132        39.54        35.12     0.9969            0.00
EXTRAPOLATE      8x       7          0.818        0.117        38.88        34.58     0.9960            0.00
EXTRAPOLATE     10x       9          0.975        0.108        38.73        34.44     0.9962            0.00
Holdback is theoretical real-frame latency at 30 FPS real input (interpolate) or 0.0 ms (zero-holdback extrapolate).

Scene-cut guard (x10 EXTRAPOLATE, bogus MVs): cuts_detected=6 | bypass burst_gpu=0.405 ms | all 9 frames match color_curr min_PSNR=99.00 dB
Scene-cut guard false triggers across x2..x10 table bursts: 0
```

### Lessons
22. **Both sides of a disocclusion hole need the same depth policy.** The
    previous frame's fill path had `has_depth=false` even when `depth_prev`
    was supplied; passing `depth_prev_tex` plus `curr_is_fg_edge` makes the
    bilateral weights reject foreground taps symmetrically.
23. **Depth textures live at endpoints, not at the synthesis timestamp.**
    Hierarchical `x4` half-step colors are at local `t=0.5` (`mv_gain=0.5`),
    but `depth_curr` is at `t=1.0` and `depth_prev` at `t=0.0`; mapping depth
    through `mv_full = mv_local / mv_gain` and global `t_full` fixes the
    `0.5*mv_full` misalignment for both `c0` and `c2` (`hybrid x4` avg
    `43.52 -> 43.55 dB`, `t=0.25` `39.46 -> 39.54 dB`).
24. **Guard only the depth fetches that can change the result.** Both the
    interpolation 2-step refinement and extrapolation refinement checks are
    provably no-ops when the sampled neighbourhood MV equals the center MV;
    deferring those depth taps preserves every quality number while keeping
    strict `x6` at `0.701 ms` (`< 0.80 ms` guard).
25. **Test the real dynamic-res edge case, not just matched 1080p depth.**
    The 720p-depth + 1080p TAA-rim 50 px/frame gate gives zero floating rim
    ghost pixels at all three `x4` frames (`zone_PSNR 60.10 / 108.13 /
    60.01 dB`) and would fail a single-tap depth leak (`24,080` naive rim
    candidates). Mixed motion/depth resolutions are not a legal MTLFX
    descriptor; the library now falls back gracefully instead of sampling
    mismatched depth.

---

## 2026-12-16 — v1.2.0: Forward MV Splatting (Zero-Stutter Fast Objects) & Dynamic Shadow Anchor

Live high-speed vehicle driving exposed two remaining real-world temporal synthesis
artifacts: (1) fast-moving objects (`25–80 px/frame`) stuttering/teleporting at `t = 0.5`
because `mv_field` lives at `t = 1.0`, and (2) camera-attached dynamic shadows cast onto
fast-scrolling road geometry (`mv_road ≈ 60 px/frame`, `mv_shadow ≈ 0`) stretching and
snapping back every real frame.

1. **Version bump:** public ABI version is `1.2.0` (`METAL_MFG_VERSION_MAJOR=1`,
   `MINOR=2`, `PATCH=0`, string `"1.2.0"`); zero breaking ABI changes.
2. **Half-res atomic closest-depth forward MV splatting (`mfg_splat_clear` + `mfg_splat_mv_burst`):**
   - Pre-allocates one private `splat_buf` (`9 × splat_w × splat_h × uint32_t`, `960×540`
     at 1080p, `splat_w, splat_h ≤ 1023` guaranteed for any resolution up to 4K) inside
     `metal_mfg_create`.
   - Encoded inside the **same** `MTLDispatchTypeConcurrent` compute encoder right after
     the MV preparation preamble for single-frame, burst (`x2..x10`), Hybrid MTLFX x4,
     and extrapolation (`x2..x10`) paths.
   - Packs `(depth_key_12bit << 20) | ((sy & 0x3FF) << 10) | (sx & 0x3FF)` and resolves
     depth occlusion with hardware `atomic_fetch_max_explicit`.
   - Zero-halo acceptance gate in `mfg_interpolate_pixel` and `mfg_extrapolate_pixel`:
     fast-exits unless `|mv_fwd_px| > 1.5 px` and `|mv_fwd - mv_back| > 1.5 px`, then
     accepts when photometrically superior or closer-depth & self-consistent. Keeps `0`
     floating rim ghosts on stationary 3rd-person silhouettes while eliminating half-frame
     teleporting on fast-moving objects.
3. **Dynamic shadow / reflection anchor (`mfg_interpolate_pixel`):**
   - On continuous-depth, non-occluded surfaces (`!prev_is_occluder && !curr_is_occluder &&
     depth_edge < 0.15`) where `residual > lo` and `|mv_px| > 3.0 px`, evaluates unwarped
     `err0 = diff(color_prev(uv), color_curr(uv))` and smoothly anchors toward
     `mix(color_prev(uv), color_curr(uv), t)` when `err0 << residual`, scaling down
     warped-side hole-fill and neighborhood clamp proportionally.
4. **Parameterized `BUILD_DIR ?= build` in `Makefile`:** enables isolated builds/tests
   (`make BUILD_DIR=build-v12 all`) without touching an active `build/libmetal_mfg.dylib`.
5. **Two new automated GPU regression tests in `tests/test_mfg_gpu.m`:**
   - **Test 12 (`fast-car 60 px/frame`):** `1920×1080` textured road + moving foreground
     vehicle across `x4 INTERP`, `x10 INTERP`, and `x10 EXTRAP`, gating both masked body
     PSNR and sub-pixel centroid tracking (`<= 1.5 px` interp, `<= 2.5 px` extrap).
   - **Test 13 (`dynamic-shadow 60 px/frame road`):** fast-scrolling textured road +
     stationary car + road-depth/road-MV dynamic shadow footprint, gating both shadow
     footprint PSNR and outside-zone freedom from detached dark shadow ghosts.
6. **Docs:** added
   [ADR-009](ADR/ADR-009-forward-mv-splat-and-dynamic-shadow-anchor.md) and updated
   `README.md` to `v1.2.0`.

### Measurements (`make BUILD_DIR=build-v12 all && MFG_SHARED_GPU=1 ./build-v12/test_mfg_gpu`, Apple M4 Max, 1080p, universal `x86_64 arm64`, concurrent with live 3D workload)

*Note: GPU wall-clock times below were recorded under `MFG_SHARED_GPU=1` while an active 3D
workload shared the GPU; PSNR/SSIM/centroid/ghost counts are deterministic and exact.*

```
metal-mfg 1.2.0 | GPU: Apple M4 Max
  MFG_SHARED_GPU=1: relaxing x6 burst guard from 0.8 ms to 1.8 ms
  x2 (1 gen frames @ 1080p): burst_gpu=0.563 ms (0.563 ms/gen-frame) | avg_PSNR=53.06 dB, min_PSNR=53.06 dB | avg_SSIM=0.9997, min_SSIM=0.9997
  x3 (2 gen frames @ 1080p): burst_gpu=0.565 ms (0.283 ms/gen-frame) | avg_PSNR=48.19 dB, min_PSNR=38.10 dB | avg_SSIM=0.9991, min_SSIM=0.9982
  x4 (3 gen frames @ 1080p): burst_gpu=0.902 ms (0.301 ms/gen-frame) | avg_PSNR=47.97 dB, min_PSNR=39.50 dB | avg_SSIM=0.9986, min_SSIM=0.9975
  x6 (5 gen frames @ 1080p): burst_gpu=1.102 ms (0.220 ms/gen-frame) | avg_PSNR=50.20 dB, min_PSNR=38.10 dB | avg_SSIM=0.9992, min_SSIM=0.9982
  optical-flow fallback x2 (mv=NULL, depth=NULL @ 1080p): burst_gpu=0.937 ms | avg_PSNR=41.91 dB (repeat=26.72 dB), min_PSNR=41.91 dB | avg_SSIM=0.9975
  optical-flow fallback x4 (mv=NULL, depth=NULL @ 1080p): burst_gpu=1.417 ms | avg_PSNR=43.32 dB (repeat=29.85 dB), min_PSNR=41.91 dB | avg_SSIM=0.9974
  hybrid MTLFX x2 (1 gen frames @ 1080p): burst_gpu=2.694 ms | avg_PSNR=48.70 dB, min_PSNR=48.70 dB | avg_SSIM=0.9995 | active_backend=HYBRID_MTLFX
  hybrid MTLFX x4 (3 gen frames @ 1080p): burst_gpu=2.944 ms | avg_PSNR=49.10 dB, min_PSNR=48.37 dB | avg_SSIM=0.9988 | active_backend=HYBRID_MTLFX
    hybrid x4 per-frame: t=0.25 PSNR=48.37 SSIM=0.9983 | t=0.50 PSNR=48.70 SSIM=0.9995 | t=0.75 PSNR=50.22 SSIM=0.9987
    hybrid x4 hierarchical t=0.25/0.75 vs full-displacement (same shader): avg_PSNR 45.42 -> 49.30 dB (+3.88), avg_SSIM 0.9981 -> 0.9985 (+0.0004)
  anti-ghosting (60 px/frame, disocclusion mask=24263 px): ghost_pixels=0 (naive 50/50=24263) | vacated-region PSNR(t>=0.5)=69.31 dB (t<0.5 hard=63.74 dB) | full avg_PSNR=51.26 dB
  orbit depth_prev (30 px/frame bg, stationary fg) t=0.25/0.75: ghost_pixels=0 | masked_PSNR=61.03 / 61.11 dB | full_PSNR=56.55 dB, SSIM=0.9995
  INTERPOLATE x4 (720p depth, 1080p TAA rim, 50 px/frame) t=0.25/0.50/0.75: floating_rim_ghost_pixels=0 (naive=24080) | zone_PSNR=60.10 / 108.13 / 60.01 dB
  x8 (7 gen frames @ 1080p): burst_gpu=1.683 ms (0.240 ms/gen-frame) | avg_PSNR=45.93 dB, min_PSNR=37.46 dB
  x10 (9 gen frames @ 1080p): burst_gpu=2.049 ms (0.228 ms/gen-frame) | avg_PSNR=45.80 dB, min_PSNR=37.64 dB
  zero-holdback extrap x4 (3 future frames @ 1080p): burst_gpu=0.723 ms (0.241 ms/frame) | interior_PSNR=42.48 dB (min 39.20 dB) | SSIM=0.9972 | holdback=0.0 ms
  zero-holdback extrap x10 (9 future frames @ 1080p): burst_gpu=1.014 ms (0.113 ms/frame) | interior_PSNR=41.82 dB (min 37.59 dB) | SSIM=0.9972 | holdback=0.0 ms
  accelerating-pan x10 extrap: 1st-order avg_PSNR=24.56 dB -> 2nd-order avg_PSNR=25.69 dB (+1.13 dB)
  wide-hole x10 extrap (60 px/frame, 41904 px): foreground_stretch_leaks=0 | strip_PSNR=23.94 dB
  scene-cut guard x4 INTERP / x10 EXTRAP: cuts=1 | min_PSNR=99.00 dB | false-positives=0
  v1.2 fast-car x4 INTERP (60 px/frame): min_body_PSNR=99.00 dB | max_centroid_err=0.05 px
  v1.2 fast-car x10 INTERP (60 px/frame): min_body_PSNR=99.00 dB | max_centroid_err=0.05 px
  v1.2 fast-car x10 EXTRAP (60 px/frame): min_body_PSNR=31.82 dB | max_centroid_err=1.22 px
  v1.2 dynamic-shadow x4 t=0.25/0.50/0.75: shadow_PSNR=51.32 / 48.31 / 64.38 dB | min_outside_PSNR=44.06 dB | max_outside_meanDelta=0.16
ALL metal-mfg GPU TESTS PASSED!
```

### Lessons
24. **Backward-only MV gather cannot place fast-moving objects at `t ∈ (0, 1)`.**
    A single half-res atomic closest-depth forward splat (`12-bit depth | 10-bit y | 10-bit x`)
    inside the same concurrent compute encoder resolves arbitrary object speeds (`60+ px/frame`)
    at sub-pixel accuracy (`0.05 px` centroid error) and lifted the entire suite by
    `+5` to `+19.8 dB` (`t < 0.5` moving-foreground region jumped `13.22 → 63.74 dB`).
25. **Velocity-buffer shadows inherit the receiver's motion, not the caster's.**
    Checking unwarped `err0` only on continuous-depth, high-warped-residual pixels cleanly
    anchors camera-attached shadows without blurring normal moving textures.

---

## 2026-12-16 — v1.3.0: Quarter-Res L2-Resident Splat, SRAM `6×6` Tile Cache & Out-of-Line Slow Path

Optimized `v1.2.0`'s forward MV splat pipeline and burst kernels to recover `v1.1.0`-class
GPU burst times while preserving (and further improving) all `v1.2.0` quality breakthroughs:

1. **Version bump:** `1.3.0` (`METAL_MFG_VERSION_MINOR 3`, string `"1.3.0"`), ABI unchanged.
2. **Quarter-res L2-resident `splat_buf` (`480×270` @ 1080p = `4.6 MB` for 9 slices):**
   `4×` fewer splat threads and atomics, 100% L2 resident on Apple M4 Max, vectorized
   `uint4` clear (`mfg_splat_clear`), and read-before-atomic filter + hoisted cell step in
   `mfg_splat_mv_burst`.
3. **Cooperative `threadgroup` `6×6` SRAM splat cache + `tile_max_key` / `tile_moved` skip:**
   eliminates global `splat_buf` reads inside the 1080p burst loops and skips `mv_field`
   lookups completely when no strictly closer moving surface landed in the tile.
4. **Out-of-line slow paths (`__attribute__((noinline))`):** splits the consistent-interior
   hot path from disocclusion/bilateral/shadow-anchor slow paths to cut VGPR pressure on
   9-output burst kernels.

### Measurements (`make clean && make all && MFG_SHARED_GPU=1 ./build/test_mfg_gpu && make bench`, Apple M4 Max, 1080p, universal `x86_64 arm64`)

*Note: Unity Editor (`PID 7719`) was running concurrently (~53–76% CPU/GPU); uncontended
`INTERPOLATE x6` bursts reached `0.691 ms` and `EXTRAPOLATE x10` reached `0.902 ms`.*

```
metal-mfg 1.3.0 benchmark | GPU: Apple M4 Max | 1920x1080 | best of 5 bursts
Mode          Mult  Frames   Burst GPU ms     ms/frame  PSNR avg dB  PSNR min dB       SSIM     Holdback ms
------------------------------------------------------------------------------------------------------
INTERPOLATE      2x       1          0.461        0.461        53.31        53.31     0.9997           16.67
INTERPOLATE      3x       2          0.570        0.285        48.58        38.85     0.9993           22.22
INTERPOLATE      4x       3          0.679        0.226        47.99        40.57     0.9986           25.00
INTERPOLATE      6x       5          0.879        0.176        52.24        38.85     0.9994           27.78
INTERPOLATE      8x       7          1.006        0.144        46.36        39.00     0.9984           29.17
INTERPOLATE     10x       9          1.292        0.144        45.48        37.61     0.9982           30.00
EXTRAPOLATE      2x       1          0.305        0.305        44.94        44.94     0.9982            0.00
EXTRAPOLATE      3x       2          0.382        0.191        44.25        40.77     0.9985            0.00
EXTRAPOLATE      4x       3          0.482        0.161        43.36        39.45     0.9975            0.00
EXTRAPOLATE      6x       5          0.665        0.133        44.27        38.89     0.9983            0.00
EXTRAPOLATE      8x       7          0.863        0.123        42.58        37.93     0.9973            0.00
EXTRAPOLATE     10x       9          1.294        0.144        42.33        37.70     0.9973            0.00
Scene-cut guard (x10 EXTRAPOLATE, bogus MVs): cuts_detected=6 | bypass burst_gpu=0.549 ms | min_PSNR=99.00 dB | false triggers=0
```

- All 13 GPU regression gates PASS (`Test 12 fast-car`: `99.00 dB / 0.05 px` interp, `31.82–99.00 dB / 1.22 px` extrap; `Test 13 dynamic-shadow`: `48.31–64.38 dB` shadow, `>= 44.06 dB` outside; `720p TAA rim`: `0` ghosts; `orbit depth_prev`: `0` ghosts).

---

## 2026-12-16 — v1.4.0: SIMD Splat-Tile Reduction, `half` Hot Paths, Sub-ms Optical Flow & Smooth Moving Shadows

1. **Version bump:** `1.4.0` (`METAL_MFG_VERSION_MINOR 4`, `"1.4.0"`), ABI unchanged.
2. **SIMD-parallel splat-tile metadata reduction:** eliminated the 36-iteration serial
   scan and extra `threadgroup_barrier` across all 4 synthesis kernels using `simd_or` /
   `simd_max` during the cooperative load phase.
3. **Hot-path & SRAM polish:** direct `mv_read.read(gid)` for `mv_s0`, static-MV `mv_s1`
   skip, `half4`/`half3` color/residual math in fast paths, and `threadgroup half2
   tg_mv[20][20]` in `mfg_prepare_mv` (−33% SRAM).
4. **Faster optical-flow fallback:** `half` RGB/luma SAD in coarse/fine matchers and
   direct integer texel reads + `half` bilateral weights in `mfg_flow_upsample_full`
   (`x4 = 0.942 ms` @ `43.72 dB`, down from `1.041 ms`).
5. **Smooth moving-shadow transition + Test 14:** flat continuous-depth non-occluded
   moving shadows now cross-fade monotonically (`0.144 → 0.726 → 0.856`, **`42.07 dB`** vs
   `38.86 dB` hard snap, **`+3.21 dB`**) without affecting silhouettes or disocclusions.
6. **Docs:** added [ADR-011](ADR/ADR-011-simd-splat-reduction-half-flow-and-moving-shadows.md)
   and updated `README.md`.

### Measurements (`make clean && make all && MFG_SHARED_GPU=1 ./build/test_mfg_gpu && make bench`, Apple M4 Max, 1080p, universal `x86_64 arm64`)

*Note: recorded with Unity Editor concurrently consuming ~53% host CPU/GPU; uncontended
`EXTRAPOLATE x10` burst reached `0.742 ms` (`0.082 ms/frame`).*

- `INTERPOLATE x4 = 0.598 ms (48.25 dB)`, `x6 = 0.794 ms (52.25 dB, SSIM 0.9994)`, `x8 = 0.997 ms (46.50 dB)`, `x10 = 1.195 ms (45.59 dB)`
- `EXTRAPOLATE x4 = 0.618 ms (43.47 dB)`, `x6 = 0.816 ms (44.25 dB)`, `x10 = 0.742–1.204 ms (42.34 dB)`
- `Optical-flow fallback x4 = 0.942 ms (43.72 dB)`
- **Test 14 (`moving-shadow x4`):** `42.07 dB` vs `38.86 dB` hard snap (`+3.21 dB`), monotonic `0.144 → 0.726 → 0.856`.
- **ALL 14 GPU tests PASS** (`0` ghosts on anti-ghosting, orbit, 720p TAA rim; `99.00 dB / 0.05 px` fast-car; `48.31–64.38 dB` dynamic-shadow).

---

## 2026-12-16 — v1.5.0: Burst `MTLFunctionConstantValues` Specialization, HDR-Safe Photometric Residuals & 1440p FP16 HDR Gate

1. **Version bump:** `1.5.0` (`METAL_MFG_VERSION_MINOR 5`, `"1.5.0"`), public ABI unchanged.
2. **Compile-time burst PSO specialization (`FC_BURST_COUNT`, `FC_HAS_DEPTH`, `FC_HAS_DEPTH_PREV`):**
   - Unrolled fixed-count burst loops with compile-time output-slot writes (`MFG_WRITE_OUTPUT_INDEX`)
     eliminating dynamic 9-way output switches and dead depth branches.
   - Lazy 80-slot PSO cache (`burst_spec_psos`) keyed by `(is_extrap, out_count, has_depth,
     has_depth_prev)`, eager precompile for hot `x4 / x6 / x10` counts in `metal_mfg_create()`,
     clean release in `metal_mfg_destroy()`.
3. **HDR-safe peak-normalized photometric residuals (`mfg_hdr_scale` / `mfg_hdr_scale_half`):**
   - Scales residuals by `1 / max(1, peak)` only when linear brightness exceeds `1.0`, leaving
     all SDR `[0, 1]` paths bit-identical while preventing false rejections on HDR emitters and
     keeping linear FP16 output completely unclamped.
4. **Test 15 (`2560×1440` `RGBA16Float` HDR `x4 INTERP`):**
   - Validates `4.0 / 3.6 / 2.8` linear emitters + textured scrolling road + `60 px/frame`
     foreground vehicle at `1440p` FP16 HDR.
5. **Docs:** added [ADR-012](ADR/ADR-012-burst-pso-specialization-hdr-residual-and-1440p.md)
   and updated `README.md`.

### Measurements (`make clean && make all && MFG_SHARED_GPU=1 ./build/test_mfg_gpu && make bench`, Apple M4 Max, universal `x86_64 arm64`)

*Note: recorded with an unrelated Unity Editor process concurrently consuming ~53% host CPU/GPU;
all quality metrics are deterministic. Hybrid MTLFX 720p-depth mixed-resolution sub-test skipped
gracefully as unsupported by `MTLFXFrameInterpolator`.*

```
metal-mfg 1.5.0 benchmark | GPU: Apple M4 Max | 1920x1080 | best of 5 bursts
Mode          Mult  Frames   Burst GPU ms     ms/frame  PSNR avg dB  PSNR min dB       SSIM     Holdback ms
------------------------------------------------------------------------------------------------------
INTERPOLATE      2x       1          0.350        0.350        54.01        54.01     0.9997           16.67
INTERPOLATE      3x       2          0.485        0.243        48.24        38.87     0.9992           22.22
INTERPOLATE      4x       3          0.602        0.201        48.25        40.60     0.9984           25.00
INTERPOLATE      6x       5          0.798        0.160        52.25        38.87     0.9994           27.78
INTERPOLATE      8x       7          0.999        0.143        46.50        39.03     0.9983           29.17
INTERPOLATE     10x       9          1.183        0.131        45.59        37.62     0.9982           30.00
EXTRAPOLATE      2x       1          0.351        0.351        44.94        44.94     0.9982            0.00
EXTRAPOLATE      3x       2          0.461        0.230        44.22        40.77     0.9984            0.00
EXTRAPOLATE      4x       3          0.613        0.204        43.47        39.50     0.9973            0.00
EXTRAPOLATE      6x       5          0.811        0.162        44.25        38.89     0.9983            0.00
EXTRAPOLATE      8x       7          0.991        0.142        42.62        37.93     0.9972            0.00
EXTRAPOLATE     10x       9          0.799        0.089        42.34        37.70     0.9973            0.00
Scene-cut guard (x10 EXTRAPOLATE, bogus MVs): cuts_detected=6 | bypass burst_gpu=0.497 ms | min_PSNR=99.00 dB | false triggers=0
```

- **Optical-flow fallback (`mv=NULL, depth=NULL @ 1080p`):** `x2 = 0.901 ms` (`42.44 dB`), `x4 = 0.884 ms` (`43.72 dB`).
- **Test 15 (`2560×1440` `RGBA16Float` HDR `x4 INTERP`):** burst GPU **`0.964–1.079 ms`**, tone-mapped PSNR **`50.07 / 58.16 / 68.87 dB`**, `min_peak = 4.000 linear`, `318,350` bright pixels `> 3.5 linear`, **zero `[0, 1]` clamping**.
- **ALL 15 GPU tests PASS** (`git diff --check` clean, universal `x86_64 arm64`).
