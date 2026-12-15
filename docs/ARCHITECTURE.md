# metal-mfg Architecture

Engine-agnostic Multi-Frame Generation (x1…x6) and a single-owner monotonic
presenter for Apple Silicon. Pure C11 ABI, Objective-C implementation, MSL 3.2
kernels, no third-party dependencies.

| | |
|---|---|
| Artifact | `build/libmetal_mfg.dylib` (universal `arm64` + `x86_64`) |
| Public headers | `include/metal_mfg.h`, `include/metal_mfg_presenter.h` |
| Shaders | `shaders/mfg_interpolate.metal` (embedded into the dylib at build time) |
| Reference hardware | Apple M4 Max (40-core GPU, 64 GB), macOS 27.0, 1920×1080 @144 Hz |
| Verified | `make test` — 0 warnings with `-Wall -Wextra -Werror`, 0.98 s wall |

---

## 1. What the library does

A renderer produces real frames at 30–60 Hz. `metal-mfg` takes two consecutive
real frames plus the auxiliary buffers the renderer already owns
(motion vectors, depth) and synthesizes the missing frames in between, at
exact times `t = k / multiplier`. All interpolation runs on the GPU; the CPU
side is a few hundred bytes of parameter setup per burst.

The presenter then owns the `CAMetalLayer` and presents
`interp[0] … interp[M-2], real_curr` in strict monotonic order on a 144 Hz
display, so the display controller never sees an out-of-order swap.

```
┌──────────────────────── engine side ────────────────────────┐
│  real frame N-1        real frame N                          │
│  color_prev            color_curr + depth_curr + motion_vecs │
└───────────┬───────────────────┬──────────────────────────────┘
            │  MTLTexture handles (C ABI, no copies)           │
            ▼                                                   │
┌──────────────────── metal_mfg_encode_burst ──────────────────┐
│                                                              │
│  [1] mfg_prepare_mv          (once per real frame)            │
│        depth 3×3 → silhouette mask (z)                        │
│        MV 3×3    → divergence in px (w)                       │
│        foreground MV dilation across depth edges → RGBA16F    │
│                                                              │
│  [2] mfg_interpolate_frame   (M-1 dispatches, full res)       │
│        bidirectional warp at t ∈ {1/M … (M-1)/M}             │
│        photometric test → soft blend | hard select            │
│        depth occlusion order → which sample wins              │
│        bilateral hole fill from the selected side only         │
│                                                              │
└───────────┬──────────────────────────────────────────────────┘
            │  out_textures[0 … M-2]
            ▼
┌──────────────── metal_mfg_presenter ─────────────────────────┐
│  snapshot blit → 3-slot ring (engine may reuse its textures)  │
│  one serial GCD queue: burst → present t=1/M … (M-1)/M → real │
│  nextDrawable + presentDrawable:afterMinimumDuration:step_dt  │
│  UI texture composited un-warped on every presented frame      │
└──────────────────────────────────────────────────────────────┘
```

Two optional paths:

* **No motion vectors** → a 5-pass GPU optical-flow fallback estimates the
  dense field from `(color_prev, color_curr)` alone.
* **`METAL_MFG_BACKEND_HYBRID_MTLFX`** → `MTLFXFrameInterpolator` is used for
  `t = 0.5` when macOS 26+ and the MetalFX framework are present, with the
  compute path filling the remaining `t` values and acting as fallback.

---

## 2. Public C ABI

### 2.1 Types (`include/metal_mfg.h`)

```c
typedef struct MetalMfgConfig {
    uint32_t width, height;
    uint32_t multiplier;      // 2..6 (1 only for the presenter's pass-through)
    MetalMfgBackend backend;  // COMPUTE_WARP | HYBRID_MTLFX
    float mv_scale_x, mv_scale_y; // raw MV → normalized UV delta (default 1,1)
    bool  reversed_z;         // near = 1.0, far = 0.0
    bool  auto_calibrate_mv;  // v0.4: probe the 8 MV conventions on first encode
    float ghosting_strictness;// v0.4: [0,1]; <= 0 → 0.75 default
} MetalMfgConfig;

typedef struct MetalMfgFrameInputs {
    void *color_prev;      // id<MTLTexture>, required
    void *color_curr;      // id<MTLTexture>, required
    void *depth_curr;      // id<MTLTexture>, optional (NULL)
    void *motion_vectors;  // id<MTLTexture>, optional (NULL → optical flow)
} MetalMfgFrameInputs;
```

`MetalMfgStats` carries `frames_generated`, `active_backend`,
`active_multiplier`, and (v0.4) the calibration diagnostics
`mv_calibrated`, `mv_calibration_probes`, `mv_scale_x/y`,
`last_calibration_ms`, and `mv_calib_error[8]` — the mean photometric error of
each of the eight candidate MV conventions, in candidate-index order:

| index | sign X | sign Y | unit |
|---|---|---|---|
| 0 | − | − | normalized UV |
| 1 | + | − | normalized UV |
| 2 | − | + | normalized UV |
| 3 | + | + | normalized UV |
| 4 | − | − | pixels (1/W, 1/H) |
| 5 | + | − | pixels |
| 6 | − | + | pixels |
| 7 | + | + | pixels |

### 2.2 Functions

| Function | Thread safety | Blocking |
|---|---|---|
| `metal_mfg_create` / `metal_mfg_destroy` | one context per thread | yes (compiles MSL) |
| `metal_mfg_encode_at` | not thread-safe per context | no |
| `metal_mfg_encode_burst` | not thread-safe per context | no (except auto-calibration on the first call) |
| `metal_mfg_calibrate_mv` | not thread-safe per context | **yes** (one probe) |
| `metal_mfg_get_stats` | read-only, caller must not race encodes | no |
| `metal_mfg_presenter_*` | fully synchronized (mutex + serial GCD queue) | `submit` no, `destroy` drains |

### 2.3 Input contract

* Textures are **never retained beyond the command buffer**: `encode_*`
  records commands into the caller's `MTLCommandBuffer`, so the caller must
  keep the textures alive until that buffer completes (standard Metal rules).
* Color formats: `RGBA8Unorm`, `BGRA8Unorm`, `RGBA16Float` (sampled, not
  blended). Depth: any single-channel sampleable format (`R32Float`,
  `Depth32Float`, …). Motion: `RG16Float` or `RG32Float`.
* Motion vectors must be **curr → prev** screen-space deltas *after*
  `mv_scale_*` is applied, i.e. `uv_prev = uv_curr + mv`. If the engine's
  convention is unknown, set `auto_calibrate_mv = true` or call
  `metal_mfg_calibrate_mv()` once and feed the returned scales back into
  `MetalMfgConfig`.
* `out_textures` must be distinct from all inputs, have
  `MTLTextureUsageShaderWrite`, and match `width × height`.

---

## 3. GPU resources

### 3.1 Per interpolation context (`metal_mfg_create`)

| Texture | Format | Size @1920×1080 | Purpose |
|---|---|---|---|
| `mv_prepared` | RGBA16F | 15.8 MiB | xy = prepared MV, z = depth-edge mask, w = 3×3 MV divergence (px) |
| `luma_prev_half`, `luma_curr_half` | RGBA16F | 3.96 MiB ×2 | optical-flow level 0 |
| `luma_prev_coarse`, `luma_curr_coarse` | RGBA16F | 0.99 MiB ×2 | optical-flow level 1 |
| `flow_coarse` | RG16F | 0.12 MiB | 1/12-res block-matched flow |
| `flow_half` | RG16F | 1.98 MiB | half-res refined flow |
| `flow_full` | RGBA16F | 15.8 MiB | full-res bilateral-upsampled flow |

≈ **44 MiB** per context at 1080p, all `MTLStorageModePrivate`. Pipeline
states are compiled once per context from the embedded MSL source.

### 3.2 Per presenter (`metal_mfg_presenter_create`)

Three ring slots, each holding private snapshots of `prev`, `curr`, `depth`,
`mv`, `ui` plus `M-1` interpolation targets:

| Slot content @1080p, x6 | Bytes |
|---|---|
| prev + curr (BGRA8) | 16.6 MB |
| depth (R32F) | 8.3 MB |
| mv (RG32F) | 16.6 MB |
| ui (RGBA8) | 8.3 MB |
| 5 × interp (BGRA8) | 41.5 MB |
| **per slot** | **≈ 91 MB** |
| **3 slots** | **≈ 274 MB** |

At 2160p this quadruples (~1.1 GB for x6) — the reason the ring is 3 slots and
not 6, and the reason `maximumDrawableCount` is pinned to 3.

---

## 4. Kernels and dispatches

All dispatches use `dispatchThreads:` (non-uniform threadgroups) with a 16×16
threadgroup, except `mfg_calib_probe` which uses an explicit 256-thread
threadgroup for its reduction.

| Kernel | Grid | Frequency | Work |
|---|---|---|---|
| `mfg_prepare_mv` | W×H | once per burst | 3×3 depth edge, foreground MV dilation, 3×3 MV divergence |
| `mfg_interpolate_frame` | W×H | M−1 per burst | bidirectional warp, anti-ghosting decision, hole fill |
| `mfg_flow_luma_half` | W/2×H/2 | optical flow only | 2×2 box downsample + luma |
| `mfg_flow_luma_coarse` | W/4×H/4 | optical flow only | 2×2 box downsample of half-res |
| `mfg_flow_match_coarse` | W/8×H/8 | optical flow only | ±12 quarter-res steps (= ±48 px) + ±1 refine |
| `mfg_flow_match_fine` | W/2×H/2 | optical flow only | ±1 half-res refinement of the bilinear coarse field |
| `mfg_flow_upsample_full` | W×H | optical flow only | joint-bilateral upsample guided by curr luma |
| `mfg_calib_probe` | W/4×H/4 | once (calibration) | 8 candidate warps, threadgroup reduction, 8 floats per group |

Measured on M4 Max @1080p (best of 5 bursts, `GPUEndTime − GPUStartTime`):

| Path | Burst | Per generated frame |
|---|---|---|
| compute x2 | 0.220 ms | 0.220 ms |
| compute x4 | 0.380 ms | 0.127 ms |
| compute x6 | 0.564 ms | 0.113 ms |
| optical flow x2 | 0.455 ms | 0.455 ms |
| optical flow x4 | 0.572 ms | 0.143 ms |
| hybrid MTLFX x2 | 2.736 ms | 2.736 ms |
| hybrid MTLFX x4 | 3.117 ms | 1.039 ms |
| MV convention probe | 0.08 ms warm, 0.12–0.18 ms first dispatch | — (one-shot) |

Burst timings move by ±0.05 ms run to run on an otherwise idle machine (more
under load — `submit_cpu` alone has measured 0.031–0.283 ms). The figures above
are from one full-verification run; every one of them is reproduced by
`make test`, which prints its own numbers.

---

## 5. Backend A: Compute warp (default)

### 5.1 Motion-vector preparation

Motion vectors are per current-frame pixel but the *surface* that pixel belongs
to may differ from the surface at the target time. `mfg_prepare_mv` therefore
dilates motion across depth discontinuities: it samples a 3×3 depth
neighbourhood, and whenever a neighbour is closer than the centre (reversed-Z:
greater) with a relative depth difference > 0.002, the neighbour's MV replaces
the centre's. Bilinear sampling of the resulting field makes background pixels
near a silhouette inherit the occluder's motion, which keeps the warp pair
photometrically consistent right up to the edge.

The same pass writes:

* `z` — `smoothstep(0.015, 0.12, max relative depth difference)` (silhouette mask),
* `w` — the maximum 3×3 MV divergence in pixels, after scaling. Computing this
  once per real frame rather than once per interpolated frame is what keeps x6
  inside the 0.8 ms budget (it removed ~0.5 ms from the v0.4 draft).

### 5.2 Bidirectional warp and selection

For an output pixel at normalized `uv`:

```
mv        = MV(uv - (1 - t) · MV(uv))      // one refinement step, re-indexes the
                                            // field at the estimated surface position
uv_prev   = uv + t · mv
uv_curr   = uv - (1 - t) · mv
c_prev    = color_prev[uv_prev]             // linear, clamp-to-edge
c_curr    = color_curr[uv_curr]
residual  = luma(|c_prev − c_curr|) + 0.5 · max_channel(|c_prev − c_curr|)
guard     = max(smoothstep(4 px, 10 px, mv_divergence), 0.75 · depth_edge)
conf      = (1 − smoothstep(lo, hi, residual)) · (1 − guard)
soft      = smoothstep(0.30, 0.95, conf)
```

`lo`/`hi` are the photometric consistency window, narrowed by
`ghosting_strictness` (`lo = mix(0.100, 0.030, s)`, `hi = mix(0.300, 0.090, s)`).

The output weight is `w_curr = mix(w_hard, t, soft)`, so:

* `soft = 1` → plain temporal blend `mix(c_prev, c_curr, t)`. This happens only
  where both warps agree *and* the motion field is locally continuous, i.e.
  where a blend cannot produce a double image anyway.
* `soft = 0` → exactly one sample is used. `w_hard` comes from depth occlusion
  order (exposed background → current frame; freshly covered background →
  previous frame) and falls back to temporal proximity
  (`t < 0.5 ? c_prev : c_curr`), which is the better guess inside an ambiguous
  occlusion band because the true surface boundary sits at
  `prev + t · (curr − prev)`.
* `0 < soft < 1` → smooth bilateral transition band. It never reaches 0.5/0.5
  in an inconsistent region because the gate is zero below `conf = 0.30`.

Disoccluded pixels additionally get an 8-tap joint-bilateral fill (spatial ×
photometric × depth weights, 1.25 px step) sampled **from the selected side
only**, so the fill can never average two surfaces.

### 5.3 Out-of-bounds handling

If the previous-frame sample falls outside the frame while the current one does
not, the current sample is used (weight 1.0) and vice versa. Both out of bounds
falls through to the clamped samples. This avoids the black-edge smear that
appears when engines feed motion vectors from a frame with a different camera
cut.

---

## 6. Backend B: GPU optical flow (no motion vectors)

Used when `inputs.motion_vectors == NULL`. Five passes:

1. **half-res luma** for both frames (2×2 box),
2. **quarter-res luma** (2×2 box of the half-res),
3. **coarse block matching** on a 1/8-res grid, ±12 quarter-res steps (covers
   ±48 px at 1080p) with a stride-2 sweep plus ±1 refinement and a small
   displacement penalty, matched on RGB (not luma) to avoid cancellation on
   isoluminant texture,
4. **half-res refinement**, ±1 half-res pixel around the bilinear coarse field,
5. **joint-bilateral upsample** to full resolution, guided by current-frame
   luma (spatial σ = 1 half-res px, luma range weight `exp(−14·Δl)`), so flow
   edges snap to silhouettes instead of blurring across them.

The result is written into the same prepared-field layout, so backends A and B
share the interpolation stage. Escaping an occlusion boundary is handled by the
same hard-selection logic; the difference is that the field itself is estimated
rather than supplied.

---

## 7. Backend C: Hybrid MetalFX (`MACOS 26+`)

`METAL_MFG_BACKEND_HYBRID_MTLFX` uses `MTLFXFrameInterpolator` for `t = 0.5`
(x2, and the midpoint of x4) and the compute path for `t = 0.25 / 0.75`.

* The MetalFX framework is weak-linked (`-weak_framework MetalFX`), so the
  dylib still loads on systems without it.
* The interpolator is created lazily on first use, keyed on the
  (color, depth, MV) pixel formats and the input size; a format change tears it
  down and recreates it.
* MetalFX maintains internal history, so the first encode after creation is
  primed with the previous frame (`shouldResetHistory = YES` then a second
  encode) before `[prev, curr]` is submitted.
* Output must be a private texture the interpolator advertises via
  `outputTextureUsage`; the result is blitted into the caller's texture.
* `motionVectorScaleX/Y` is `mv_scale × (width, height)` because MetalFX
  consumes pixel deltas.
* Any failure (`supportsDevice:`, exception, missing depth/MV) falls back to the
  compute path within the same command buffer; `active_backend` reports which
  path actually ran.

MetalFX is **2–4× more expensive** than the compute path here (2.79 ms vs
0.22 ms for x2) for +13.9 dB at the midpoint. It is exposed as a quality
option, not the default.

---

## 8. Monotonic presenter

See `docs/ADR/ADR-001-monotonic-144hz-presenter.md` for the full reasoning.

Key invariants:

1. **One owner per layer.** Only the presenter calls `nextDrawable` on its
   `CAMetalLayer`; `maximumDrawableCount = 3`, `framebufferOnly = YES`,
   `presentsWithTransaction = NO`.
2. **One serial queue.** All bursts and all presentations run on
   `com.metalmfg.presenter`, so two bursts can never interleave their
   presentation.
3. **Monotonic order.** A job with sequence `seq` presents
   `order = seq · 8 + frame_index`; `record_present` counts a violation if an
   order or a wall-clock timestamp goes backwards. `monotonic_violations` must
   stay 0.
4. **Staleness wins over completeness.** If a newer real frame arrives mid-burst
   or mid-presentation, the remaining intermediates are counted in
   `stale_drops` and skipped, and the newer job jumps forward. Interpolation is
   a latency-hiding device, never a source of extra latency.
5. **No caller lifetime coupling.** `submit()` blits `prev/curr/depth/mv/ui`
   into the ring slot and returns immediately, so the engine may reuse its
   textures on the next frame.
6. **UI stays crisp.** An optional UI texture is composited with
   `address::clamp_to_edge` + nearest sampling and premultiplied blending on
   every presented frame, after the interpolated/warped frame.

Presentation spacing uses `presentDrawable:afterMinimumDuration:` with
`step_dt = frame_interval / multiplier`, which is what makes x2…x6 land on a
144 Hz display without drifting.

---

## 9. Failure modes and invariants

| Condition | Behaviour |
|---|---|
| `multiplier` outside 2..6 (1 allowed for presenter) | `NULL` + stderr diagnostic |
| MSL compile failure | `NULL` + compiler diagnostic |
| `depth_curr == NULL` | depth-edge dilation, occlusion classification and depth-weighted fill disabled; MV divergence still guards silhouettes |
| `motion_vectors == NULL` | optical-flow fallback, same interpolation stage |
| MetalFX unsupported / throws | per-frame compute fallback, `active_backend` updated |
| drawable unavailable (occluded window) | presentation loop stops cleanly, stats unchanged |
| newer real frame mid-burst | stale skip, `stale_drops` increments, order preserved |
| `out_count != multiplier − 1` | `false`, nothing encoded |
| `t` outside (0,1) | `false`, nothing encoded |

---

## 10. Build and verification

```sh
make clean && make test && make viewer
lipo -info build/libmetal_mfg.dylib      # x86_64 arm64
```

`make test` is headless (no window, no `NSApplication`), takes ~1 s, and covers:

1. compute x2/x3/x4/x6 — PSNR/SSIM per generated frame + burst GPU time,
2. optical-flow fallback x2/x4 — quality vs a frame-repeat baseline,
3. hybrid MTLFX x2/x4 — skipped gracefully when unavailable,
4. MV convention auto-calibration — inverted sign + pixel units, explicit and
   automatic, exact scale recovery, PSNR recovery 15.48 → 37.35 dB,
5. fast-silhouette anti-ghosting — 60 px/frame, disocclusion mask derived from
   the data, ghost-pixel count and masked PSNR vs a naive 50/50 blend,
6. presenter — monotonic ordering, stale skip, x1 pass-through.

`docs/CHRONICLE.md` records the measurements behind every number in this file.
