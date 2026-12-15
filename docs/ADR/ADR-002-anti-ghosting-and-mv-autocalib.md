# ADR-002 — Anti-ghosting selection and motion-vector convention auto-calibration

* Status: Accepted
* Date: 2026-12-15
* Context: `metal-mfg` v0.4
* Affects: `shaders/mfg_interpolate.metal`, `src/metal_mfg.m`,
  `include/metal_mfg.h`, `tests/test_mfg_gpu.m`

---

## 1. Problem

v0.3 removed the temporal flicker (ADR-001) but two visual defects remained in
real games:

1. **Double silhouettes / ghosting.** A fast object produced two or three
   semi-transparent copies of itself, the classic motion-blur-like artifact.
2. **Convention-dependent collapse.** With some engines the *entire* image
   ghosted. Nothing in the ABI says whether motion vectors are
   `prev → curr` or `curr → prev`, Y-up or Y-down, normalized UV or pixels.
   Every game that guessed differently produced garbage warps.

Both bugs are visible in a single frame and easy to reproduce: a high-contrast
slab moving 60 px per frame over a textured background.

## 2. Root-cause analysis

### 2.1 Ghosting is a blending decision, not a warping error

The v0.3 kernel treated disocclusion as a soft problem:

```metal
float disocc = smoothstep(0.18, 0.45, luma_diff);
float w_curr = mix(p.t, hard_side, disocc * 0.85);
float3 base  = mix(c_prev.rgb, c_curr.rgb, w_curr);
```

For `disocc ≈ 0.6` at `t = 0.5`, `w_curr ≈ 0.92` … but for a *partially*
inconsistent pixel, `w_curr ≈ 0.6`, which renders both surfaces at 40–60 %
opacity. Inside a 40–60 px wide occlusion band there are thousands of such
pixels: two 50 %-opaque silhouettes, exactly the observed artifact. The
threshold window (0.18…0.45 luma) was also too wide: content with real
chromatic difference but similar luma (a red object over a blue background)
never triggered the disocclusion path at all.

Fundamental point: **inside a disocclusion band one of the two samples does not
exist.** Averaging a sample that exists with a sample that does not is not a
compromise, it is a fabrication.

### 2.2 A wrong MV convention makes ghosting universal

If the sign of X is inverted, `uv_prev = uv + t·mv` walks in the wrong
direction. Photometric error becomes large everywhere, so the disocclusion path
fires on every pixel and every pixel is blended — measured below as 15.48 dB
against a 36+ dB baseline. No amount of anti-ghosting logic can fix this,
because the *input* is wrong. Asking the integrator for a convention flag is
unreliable: engines, engine plugins, upscalers and video sources all differ, and
some flip Y between passes.

## 3. Decision 1 — Hard disocclusion selection with a photometric consistency gate

Replace the soft disocclusion weight with an explicit gate:

```metal
residual = luma(|c_prev − c_curr|) + 0.5 · max_channel(|c_prev − c_curr|)
guard    = max(smoothstep(4 px, 10 px, mv_divergence_px), 0.75 · depth_edge)
conf     = (1 − smoothstep(lo, hi, residual)) · (1 − guard)
soft     = smoothstep(0.30, 0.95, conf)
w_curr   = mix(w_hard, t, soft)
```

with `lo = mix(0.100, 0.030, strictness)` and
`hi = mix(0.300, 0.090, strictness)` (`strictness` defaults to 0.75, so
`lo = 0.054`, `hi = 0.145`).

Properties:

* `soft = 1` only where both warps agree *and* the motion field is locally
  continuous. A 50/50 blend is harmless there — the two samples are the same
  colour — so temporal blending is preserved at full quality on consistent
  content (this is where all the PSNR lives).
* `soft = 0` in every inconsistent region: the output is exactly one warped
  sample, chosen by depth occlusion order and temporal proximity. **No blend
  weight between 0.05 and 0.95 can survive**, because `soft` is zero below
  `conf = 0.30`, and `conf < 0.30` whenever the residual exceeds the window.
* The transition is a smoothstep over consistency, not a spatial kernel, so
  edges stay bilateral: an occluder edge cannot bleed onto the background it
  uncovered.
* `mv_divergence` (cached in the prepared field's `.w` by `mfg_prepare_mv`) arms
  the guard at silhouette edges even when depth is unavailable and even when the
  two surfaces happen to have similar luma.
* The 8-tap bilateral hole fill now samples **only the selected side**; the
  previous implementation could mix both sides into the fill.

### 3.1 Which side wins

```
w_hard = (t < 0.5) ? c_prev : c_curr                    // temporal proximity
if (depth available):
    if (current pixel is background with a closer neighbour)  → c_curr
    if (current pixel is foreground with a farther neighbour) → c_prev
```

Depth gives an *occlusion order*: an exposed background exists only in the
current frame, a background that was just covered exists only in the previous
frame. When depth does not resolve the question — the interior of a motion
boundary band, or an engine that supplies no depth — temporal proximity is
used. It is the better of the two blind guesses: the true surface boundary sits
at `prev + t · (curr − prev)`, so the temporally closer frame is correct for a
fraction `1 − t` of the band, while the other frame is correct for `t`.

## 4. Decision 2 — Measure the MV convention on the GPU instead of asking

`metal_mfg_calibrate_mv(ctx, queue, inputs, &sx, &sy)` dispatches
`mfg_calib_probe` once:

* samples every 4th pixel (a 480×270 grid at 1080p),
* for each sample, warps the previous frame by `raw_mv × candidate` for all eight
  candidates,
* accumulates `luma|Δ| + 0.5·max_channel|Δ|` against the current frame,
* reduces 256 samples per threadgroup in threadgroup memory, writes 8 floats per
  threadgroup (no atomics, no second pass),
* blocks, reduces the ~500 partials on the CPU, picks the minimum, and locks
  `mv_scale_x/y`.

Candidates are `(sign_x, sign_y) ∈ {−1,+1}²` crossed with
`(UV 1.0, pixels 1/W and 1/H)` — the eight combinations that cover every
convention actually seen in the wild. The chosen scale is exposed both through
`out_scale_x/y` and through `MetalMfgStats.mv_scale_x/y`, together with the
per-candidate error vector for diagnostics.

`MetalMfgConfig.auto_calibrate_mv = true` runs the same probe automatically on
the first `encode_*` call (on a private command buffer from the same queue) and
locks the result for the lifetime of the context. Default is `false`, so a
zero-initialized `MetalMfgConfig` keeps v0.3 behaviour exactly.

Measured on M4 Max @1080p:

| | |
|---|---|
| Probe GPU time | **0.08–0.18 ms** (0.084 ms warm; the first dispatch of a process includes cold caches); target was < 0.2 ms |
| Mean error at the correct candidate | 0.00259 |
| Recovered scale | `sx = −1/1920 = −0.00052083336`, `sy = +1/1080 = 0.00092592591` (exact) |
| x4 PSNR, uncalibrated | 15.48 dB |
| x4 PSNR, calibrated | **37.35 dB** |

## 5. Consequences

**Positive**

* Zero double-vision pixels in the disocclusion regression (0 of 20 837 masked
  pixels at `t ≥ 0.5`, versus 21 263 ghost pixels for a naive 50/50 blend);
  masked MSE is 0.0000000 against 6399.7 for the blend.
* Convention bugs become self-healing: an engine that feeds inverted,
  Y-flipped, pixel-unit motion vectors still lands at 37.35 dB instead of
  15.48 dB, at a one-time cost of ~0.1 ms.
* The consistency gate is content-adaptive: on well-matched content the shader
  still does the plain temporal blend, so v0.3 image quality is preserved where
  it was already correct.

**Negative / accepted**

* **PSNR at motion boundaries drops.** On the v0.2/v0.3 synthetic benchmark the
  x2 midpoint falls from 36.42 dB to 34.85 dB (avg x4 38.28 → 37.35 dB). This is
  *not* a regression in perceived quality: that benchmark's ground truth rewards
  a 50/50 blend exactly in the middle of the ambiguous occlusion band, i.e. the
  metric was paying for the ghost. A hard selection is wrong on one half of the
  band and exactly right on the other; a blend is half-wrong everywhere. The
  ghost metric in §6 is the honest measure of the trade. The test gate for the
  legacy benchmark is therefore 34 dB, and the calibration test asserts
  ≥ 36 dB.
* **Known limitation — stale silhouette at `t < 0.5`.** Temporal proximity is
  the only signal available in the interior of a boundary band, so at
  `t = 0.25` a freshly vacated strip can briefly show the *previous* frame's
  foreground (measured: 13.23 dB in that strip versus 108 dB at `t ≥ 0.5`). It
  is a stale silhouette, not a double image. Resolving it needs a *previous*
  depth buffer (to know that the previous sample's surface is no longer
  visible); the ABI takes only `depth_curr` today, and extending it was out of
  scope for v0.4. The documented remedy is to add
  `depth_prev` + `motion_vectors_prev` to `MetalMfgFrameInputs` and extend the
  occlusion classification, or to raise `ghosting_strictness` and accept the
  bounded 1-frame lifetime of the artifact at low `t`.
* `auto_calibrate_mv` blocks once (~0.1 ms) on the first frame. It is opt-in for
  that reason.

## 6. Verification

`tests/test_mfg_gpu.m`, both tests run headless at 1080p:

```
mv auto-calib: uncalibrated x4 avg_PSNR=15.48 dB
               -> locked sx=-0.00052083336 sy=0.00092592591
                  (probe 0.180 ms cold, err best=0.00259 vs next=0.06016)
               -> calibrated x4 avg_PSNR=37.35 dB, min=34.85 dB

mv auto-calib (auto_calibrate_mv=1, first encode): x4 avg_PSNR=37.35 dB,
               locked sx=-0.00052083336 sy=0.00092592591, probes=1

anti-ghosting (60 px/frame, disocclusion mask=24263 px):
               ghost_pixels=0 (naive 50/50=21263)
               vacated-region PSNR(t>=0.5)=108.13 dB (MSE 0.0000000, 0/20837 px differ;
                                             naive 10.07 dB, MSE 6399.7;
                                             t<0.5 hard=13.23 dB)
               full avg_PSNR=29.30 dB
```

Assertions:

* the recovered scale must equal `−1/W`, `+1/H` to within `1e-12`,
* `mv_calibrated == true`, `mv_calibration_probes == 1`,
  `stats.mv_scale_* == out_scale_*`,
* calibrated x4 PSNR ≥ 36 dB **and** ≥ uncalibrated + 15 dB,
* the anti-ghosting mask (pixels where the ground truth equals the current frame
  but the previous frame shows the occluder) must contain ≥ 500 px,
* `ghost_pixels == 0`, and the same metric must flag ≥ 25 % of the mask as ghosts
  for a naive 50/50 blend (metric sensitivity),
* masked PSNR ≥ naive + 6 dB,
* full-frame PSNR of the silhouette scene ≥ 27 dB.

## 7. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Ask the engine for a convention enum | The failure mode is exactly "the engine reports the wrong thing"; also breaks on engine plugins and video sources. `auto_calibrate_mv` measures instead of trusting. |
| Try all 8 conventions per frame | 8× the warp cost; the convention is a property of the pipeline, not of the frame. One probe + lock is sufficient, and `metal_mfg_calibrate_mv` can be re-called for stream switches. |
| Reject disoccluded pixels (leave them black / copy nearest) | Visible holes and halos; the hard-select path plus same-side bilateral fill already produces a plausible background. |
| Always take the current frame in inconsistent regions | Measured worse than temporal proximity (x3 min PSNR 33.36 dB vs 37.04 dB) because it is wrong for the leading part of every occlusion band at `t < 0.5`. |
| Median of 3×3 warped neighbourhoods | Costs 9× the samples per pixel (blows the 0.8 ms x6 budget) and still averages across the occlusion boundary, which is the definition of the artifact. |
| Flow-based fallback for MV convention detection | The optical-flow estimator would have to run first (0.4 ms) to compare against, 6× the probe cost, and it fails on the same content the probe is meant to fix. |
