# ADR-001 — Single-owner monotonic 144 Hz presenter

* Status: Accepted
* Date: 2026-12-15
* Context: `metal-mfg` v0.2 (commit `460d22e`), unchanged through v0.4
* Supersedes: the "caller presents" model of v0.1 (`6a40a12`)

---

## 1. Problem

v0.1 exposed only `metal_mfg_encode_at` / `metal_mfg_encode_burst`: the engine
encoded interpolated frames and presented them itself. In real games the result
flickered, and the flicker was not a shader artifact — the frames were correct,
their *order on screen* was not.

Symptoms observed on a 1920×1080 @144 Hz panel with a 30 FPS source and x4
(x4 = 4 frames per real frame, target 120 Hz):

* a periodic 1-frame "jump back" of moving objects, most visible on a panning
  camera at 2–4 s intervals,
* alternating bright/dark frames when the game's own TAA jitter was enabled,
* streaks that appeared only when the engine's render thread and present thread
  differed,
* worse at higher multipliers, because more interpolated frames per real frame
  means more chances to present out of order.

## 2. Root cause

Four independent mechanisms produced out-of-order presentation:

1. **Multiple presenters.** Interpolated frames were encoded on the render
   thread's command buffer and presented on whatever thread finished first.
   Two `MTLCommandBuffer`s from different queues have no mutual ordering
   guarantee; `presentDrawable:` only orders within a queue.
2. **Drawable starvation.** Callers used `nextDrawable` on a layer with the
   default `maximumDrawableCount = 3`. Under load `nextDrawable` blocks on the
   *next* available drawable, silently inverting the intent of a frame that was
   already encoded.
3. **Bursts finishing late.** A burst for real frame N could still be presenting
   `t = 0.25` when real frame N+1 was already available. The old code presented
   the whole stale burst and then the new one, so the display saw
   `…, t=0.75(N), t=0.25(N+1), t=0.5(N+1), …, t=1.0(N)` — a visible temporal
   inversion.
4. **Uneven pacing.** Frames were presented with `presentDrawable:` (present as
   soon as possible). On a 144 Hz panel that maps 5–6 unevenly spaced draws onto
   6 refreshes, which produces a beat pattern that reads as flicker even when
   the order is correct.

The v0.1 API could not fix any of this: the ordering information (which real
frame an interpolated frame belongs to) lives inside the library, but the
presentation decision lived in the caller.

## 3. Decision

Make the library the **single owner of the presentation path**, with one serial
queue and an explicit monotonic order.

### 3.1 Single owner, single serial queue

`metal_mfg_presenter_create(device, queue, ca_metal_layer, cfg)` takes exclusive
ownership of the layer:

* `layer.maximumDrawableCount = 3`, `framebufferOnly = YES`,
  `presentsWithTransaction = NO`;
* all bursts *and* all `nextDrawable`/`presentDrawable` calls happen on one
  `DISPATCH_QUEUE_SERIAL` queue (`com.metalmfg.presenter`);
* `metal_mfg_presenter_submit()` only snapshots inputs and enqueues; it returns
  in microseconds.

### 3.2 Three-slot ring with private snapshots

`submit()` blits `color_prev`, `color_curr`, `depth`, `motion_vectors` and the
optional UI texture into a ring slot (`MFG_PRESENTER_RING = 3`) using a
non-blocking blit, then returns. Consequently:

* the engine may immediately reuse or write its own textures next frame (no
  "don't touch this until presented" contract),
* at most 3 jobs exist in flight, matching the 3 drawables,
* if all three slots are busy, the oldest *queued* (not yet started) job is
  cancelled via `_Atomic bool cancelled` and its slot reused. A job that has
  started presenting is never cancelled mid-order.

### 3.3 Monotonic order and stale skipping

Each job carries `seq` (monotonic counter). Presentation order is
`order = seq · 8 + frame_index` (8 > max multiplier, so orders never collide).
`record_present()` increments `monotonic_violations` if either the order or the
wall-clock timestamp goes backwards; both must stay 0.

Before each presented frame, the job re-reads `latest_seq`. If a newer real
frame has arrived, the rest of the burst is dropped
(`stale_drops += remaining`) and the newer job takes over. Interpolation is
therefore a *latency-hiding* device and never adds latency:

```
real frame N arrives  →  burst N (M-1 interp)  →  present t=1/M … (M-1)/M, then N
real frame N+1 arrives mid-burst → remaining interp of N are dropped,
                                    N+1 starts at t=1/M
```

### 3.4 Deterministic 144 Hz pacing

Each presented frame calls
`presentDrawable:afterMinimumDuration:(frame_interval / multiplier)`, so the
compositor spaces the M output frames evenly across the real interval instead of
presenting them as fast as they are encoded.

### 3.5 Headless mode

`ca_metal_layer == NULL` creates a headless presenter: identical state machine,
bursts and staleness logic, but presentation pacing is simulated with `usleep`.
That keeps the ordering logic testable in CI without a window or a display.

## 4. Consequences

**Positive**

* `monotonic_violations` is structurally impossible to exceed 0 in the tested
  paths; verified in `make test` (headless, including a deliberate mid-burst
  frame arrival: `stale_drops=4`, `frames_presented=13`, `monotonic_violations=0`).
* The caller can no longer break ordering; the API surface that could is gone.
* `submit()` CPU cost is 0.031–0.054 ms at 1080p (snapshot + mutex + dispatch),
  well inside a 6.9 ms 144 Hz budget.
* Stale work is dropped instead of queued, so the pipeline degrades by *losing
  interpolated frames* rather than by *adding* latency.

**Negative / accepted**

* Up to 3 in-flight jobs' worth of memory (~274 MB at 1080p x6, ~1.1 GB at
  2160p x6). Accepted because a full-speed, unstalled presenter needs
  double/triple buffering; the ring is capped at 3.
* The presenter always presents the real frame last, i.e. one real-frame
  interval of added latency is *not* added, but the ordinal order means an
  interpolated frame cannot be skipped in the middle of a burst without dropping
  the rest of the burst.
* Owning the layer means the engine cannot also present to it (HUD overlays must
  be passed as `optional_ui_tex`).
* MetalFX (`HYBRID_MTLFX`) inside the presenter keeps its own temporal history;
  a dropped burst leaves that history one frame stale. Accepted: the next encode
  re-primes it.

## 5. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Expose `metal_mfg_present_ordered()` and let the engine order frames | Keeps the ordering knowledge in the caller — the original bug. |
| One command buffer per burst with `waitUntilScheduled` ordering | Does not constrain `nextDrawable` acquisition across threads; still reorders under load. |
| Bigger ring (6+) to never drop work | More memory, more latency under load, no correctness gain: stale frames are still stale. |
| `presentDrawable:` without `afterMinimumDuration:` | Reintroduces the beat pattern on 144 Hz (uneven mapping of M frames to refreshes). |
| Present on the render thread with a mutex | Serializes the render thread on drawable availability — the exact stall we removed. |

## 6. Verification

```
presenter headless: 6 frames ordered (5 interp + real), monotonic_violations=0,
                    submit_cpu=0.040 ms, burst_gpu=0.091 ms
presenter stale skip: stale_drops=4, frames_presented=13, monotonic_violations=0
presenter x1 pass-through: 1 real frame, monotonic_violations=0
```

Assertions in `tests/test_mfg_gpu.m`: `frames_presented == 6`,
`intermediates_presented == 5`, `real_frames_presented == 1`,
`stale_drops == 0` for a clean burst; `stale_drops > 0` and
`monotonic_violations == 0` for the overlapping case; x1 pass-through presents
exactly one real frame with no interpolation context.
