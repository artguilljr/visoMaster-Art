# Expression Restoration profiling (Windows / NVIDIA)

Branch purpose: measure host-side inference and synchronization costs before changing
image processing. No models, precision, lock ordering, provider configuration, or
output quality settings are changed.

## Benchmark

Use the same 7-second 1080p two-face clip and preset with eight worker threads,
two requested CUDA streams and TensorRT-Engine. Run with Expression Restoration
on, then off, in separate application launches.

1. In a clean development checkout of visoMaster-Art, fetch and switch to
   `perf/expression-profiling`. Keep the existing working installation intact
   (use a separate checkout when needed). Do not run a launcher update that
   replaces this branch. Ensure the normal dependencies and models are available.
2. Open PowerShell in that checkout. Enable tracing for the current shell:
   ```powershell
   $env:VISOMASTER_PROFILE_DIR = "$env:USERPROFILE\Desktop\VisoMaster-Profiles\Expression-On"
   .\Start.bat
   ```
   If you normally launch via an already activated environment, use
   `python main.py` from the checkout instead.
3. Load the preset, warm up the models, start the external Benchmark Monitor
   and render the clip. Record the monitor FPS. Close VisoMaster normally.
   The trace is saved at normal process exit. Do not end the process forcibly.
4. Repeat with a different output directory, changing only Expression Restoration:
   ```powershell
   $env:VISOMASTER_PROFILE_DIR = "$env:USERPROFILE\Desktop\VisoMaster-Profiles\Expression-Off"
   .\Start.bat
   ```
5. Share the two trace CSVs and corresponding external monitor logs. Include
   the frame range rendered and output FPS. If the console reports dropped events,
   repeat using a shorter clip.
6. To disable profiling before normal work:
   ```powershell
   Remove-Item Env:VISOMASTER_PROFILE_DIR -ErrorAction SilentlyContinue
   ```

## Trace interpretation

* `scope_total`: elapsed host time for an expression-restoration invocation or
  a frame worker's processing call. Nested scope IDs link expression calls to
  frames. Preview/warm-up calls can appear in the same file.
* `lock_lookup`: session-lock lookup. `pre_sync`: existing PyTorch stream sync.
* `gate_wait`: wait to enter the shared/exclusive ORT gate (GFPGAN is exclusive).
* `session_wait`: wait to acquire the particular ONNX model session lock.
* `inference`: wall time of run_with_iobinding (may include provider-side waits).
* `post_sync`: existing ONNX output synchronization.
* `interrupted`: incomplete operation after an exception; not a successful timing.

Thread, frame, scope, model, monotonic relative start time, elapsed milliseconds,
and status are recorded. Detector calls outside frame scope may have blank frame
and scope. This covers calls using FunctionWorker.run_ort_with_iobinding; other
backends can be represented only by enclosing scope totals. All timing is host
wall time, not CUDA kernel timing. Concurrent rows and nested totals overlap:
do not sum them as elapsed render time. Use per-model distributions and the
timeline across threads to investigate the GPU cycling. Profiling introduces
some measurement overhead; compare unprofiled FPS separately. Max 250,000
events per process, buffered in memory, written at normal exit. No image data,
model tensors, or network uploads are included.

CPU-only verification:
```shell
python -m unittest discover -s tests/unit/processors -p test_performance_trace.py
```
GPU performance and visual equivalence must still be checked on the PC.

## Phase 2: optional session-first scheduling

The first two profiling runs showed that expression reconstruction was
serialized at LivePortraitWarpingSpade, with an average 287 ms session wait
versus 147 ms inference for the two-face run. Queued same-session workers
could hold reader slots in the shared gate, delaying GFPGAN's exclusive
access and indirectly holding up other models. The comparison run still
executed expression restoration for one face per frame.

The experiment changes lock acquisition order only. Existing per-session
serialization, the GFPGAN exclusive gate, and pre/post synchronization stay
in place. Default ordering is unchanged unless VISOMASTER_SESSION_FIRST=1
is set before starting Python. Set it consistently for the full process.

For this comparison, use the **same settings for both tests**, with Expression
Restoration enabled on BOTH target faces, 8 threads, 2 requested streams,
TensorRT-Engine, and the same 1080p two-face clip. Confirm every frame has
two expression calls in the trace. Warm up each launch before timing. Run
the external monitor as well and record VisoMaster's average FPS. Close
normally after each render. Repeat the pair if feasible.

Windows portable installation: open PowerShell in the Git checkout
(the nested VisoMaster-Fusion folder, beside main.py). After closing the
app and verifying no tracked local edits, update the existing branch:

```powershell
git pull --ff-only
$portable = (Resolve-Path "..\portable-files").Path
$env:PYTHONPATH = (Get-Location).Path
$env:Path = "$portable\ffmpeg-7.1.1-essentials_build\bin;$portable\git\bin;$env:Path"

# Legacy ordering (control)
Remove-Item Env:VISOMASTER_SESSION_FIRST -ErrorAction SilentlyContinue
$env:VISOMASTER_PROFILE_DIR = "$env:USERPROFILE\Desktop\VisoMaster-Profiles\Scheduling-Legacy"
& "$portable\python\python.exe" main.py

# After the first app has closed: session-first ordering (experiment)
$env:VISOMASTER_SESSION_FIRST = "1"
$env:VISOMASTER_PROFILE_DIR = "$env:USERPROFILE\Desktop\VisoMaster-Profiles\Scheduling-SessionFirst"
& "$portable\python\python.exe" main.py
```

Afterward remove both environment variables to disable the experiment and
profiling. On successful startup, experimental mode prints
`[PERF] Session-first inference scheduling enabled`.

Compare FPS, gate waits, session waits, per-frame scope durations, VRAM and
output quality. Waiting may shift between the two labels; use the combined
wait per model and total rendering throughput, not a single average alone.
Host timing cannot measure GPU kernel occupancy directly. CPU tests exercise
both lock orders and a deterministic contention regression; GPU safety,
performance and rendering quality must be verified on hardware before adopting
the experimental ordering by default.

## Phase 3A: opt-in second reconstruction session

Phase 2 reduced combined lock wait but did not improve matched final-pass
throughput (2.653 vs 2.650 frame-worker FPS). Both complete passes produced
two expression calls per frame. LivePortraitWarpingSpade remained serialized.

The new experiment alternates reconstruction calls between the primary and
one independent ONNX Runtime TensorRT session. It uses the same ONNX path,
cache naming and precision configuration; existing locks still serialize
each individual session and GFPGAN remains exclusive. It does not change
batch shape, other models, or the output algorithm. This can increase GPU
memory use and does not guarantee faster inference.

The extra session is attempted only after the first successful primary
inference, if the TensorRT engine cache passes the existing validity check
and there is at least 4 GiB of free VRAM. The loader does not run the replica
through its isolated engine probe or dump another EP context file. ORT may
still compile internally if it rejects the existing cache. A failed load or
less than 2 GiB free immediately after loading falls back to the primary.
These are conservative checks, not complete protection against peak
allocation or native driver errors. The attempt is limited to once per
model lifetime. Unloading the primary also unloads the replica.

On the Windows portable checkout, close the app and run:

```powershell
git pull --ff-only
$portable = (Resolve-Path "..\portable-files").Path
$env:PYTHONPATH = (Get-Location).Path
$env:Path = "$portable\ffmpeg-7.1.1-essentials_build\bin;$portable\git\bin;$env:Path"

# Use legacy ordering to isolate the effect of an additional session.
Remove-Item Env:VISOMASTER_SESSION_FIRST -ErrorAction SilentlyContinue
$env:VISOMASTER_WARP_SESSIONS = "2"
$env:VISOMASTER_PROFILE_DIR = "$env:USERPROFILE\Desktop\VisoMaster-Profiles\Warp-TwoSessions"
& "$portable\python\python.exe" main.py
```

Warm up with BOTH faces enabled for expression restoration; watch for
`[PERF] Two independent warp sessions enabled`. If the replica is skipped,
note the message and do not raise the memory guard or clear caches to
force it. Use 8 threads, 2 CUDA streams, TensorRT-Engine and the same
seven-second clip. Use the external monitor. Close normally and send
both monitoring CSVs and the internal trace. Verify both faces and compare
output against the control. A successful replica appears in the trace as
`LivePortraitWarpingSpadeReplica`; compare counts and combined wait and
inference distributions for both sessions. Preview frames can repeat, so
isolate the final complete render.

To return to the single-session configuration, close the app and run
`Remove-Item Env:VISOMASTER_WARP_SESSIONS -ErrorAction SilentlyContinue`.
Default startup stays single-session. The experimental session-first option
is independent and should remain disabled for this test.

### Phase 3A observed result (RTX 4070 Super, 12 GB)

One complete 1080p two-face render, frames 1–208 (frame 0 omitted to
exclude repeated previews), confirmed exactly 416 expression calls:
207 primary WarpSpade inferences and 209 replica inferences. No trace
events reported errors. These are results from single trials, not repeated
statistical estimates.

| Metric | Original single session | Two sessions, legacy ordering |
| --- | ---: | ---: |
| Frame-worker throughput | 2.653 FPS | 3.761 FPS |
| Matched frame-worker time | 78.40 s | 55.30 s |
| Avg expression scope time per face | 545.36 ms | 388.52 ms |
| Combined model wait per frame (overlapping worker time) | 1693.11 ms | 906.90 ms |
| Warp mean session wait | 286.61 ms | 110.90 ms |
| Warp mean inference time | 147.44 ms | 164.12 ms |
| External monitor reported FPS | 2.39 (earlier 8/2 benchmark) | 3.26 |
| External monitor peak VRAM | 6254 MiB (earlier 8/2 benchmark) | 7846 MiB |

Phase 2 single-session scheduling benchmark reported 2.40 external FPS
and 7234 MiB peak VRAM. Internal matched throughput gain against the
original trace is 41.8%. Warp host inference intervals overlapped for
29.43 seconds. This establishes concurrent host invocations, not direct
CUDA kernel overlap measurements. Visual equivalence and sustained
stability have not been verified.

Next controlled test: leave both faces enabled, 8 threads, 2 requested streams,
TensorRT-Engine, and the same clip and preset. With the app closed, launch
with BOTH experimental options enabled:
```powershell
$env:VISOMASTER_SESSION_FIRST = "1"
$env:VISOMASTER_WARP_SESSIONS = "2"
$env:VISOMASTER_PROFILE_DIR = "$env:USERPROFILE\Desktop\VisoMaster-Profiles\Warp-TwoSessions-SessionFirst"
& "$portable\python\python.exe" main.py
```
Compare against the two-session legacy run, including FPS, both model
call counts, memory use, combined waits and output quality. Keep both
experiments opt-in until repeat and longer-clip validation.

### Combined scheduling and dual reconstruction result

The final complete pass (frames 1–208) contained 416 expression calls:
209 primary and 207 replica. Trace phase order confirmed session-first
mode. No trace events reported an error.

| Metric | Dual sessions, legacy ordering | Dual sessions, session-first |
| --- | ---: | ---: |
| Reported FPS | 3.26 | 3.15 |
| Matched frame-worker FPS | 3.761 | 3.607 |
| Matched frame-worker elapsed time | 55.30 s | 57.66 s |
| Mean expression scope duration per face | 388.52 ms | 440.89 ms |
| Combined model wait per frame (overlapping worker time) | 906.90 ms | 941.43 ms |
| External monitor peak VRAM | 7846 MiB | 7608 MiB |

The combination was 4.1% slower internally than the dual-session legacy
run. This is a single A/B pair and the difference could reflect variation;
for now prefer the observed faster configuration, two WarpSpade sessions
with legacy scheduling. No change to defaults and no merge into main.

Next: repeat the matched pair if useful, then compare a longer original vs
optimized clip (same two faces and settings, 8 threads, 2 streams,
TensorRT-Engine). Inspect output quality, frame count, temporal consistency,
VRAM peaks, errors and completion FPS. For the optimized long pass use
VISOMASTER_WARP_SESSIONS=2 with VISOMASTER_SESSION_FIRST unset. The profiler
has a 250,000 event cap; a long clip can exceed it. For sustained throughput
use the external monitor and disable the internal trace, or collect a shorter
representative trace separately.

### Longer workload check: 720p, single face

A separate reported single-face 1280x720 render with 8 threads and 2
requested streams, under the recommended dual-session launch, completed
at 9.57 reported FPS. The external monitor captured 576 seconds (9.6 min),
49.51% average CPU, 46.52% average GPU, peak VRAM 8056 of 12282 MiB
(65.6%), peak temperature 73.07 C, and peak power 161.29 W. During the
central eight-minute sample window (samples 61–540) GPU averaged 48.21%,
CPU 50.95%, and 24/480 GPU samples were below 10%. VRAM increased in
steps and remained at 8056 MiB through the ninth full minute; this run
does not establish a memory leak or guarantee longer-term behavior.

This is a different resolution, duration and number of faces from the
short 1080p test; do not calculate an optimization speedup across those
workloads. No internal trace was collected, so replica activation and
per-face call counts are not independently verified for this longer run.
A matched single-session render of this same clip, plus output quality
and frame-count verification, is needed to establish the benefit and
visual equivalence for a typical single-face workflow.

### Matched longer single-face control and validation

The subsequent single-session control used the same 1280x720 one-face
clip, preset, 8 threads, and 2 requested streams. Both completed successfully
according to the user and monitor. Internal tracing was disabled for this
pair; replica activation is inferred from launch configuration rather than
verified by an internal trace. The user reported good visual quality for
the optimized output (visual review, not a pixel-by-pixel equivalence test).

| Metric | Single session | Two sessions |
| --- | ---: | ---: |
| Reported FPS | 7.47 | 9.57 |
| Capture duration | 735.32 s | 576.11 s |
| Average CPU | 35.81% | 49.51% |
| Average GPU | 33.02% | 46.52% |
| Peak VRAM | 7502 MiB | 8056 MiB |
| Peak GPU temperature | 70.15 C | 73.07 C |
| Average GPU power | 107.09 W | 133.80 W |

Reported FPS improved 28.1%; monitored duration fell 21.7% (159.21 s).
Peak VRAM increased 554 MiB, leaving 4226 MiB of the reported 12282 MiB.
In the same 480-sample window (samples 61–540), mean GPU utilization was
33.55% vs 48.21%, and GPU readings below 10% fell from 102 to 24. The
pair provides evidence of improved sustained GPU feeding. No independent
frame-count/temporal-equivalence or multi-hardware validation has yet
been conducted. Keep the optimization opt-in pending a user-facing
setting and appropriate verification; no default or main-branch changes.

### Integrated user setting

In Settings → General, select **LivePortrait Reconstruction Sessions**:

- **Standard (1)** (default): the existing single-session behavior.
- **High Performance (2)**: opt-in independent reconstruction sessions with
  legacy lock ordering on compatible TensorRT and Apple Silicon CoreML paths.

Stop processing before changing the setting, and save your usual settings or
preset. Remove any old VISOMASTER_WARP_SESSIONS, VISOMASTER_SESSION_FIRST and
VISOMASTER_PROFILE_DIR launch overrides for normal use. The replica is created
lazily after warming up the primary. Memory guards and failed creation fall
back to the primary session; the Windows guard checks 4 GiB before creation
and 2 GiB after. Apple Silicon uses available system memory (6 GiB before,
4 GiB after), not CUDA VRAM. CoreML may serialize or compete for resources;
Mac throughput must be verified on actual hardware before recommending this
mode. No claim of Mac speedup is made. Windows benchmark figures above refer
to the tested experimental implementation; the integrated UI requires a
runtime smoke test. CPU-side unit tests exercise routing and memory fallback.
