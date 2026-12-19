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
