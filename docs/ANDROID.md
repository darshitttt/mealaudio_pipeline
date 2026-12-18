> Historical notes from before the refactor; module paths updated. The end-to-end workflow is in the top-level README.md.

# From the exported graphs to a phone

Files from `export_onnx --split` + `quantize_onnx`:

| file | runs | purpose |
|---|---|---|
| `always_on_int8.onnx` | every hop (1 s) | mel -> `tag_probs`, `overlap_prob`, `map_3`, `map_6` |
| `speaker_int8.onnx` | only if `tag_probs[speech_index] >= speech_threshold` | (`mel`, `map_3`, `map_6`) -> `spk_emb` |
| `mel_constants.npz` | - | exact filterbank + window for the front end (`mel_reference.py` is the spec) |
| `deploy_config.json` | - | window/hop, class names, thresholds, clustering settings |

## Pipeline on the phone
1. **Capture** with `AudioRecord` in a foreground service (type `microphone`), mono. Prefer **48 kHz** (or 32 kHz if the
   device offers it) and resample to **32 kHz**. Do not capture at 16 kHz: the tag model uses content up to 15 kHz
   (cutlery/dishes are high-frequency), and you cannot get that back.
2. **Window** 3.0 s every 1.0 s (ring buffer). **Front end** per window = `mel_reference.py` (pre-emphasis, STFT 1024/320,
   power, 128x513 filterbank from `mel_constants.npz`, `log(x+1e-5)`, `(x+4.5)/5`). Input tensor `(1,1,128,T)`, T in the config.
   Unit-test your Kotlin/C++ port against the NumPy output on a recorded wav: max abs diff should be ~1e-4.
3. **Graph A** every window. If Speech >= `speech_threshold`, feed the same `mel` plus A's `map_*` outputs to **graph B**
   (keep them as `OnnxTensor`s; no copy needed).
4. **Post-processing** (cheap, no model): L2-normalise embeddings; subtract the session mean; agglomerative clustering
   (average linkage, cosine, threshold + merge clusters under 5 % of speech) after the meal, or the online variant while
   recording; overlap flag from `overlap_prob` with `overlap_threshold` (the central 1 s of each window, 25 frames).

## Runtime
ONNX Runtime Mobile: `com.microsoft.onnxruntime:onnxruntime-android`. Start with the CPU provider (2 threads); try the
XNNPACK EP next. NNAPI behaviour differs a lot between vendors, so only enable it if it measurably wins on your phones.
Optional: `python -m onnxruntime.tools.convert_onnx_models_to_ort <dir>` for the smaller ORT format.

Minimal latency probe (Kotlin, **not compiled or run by me** - treat as a starting point):
```kotlin
val env = OrtEnvironment.getEnvironment()
val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
val session = env.createSession(File(filesDir, "always_on_int8.onnx").readBytes(), opts)
val shape = longArrayOf(1, 1, 128, MEL_FRAMES.toLong())              // from deploy_config.json
val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(128 * MEL_FRAMES) { 0.1f * Random.nextFloat() }), shape)
repeat(10) { session.run(mapOf("mel" to input)).close() }              // warm-up
val ms = List(100) { val t = System.nanoTime(); session.run(mapOf("mel" to input)).close(); (System.nanoTime() - t) / 1e6 }
Log.i("bench", "median ${ms.sorted()[50]} ms, p95 ${ms.sorted()[95]} ms")
```

## What to measure (per phone: one low-end, one mid-range, one flagship if possible)
1. **Latency**: median / p95 for graph A and B, cold device and after 20 min of continuous running (thermal throttling).
2. **Battery**: 1 h with screen off, three runs, same conditions: (a) foreground service recording audio only,
   (b) + mel front end, (c) full pipeline. The (c)-(a) difference is the inference cost. Use `adb shell dumpsys batterystats --reset`
   before and `dumpsys batterystats` / Battery Historian after, or Android Studio's Energy Profiler.
3. **Fidelity**: run the same wav through the app and through `onnx_runner` on the desktop; tag probs and embeddings
   should agree to int8 tolerance. This verifies the mel port and the resampler, which are the usual silent bugs.
4. **Task accuracy**: run `onnx_runner diarize` / `tags` with `--precision int8` vs `fp32`; this, not the agreement
   numbers of `quantize_onnx`, decides whether int8 is acceptable.

## Open decisions that only phone measurements can settle
* hop 1 s vs 1.5 s (hop 1.5 s cuts always-on compute by a third; check DER),
* whether to duty-cycle the always-on graph itself (e.g. a cheap energy gate in front) when the room is silent,
* int8 vs fp16 for the speaker graph if its embedding agreement is poor.
