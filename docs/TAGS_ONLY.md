> Historical notes from before the refactor; module paths updated. The end-to-end workflow is in the top-level README.md.

# Tags-only deployment (no speaker / overlap graphs)

```bash
python -m mealaudio.export.export_onnx   --tag_ckpt runs/tags_mn10/best.pt --out_dir exports/tags_mn10 --tags_only
python -m mealaudio.export.quantize_onnx --out_dir exports/tags_mn10 --tags_only --tag_ckpt runs/tags_mn10/best.pt \
     --calib_list data/tags/noise_files.txt --sessions data/speaker/dipco/sessions.csv --n_calib 300
for p in fp32 int8; do python -m mealaudio.export.onnx_runner tags --export_dir exports/tags_mn10 --precision $p \
     --manifest data/tags/eval.jsonl --window_s 3.0 --hop_s 1.5; done
python -m mealaudio.export.bench_onnx --export_dir exports/tags_mn10
```
Assets for the app (src/main/assets/): `tags_int8.onnx` (or `tags_fp32.onnx` renamed to `tags_int8.onnx`), `deploy_config.json`,
`mel_basis.bin`, `window.bin`. Do NOT put `always_on_*` / `speaker_*` there: `JointModelProcessor` picks tags-only mode when
`tags_int8.onnx` is present. `AudioProcessingService` needs one edit (already in the file here): only add to the diarization
accumulator when the window has an embedding or overlap output.
