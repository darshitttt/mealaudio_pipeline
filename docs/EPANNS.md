> Historical notes from before the refactor; module paths updated. The end-to-end workflow is in the top-level README.md.

# E-PANNs (pruned Cnn14) as the tag model: export, int8 comparison, series for the episode classifier

Same workflow as for the EfficientAT tags-only model, with one structural difference: the E-PANNs graph takes the **raw waveform**
(32 kHz, mono, [-1, 1]) and contains the log-mel front end (conv STFT, mel matrix, log) - so there is no separate mel step.
Output: probabilities of YOUR taxonomy (K classes) = the matching rows of the pretrained 527-way AudioSet layer (zero-shot),
or a head fine-tuned on your data (`train_head.py`).

## Loading your model
`--impl repo --repo_dir <E-PANNs checkout> --model_import "<module>:<Class>"` imports your own class (constructor kwargs default to the PANNs
ones; override with `--ctor_json '{...}'`), or `--impl builtin` uses the reference in `model.py` written from the module tree you printed.
`--ckpt` is the .pth file (`--ckpt_key` if the state dict sits under a key other than "model"). **Check that "missing keys" and "unexpected keys"
printed at load time are both empty.** The wrapper expects the model to return a dict with `clipwise_output` (B,527) and `embedding` (B,2048);
if your class returns something else, adapt `EpannsTags.forward` in `export_onnx.py` (and `train_head.py`).

## Commands (run from the project root)
```bash
python scripts/epanns_smoke_test.py                        # optional: synthetic end-to-end check, random weights

# 1) export fp32 (dynamic batch = faster offline evaluation / series extraction; export a separate static graph for the phone)
python -m mealaudio.epanns.export_onnx --ckpt E-PANNs.pth --impl repo --repo_dir /path/to/E-PANNs --model_import "models:Cnn14_pruned" \
    --classes configs/classes/meal22.txt --out_dir exports/tags_epanns --dynamic_batch

# 2) int8 (STFT / mel / log and the last layer stay fp32); calibrate on audio that looks like deployment
python -m mealaudio.epanns.quantize_onnx --export_dir exports/tags_epanns --calib_list data/tags_v2/noise_files.txt \
    --sessions data/speaker/dipco/sessions.csv --n_calib 200

# 3) fp32 vs int8: per-class AP and mAP on the eval manifest; thresholds are calibrated on VAL only and written to deploy_config.json
python -m mealaudio.export.eval_onnx --export_dir exports/tags_epanns --precision both --manifest data/tags_v2/eval.jsonl
python -m mealaudio.export.eval_onnx --export_dir exports/tags_epanns --precision fp32 --manifest data/tags_v2/val.jsonl --calibrate

# 4) optional: fine-tune the head on the frozen embedding, then re-export with it (needs torchaudio)
python -m mealaudio.epanns.train_head --ckpt E-PANNs.pth --impl repo --repo_dir ... --model_import ... --classes configs/classes/meal22.txt \
    --manifest_dir data/tags_v2 --out_dir runs/epanns_head --epochs 10
python -m mealaudio.epanns.export_onnx ... --head_ckpt runs/epanns_head/head.pt --out_dir exports/tags_epanns_ft --dynamic_batch

# 5) per-second series for the episode classifier (same labels.csv as before; resumable), then train it unchanged
python -m mealaudio.episode.extract_series --labels data/episodes/labels.csv --export_dir exports/tags_epanns --precision fp32 \
    --out_dir data/episodes/series_epanns --workers 4
python -m mealaudio.episode.train_episode --labels data/episodes/labels.csv --series_dir data/episodes/series_epanns \
    --export_dir exports/tags_epanns --out_dir runs/episode_epanns --features_file features.txt
```
Compare against the EfficientAT pipeline on the same manifests and the same labels.csv (per-class AP of the meal classes; within-group AUC of the episode classifier).

## Things to know
* **Compute:** the pruned Cnn14 is about 24 M parameters and about 4 GMAC per 3 s window (of which about 0.3 GMAC is the conv-based STFT), roughly 20x the
  EfficientAT tags-only graph (178 MMAC). At a 1 s hop that is 4 GMAC per second of audio: measure latency and battery on the phone, and consider a 2 s hop or a shorter window.
* **int8:** the in-graph front end must stay fp32 (the script enforces it). The smoke test uses random weights, so its fp32-vs-int8 agreement means nothing; judge by `eval_onnx --precision both`.
* **Thresholds:** `deploy_config.json` starts with 0.5 for every class until `--calibrate` is run (key name `tag_thresholds_calibrated_on_2s_windows` kept for compatibility with the app and the episode classifier).
  `train_episode` reads the class list, hop and thresholds from this file, so re-run `extract_series` and `train_episode` whenever the graph or thresholds change.
* **Android:** the app's tags-only path builds a mel input; this graph wants the waveform window (`deploy_config.mode == "tags_wave"`, input name `wave`, shape [1, 96000]) and needs no Kotlin mel front end.
  `JointModelProcessor` needs a small change for that (not included).
