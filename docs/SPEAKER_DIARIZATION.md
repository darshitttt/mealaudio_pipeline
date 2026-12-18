> Historical notes from before the refactor; module paths updated. The end-to-end workflow is in the top-level README.md.

# mealaudio — on-device eating-scene audio: tag head + speaker/diarization head

One **frozen EfficientAT MobileNetV3** (`mn*_as`, AudioSet-pretrained) is shared by two small trainable heads:

```
audio 32 kHz ─ log-mel (128) ─ MobileNetV3 (frozen) ─┬─ final map ──► TagHead  (your ~30 classes incl. Speech)
                                                    └─ stride-4/8 maps + log-mel ─► SpeakerBranch ─► 192-d embedding
                                                                                      (only when Speech is on)
embeddings of 1.5 s windows ──► clustering (agglomerative, or online) ──► diarization
```
* **TagHead** (1.2 M params at `hidden=1280`): 1x1 convs, warm-started *exactly* from the pretrained 527-class head rows of
  your taxonomy (verified numerically), then fine-tuned. Gives clip tags and coarse frame tags (~0.32 s).
* **SpeakerBranch** (2.9 M params): log-mel stem + two projected backbone feature maps -> 3 SE-residual TDNN blocks ->
  attentive statistics pooling -> AAM-softmax. Trained on VoxCeleb1 + DiPCo + NOTSOFAR1 single-channel audio.
* No distillation; backbone never changes, so the two heads add ~4 M params on top of a 3 M backbone.

## Setup
```bash
pip install -r requirements.txt        # EfficientAT code is vendored (MIT) in mealaudio/third_party
python scripts/smoke_test.py           # synthetic end-to-end run (downloads the pretrained mn10_as weights once)
```
Run everything from the project root with `python -m ...`.

## 1. Tag head
```bash
# edit configs/classes/meal22.txt (MID | index | exact display name, optional "| group"); Speech must stay in
python -m mealaudio.tags.prepare_manifests --classes configs/classes/meal22.txt --out data/tags \
    --audioset_dir /data/audioset --meal_dir /data/meal_strong [--meal_audio_root /data/meal_audio]
python -m mealaudio.tags.train --config configs/tags/mn10.yaml
python -m mealaudio.tags.evaluate --ckpt runs/tags_mn10/best.pt --manifest data/tags/eval.jsonl --window_s 2 --hop_s 1
```
Outputs: `best.pt` (head + class list + per-class thresholds tuned on the *val* split), `metrics.json`
(val/eval, full 10 s clip and the deployment-style sliding 2 s windows), `thresholds.json`.

Assumptions you should check (all in `tags/prepare_manifests.py`):
* AudioSet csv: `YTID, start_seconds, end_seconds, positive_labels` (indices *or* MIDs both work); audio files found by YTID in
  `<audioset_dir>/audio` (stem may be `YTID`, `YTID_start`, `Y<YTID>`...). Files are assumed to be already-cropped 10 s clips
  (`--use_segment_offsets` otherwise). Clips with no taxonomy class are kept as negatives (`--neg_ratio`).
* Meal tsv: columns `path, label_machine, label_display`. If it *also* has `onset/offset` (or start/end...) columns, real
  strong labels are used (event-aware cropping, frame loss, window-overlap labels); otherwise each file is clip-level.
* Val split = 5 % of train, hashed by clip; **thresholds are tuned on val only, never on eval.**

## 2. Speaker branch + diarization
```bash
python -m mealaudio.speaker.prepare_voxceleb --root /data/VoxCeleb1 --out data/speaker/voxceleb1_dev.csv
python -m mealaudio.speaker.prepare_dipco    --root /data/DiPCo --out data/speaker/dipco --device U01 --channel CH1 \
        [--splits train eval | --splits dev eval --split_rename dev=train]
python -m mealaudio.speaker.prepare_notsofar --root /data/NOTSOFAR/dev  --split dev  --out data/speaker/notsofar
python -m mealaudio.speaker.prepare_notsofar --root /data/NOTSOFAR/eval --split eval --out data/speaker/notsofar --append

# hold out a few groups (ids are in sessions.csv, column group_id) in configs/speaker/speaker.yaml -> holdout_groups, then:
python -m mealaudio.speaker.train --config configs/speaker/speaker.yaml
python -m mealaudio.speaker.diarize --spk_ckpt runs/speaker_mn10/last.pt --tag_ckpt runs/tags_mn10/best.pt \
    --sessions data/speaker/dipco/sessions.csv data/speaker/notsofar/sessions.csv \
    --tune_groups <held-out group ids> --eval_split eval --vad oracle      # embeddings + clustering only
    # ... then --vad tag  (Speech tag head as the gate = the real pipeline)  and --method online
```
Only single-channel streams are used (one far-field device/channel per recording). Multi-channel audio is deliberately ignored.
`--vad oracle` isolates embedding/clustering quality; `--vad tag` measures the whole chain. Reported: DER (collar 0.25 s),
DER ignoring overlapped speech, and DER with oracle speaker count (shows how much error is just the clustering threshold).

**The converters for NOTSOFAR1 / DiPCo are the part most likely to need a tweak** (I wrote them from the documented formats, not
from your files). `prepare_notsofar` prints the meeting folder tree if its `--audio_glob` matches nothing; transcript keys are tried
tolerantly (`speaker_id|speaker`, `start_time|begin_time|start`, `end_time|end`). Everything downstream only needs
`sessions.csv` + RTTM, so adapting a converter is all that is ever needed.

## Things to know before trusting numbers
1. **Sample rate.** EfficientAT expects 32 kHz mel features. VoxCeleb/DiPCo/NOTSOFAR are 16 kHz, so the speaker branch sees
   16 kHz speech upsampled to 32 kHz; real phone audio will be full-band. `bandlimit_16k_prob` augmentation exposes the branch
   to both. On device, either record at 16 kHz and upsample for both heads, or apply the same 32->16->32 kHz band-limit for the
   speaker branch input. Check this on your own phone recordings early.
2. **Speaker information in a frozen tagger is limited.** The branch taps early/mid feature maps and the raw log-mel for that
   reason, but if DER with `--vad oracle` is poor, the first thing to try is unfreezing / a larger `c`, or a standalone speaker
   model gated by the Speech tag.
3. **Few speakers in DiPCo/NOTSOFAR** (tens each): they adapt the branch to far-field, noisy, overlapping speech; VoxCeleb
   supplies speaker diversity. Speaker classes are `<group>::<speaker>` so identities across sessions are never merged.
4. **Eating-specific noise.** `data/tags/noise_files.txt` (non-speech clips carrying your meal/domestic classes) is mixed into
   speaker training as background; add your own recorded restaurant/kitchen noise to it for better robustness.
5. Overlapped speech is single-labelled by the clustering stage (counted as miss in DER). EEND-style overlap handling is future work.

## Mobile-friendliness already built in
Only conv/BN/ReLU/Hardswish/sigmoid/softmax/mean/std ops; fixed-size windows (1.5-2 s); the Speech tag gates the speaker branch;
the speaker branch only needs backbone layers up to index 6, the tag head the full network -> one pass serves both.
Export (ONNX / LiteRT / ExecuTorch), int8 QAT and on-device benchmarking come after the heads are trained.

## Layout
```
configs/                 tags.yaml, speaker.yaml, classes_example.txt
mealaudio/common/        audio I/O + augmentation, frozen backbone wrapper (taps), config utils
mealaudio/tags/          ontology, manifests, dataset, TagHead, train, evaluate
mealaudio/speaker/       dataset converters, datasets, SpeakerBranch + AAM, train, diarize (joint runner, clustering, DER)
mealaudio/third_party/   vendored EfficientAT MobileNetV3 (MIT, see LICENSE)
scripts/smoke_test.py    synthetic end-to-end check
```
