# mealaudio — on-device meal detection from audio

## What this project does
mealaudio detects **when a person is eating**, using only the sound picked up by a smartphone lying nearby. It is meant for
eating-behaviour research and health apps: instead of asking people to log their meals, the phone records ambient audio in the
background and reports meal episodes with a start and end time. Everything runs **on the phone**, with no audio uploaded.

Telling a meal apart from everything else happening in a home is hard. Dishes clatter while the dishwasher is unloaded, people
talk without eating, the TV runs during dinner, cooking sounds a lot like eating. So the project does not try to recognise "a meal"
from a single snippet of sound. It works in two steps:

1. **What can be heard right now?** A compact audio tagger looks at 3 seconds of sound every second and gives the probability
   of 22 everyday sound classes: eating sounds (cutlery, dishes, chewing, pouring, glass), context (speech, music, TV, silence)
   and typical confusers (doors, cupboards, footsteps, typing, tap water, frying...). The tagger reuses a small network
   pretrained on AudioSet (EfficientAT MobileNetV3, `mn10` / `mn20`) with a new head trained on the project's classes; a larger
   model (E-PANNs) is kept as a comparison. It is exported to ONNX and quantised to int8 so it can run continuously on a phone.
2. **Is this a meal?** An episode classifier looks at the last 3 minutes of tag probabilities: how often cutlery is heard, how
   many separate dish or door events there are, how much speech... A small logistic regression turns these summaries into a
   meal probability, and a state machine turns that stream of decisions into meal **start** and **end** events. The whole model
   is a few numbers in a JSON file that the app evaluates directly.

The repository contains everything needed to get from raw recordings to the files the Android app loads:
building training data, training and evaluating the tagger, exporting and quantising it, extracting tag series from labelled
recordings, training and validating the episode classifier honestly (cross-validation grouped by household / recording day),
and comparing tag models and classifier types. An earlier research track on speaker diarization (who is talking at the table)
on the same backbone is kept in `mealaudio/speaker/`.

## How it works

Two stages, both designed to run on a phone:

```
audio 32 kHz ── 3 s window every 1 s ──► TAG MODEL ──► 22 tag probabilities per second (cutlery, chewing, speech, door ...)
                                         (EfficientAT mn10/mn20 + trained head, or E-PANNs)
per-second series ── last 3 min every 1 min ──► EPISODE MODEL ──► meal / no meal ──► state machine ──► meal start / end
                                                (summary features + logistic regression)
```

The tag model is exported to ONNX (fp32 + int8) and runs on the phone. The episode model is a small JSON file
(`meal_model.json`) that the app evaluates itself (`mealaudio/episode/stream.py` is the reference implementation).

## Setup
```bash
conda activate meal                  # or: pip install -r requirements.txt
python scripts/episode_smoke_test.py          # ~1 min, torch-free: series -> episode classifier -> streaming
python scripts/tags_pipeline_smoke_test.py    # ~3 min: tags-only export/int8/eval/series through the pipeline runner
python scripts/epanns_smoke_test.py           # ~4 min: E-PANNs export/int8/eval/series/head
python scripts/compare_models_smoke_test.py   # ~2 min: episode model comparison
```
Run everything from the project root. EfficientAT weights are downloaded once to `$EFFICIENTAT_CACHE` (default `~/.cache/efficientat`).

## The pipeline
One YAML file per tag model describes the whole chain; one command runs it.

```bash
python -m mealaudio steps                                              # what the steps are
python -m mealaudio status --config configs/pipelines/mn10.yaml        # which outputs exist
python -m mealaudio run    --config configs/pipelines/mn10.yaml all    # run every step that is not done yet
python -m mealaudio run    --config configs/pipelines/mn10.yaml series train_episode --force
python -m mealaudio run    --config configs/pipelines/epanns.yaml all --dry_run       # print the commands only
python -m mealaudio run    --config configs/pipelines/mn10.yaml train_episode --set episode.train.k=8 episode.train.out_dir=runs/pipeline/mn10/k8
```

| step | what it does (module) | output |
|---|---|---|
| `manifests` | AudioSet + your strong-label tsv (+ FSD50K / ESC-50) → clip manifests (`tags.prepare_manifests`, `tags.add_datasets`). Runs only if dataset dirs are configured. | `data/tags_v2/{train,val,eval}.jsonl` |
| `train_tags` | train the tag head on the frozen backbone, thresholds tuned on val (`tags.train`); E-PANNs: optional head (`epanns.train_head`). GPU. | `runs/tags_*/best.pt` |
| `export` | tags-only ONNX + mel constants + `deploy_config.json` (`export.export_onnx --tags_only` / `epanns.export_onnx`) | `exports/tags_*/` |
| `quantize` | static int8, calibrated on real audio (`export.quantize_onnx --tags_only` / `epanns.quantize_onnx`) | `tags_int8.onnx` |
| `calibrate` | E-PANNs only: per-class thresholds on the VAL manifest (`export.eval_onnx --calibrate`) | thresholds in `deploy_config.json` |
| `eval_tags` | per-class AP / mAP on the eval manifest, fp32 vs int8, phone-style windows (`export.eval_onnx`) | `exports/tags_*/eval_tags.json` |
| `bench` | CPU latency of the graphs on this machine (`export.bench_onnx`); not part of `all` | console |
| `series` | every labelled recording → per-second tag probabilities with the exported graph (`episode.extract_series`, resumable) | `data/episodes/series_*/` |
| `train_episode` | grouped CV, feature selection, post-processing search, final model (`episode.train_episode`) | `runs/pipeline/<name>/episode/meal_model.json` |
| `compare` | logreg / boosting / extra-trees / 1D-CNN, leave-one-group-out, within-group AUC (`episode.compare_models`) | `runs/pipeline/<name>/episode_cmp/` |
| `level_baseline` | loudness-only baseline the tag-based models must beat (`episode.level_baseline`) | `runs/level_baseline/` |

A step is skipped when its output exists (`--force` redoes it). Every step prints the plain `python -m ...` command it
runs and appends to `logs/<name>/<step>.log`, so any step can be re-run by hand with other flags.

**Consistency checks built in:** the series folder records the sha256 of the graph that produced it; `extract_series`
refuses to add series of a different graph to an existing folder, and `train_episode` / `compare_models` refuse series
with a different class list and warn when the export was replaced after the series were extracted.
**If you change the tag model or a threshold, use a new export dir and series dir and re-run `series` + `train_episode`.**

## Comparing tag models (mn10 vs mn20 vs E-PANNs)
`configs/pipelines/{mn10,mn20,epanns}.yaml` use the same classes, eval manifest (`data/tags_v2/eval.jsonl`), labels file
and episode settings, so after `run ... all` for each of them the numbers are directly comparable:

* tag level: `exports/tags_*/eval_tags.json` (same protocol for mel-input and waveform-input graphs)
* episode level: `runs/pipeline/*/episode/report.json` and `runs/pipeline/*/episode_cmp/results.json` (within-group AUC)
* phone cost: `python -m mealaudio run --config ... bench` (MACs are printed by the export step)

E-PANNs: waveform input with the mel front end inside the graph (`deploy_config.mode == "tags_wave"`), ~24 M params and
~4 GMAC per window (~20x mn10). `export.dynamic_batch: true` speeds up offline evaluation; export a static graph for the phone.

## Episode classifier settings
`episode.train` in the pipeline config (all are `train_episode` flags):

* `features_file`: force a feature list (`kind::class` per line, kinds `frac|mean|events`), e.g.
  `configs/episode/features_mealonly8.txt` (the set of `runs/episodes_meal`), `features_mean10.txt`, `features_mean7.txt`.
  `null` = select `k` features inside every CV fold.
* `post_grid` / `post_select`: how the streaming post-processing is tuned. Defaults `compact` / `fe_cap` are the latest
  version (at most `max_false_per_hour` false episodes per hour of no-meal audio, then best balanced accuracy);
  `wide` / `bacc` reproduce the earlier `episode_v2` search.
* `drop_single_class_groups`: train only on groups that contain both classes.

`labels/*.csv` (`audio_path,label,start_s,end_s,group,subtype`): `group` must separate recording days / households,
otherwise the cross-validation is far too optimistic. Details: `docs/EPISODE.md`, `docs/EPISODE_COMPARISON.md`.
The label files point at private recordings and are **not in the repository**; `labels/examples/labels_example.csv` shows the
format. The pipeline configs expect `labels/all_all_labels.csv` (change `episode.labels` to use your own file). Label sets used so far:

| labels file | rows | content |
|---|---|---|
| `labels.csv` | 73 | CHiME-6 arrays + own meal and cooking recordings |
| `labels_matched.csv` | 66 | CHiME-6 dining array only: kitchen phase vs dining phase (device-matched) |
| `all_labels.csv` | 106 | matched + 40 NOTSOFAR no-meal meetings |
| `all_all_labels.csv` | 114 | all of the above + remaining CHiME-6 rows — pipeline default |

## Layout
```
mealaudio/
  pipeline.py, __main__.py   the runner (python -m mealaudio ...)
  common/        audio I/O + augmentation (torch), audio_np (numpy, phone path), frozen EfficientAT backbone, io, labels, config
  tags/          taxonomy, manifests, dataset, tag head (mean/max mixed pooling), train, evaluate, speech gate
  export/        tags-only / joint ONNX export, int8, NumPy mel front end (spec for the app), runtime (TagGraph), eval, bench
  epanns/        E-PANNs model, export, int8, optional head training
  episode/       series extraction, features, episode classifier, streaming reference, model comparison, level baseline
  speaker/       speaker embedding branch, overlap detector, diarization (DER) — earlier track, see docs/SPEAKER_DIARIZATION.md
  third_party/   vendored EfficientAT (MIT)
configs/         classes/, tags/ (training), pipelines/ (end to end), episode/ (feature lists), speaker/
labels/          episode label files (private, not versioned) + examples/
scripts/         smoke tests
docs/            ANDROID.md, TAGS_ONLY.md, EPISODE*.md, EPANNS.md, SPEAKER_DIARIZATION.md (notes from before the refactor)
android/         app sources for the tags-only mode (reference copy)
notebooks/       label building (chimeExtractor), scratch analysis, E-PANNs export experiments
data/ runs/ exports/ models/ logs/      artifacts, not in git (.gitignore)
```

## Artifacts (where the existing results live)
| what | path | made from |
|---|---|---|
| mn10 tag model (current) | `runs/tags_mn10_v2.1/best.pt` | `configs/tags/mn10.yaml`, `data/tags_v2` |
| mn20 tag model | `runs/tags_mn20/best.pt` | `configs/tags/mn20.yaml` |
| E-PANNs checkpoint | `models/epanns.pt` | pretrained (zero-shot AudioSet rows) |
| exports | `exports/tags_mn10`, `exports/tags_mn20`, `exports/tags_epanns` | the three models above |
| series | `data/episodes/series_mn10`, `series_mn20`, `series_epanns` | fp32 graphs of the matching export |
| earlier 55-class joint export (tags + speaker + overlap) | `exports/joint_mn10_55cls` | `runs/tags_mn10`, `runs/speaker_mn10`, `runs/overlap_mn10` |
| earlier episode runs | `runs/episode*`, `runs/episodes*`, `runs/*cmp*`, `runs/cmp_eat` | various labels files, see table above |

## Changes compared with the previous code
* `export_tOnly/` is now `mealaudio/export/` (old `export/` and the `tags_only_update/` copy removed; the Kotlin files are in `android/`).
* `episode_v2/` was an older partial copy of `episode/`; merged. Its post-processing search is `--post_grid wide --post_select bacc`.
* E-PANNs series extraction and ONNX evaluation are no longer separate scripts: `episode.extract_series` and `export.eval_onnx`
  handle both graph kinds (`export/runtime.py: TagGraph`).
* Shared helpers in `common/` (`io`, `labels`, `audio_np`); every module's `main()` accepts an argument list.
* `compare_models --classes_file` also accepts `kind::class` feature files.
* Series indexes resolve `.npy` files inside the series folder, so series folders can be moved.
* `export_onnx --tags_only` records `backbone` and `tag_checkpoint` in `deploy_config.json` (extra keys; the app ignores them).

## License
MIT, see `LICENSE`. `mealaudio/third_party/efficientat` is vendored from
[EfficientAT](https://github.com/fschmid56/EfficientAT) (MIT, see its `LICENSE`). Pretrained weights (EfficientAT, E-PANNs)
and datasets (AudioSet, FSD50K, ESC-50, CHiME-6, DiPCo, NOTSOFAR-1, VoxCeleb) are not part of this repository and come
with their own licenses and terms of use.
