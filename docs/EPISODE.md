> Historical notes from before the refactor; module paths updated. The end-to-end workflow is in the top-level README.md.

# Meal / no-meal episode classifier (on top of the tag model)

Stage 2 of the pipeline: the tag model gives 22 probabilities per second; this stage looks at the last 3 minutes of them and
decides "meal episode" vs "not a meal", then a small state machine turns that into start / end times. Everything is torch-free
except the tag model itself (exported ONNX).

```
audio files + labels.csv --extract_series--> per-second tag probabilities (npy)
   --train_episode--> windows (3 min every 1 min) -> frac/mean/events per class -> grouped CV (+ feature selection)
   --> meal_model.json (10 features, logistic regression, post-processing)  --> app assets/ (MealEpisodeDetector.kt)
```

## 1. Record and label
`labels.csv` (one row per labelled file or part of a file):
```
audio_path,label,start_s,end_s,group,subtype
/data/rec/day1_dinner.wav,meal,,,household1_day1,dinner
/data/rec/day1_unload.wav,no_meal,,,household1_day1,dishwasher
/data/rec/day2_long.wav,meal,600,2400,household1_day2,lunch
/data/rec/day2_long.wav,no_meal,2400,3300,household1_day2,tidying
```
* `label` meal | no_meal. `start_s,end_s` optional (blank = whole file; a file can appear in several rows).
* `group` = what must never be split between training and test (recording day / household / person). Windows of one recording
  are almost identical, so **without a sensible group the cross-validation numbers are far too optimistic**.
* `subtype` is only used in the report (fraction of windows flagged as a meal per subtype - this is where you see the
  dishwasher problem).
* Recordings shorter than the analysis window (3 min) are skipped. Aim for 10+ minutes each.
* Record with the phone and app you will deploy on. Include the hard negatives that fooled the tag model: dishwasher loading and
  unloading, putting vessels away, cooking, setting the table, washing up, TV or music with speech, conversation without eating,
  quiet rooms. And meals in different conditions: alone / with others, with TV, noisy kitchen, restaurant.

## 2. Commands
```bash
python -m mealaudio.episode.extract_series --labels data/episodes/labels.csv --export_dir exports/tags_mn10 \
    --precision fp32 --out_dir data/episodes/series --workers 4
python -m mealaudio.episode.train_episode  --labels data/episodes/labels.csv --series_dir data/episodes/series \
    --export_dir exports/tags_mn10 --out_dir runs/episode --k 10
python scripts/episode_smoke_test.py       # optional: synthetic end-to-end check of the whole chain
```
`exports/tags_mn10` is the tags-only export folder of the model that will be in the app (same precision!). The per-class detection
thresholds are read from its `deploy_config.json` (including the values you tuned by hand). **If you change the tag model or any
threshold, run both commands again**: the features, and so the classifier, change with them.

Useful options: `--win_s 180 --stride_s 60` (analysis window and step), `--folds 5`, `--features_file f.txt` (force a feature
list, one `kind::class` per line, kinds frac|mean|events), `--thresholds_json` (override thresholds), `--allow_same_class`.

## 3. Reading the output
* `report.json` / console: out-of-fold AUC and AP at window level (windows of unseen groups only), the post-processing that was
  chosen, and for streaming use: balanced accuracy, **false episodes per hour of no-meal audio**, share of meal recordings
  detected, coverage, and the fraction of windows flagged ON per subtype.
* Selected features with their standardised coefficients and in how many folds each was chosen. A feature chosen in only 1-2 of
  5 folds is unstable (typical with a few dozen recordings): consider `--features_file` with the stable ones.
* `oof_windows.csv`: out-of-fold probability of every window, to look at the mistakes.
* With few recordings (< ~30 per class) treat the numbers as indicative only.

## 4. App
Copy `runs/episode/meal_model.json` to `src/main/assets/` next to the tag model files. Without it the app keeps its old
tag-timeout logic. With it: the first decision needs a full 3 minute window, meal start and end times are filled in
retroactively (start of the first positive window to end of the last one, ±30 s resolution), and the UI shows a
"Meal episode: ON/off" row. See `INTEGRATION_EPISODE.md`.
