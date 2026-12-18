> Historical notes from before the refactor; module paths updated. The end-to-end workflow is in the top-level README.md.

# Episode classifier v2: richer features and model types, honest comparison

`compare_models.py` answers "does a richer representation or a more complex classifier help?" with leave-one-group-out validation and
the numbers that matter with few groups: the AUC INSIDE each held-out group that has both classes (mean and minimum), recall / specificity
on single-class groups, and the streaming false-episode rate. Pooled AUC is printed too but is inflated by single-class groups.

```bash
python -m mealaudio.episode.compare_models --labels data/episodes/labels.csv --series_dir data/episodes/series --export_dir exports/tags_mn10 \
    --out_dir runs/episode_cmp --classes_file classes10.txt --models logreg,gbt,rf,cnn1d
python -m mealaudio.episode.compare_models ... --single_class_groups drop      # never train on single-class groups: do they teach shortcuts?
python scripts/compare_models_smoke_test.py                                          # synthetic check of the harness (needs scripts/episode_smoke_test.py)
```
`classes10.txt`: 7-10 class names, one per line (for example Chewing, Cutlery, Chink/clink, Dishes, Glass, Pour, Speech, Walk, Door, Cupboard).

Representations: `ext` = 8 summaries per class (mean, median, p90, std, max, share above threshold, events per minute, longest run) for
logreg / gbt / extra-trees; `raw` = the per-class probability series pooled to 36 steps of 5 s for the 1D-CNN (channel dropout, noise and time shift against shortcuts).
Outputs: `results.json` (all configs), `oof_<best>.csv`, and the winner fitted on all windows (`final_<best>.pkl` / `.pt`).

How to read it: choose by mean and minimum within-group AUC, not pooled AUC. If every model stays near 0.5-0.65 within groups, the limit is the data
(too few groups with both classes in the same conditions), not the classifier. A winner that is only 0.02-0.03 better than logreg is noise with this few groups.
The grids are small on purpose; the final ranking still carries some selection optimism.
Android export of a non-logistic winner (tree ensemble, or a tiny ONNX CNN) is deliberately not part of this step: decide on the numbers first.

## Other tag backbones (mn20_as, E-PANNs): same pipeline, one series folder each
```bash
python -m mealaudio.export.export_onnx --tags_only --tag_ckpt runs/tags_mn20/best.pt --out_dir exports/tags_mn20        # prints MACs: expect roughly 4x mn10
python -m mealaudio.export.onnx_runner tags --export_dir exports/tags_mn20 --precision fp32 --manifest data/tags_v2/eval.jsonl --window_s 3.0 --hop_s 1.5
python -m mealaudio.export.bench_onnx --export_dir exports/tags_mn20
python -m mealaudio.episode.extract_series --labels data/episodes/labels.csv --export_dir exports/tags_mn20 --precision fp32 --out_dir data/episodes/series_mn20
python -m mealaudio.episode.compare_models --labels data/episodes/labels.csv --series_dir data/episodes/series_mn20 --export_dir exports/tags_mn20 --out_dir runs/episode_cmp_mn20 --classes_file classes10.txt
```
Compare the three backbones (mn10, mn20, E-PANNs) on the SAME labels and the same classes file: tag AP of the meal classes, within-group episode AUC, and phone cost (MACs, latency).

## Checks added after the first device-matched run
* `python -m mealaudio.episode.level_baseline --labels labels_matched.csv --out_dir runs/level_baseline`: loudness-only classifier, AUC inside each group.
  With device-matched labels the no-meal part is the faint kitchen phase heard from the dining room, so a loudness-only model may already separate the
  classes (near vs far). The tag-based models must beat this baseline clearly to claim they hear eating.
* `train_episode.py --drop_single_class_groups`: train the deployable logistic model on groups that contain both classes only (in the comparison, dropping the
  single-class groups helped the logistic regression: mean within-group AUC 0.83 -> 0.88, minimum 0.49 -> 0.73).
