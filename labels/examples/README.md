# Episode label files

The real label files (`labels/*.csv`) point at private recordings and are not part of the repository.
`labels_example.csv` shows the format:

| column | meaning |
|---|---|
| `audio_path` | audio file (wav/flac; mp3/m4a via librosa). The same file may appear in several rows. |
| `label` | `meal` or `no_meal` |
| `start_s`, `end_s` | optional: the labelled part of the file in seconds (blank = whole file) |
| `group` | what must never be split between training and test: recording day / household / session. Cross-validation is grouped by it. |
| `subtype` | optional free text, only used in reports (fraction of windows flagged as meal per subtype) |

Recordings (or labelled ranges) shorter than the analysis window (3 min) are skipped. Put your file at `labels/<name>.csv`
and set `episode.labels` in the pipeline config.
