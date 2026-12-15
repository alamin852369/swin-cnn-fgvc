# datasets/

Storage for the benchmark data. Nothing here is tracked by git except this file.

`train.py`, `evaluate.py` and `visualize.py` download each dataset from the Hugging Face Hub the
first time it is used and keep it here (`--data-dir` points elsewhere):

```
datasets/
├── hub/             Hugging Face dataset cache (Arrow files, one folder per repository)
└── feature_cache/   backbone feature maps written by train.py --cache-features
```

| `--dataset` | Benchmark | Hub repository | Classes | Train | Val | Test |
|---|---|---|---:|---:|---:|---:|
| `cub` | CUB-200-2011 | `bentrevett/caltech-ucsd-birds-200-2011` | 200 | 5,994 | – | 5,794 |
| `nabirds` | NABirds | `zguo0525/nabirds-dataset` | 555 | 23,929 | – | 24,633 |
| `dogs` | Stanford Dogs | `RMASD/stanford-dogs` | 120 | 12,000 | – | 8,580 |
| `flowers` | Oxford Flowers-102 | `dpdl-benchmark/oxford_flowers102` | 102 | 1,020 | 1,020 | 6,149 |
| `cars` | Stanford Cars | `tanganke/stanford_cars` | 196 | 8,144 | – | 8,041 |
| `aircraft` | FGVC-Aircraft (variant) | `dpdl-benchmark/fgvc_aircraft` | 100 | 3,334 | 3,333 | 3,333 |

All splits are the official ones. Where a benchmark has no validation split, `train.py` holds out
a stratified 10% of the training split for model selection (`--val-fraction`).

To fetch a dataset ahead of time:

```bash
python -c "import datasets; datasets.load_dataset('bentrevett/caltech-ucsd-birds-200-2011', cache_dir='datasets/hub')"
```

This folder has no `__init__.py` on purpose: it is a data folder, not a Python package, so it
never hides the Hugging Face `datasets` library.
