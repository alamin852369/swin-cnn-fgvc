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
| `cub` | [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) | [`bentrevett/caltech-ucsd-birds-200-2011`](https://huggingface.co/datasets/bentrevett/caltech-ucsd-birds-200-2011) | 200 | 5,994 | – | 5,794 |
| `nabirds` | [NABirds](https://dl.allaboutbirds.org/nabirds) | [`zguo0525/nabirds-dataset`](https://huggingface.co/datasets/zguo0525/nabirds-dataset) | 555 | 23,929 | – | 24,633 |
| `dogs` | [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) | [`RMASD/stanford-dogs`](https://huggingface.co/datasets/RMASD/stanford-dogs) | 120 | 12,000 | – | 8,580 |
| `flowers` | [Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) | [`dpdl-benchmark/oxford_flowers102`](https://huggingface.co/datasets/dpdl-benchmark/oxford_flowers102) | 102 | 1,020 | 1,020 | 6,149 |
| `cars` | Stanford Cars | [`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars) | 196 | 8,144 | – | 8,041 |
| `aircraft` | [FGVC-Aircraft (variant)](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) | [`dpdl-benchmark/fgvc_aircraft`](https://huggingface.co/datasets/dpdl-benchmark/fgvc_aircraft) | 100 | 3,334 | 3,333 | 3,333 |

Sources: CUB-200-2011 (Wah et al., 2011), NABirds (Van Horn et al., 2015), Stanford Dogs (Khosla et al., 2011),
Oxford Flowers-102 (Nilsback and Zisserman, 2008), Stanford Cars (Krause et al., 2013; its original page is no
longer online) and FGVC-Aircraft (Maji et al., 2013). Benchmark names link to the official pages, repositories to
the Hugging Face copies the code downloads.

All splits are the official ones. Where a benchmark has no validation split, `train.py` holds out
a stratified 10% of the training split for model selection (`--val-fraction`).

To fetch a dataset ahead of time:

```bash
python -c "import datasets; datasets.load_dataset('bentrevett/caltech-ucsd-birds-200-2011', cache_dir='datasets/hub')"
```

This folder has no `__init__.py` on purpose: it is a data folder, not a Python package, so it
never hides the Hugging Face `datasets` library.
