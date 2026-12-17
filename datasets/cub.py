"""CUB-200-2011 with the official train/test split (5,994 / 5,794 images, 200 classes).

The images come from one of two sources, with the same split and the same 200 class names:

* Kaggle or the official archive: a folder CUB_200_2011 under root, holding images/, images.txt,
  image_class_labels.txt, train_test_split.txt and classes.txt.
* Hugging Face, bentrevett/caltech-ucsd-birds-200-2011, used when root holds no CUB_200_2011 folder.
  root is then a Hugging Face cache folder: a copy cached there by `datasets.load_dataset(...,
  cache_dir=root)` is read as it is; otherwise the parquet files are downloaded into root and
  converted once to an Arrow file next to them.

    python train.py --dataset cub --data-root /path/to/folder_with_CUB_200_2011
    python train.py --dataset cub --data-root /path/to/huggingface_cache

The Hugging Face files are read with pyarrow, because inside this repository the name of this
package hides the Hugging Face `datasets` library. They are memory-mapped and opened in each
data-loader worker, so the images are neither copied into every worker nor held in memory.
"""

import glob
import io
import json
import os

from datasets.common import ImageListDataset, read_split_files

HUB_REPO = "bentrevett/caltech-ucsd-birds-200-2011"
HUB_CACHE_NAME = "bentrevett___caltech-ucsd-birds-200-2011"   # folder name used by the `datasets` library
SPLITS = {True: "train", False: "test"}


class CUB(ImageListDataset):
    def __init__(self, root, train=True, img_size=510, crop_size=384):
        base = os.path.join(root, "CUB_200_2011")
        if os.path.isdir(base):
            samples, class_names = read_split_files(base, "images", train)
        else:
            samples = HubSplit(hub_files(root, SPLITS[train]))
            class_names = samples.class_names
        super().__init__(samples, class_names, train, img_size, crop_size)


class HubSplit:
    """One split of the Hugging Face copy as a sequence of (image file object, label) pairs, the form
    ImageListDataset reads. Labels count from 0 in the order of the class names."""

    def __init__(self, files):
        self.files = list(files)
        tables = [read_arrow(f) for f in self.files]
        self.lengths = [t.num_rows for t in tables]
        self.class_names = label_names(tables[0].schema, self.files[0])
        self._tables = None          # opened on first use in each process

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        if self._tables is None:
            self._tables = [read_arrow(f) for f in self.files]
        for table, n in zip(self._tables, self.lengths):
            if idx < n:
                image = table.column("image")[idx].as_py()
                return io.BytesIO(image["bytes"]), int(table.column("label")[idx].as_py())
            idx -= n

    def __getstate__(self):
        # data-loader workers receive the file names, not the tables
        return {**self.__dict__, "_tables": None}


def read_arrow(path):
    import pyarrow as pa

    return pa.ipc.open_stream(pa.memory_map(path)).read_all()


def label_names(schema, path):
    """The 200 class names, from the dataset features stored with the files."""
    meta = (schema.metadata or {}).get(b"huggingface")
    if meta:
        return json.loads(meta)["info"]["features"]["label"]["names"]
    with open(os.path.join(os.path.dirname(path), "dataset_info.json"), encoding="utf-8") as f:
        return json.load(f)["features"]["label"]["names"]


def hub_files(root, split):
    """Arrow files of one split, in shard order: the `datasets` cache in root if there is one,
    otherwise the parquet files from the Hub, converted once."""
    folders = {}
    for f in glob.glob(os.path.join(root, HUB_CACHE_NAME, "*", "*", "*", f"*-{split}-*.arrow")):
        folders.setdefault(os.path.dirname(f), []).append(f)
    if folders:
        newest = max(folders, key=os.path.getmtime)
        return sorted(folders[newest])

    converted = os.path.join(root, "cub_200_2011_arrow", f"{split}.arrow")
    if not os.path.exists(converted):
        convert(download(root, split), converted)
    return [converted]


def download(root, split):
    from huggingface_hub import snapshot_download

    folder = snapshot_download(HUB_REPO, repo_type="dataset", cache_dir=root,
                               allow_patterns=[f"data/{split}-*.parquet"])
    files = sorted(glob.glob(os.path.join(folder, "data", f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no {split} files of {HUB_REPO} in {folder}")
    return files


def convert(parquet_files, path):
    """Write the parquet shards, in order, to one Arrow stream file that can be memory-mapped."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(os.path.dirname(path), exist_ok=True)
    schema = pq.ParquetFile(parquet_files[0]).schema_arrow
    partial = path + ".partial"
    with pa.OSFile(partial, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
        for f in parquet_files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=256):
                writer.write_batch(batch)
    os.replace(partial, path)
