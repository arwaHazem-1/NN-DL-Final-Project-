"""Data pipeline: read the original image files, remove duplicates, split, preprocess.

Preprocessing is exactly the paper's (Section 2.1):
    1. read the image as grayscale       (cv2.IMREAD_GRAYSCALE)
    2. resize to 64 x 64                  (cv2.resize, bilinear)
    3. scale pixels from [0, 255] to [0, 1]
"""
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import CACHE_DIR, DATA_DIR, DATASETS, RESULTS_DIR, ROOT, SPLIT_SEED, TEST_FRACTION, VAL_FRACTION

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def list_images(name):
    """Return a DataFrame with one row per image file: path, label, class name, origin folder."""
    cfg = DATASETS[name]
    rows = []
    groups = [("train", d) for d in cfg["train_dirs"]]
    if cfg["test_dirs"]:
        groups += [("test", d) for d in cfg["test_dirs"]]
    for origin, sub in groups:
        base = cfg["root"] / sub
        if not base.exists():
            raise FileNotFoundError(f"{base} not found - see README 'Get the data'")
        if cfg.get("filename_label_offset") is not None:
            # AHCD stores labels in filenames such as ..._1.png through ..._28.png.
            offset = cfg["filename_label_offset"]
            files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
            for f in files:
                try:
                    label = int(f.stem.rsplit("_", 1)[-1]) - offset
                except ValueError as exc:
                    raise ValueError(f"Cannot parse AHCD label from filename: {f}") from exc
                if label < 0 or label >= len(cfg["classes"]):
                    raise ValueError(f"Label {label} from {f} is outside the configured class range")
                rows.append({"path": str(f), "label": label,
                             "class": cfg["classes"][label], "origin": origin})
        else:
            for label, cls in enumerate(cfg["classes"]):
                folder = base / cls
                if not folder.exists():
                    raise FileNotFoundError(f"{folder} not found - see README 'Get the data'")
                for f in sorted(folder.iterdir()):
                    if f.suffix.lower() in IMG_EXTS:
                        rows.append({"path": str(f), "label": label, "class": cls, "origin": origin})
    return pd.DataFrame(rows)


def file_md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def remove_duplicates(df):
    """Drop byte-identical copies of the same image (keep the first one).

    The Brain Tumor MRI dataset contains 187 duplicated files. If two copies of
    one image land in train and test, the test score is inflated (data leakage).
    """
    df = df.copy()
    df["md5"] = [file_md5(p) for p in df["path"]]
    n_before = len(df)
    # a duplicate inside the test folder is dropped; a test image duplicated in
    # train would also be dropped from test (none exist in this dataset)
    df = df.sort_values("origin", key=lambda s: s.map({"train": 0, "test": 1}))
    df = df.drop_duplicates("md5", keep="first").sort_index()
    return df, n_before - len(df)


def to_relative(path):
    """'.../<repo>/data/brain_tumor_mri/x.jpg' -> 'data/brain_tumor_mri/x.jpg'."""
    path = str(path)
    i = path.find("/data/")
    return path[i + 1:] if i >= 0 else path


def to_absolute(path):
    """Relative split.csv path -> absolute path inside this repository."""
    return ROOT / to_relative(path)


def make_split(name):
    """Create (or load) the fixed train/val/test split and save it to results/<name>/split.csv."""
    out = RESULTS_DIR / name / "split.csv"
    if out.exists():
        split = pd.read_csv(out)
        split["path"] = [str(to_absolute(p)) for p in split.path]
        return split
    df, n_dup = remove_duplicates(list_images(name))
    if DATASETS[name]["test_dirs"]:
        # official test folder = test set; stratified validation set from Training
        train_pool = df[df.origin == "train"]
        tr, va = train_test_split(train_pool, test_size=VAL_FRACTION,
                                  stratify=train_pool.label, random_state=SPLIT_SEED)
        te = df[df.origin == "test"]
    else:
        # 70 / 15 / 15 stratified split
        tr, te = train_test_split(df, test_size=TEST_FRACTION, stratify=df.label,
                                  random_state=SPLIT_SEED)
        tr, va = train_test_split(tr, test_size=VAL_FRACTION / (1 - TEST_FRACTION),
                                  stratify=tr.label, random_state=SPLIT_SEED)
    tr, va, te = tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")
    split = pd.concat([tr, va, te]).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    # paths are saved relative to the repository, so the split works on any computer
    split.assign(path=[to_relative(p) for p in split.path]).to_csv(out, index=False)

    summary = {
        "dataset": name,
        "duplicates_removed": int(n_dup),
        "total_after_dedup": int(len(split)),
        "sizes": {s: int((split.split == s).sum()) for s in ["train", "val", "test"]},
        "per_class": split.groupby(["split", "class"]).size().unstack(0).to_dict(),
    }
    (out.parent / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return split


def preprocess(path, img_size, grayscale=True):
    """Paper preprocessing for ONE image file -> float32 array (H, W, C) in [0, 1]."""
    if grayscale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))
        img = img[..., np.newaxis]                 # (H, W) -> (H, W, 1)
    else:
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))
    return img.astype("float32") / 255.0


def load_arrays(name, img_size=64, grayscale=True):
    """Return dict split -> (X, y). Arrays are cached in data/cache so later runs are fast."""
    split = make_split(name)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{name}_{img_size}_{'g' if grayscale else 'rgb'}.npz"
    if cache.exists():
        z = np.load(cache)
        return {s: (z[f"X_{s}"], z[f"y_{s}"]) for s in ["train", "val", "test"]}
    arrays = {}
    for s in ["train", "val", "test"]:
        part = split[split.split == s]
        X = np.stack([preprocess(p, img_size, grayscale) for p in part.path])
        y = part.label.to_numpy()
        arrays[s] = (X, y)
    np.savez_compressed(cache, **{f"X_{s}": a[0] for s, a in arrays.items()},
                        **{f"y_{s}": a[1] for s, a in arrays.items()})
    return arrays


if __name__ == "__main__":
    import sys
    load_arrays(sys.argv[1] if len(sys.argv) > 1 else "brain")
