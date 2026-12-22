"""SIIM-ACR pneumothorax data pipeline: locate, preprocess (resize + CLAHE), split 80/10/10, load.

Same procedure as the Task 2 notebook, so the cached images and the split are identical.
"""
import os
import re
import random
from functools import partial
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_EXT = (".png", ".jpg", ".jpeg")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- locate
def _stem(p):
    return re.sub(r"[_\-]?mask$", "", Path(p).stem, flags=re.I)


def find_png_layout(root):
    """Return (image_dir, mask_dir) whose file names match best, or None."""
    dirs = {}
    for f in Path(root).rglob("*"):
        if f.suffix.lower() in IMG_EXT:
            dirs.setdefault(f.parent, []).append(f)
    best, best_n = None, 0
    for md in [d for d in dirs if "mask" in d.name.lower()]:
        mstems = {_stem(f) for f in dirs[md]}
        for d, files in dirs.items():
            if d == md or "mask" in d.name.lower():
                continue
            n = len(mstems & {f.stem for f in files})
            if n > best_n:
                best, best_n = (d, md), n
    return best if best_n >= 10 else None


def find_dicom_layout(root):
    rle = [p for p in Path(root).rglob("*.csv") if "rle" in p.name.lower()]
    dcm = list(Path(root).rglob("*.dcm"))
    return (rle[0], dcm) if rle and dcm else None


def rle2mask(rle, width, height):
    """SIIM-ACR RLE: relative start offsets on the column major (transposed) image."""
    mask = np.zeros(width * height, dtype=np.uint8)
    arr = np.asarray([int(x) for x in rle.split()])
    pos = 0
    for start, length in zip(arr[0::2], arr[1::2]):
        pos += start
        mask[pos:pos + length] = 255
        pos += length
    return mask.reshape(width, height).T


def build_index(input_root):
    png = find_png_layout(input_root)
    if png:
        img_dir, mask_dir = png
        masks = {_stem(f): f for f in mask_dir.iterdir() if f.suffix.lower() in IMG_EXT}
        rows = [dict(image_id=f.stem, src_image=str(f), src_mask=str(masks.get(f.stem, "")), src_rle="")
                for f in sorted(img_dir.iterdir()) if f.suffix.lower() in IMG_EXT]
        return pd.DataFrame(rows), f"PNG copy: {img_dir} | {mask_dir}"
    dl = find_dicom_layout(input_root)
    if not dl:
        raise FileNotFoundError(f"No SIIM-ACR copy found under {input_root}")
    rle_csv, dcm_files = dl
    rle_df = pd.read_csv(rle_csv)
    rle_df.columns = [c.strip() for c in rle_df.columns]
    rle_map = rle_df.groupby("ImageId")["EncodedPixels"].apply(lambda s: "|".join(map(str, s))).to_dict()
    rows = [dict(image_id=f.stem, src_image=str(f), src_mask="", src_rle=rle_map[f.stem])
            for f in sorted(dcm_files) if f.stem in rle_map]
    return pd.DataFrame(rows), f"DICOM copy: {len(dcm_files)} files, RLE {rle_csv.name}"


# --------------------------------------------------------------------------- preprocess
def load_gray(path):
    if path.lower().endswith(".dcm"):
        import pydicom
        arr = pydicom.dcmread(path).pixel_array.astype(np.float32)
        arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6) * 255
        return arr.astype(np.uint8)
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def preprocess_one(row, cache, size=512, clip=2.0, grid=8):
    """Resize to size x size, apply CLAHE, binarise mask; write PNGs to cache."""
    cache = Path(cache)
    img = load_gray(row["src_image"])
    h, w = img.shape
    if row["src_rle"]:
        mask = np.zeros((h, w), np.uint8)
        for r in row["src_rle"].split("|"):
            if r.strip() != "-1":
                mask = np.maximum(mask, rle2mask(r, w, h))
    elif row["src_mask"]:
        mask = cv2.imread(row["src_mask"], cv2.IMREAD_GRAYSCALE)
    else:
        mask = np.zeros((h, w), np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(img)
    mask = (cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    cv2.imwrite(str(cache / "images" / f"{row['image_id']}.png"), img)
    cv2.imwrite(str(cache / "masks" / f"{row['image_id']}.png"), mask * 255)
    return dict(image_id=row["image_id"], orig_h=h, orig_w=w, mask_pixels=int(mask.sum()),
                mask_frac=float(mask.mean()), has_pneumo=int(mask.sum() > 0))


def prepare_dataset(input_root, work, size=512, clip=2.0, grid=8, seed=42,
                    split=(0.8, 0.1, 0.1), workers=4, log=print):
    """Cache preprocessed images and write train/val/test CSVs. Idempotent."""
    import multiprocessing as mp
    work = Path(work)
    cache, splits = work / f"cache_{size}", work / "splits"
    for d in (cache / "images", cache / "masks", splits):
        d.mkdir(parents=True, exist_ok=True)
    index, layout = build_index(input_root)
    log(layout, "| images:", len(index))
    meta_path = work / "metadata.csv"
    done = len(list((cache / "images").glob("*.png")))
    if meta_path.exists() and done == len(index) and len(pd.read_csv(meta_path)) == len(index):
        meta = pd.read_csv(meta_path)
        log("Using cached preprocessing:", done, "images")
    else:
        fn = partial(preprocess_one, cache=str(cache), size=size, clip=clip, grid=grid)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            meta = pd.DataFrame(list(ex.map(fn, index.to_dict("records"), chunksize=32)))
        meta.to_csv(meta_path, index=False)
        log("Preprocessed", len(meta), "images")
    if not all((splits / f"{s}.csv").exists() for s in ("train", "val", "test")):
        tr, va, te = split
        train_df, rest = train_test_split(meta, test_size=va + te, stratify=meta["has_pneumo"], random_state=seed)
        val_df, test_df = train_test_split(rest, test_size=te / (va + te), stratify=rest["has_pneumo"],
                                           random_state=seed)
        for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
            df.sort_values("image_id").to_csv(splits / f"{name}.csv", index=False)
    sizes = {s: len(pd.read_csv(splits / f"{s}.csv")) for s in ("train", "val", "test")}
    log("Split sizes:", sizes)
    return cache, splits, meta


# --------------------------------------------------------------------------- augmentation
def build_transforms(train):
    norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0), ToTensorV2()]
    if not train:
        return A.Compose(norm)
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=(-0.0625, 0.0625), scale=(0.9, 1.1), rotate=(-10, 10), p=0.5),
        A.ElasticTransform(alpha=30, sigma=6, p=0.25),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    ] + norm)


# --------------------------------------------------------------------------- dataset
class PneumothoraxDataset(Dataset):
    """Image [3,H,W] normalised, mask [1,H,W] in {0,1}, label, image_id."""

    def __init__(self, csv_path, cache_dir, transform):
        self.df = pd.read_csv(csv_path)
        self.cache = Path(cache_dir)
        self.transform = transform
        self.labels = self.df["has_pneumo"].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(str(self.cache / "images" / f"{r.image_id}.png"), cv2.IMREAD_GRAYSCALE)
        img = np.repeat(img[..., None], 3, axis=2)
        mask = (cv2.imread(str(self.cache / "masks" / f"{r.image_id}.png"), cv2.IMREAD_GRAYSCALE) > 127)
        out = self.transform(image=img, mask=mask.astype(np.uint8))
        return out["image"], out["mask"].unsqueeze(0).float(), float(r.has_pneumo), r.image_id


class BalancedEpochSampler(Sampler):
    """Each epoch: every positive image plus an equal number (x neg_ratio) of freshly drawn negatives.

    Positives are 22% of SIIM-ACR, so this halves epoch length and stops the model from learning
    to predict empty masks everywhere. set_epoch() keeps the draw reproducible.
    """

    def __init__(self, labels, neg_ratio=1.0, seed=42):
        self.pos = np.where(labels == 1)[0]
        self.neg = np.where(labels == 0)[0]
        self.n_neg = min(len(self.neg), int(round(len(self.pos) * neg_ratio)))
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.pos) + self.n_neg

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        idx = np.concatenate([self.pos, rng.choice(self.neg, self.n_neg, replace=False)])
        rng.shuffle(idx)
        return iter(idx.tolist())


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loaders(cache, splits, batch_size=8, workers=4, neg_ratio=1.0, seed=42):
    g = torch.Generator()
    g.manual_seed(seed)
    tr = PneumothoraxDataset(Path(splits) / "train.csv", cache, build_transforms(True))
    va = PneumothoraxDataset(Path(splits) / "val.csv", cache, build_transforms(False))
    te = PneumothoraxDataset(Path(splits) / "test.csv", cache, build_transforms(False))
    sampler = BalancedEpochSampler(tr.labels, neg_ratio=neg_ratio, seed=seed)
    common = dict(num_workers=workers, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())
    return dict(
        train=DataLoader(tr, batch_size=batch_size, sampler=sampler, drop_last=True, generator=g, **common),
        val=DataLoader(va, batch_size=batch_size, shuffle=False, **common),
        test=DataLoader(te, batch_size=batch_size, shuffle=False, **common),
    )
