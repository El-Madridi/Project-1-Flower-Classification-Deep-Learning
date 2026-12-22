"""
common.py - shared helpers for the Petals-to-the-Metal deep learning project.

Everything that must be identical across notebooks (data parsing, splits, datasets,
training loop, metrics, model builders) lives here so that all models are compared
under exactly the same protocol.  It also has to live in a real module (not inside a
notebook) so that PyTorch DataLoader workers work on Windows.
"""
import os, io, json, time, glob, struct, random, copy, hashlib, re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# --------------------------------------------------------------------------------------
# 0. Project configuration
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent          # folder that contains the notebooks
DATA_DIR = ROOT / "data"                        # <- put the downloaded dataset here
CACHE_DIR = ROOT / "cache"                      # decoded images as uint8 .npy
ART_DIR = ROOT / ("artifacts_debug" if os.environ.get("FLOWERS_DEBUG") == "1" else "artifacts")                    # split, checkpoints, logs, figures
RUNS_DIR = ART_DIR / "runs"
FIG_DIR = ART_DIR / "figures"
PRED_DIR = ART_DIR / "preds"
for _d in (CACHE_DIR, ART_DIR, RUNS_DIR, FIG_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = 224
NUM_CLASSES = 104
VAL_FRACTION = 0.20
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Smoke-test switches (leave unset for the real experiments)
DEBUG = os.environ.get("FLOWERS_DEBUG", "0") == "1"             # tiny epochs / subsets
PRETRAINED = os.environ.get("NO_PRETRAINED", "0") != "1"        # False => random weights
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "0"))

# The 104 class names of the "Petals to the Metal" competition, in label-index order.
CLASS_NAMES = [
    'pink primrose', 'hard-leaved pocket orchid', 'canterbury bells', 'sweet pea', 'wild geranium',
    'tiger lily', 'moon orchid', 'bird of paradise', 'monkshood', 'globe thistle',
    'snapdragon', "colt's foot", 'king protea', 'spear thistle', 'yellow iris',
    'globe-flower', 'purple coneflower', 'peruvian lily', 'balloon flower', 'giant white arum lily',
    'fire lily', 'pincushion flower', 'fritillary', 'red ginger', 'grape hyacinth',
    'corn poppy', 'prince of wales feathers', 'stemless gentian', 'artichoke', 'sweet william',
    'carnation', 'garden phlox', 'love in the mist', 'cosmos', 'alpine sea holly',
    'ruby-lipped cattleya', 'cape flower', 'great masterwort', 'siam tulip', 'lenten rose',
    'barberton daisy', 'daffodil', 'sword lily', 'poinsettia', 'bolero deep blue',
    'wallflower', 'marigold', 'buttercup', 'daisy', 'common dandelion',
    'petunia', 'wild pansy', 'primula', 'sunflower', 'lilac hibiscus',
    'bishop of llandaff', 'gaura', 'geranium', 'orange dahlia', 'pink-yellow dahlia',
    'cautleya spicata', 'japanese anemone', 'black-eyed susan', 'silverbush', 'californian poppy',
    'osteospermum', 'spring crocus', 'iris', 'windflower', 'tree poppy',
    'gazania', 'azalea', 'water lily', 'rose', 'thorn apple',
    'morning glory', 'passion flower', 'lotus', 'toad lily', 'anthurium',
    'frangipani', 'clematis', 'hibiscus', 'columbine', 'desert-rose',
    'tree mallow', 'magnolia', 'cyclamen', 'watercress', 'canna lily',
    'hippeastrum', 'bee balm', 'pink quill', 'foxglove', 'bougainvillea',
    'camellia', 'mallow', 'mexican petunia', 'bromelia', 'blanket flower',
    'trumpet creeper', 'blackberry lily', 'common tulip', 'wild rose',
]
def read_class_names(path):
    lines = [x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if len(lines) != NUM_CLASSES:
        raise ValueError(f"Expected 104 class lines in {path}; found {len(lines)}")
    parsed = [re.match(r"^(\d+)\s*[:.,)\-]?\s+(.+)$|^(\d+)\s*[:.,)\-]\s*(.+)$", x) for x in lines]
    if all(parsed):
        pairs = [(int(m.group(1) or m.group(3)), (m.group(2) or m.group(4)).strip()) for m in parsed]
        base = min(i for i, _ in pairs)
        if base not in (0, 1) or sorted(i for i, _ in pairs) != list(range(base, base+NUM_CLASSES)):
            raise ValueError("Class IDs must be contiguous 0–103 or 1–104")
        return [n for _, n in sorted(pairs)]
    if any(parsed):
        raise ValueError("Mixed numbered and unnumbered class lines")
    return lines

_class_file = next((p for p in DATA_DIR.glob("*") if p.is_file() and p.stem.lower() == "classes"), None)
if _class_file is not None:
    CLASS_NAMES = read_class_names(_class_file)
assert len(CLASS_NAMES) == NUM_CLASSES and len(set(n.casefold() for n in CLASS_NAMES)) == NUM_CLASSES
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_init(worker_id):
    s = SEED + worker_id
    np.random.seed(s)
    random.seed(s)


# --------------------------------------------------------------------------------------
# 1. Reading the dataset (TFRecords without TensorFlow, or plain image folders)
# --------------------------------------------------------------------------------------
def iter_tfrecord(path):
    """Yield the raw serialized `tf.train.Example` bytes of an (uncompressed) .tfrec file."""
    with open(path, "rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                break
            (n,) = struct.unpack("<Q", head)
            f.read(4)                 # masked crc of the length
            data = f.read(n)
            f.read(4)                 # masked crc of the data
            yield data


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if not c & 0x80:
            return r, i
        s += 7


def _fields(b):
    i, n = 0, len(b)
    while i < n:
        k, i = _varint(b, i)
        fn, wt = k >> 3, k & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            l, i = _varint(b, i)
            v = b[i:i + l]
            i += l
        elif wt == 1:
            v = b[i:i + 8]
            i += 8
        elif wt == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wt}")
        yield fn, wt, v


def parse_example(rec):
    """Minimal protobuf decoder for tf.train.Example -> {key: list of bytes | list of int}."""
    out = {}
    for fn, _, feats in _fields(rec):                       # Example.features
        if fn != 1:
            continue
        for fn2, _, entry in _fields(feats):                # Features.feature (map entry)
            if fn2 != 1:
                continue
            key = val = None
            for fn3, _, v in _fields(entry):
                if fn3 == 1:
                    key = v.decode()
                elif fn3 == 2:
                    val = v
            if val is None:
                continue
            for fn4, _, lst in _fields(val):                # Feature.{bytes,float,int64}_list
                if fn4 == 1:
                    out[key] = [v for f, _, v in _fields(lst) if f == 1]
                elif fn4 == 3:
                    vals = []
                    for f, wt, v in _fields(lst):
                        if f != 1:
                            continue
                        if wt == 2:                          # packed varints
                            j = 0
                            while j < len(v):
                                x, j = _varint(v, j)
                                vals.append(x)
                        else:
                            vals.append(v)
                    out[key] = vals
    return out


def _decode(img_bytes, size):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def find_tfrecord_dirs(data_dir=DATA_DIR, size=IMG_SIZE):
    """Locate the train/val/test .tfrec folders (prefers the `{size}x{size}` variant)."""
    files = glob.glob(str(Path(data_dir) / "**" / "*.tfrec"), recursive=True)
    groups = {}
    for f in files:
        p = Path(f)
        split = p.parent.name.lower()
        res = p.parent.parent.name.lower()
        groups.setdefault((res, split), []).append(f)
    if not groups:
        return None
    resolutions = sorted({r for r, _ in groups})
    want = [r for r in resolutions if f"{size}x{size}" in r]
    res = want[0] if want else resolutions[0]
    return {s: sorted(groups[(r, s)]) for (r, s) in groups if r == res}


def _read_tfrecords(files, size, desc=""):
    try:
        from tqdm.auto import tqdm
    except Exception:                                       # pragma: no cover
        tqdm = lambda x, **k: x
    imgs, labels, ids = [], [], []
    for f in tqdm(files, desc=desc):
        for rec in iter_tfrecord(f):
            ex = parse_example(rec)
            imgs.append(_decode(ex["image"][0], size))
            labels.append(int(ex["class"][0]) if "class" in ex else -1)
            ids.append(ex["id"][0].decode() if "id" in ex else "")
    return np.stack(imgs), np.array(labels, dtype=np.int64), np.array(ids)


def _read_image_folder(folder, size, desc=""):
    from tqdm.auto import tqdm
    folder = Path(folder)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    train = folder.parent / "train"
    names = [p.name for p in train.iterdir() if p.is_dir()]
    numeric = [int(n) for n in names if n.isdigit()]
    base = 0
    if numeric:
        if set(numeric) == set(range(1, NUM_CLASSES+1)): base = 1
        elif set(numeric) != set(range(NUM_CLASSES)):
            raise ValueError("Ambiguous numeric training folder IDs; expected 0–103 or 1–104")
    lookup = {n.casefold(): i for i, n in enumerate(CLASS_NAMES)}
    records = []
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir(): continue
        name = sub.name
        lab = int(name)-base if name.isdigit() else lookup.get(name.casefold(), -1)
        if not 0 <= lab < NUM_CLASSES: raise ValueError(f"Unknown class folder {sub}")
        records.extend((p, lab) for p in sorted(sub.rglob("*")) if p.is_file() and p.suffix.lower() in exts)
    if not records: raise ValueError(f"No labelled images found in {folder}")
    imgs = np.empty((len(records), size, size, 3), dtype=np.uint8)
    labels, ids = [], []
    for i, (p, lab) in enumerate(tqdm(records, desc=desc)):
        imgs[i] = _decode(p.read_bytes(), size)
        labels.append(lab); ids.append(str(p.relative_to(folder)))
    return imgs, np.asarray(labels, dtype=np.int64), np.asarray(ids)


def describe_data_dir(data_dir=DATA_DIR, max_items=40):
    """Print a short tree of the data folder (helps when the layout is unexpected)."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        print(f"[!] {data_dir} does not exist. Create it and put the dataset inside.")
        return
    n = 0
    for p in sorted(data_dir.rglob("*")):
        if p.is_dir():
            print(" " * 2 * (len(p.relative_to(data_dir).parts) - 1) + p.name + "/")
            n += 1
            if n >= max_items:
                print("  ...")
                break


def build_cache(data_dir=DATA_DIR, size=IMG_SIZE, force=False):
    """
    Decode the raw dataset once and store it as uint8 arrays:
        cache/pool_X.npy, pool_y.npy   -> labelled data used for train/validation (Kaggle `train`)
        cache/test_X.npy, test_y.npy   -> labelled held-out TEST set (never used for training/selection)
        cache/unlabeled_X.npy, ids     -> unlabeled Kaggle test images (only for the inference demo)
    The Kaggle `test` split has NO labels, so the labelled Kaggle `val` split plays the role of
    the untouched test set. If a labelled `test` split is provided, that one is used instead.
    """
    digest = hashlib.sha256(json.dumps(CLASS_NAMES).encode())
    for p in sorted(Path(data_dir).rglob("*")):
        if p.is_file():
            st = p.stat(); digest.update(str((str(p.relative_to(data_dir)), st.st_size, st.st_mtime_ns)).encode())
    fingerprint = digest.hexdigest()
    meta_path = CACHE_DIR / "meta.json"
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get("size") == size and meta.get("fingerprint") == fingerprint and all((CACHE_DIR / (n+".npy")).exists() for n in ("pool_X","pool_y","test_X","test_y")):
            return meta

    # Never overwrite the original cache when trained artifacts depend on it.
    # Legacy fingerprints include mtimes; a copied dataset may not match.
    if (ART_DIR / "split.json").exists() or any(RUNS_DIR.glob("*/best.pt")) or (ART_DIR / "qwen").exists():
        raise RuntimeError("Cache missing or fingerprint changed. Restore the original cache and dataset together; do not rebuild over completed artifacts. For a fresh experiment use a separate project directory.")

    dirs = find_tfrecord_dirs(data_dir, size)
    unl = None
    if dirs:
        print("TFRecord splits found:", {k: len(v) for k, v in dirs.items()})
        Xp, yp, _ = _read_tfrecords(dirs["train"], size, "train")
        Xv, yv, _ = _read_tfrecords(dirs["val"], size, "val") if "val" in dirs else (None, None, None)
        test_source = "kaggle_val"
        if "test" in dirs:
            Xt, yt, idt = _read_tfrecords(dirs["test"], size, "test")
            if (yt >= 0).all():                      # labelled test provided -> use it
                Xv, yv, test_source = Xt, yt, "provided_test"
            else:
                unl = (Xt, idt)
        if Xv is None:
            raise RuntimeError("No labelled held-out split (val/test) found.")
        Xtest, ytest = Xv, yv
    else:
        subdirs = {p.name.lower(): p for p in Path(data_dir).rglob("*") if p.is_dir()}
        if "train" in subdirs and ("test" in subdirs or "val" in subdirs):
            Xp, yp, _ = _read_image_folder(subdirs["train"], size, "train")
            tk = "test" if "test" in subdirs else "val"
            Xtest, ytest, _ = _read_image_folder(subdirs[tk], size, tk)
            test_source = f"folder_{tk}"
        else:
            describe_data_dir(data_dir)
            raise FileNotFoundError(
                f"No .tfrec files or train/test image folders found under {data_dir}. "
                "See the tree above and adapt `build_cache`.")

    for labels in (yp, ytest):
        if not len(labels) or np.any((labels < 0) | (labels >= NUM_CLASSES)):
            raise ValueError("Invalid labelled split")
    if len(np.unique(yp)) != NUM_CLASSES: raise ValueError("Training pool must contain all 104 classes")
    for name in ("unlabeled_X.npy", "unlabeled_ids.npy"):
        (CACHE_DIR / name).unlink(missing_ok=True)
    np.save(CACHE_DIR / "pool_X.npy", Xp)
    np.save(CACHE_DIR / "pool_y.npy", yp)
    np.save(CACHE_DIR / "test_X.npy", Xtest)
    np.save(CACHE_DIR / "test_y.npy", ytest)
    if unl is not None:
        np.save(CACHE_DIR / "unlabeled_X.npy", unl[0])
        np.save(CACHE_DIR / "unlabeled_ids.npy", unl[1])
    meta = dict(fingerprint=fingerprint, file_format="TFRecord" if dirs else "Image folders", size=size, n_pool=int(len(yp)), n_test=int(len(ytest)),
                n_unlabeled=int(len(unl[0])) if unl else 0, test_source=test_source)
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def load_arrays(name, mmap=True):
    return np.load(CACHE_DIR / f"{name}.npy", mmap_mode="r" if mmap else None)


# --------------------------------------------------------------------------------------
# 2. Split (80/20 stratified, saved to disk) and dataset statistics
# --------------------------------------------------------------------------------------
def make_split(seed=SEED, val_fraction=VAL_FRACTION, force=False):
    """Stratified 80/20 split of the labelled pool. Indices are saved so every model reuses them."""
    from sklearn.model_selection import train_test_split
    path = ART_DIR / "split.json"
    fingerprint = json.loads((CACHE_DIR / "meta.json").read_text())["fingerprint"]
    if path.exists() and not force:
        old = json.loads(path.read_text())
        if old.get("fingerprint") == fingerprint and old.get("seed") == seed and old.get("val_fraction") == val_fraction:
            return old
        if any(RUNS_DIR.glob("*/best.pt")) or (ART_DIR / "qwen").exists():
            raise RuntimeError("Dataset/split changed; archive artifacts before retraining")
    y = np.load(CACHE_DIR / "pool_y.npy")
    idx = np.arange(len(y))
    counts = np.bincount(y, minlength=NUM_CLASSES)
    strat = y if counts[counts > 0].min() >= 2 and min(int(len(y)*val_fraction), int(len(y)*(1-val_fraction))) >= len(np.unique(y)) else None    # stratify "where feasible"
    tr, va = train_test_split(idx, test_size=val_fraction, random_state=seed, stratify=strat)
    split = dict(fingerprint=fingerprint, seed=seed, val_fraction=val_fraction, stratified=strat is not None,
                 train=sorted(tr.tolist()), val=sorted(va.tolist()))
    path.write_text(json.dumps(split))
    (ART_DIR / "class_to_idx.json").write_text(json.dumps(CLASS_TO_IDX, indent=1))
    return split


def compute_mean_std(indices, X=None, batch=32):
    """Per-channel mean/std over the TRAINING split only (used for the from-scratch CNN)."""
    X = load_arrays("pool_X") if X is None else X
    indices = np.asarray(indices)
    s = np.zeros(3)
    s2 = np.zeros(3)
    n = 0
    for i in range(0, len(indices), batch):
        b = np.asarray(X[indices[i:i + batch]], dtype=np.float64) / 255.0
        s += b.sum((0, 1, 2))
        s2 += (b ** 2).sum((0, 1, 2))
        n += b.shape[0] * b.shape[1] * b.shape[2]
    mean = s / n
    std = np.sqrt(s2 / n - mean ** 2)
    return mean.tolist(), std.tolist()


# --------------------------------------------------------------------------------------
# 3. Datasets / transforms / loaders
# --------------------------------------------------------------------------------------
class FlowerDataset(Dataset):
    """Reads uint8 HWC images from a cached .npy (opened lazily -> safe with DataLoader workers)."""

    def __init__(self, array_name, indices, transform=None, labels_name=None):
        self.array_name = array_name
        self.labels_name = labels_name or array_name.replace("_X", "_y")
        self.indices = np.asarray(indices)
        self.transform = transform
        self._X = None
        self.labels = np.load(CACHE_DIR / f"{self.labels_name}.npy")[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._X is None:
            self._X = np.load(CACHE_DIR / f"{self.array_name}.npy", mmap_mode="r")
        img = torch.from_numpy(np.array(self._X[self.indices[i]], copy=True)).permute(2, 0, 1)  # uint8 CHW
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])


def get_transforms(mean, std, augment, size=IMG_SIZE):
    """Resize/scale/normalise always; random augmentation ONLY when augment=True (training data)."""
    from torchvision.transforms import v2
    norm = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    if augment:
        return v2.Compose([
            v2.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.85, 1.18), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomRotation(15),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            *norm])
    return v2.Compose([v2.Resize((size, size), antialias=True), *norm])


def make_loaders(mean, std, augment, batch_size=16, workers=NUM_WORKERS, splits=("train", "val")):
    """Return {name: DataLoader} for the requested splits ('train','val','test')."""
    split = make_split()
    g = torch.Generator()
    g.manual_seed(SEED)
    out = {}
    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=workers > 0, worker_init_fn=_worker_init)
    if "train" in splits:
        tr_idx = split["train"][:64] if DEBUG else split["train"]
        ds = FlowerDataset("pool_X", tr_idx, get_transforms(mean, std, augment))
        out["train"] = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g, **kw)
    if "val" in splits:
        va_idx = split["val"][:64] if DEBUG else split["val"]
        ds = FlowerDataset("pool_X", va_idx, get_transforms(mean, std, False))
        out["val"] = DataLoader(ds, batch_size=batch_size, shuffle=False, **kw)
    if "test" in splits:
        n = len(np.load(CACHE_DIR / "test_y.npy"))
        te_idx = np.arange(min(64, n) if DEBUG else n)
        ds = FlowerDataset("test_X", te_idx, get_transforms(mean, std, False))
        out["test"] = DataLoader(ds, batch_size=batch_size, shuffle=False, **kw)
    return out


# --------------------------------------------------------------------------------------
# 4. Models
# --------------------------------------------------------------------------------------
class CustomCNN(nn.Module):
    """
    From-scratch CNN (random init): conv stem -> 4 stages of [conv-BN-ReLU x2 -> max-pool]
    -> global average pooling -> dropout -> linear(104).
    """

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3, widths=(32, 64, 128, 256, 256)):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True), nn.MaxPool2d(2))                       # 224 -> 56
        chans = list(widths)
        self.stages = nn.Sequential(*[block(chans[i], chans[i + 1]) for i in range(len(chans) - 1)])  # 56->3
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(chans[-1], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.stages(self.stem(x))
        return self.fc(self.drop(self.pool(x).flatten(1)))


def build_pretrained(arch, num_classes=NUM_CLASSES, head_dropout=0.3, pretrained=None):
    pretrained = PRETRAINED if pretrained is None else pretrained
    """
    ImageNet-pretrained backbone with a new 104-way head.
    Returns the model and a dict of parameter-name groups used for freezing/unfreezing:
        head_prefixes, stages (ordered list of prefixes from "last block" to earlier ones)
    """
    import torchvision.models as tvm
    if arch == "vgg16":
        w = tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.vgg16(weights=w)
        m.classifier[6] = nn.Linear(4096, num_classes)
        info = dict(head=["classifier.6"],
                    stages=[["features.24", "features.26", "features.28"],      # conv5 block
                            ["features.17", "features.19", "features.21"]])     # conv4 block
    elif arch == "resnet50":
        w = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = tvm.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(m.fc.in_features, num_classes))
        info = dict(head=["fc"], stages=[["layer4"], ["layer3"]])
    elif arch == "googlenet":
        w = tvm.GoogLeNet_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.googlenet(weights=w, init_weights=False, transform_input=True)              # with weights torchvision builds aux heads too
        m.aux_logits = False                      # drop the two auxiliary classifiers
        m.aux1 = None
        m.aux2 = None
        m.fc = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(m.fc.in_features, num_classes))
        info = dict(head=["fc"], stages=[["inception5a", "inception5b"],
                                         ["inception4d", "inception4e"]])
    else:
        raise ValueError(arch)
    return m, info


def configure_trainable(model, info, mode, unfreeze_blocks=1):
    """
    mode='frozen'   : only the new head is trainable (backbone frozen)
    mode='finetune' : head + the last `unfreeze_blocks` stages of the backbone are trainable
    Returns (head_params, backbone_params) that require grad.
    """
    for p in model.parameters():
        p.requires_grad = False
    prefixes_backbone = []
    if mode == "finetune":
        for st in info["stages"][:unfreeze_blocks]:
            prefixes_backbone += st
    head, back = [], []
    for n, p in model.named_parameters():
        if any(n.startswith(h + ".") for h in info["head"]):
            p.requires_grad = True
            head.append(p)
        elif any(n.startswith(b + ".") for b in prefixes_backbone):
            p.requires_grad = True
            back.append(p)
    return head, back


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


def _set_train_mode(model):
    """train() but keep BatchNorm layers of frozen blocks in eval mode (keep ImageNet statistics)."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


# --------------------------------------------------------------------------------------
# 5. Training loop (per-epoch checkpoints, best-on-validation selection)
# --------------------------------------------------------------------------------------
def _logits(out):
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def evaluate_loader(model, loader, device, amp=True, criterion=None):
    """Returns dict(loss, acc, probs(N,C), labels(N), forward_time_s)."""
    model.eval()
    probs, labels = [], []
    loss_sum, n, fwd = 0.0, 0, 0.0
    use_amp = amp and device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = _logits(model(x))
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd += time.perf_counter() - t0
        out = out.float()
        if criterion is not None:
            loss_sum += criterion(out, y_dev).item() * len(y)
        n += len(y)
        probs.append(F.softmax(out, 1).cpu().numpy())
        labels.append(y.numpy())
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    return dict(loss=loss_sum / max(n, 1), acc=float((probs.argmax(1) == labels).mean()),
                probs=probs, labels=labels, forward_time_s=fwd)


def run_dir(name):
    d = RUNS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_done(name):
    return (RUNS_DIR / name / "history.json").exists() and (RUNS_DIR / name / "best.pt").exists()


def load_history(name):
    return json.loads((RUNS_DIR / name / "history.json").read_text())


def train_model(model, name, loaders, epochs, lr, *, config=None, head_params=None, backbone_params=None,
                head_lr_mult=1.0, weight_decay=1e-4, label_smoothing=0.0, amp=True, patience=None,
                force=False, grad_clip=None):
    """
    Train `model` and keep the checkpoint with the best validation accuracy.

    Saved in artifacts/runs/<name>/ :
        epoch_XX.pt  - checkpoint after EVERY epoch (trainable weights + optimizer-free state, small for transfer learning)
        best.pt      - full state_dict of the best-validation epoch
        history.json - config, per-epoch train/val loss+acc, times, best epoch, training time
    A run whose history.json already exists is skipped (so notebooks can be re-run safely).
    """
    if run_done(name) and not force:
        print(f"[skip] {name}: already trained (best val acc {load_history(name)['best_val_acc']:.4f})")
        return load_history(name)

    device = get_device()
    set_seed(SEED)
    model = model.to(device)
    d = run_dir(name)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()

    if head_params is None:                                     # train everything
        params = [dict(params=[p for p in model.parameters() if p.requires_grad], lr=lr)]
    else:
        params = [dict(params=head_params, lr=lr * head_lr_mult)]
        if backbone_params:
            params.append(dict(params=backbone_params, lr=lr))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps = epochs * len(loaders["train"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    use_amp = amp and device.type == "cuda"

    total_p, train_p = count_params(model)
    hist = dict(name=name, config=dict(config or {}, lr=lr, epochs=epochs, weight_decay=weight_decay,
                                       label_smoothing=label_smoothing, head_lr_mult=head_lr_mult,
                                       batch_size=loaders["train"].batch_size, optimizer="AdamW",
                                       scheduler="OneCycle", amp=use_amp, seed=SEED),
                total_params=total_p, trainable_params=train_p,
                train_loss=[], train_acc=[], val_loss=[], val_acc=[], epoch_time=[])
    if patience is not None:
        hist["config"]["patience"] = patience
    best_acc, best_epoch, bad = -1.0, -1, 0
    t_start = time.time()
    print(f"== {name} | params {total_p/1e6:.1f}M (trainable {train_p/1e6:.2f}M) | device {device}")
    start_epoch = 1
    latest = d / "resume.pt"
    if latest.exists() and not force:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["hist"]["config"] != hist["config"]: raise RuntimeError("Resume configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"]); scaler.load_state_dict(state["scaler"])
        hist = state["hist"]; best_acc, best_epoch, bad = state["best_acc"], state["best_epoch"], state["bad"]
        start_epoch = state["epoch"] + 1; t_start -= state["elapsed"]
        torch.set_rng_state(state["torch_rng"]); random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        if device.type == "cuda": torch.cuda.set_rng_state_all(state["cuda_rng"])
        loaders["train"].generator.set_state(state["loader_rng"])
    if patience and bad >= patience:
        start_epoch = epochs + 1
    for ep in range(start_epoch, epochs + 1):
        t0 = time.time()
        _set_train_mode(model)
        run_loss, run_correct, seen = 0.0, 0, 0
        for x, y in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = _logits(model(x))
                loss = criterion(out.float(), y)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], grad_clip)
            previous_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if not use_amp or scaler.get_scale() >= previous_scale:
                sched.step()
            run_loss += loss.item() * len(y)
            run_correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        va = evaluate_loader(model, loaders["val"], device, amp, eval_criterion)
        hist["train_loss"].append(run_loss / seen)
        hist["train_acc"].append(run_correct / seen)
        hist["val_loss"].append(va["loss"])
        hist["val_acc"].append(va["acc"])
        hist["epoch_time"].append(time.time() - t0)

        # --- checkpoint after every epoch (trainable tensors only => small) -------------------
        trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
        mods = {n.rsplit(".", 1)[0] for n in trainable}
        extra = {n: b.detach().cpu() for n, b in model.named_buffers() if n.rsplit(".", 1)[0] in mods}
        torch.save(dict(epoch=ep, trainable=trainable, buffers=extra, val_acc=va["acc"]),
                   d / f"epoch_{ep:02d}.pt")
        if va["acc"] > best_acc:
            best_acc, best_epoch, bad = va["acc"], ep, 0
            torch.save(model.state_dict(), d / "best.pt")
        else:
            bad += 1
        print(f"  ep {ep:02d}/{epochs} | train loss {hist['train_loss'][-1]:.3f} acc {hist['train_acc'][-1]:.3f}"
              f" | val loss {va['loss']:.3f} acc {va['acc']:.3f} | {hist['epoch_time'][-1]:.0f}s"
              f"{'  <- best' if best_epoch == ep else ''}")
        tmp = d / "resume.tmp"
        torch.save(dict(epoch=ep, model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), scaler=scaler.state_dict(), hist=hist, best_acc=best_acc, best_epoch=best_epoch, bad=bad, elapsed=time.time()-t_start, torch_rng=torch.get_rng_state(), python_rng=random.getstate(), numpy_rng=np.random.get_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [], loader_rng=loaders["train"].generator.get_state()), tmp)
        os.replace(tmp, latest)
        if patience and bad >= patience:
            print(f"  early stop (no val improvement for {patience} epochs)")
            break
    hist.update(best_val_acc=best_acc, best_epoch=best_epoch, train_time_sec=time.time() - t_start,
                epochs_run=len(hist["val_acc"]))
    (d / "history.json").write_text(json.dumps(hist, indent=1))
    latest.unlink(missing_ok=True)
    # restore the best weights so the caller can use the model directly
    model.load_state_dict(torch.load(d / "best.pt", map_location=device))
    return hist


def load_best(model, name, device=None):
    device = device or get_device()
    model.load_state_dict(torch.load(RUNS_DIR / name / "best.pt", map_location="cpu"))
    return model.to(device).eval()


def all_histories():
    out = {}
    for p in sorted(RUNS_DIR.glob("*/history.json")):
        out[p.parent.name] = json.loads(p.read_text())
    return out


# --------------------------------------------------------------------------------------
# 6. Metrics + plotting helpers
# --------------------------------------------------------------------------------------
def classification_metrics(y_true, y_pred):
    """Accuracy and macro-F1 over all 104 classes. y_pred == -1 (invalid) always counts as wrong."""
    from sklearn.metrics import f1_score
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return dict(acc=float((y_true == y_pred).mean()),
                macro_f1=float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                                        average="macro", zero_division=0)))


def top_confusions(y_true, y_pred, k=15):
    """Most frequent (true -> predicted) mistakes, ignoring invalid (-1) predictions."""
    from collections import Counter
    c = Counter((int(t), int(p)) for t, p in zip(y_true, y_pred) if p >= 0 and t != p)
    return [(CLASS_NAMES[t], CLASS_NAMES[p], n) for (t, p), n in c.most_common(k)]


def plot_history(histories, title="", save=None, keys=("loss", "acc")):
    """Training/validation curves for several runs. histories: {label: history dict}."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    cmap = plt.get_cmap("tab10")
    for i, (label, h) in enumerate(histories.items()):
        ep = np.arange(1, len(h["val_acc"]) + 1)
        c = cmap(i % 10)
        axes[0].plot(ep, h["train_loss"], "--", color=c, alpha=.7)
        axes[0].plot(ep, h["val_loss"], "-", color=c, label=label)
        axes[1].plot(ep, h["train_acc"], "--", color=c, alpha=.7)
        axes[1].plot(ep, h["val_acc"], "-", color=c, label=label)
    axes[0].set_title("Loss (dashed = train, solid = validation)")
    axes[1].set_title("Accuracy (dashed = train, solid = validation)")
    for a in axes:
        a.set_xlabel("epoch")
        a.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        fig.savefig(FIG_DIR / save, dpi=140, bbox_inches="tight")
    return fig


def experiments_table():
    """DataFrame summarising every finished run (config, best val acc, time)."""
    import pandas as pd
    rows = []
    for name, h in all_histories().items():
        c = h["config"]
        rows.append(dict(run=name, model=c.get("model", ""), stage=c.get("stage", ""),
                         augmentation=c.get("augment", ""), lr=c["lr"], extra=c.get("extra", ""),
                         epochs=h["epochs_run"], batch=c["batch_size"],
                         trainable_M=round(h["trainable_params"] / 1e6, 2),
                         best_epoch=h["best_epoch"], best_val_acc=round(h["best_val_acc"], 4),
                         final_train_acc=round(h["train_acc"][-1], 4),
                         train_time_min=round(h["train_time_sec"] / 60, 1)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 7. Qwen-VL helpers (prompts, output -> label mapping)
# --------------------------------------------------------------------------------------
import re as _re


def normalize_label(text):
    """Lower-case, unify apostrophes/dashes, drop surrounding quotes/punctuation, collapse spaces."""
    t = str(text).strip().lower().replace("’", "'").replace("‘", "'").replace("–", "-")
    t = t.strip()
    t = _re.sub(r"^(answer|label)\s*:\s*", "", t)
    t = t.strip(" \t\"'`*.,;:!?()[]{}")
    return _re.sub(r"\s+", " ", t)


_NORM_TO_IDX = None


def output_to_index(text):
    """Exact (normalised) match to one of the 104 allowed labels; otherwise -1 = INVALID output."""
    global _NORM_TO_IDX
    if _NORM_TO_IDX is None:
        _NORM_TO_IDX = {normalize_label(n): i for i, n in enumerate(CLASS_NAMES)}
    return _NORM_TO_IDX.get(normalize_label(text), -1)


QWEN_PROMPTS = {
    "basic": "What type of flower is in this image? Answer with the flower name only.",
    "constrained": ("This image shows one flower species. Choose exactly ONE label from the allowed list below and "
                    "answer with that label only, copied exactly as written, with no other words.\n"
                    "Allowed labels: " + ", ".join(CLASS_NAMES)),
    "constrained_lines": ("Identify the flower in the image. You must answer with exactly one of the following "
                          "104 labels and nothing else (no punctuation, no explanation):\n"
                          + "\n".join(CLASS_NAMES) + "\nAnswer:"),
}
