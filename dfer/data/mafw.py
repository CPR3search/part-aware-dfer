from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from dfer.data.datasets import ArrayDataset, register_dataset
from dfer.data.emfacs import (
    AFFWILD2_AUS,
    VERIFIED_AUS,
    basic_matrix,
    basic_vocabulary,
    emfacs_coverage,
    signature_matrix,
)

MAFW_DIRNAME = "MAFW"
N_COMPOUND_CLASSES = 43
N_BASIC_CLASSES = 11

MAFW_COMPOUND_CLASSES: tuple[str, ...] = (
    "anger",
    "anger_anxiety",
    "anger_disgust",
    "anger_disgust_anxiety",
    "anger_disgust_contempt",
    "anger_helplessness",
    "anger_sadness",
    "anger_surprise",
    "anxiety",
    "anxiety_helplessness",
    "anxiety_helplessness_disappointment",
    "contempt",
    "disappointment",
    "disgust",
    "disgust_anxiety",
    "disgust_anxiety_helplessness",
    "disgust_contempt",
    "disgust_disappointment",
    "disgust_helplessness",
    "disgust_helplessness_disappointment",
    "disgust_sadness",
    "disgust_surprise",
    "fear",
    "fear_anxiety",
    "fear_sadness",
    "fear_sadness_anxiety",
    "fear_surprise",
    "fear_surprise_anxiety",
    "happiness",
    "happiness_contempt",
    "happiness_surprise",
    "helplessness",
    "helplessness_disappointment",
    "neutral",
    "sadness",
    "sadness_anxiety",
    "sadness_anxiety_helplessness",
    "sadness_disappointment",
    "sadness_helplessness",
    "sadness_helplessness_disappointment",
    "sadness_surprise",
    "surprise",
    "surprise_anxiety",
)


class MAFWCompound(ArrayDataset):

    def __init__(self, *args, official_folds=None, model_kwargs=None, meta=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.official_folds = official_folds or []
        self.model_kwargs = model_kwargs or {}
        self.meta = meta or {}


def split_dir(root: Path, task: str = "compound", caption: str = "no_caption") -> Path:
    return Path(root) / MAFW_DIRNAME / "splits" / task / caption


def read_fold(root: Path, fold: int, task: str = "compound") -> dict[str, list[tuple[str, str]]]:
    base = split_dir(root, task) / f"set_{fold + 1}"
    out: dict[str, list[tuple[str, str]]] = {}
    for part in ("train", "test"):
        path = base / f"{part}.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"MAFW split file missing: {path}. Expected the official "
                f"'Train & Test Set' tree under <data.root>/{MAFW_DIRNAME}/splits/."
            )
        rows = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            clip, label = line.split(maxsplit=1)
            rows.append((clip.strip(), label.strip()))
        out[part] = rows
    return out


def label_vocabulary(root: Path, n_folds: int = 5, task: str = "compound") -> list[str]:
    labels: set[str] = set()
    for k in range(n_folds):
        for rows in read_fold(root, k, task).values():
            labels.update(lab for _, lab in rows)
    return sorted(labels)


def vocabulary_hash(labels: list[str]) -> str:
    return hashlib.sha256("\n".join(labels).encode()).hexdigest()[:16]


def load_identity_map(path: str | Path | None, clips: list[str]) -> tuple[np.ndarray, bool]:
    if not path:
        return np.arange(len(clips)), True
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"data.identity_map={p} does not exist. Remove the setting to run the "
            f"official clip-level protocol, or build the map with "
            f"`scripts/preprocess_mafw.py --identities`."
        )
    mapping = json.loads(p.read_text())
    missing = [c for c in clips if c not in mapping]
    if missing:
        raise ValueError(
            f"identity map {p} covers {len(mapping)} clips but {len(missing)} in the "
            f"protocol are absent (e.g. {missing[:5]}). A partial map would silently "
            f"give the uncovered clips their own identity."
        )
    ids = np.array([str(mapping[c]) for c in clips])
    return ids, len(np.unique(ids)) == len(ids)


def _load_cached(path: Path, key: str, what: str) -> tuple[np.ndarray, np.ndarray]:
    base = path.parent
    arr_npy, ids_npy = base / f"{key}.npy", base / "clip_ids.npy"
    if arr_npy.exists() and ids_npy.exists():
        return (
            np.load(ids_npy, allow_pickle=False).astype(str),
            np.load(arr_npy, mmap_mode="r"),
        )
    if not path.exists():
        raise FileNotFoundError(
            f"{what} cache missing: {path}\n"
            f"Build it once with:  uv run python scripts/preprocess_mafw.py --help\n"
            f"(the pilot trains a head over a frozen backbone, so features are "
            f"extracted once and reused by every arm of the sweep)."
        )
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["clip_ids"]).astype(str), np.asarray(z[key], dtype=np.float32)


@register_dataset("mafw_compound")
def _mafw_compound(cfg) -> MAFWCompound:
    d = cfg.data
    root = Path(str(d.root))
    n_folds = int(d.n_folds)
    task = str(getattr(d, "task", "compound"))

    if not str(d.au_tag) and str((cfg.model.args or {}).get("block", "")) == "prototype_comp":
        raise ValueError(
            "model.args.block='prototype_comp' needs AU channels, but data.au_tag is empty. "
            "The composition operator maps [basic | AU] evidence onto compounds; with no AU "
            "it would silently become a basic-only head and the D5 mechanism would be "
            "untested while still reporting under its name. Set data.au_tag, or use "
            "block=flat_matched for a backbone probe."
        )

    labels = label_vocabulary(root, n_folds, task)
    if task == "compound" and len(labels) != N_COMPOUND_CLASSES:
        raise ValueError(
            f"expected {N_COMPOUND_CLASSES} MAFW compound classes, found {len(labels)}: "
            f"the split files under {split_dir(root, task)} are not the official ones."
        )
    basics = basic_vocabulary(labels)
    index = {lab: i for i, lab in enumerate(labels)}

    per_fold = [read_fold(root, k, task) for k in range(n_folds)]
    clip_label: dict[str, str] = {}
    for fold in per_fold:
        for rows in fold.values():
            for clip, lab in rows:
                if clip_label.setdefault(clip, lab) != lab:
                    raise ValueError(
                        f"clip {clip} is labelled '{clip_label[clip]}' in one official fold "
                        f"and '{lab}' in another; the vocabulary cannot be frozen."
                    )
    clips = sorted(clip_label)
    row_of = {c: i for i, c in enumerate(clips)}
    y = np.array([index[clip_label[c]] for c in clips], dtype=np.int64)

    feature_tag, au_tag = str(d.feature_tag), str(d.au_tag)
    mafw = root / MAFW_DIRNAME
    fid, features = _load_cached(
        mafw / "features" / feature_tag / "features.npz", "features", "Clip feature"
    )

    if au_tag:
        aid, au = _load_cached(mafw / "au" / au_tag / "au.npz", "au", "AU activation")
    else:
        aid = fid
        au = np.zeros((len(fid), 0), dtype=np.float32)

    def align(ids: np.ndarray, arr: np.ndarray, what: str) -> np.ndarray:
        pos = {c: i for i, c in enumerate(ids)}
        missing = [c for c in clips if c not in pos]
        if missing:
            raise ValueError(
                f"{what} cache is missing {len(missing)} of the {len(clips)} clips in the "
                f"protocol (e.g. {missing[:5]}). Re-run the preprocessing for this split "
                f"rather than training on a silently smaller corpus."
            )
        return arr[[pos[c] for c in clips]]

    features = align(fid, features, "Clip feature")
    au = align(aid, au, "AU activation")

    if au.ndim == 3:
        n_au_frames, n_au = int(au.shape[1]), int(au.shape[2])
        au = au.reshape(len(au), n_au_frames * n_au)
    elif au.ndim == 2:
        n_au_frames, n_au = 1, int(au.shape[1])
    else:
        raise ValueError(
            f"AU cache has shape {au.shape}; expected (clips, n_au) or (clips, frames, n_au)."
        )
    x = np.concatenate([features, au], axis=1).astype(np.float32)

    subject_ids, degenerate = load_identity_map(getattr(d, "identity_map", "") or "", clips)

    official = []
    for fold in per_fold:
        tr = np.array([row_of[c] for c, _ in fold["train"]], dtype=int)
        te = np.array([row_of[c] for c, _ in fold["test"]], dtype=int)
        official.append((tr, te))

    aus = VERIFIED_AUS if n_au else ()
    sig = signature_matrix(labels, basics, aus)
    if sig.shape[1] != len(basics) + n_au:
        raise ValueError(
            f"EMFACS signature expects {sig.shape[1]} columns but the AU cache supplies "
            f"{n_au} channels alongside {len(basics)} basics. The composition uses the "
            f"{len(VERIFIED_AUS)} cross-corpus-verified AUs {VERIFIED_AUS}, not the "
            f"{len(AFFWILD2_AUS)} the detector emits -- build the cache by selecting those "
            f"columns, never by feeding all of them and hoping the order lines up."
        )

    return MAFWCompound(
        x,
        y,
        subject_ids,
        sample_ids=np.array(clips),
        n_classes=len(labels),
        official_folds=official,
        model_kwargs={
            "n_au": n_au,
            "n_au_frames": n_au_frames,
            "n_basic": len(basics),
            "signature": sig,
        },
        meta={
            "class_names": labels,
            "basic_names": basics,
            "vocabulary_sha": vocabulary_hash(labels),
            "identity_grouping_degenerate": bool(degenerate),
            "feature_tag": feature_tag,
            "au_tag": au_tag,
            "n_au_frames": n_au_frames,
            "feature_dim": int(features.shape[1]),
            "au_set": list(aus),
            "emfacs": emfacs_coverage(labels, aus),
        },
    )


@register_dataset("mafw_compound_synthetic")
def _mafw_compound_synthetic(cfg) -> MAFWCompound:
    d = cfg.data
    rng = np.random.default_rng(int(cfg.train.seed))
    n_au = len(VERIFIED_AUS)

    labels = list(MAFW_COMPOUND_CLASSES)
    basics = basic_vocabulary(labels)
    n_basic = len(basics)

    n_identities = int(d.n_subjects)
    per_identity = int(d.n_per_subject)
    dim = max(8, int(d.n_features) - n_au)

    sig = signature_matrix(labels, basics, VERIFIED_AUS)
    b_mat = basic_matrix(labels, basics)
    class_means = rng.normal(0, 1, size=(len(labels), dim))
    identity_offset = rng.normal(0, 0.8, size=(n_identities, dim))

    prior = 1.0 / np.arange(1, len(labels) + 1) ** 1.2
    prior = prior / prior.sum()

    feats, aus, ys, ids = [], [], [], []
    for s in range(n_identities):
        y = rng.choice(len(labels), size=per_identity, p=prior)
        feats.append(class_means[y] + identity_offset[s] + rng.normal(0, 1.0, (per_identity, dim)))
        frames = int(getattr(d, "au_frames", 4) or 1)
        base = rng.normal(0, 0.3, (per_identity, frames, n_au))
        apex = rng.integers(0, frames, size=per_identity)
        base[np.arange(per_identity), apex] += sig[y, n_basic:] * 3.0
        aus.append(base.reshape(per_identity, frames * n_au))
        ys.append(y)
        ids.append(np.full(per_identity, s))

    x = np.concatenate([np.concatenate(feats), np.concatenate(aus)], axis=1).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    subject_ids = np.concatenate(ids)
    clips = np.array([f"syn{i:05d}.mp4" for i in range(len(y))])

    order = rng.permutation(len(y))
    official = []
    for chunk in np.array_split(order, int(d.n_folds)):
        te = np.sort(chunk)
        tr = np.sort(np.setdiff1d(order, chunk))
        official.append((tr, te))

    return MAFWCompound(
        x,
        y,
        subject_ids,
        sample_ids=clips,
        n_classes=len(labels),
        official_folds=official,
        model_kwargs={
            "n_au": n_au,
            "n_au_frames": int(getattr(d, "au_frames", 4) or 1),
            "n_basic": n_basic,
            "signature": sig,
        },
        meta={
            "class_names": labels,
            "basic_names": basics,
            "vocabulary_sha": vocabulary_hash(labels),
            "identity_grouping_degenerate": False,
            "feature_tag": "synthetic",
            "au_tag": "synthetic",
            "feature_dim": dim,
            "basic_matrix_rank": int(np.linalg.matrix_rank(b_mat)),
        },
    )
