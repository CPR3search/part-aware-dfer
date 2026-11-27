from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from dfer.data.datasets import ArrayDataset, register_dataset
from dfer.data.emfacs import AFFWILD2_AUS

AFFWILD2_DIRNAME = "Aff-Wild2"

AU_HEADER: tuple[str, ...] = tuple(f"AU{n}" for n in AFFWILD2_AUS)

_ANNOTATION_DIRS: tuple[str, ...] = (
    "8th_ABAW_Annotations",
    "6th ABAW Annotations",
    "annotations",
)
_AU_TASK = "AU_Detection_Challenge"
_SPLITS: tuple[str, ...] = ("Train_Set", "Validation_Set")

_RESOLUTION_SUFFIX = re.compile(r"-\d+-\d+x\d+.*$")
_VIEW_SUFFIX = re.compile(r"_(left|right)$")

UNLABELED = -1


class AffWild2AU(ArrayDataset):

    task_type = "multilabel"

    def __init__(self, *args, mask=None, official_folds=None, meta=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.y is not None and self.y.ndim != 2:
            raise ValueError(
                f"AffWild2AU expects a 2-D (n_samples, n_aus) target, got shape {self.y.shape}."
            )
        self.mask = None if mask is None else np.asarray(mask, dtype=bool)
        if self.mask is not None and self.mask.shape != self.y.shape:
            raise ValueError(
                f"mask shape {self.mask.shape} does not match target shape {self.y.shape}; "
                f"every label must have exactly one annotated/not-annotated flag."
            )
        self.official_folds = official_folds or []
        self.meta = meta or {}

    def __getitem__(self, i: int):
        import torch

        target = torch.from_numpy(self.y[i].astype(np.float32))
        m = (
            torch.ones_like(target)
            if self.mask is None
            else torch.from_numpy(self.mask[i].astype(np.float32))
        )
        return torch.from_numpy(self.x[i]), target, m

    @property
    def n_classes(self) -> int:
        stored = getattr(self, "_n_classes", None)
        return int(stored) if stored is not None else int(self.y.shape[1])


def identity_stem(video: str) -> str:
    name = Path(video).stem
    name = _VIEW_SUFFIX.sub("", name)
    return _RESOLUTION_SUFFIX.sub("", name)


def annotation_dir(root: str | Path) -> Path:
    base = Path(root) / AFFWILD2_DIRNAME
    tried = []
    for name in _ANNOTATION_DIRS:
        candidate = base / name / _AU_TASK
        tried.append(str(candidate))
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Aff-Wild2 AU annotations not found. Tried:\n  " + "\n  ".join(tried) + "\n"
        "Extract the ABAW annotation archive under "
        f"{base}/ (the 6th and 8th releases are byte-identical for AU)."
    )


def read_au_annotation(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    lines = path.read_text().splitlines()
    if not lines:
        raise ValueError(f"{path} is empty; expected a header and one row per frame.")

    header = tuple(h.strip() for h in lines[0].split(","))
    if header != AU_HEADER:
        raise ValueError(
            f"{path} header is {header}, expected {AU_HEADER}. The AU set and its column "
            f"order are frozen against dfer.data.emfacs.AFFWILD2_AUS; a different header "
            f"means every AU channel downstream refers to a different muscle."
        )

    rows = []
    for n, line in enumerate(lines[1:], start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != len(AU_HEADER):
            raise ValueError(f"{path}:{n + 1} has {len(parts)} fields, expected {len(AU_HEADER)}.")
        rows.append([int(p) for p in parts])

    au = np.asarray(rows, dtype=np.int8)
    bad = np.setdiff1d(np.unique(au), np.array([0, 1, UNLABELED], dtype=np.int8))
    if bad.size:
        raise ValueError(f"{path} contains AU values {bad.tolist()}; expected only 0, 1, -1.")
    return np.arange(1, len(au) + 1, dtype=np.int64), au


def list_videos(root: str | Path, split: str) -> dict[str, Path]:
    if split not in _SPLITS:
        raise ValueError(f"Unknown Aff-Wild2 split '{split}'. Use one of {_SPLITS}.")
    d = annotation_dir(root) / split
    if not d.is_dir():
        raise FileNotFoundError(f"Aff-Wild2 split directory missing: {d}")
    return {p.stem: p for p in sorted(d.glob("*.txt"))}


def available_frames(root: str | Path, video: str) -> np.ndarray | None:
    d = Path(root) / AFFWILD2_DIRNAME / "cropped_aligned" / video
    if not d.is_dir():
        return None
    idx = [int(p.stem) for p in d.glob("*.jpg") if p.stem.isdigit()]
    return np.sort(np.asarray(idx, dtype=np.int64))


def _load_features(root: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    base = Path(root) / AFFWILD2_DIRNAME / "features" / tag
    npy, ids = base / "features.npy", base / "frame_ids.npy"
    if npy.exists() and ids.exists():
        return (
            np.load(ids, allow_pickle=False).astype(str),
            np.load(npy, mmap_mode="r"),
        )

    path = base / "features.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Aff-Wild2 frame-feature cache missing under {base}\n"
            f"The AU detector trains over a frozen backbone, so frames are encoded once "
            f"and every arm reads the same array. Build it with the frames stage of the "
            f"preprocessing script, writing arrays `frame_ids` (strings '<video>/<index>') "
            f"and `features`. Until the backbone is chosen, use the "
            f"'affwild2_au_synthetic' dataset, which exercises this same code path."
        )
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["frame_ids"]).astype(str), np.asarray(z["features"], dtype=np.float32)


def build_label_table(root: str | Path, *, require_frames: bool = True) -> dict[str, object]:
    frame_ids: list[str] = []
    au_rows: list[np.ndarray] = []
    subjects: list[str] = []
    splits: list[int] = []
    dropped = {"no_frame": 0, "fully_unlabeled": 0, "videos_without_crops": []}

    for split_id, split in enumerate(_SPLITS):
        for video, path in list_videos(root, split).items():
            index, au = read_au_annotation(path)

            present = available_frames(root, video)
            if present is None:
                if require_frames:
                    dropped["videos_without_crops"].append(video)
                    continue
                present = index

            keep_frame = np.isin(index, present)
            dropped["no_frame"] += int((~keep_frame).sum())

            annotated = (au != UNLABELED).any(axis=1)
            dropped["fully_unlabeled"] += int((~annotated & keep_frame).sum())

            keep = keep_frame & annotated
            if not keep.any():
                continue

            kept_index, kept_au = index[keep], au[keep]
            frame_ids.extend(f"{video}/{i}" for i in kept_index.tolist())
            au_rows.append(kept_au)
            subjects.extend([identity_stem(video)] * len(kept_index))
            splits.extend([split_id] * len(kept_index))

    if not au_rows:
        raise ValueError(
            f"No usable AU rows found under {Path(root) / AFFWILD2_DIRNAME}. Either the "
            f"annotations or the cropped_aligned frames are missing; both are required."
        )

    au = np.concatenate(au_rows)
    mask = au != UNLABELED
    return {
        "frame_ids": np.asarray(frame_ids),
        "au": np.where(mask, au, 0).astype(np.int64),
        "mask": mask,
        "subject_ids": np.asarray(subjects),
        "split": np.asarray(splits, dtype=np.int64),
        "dropped": dropped,
    }


@register_dataset("affwild2_au")
def _affwild2_au(cfg) -> AffWild2AU:
    d = cfg.data
    root = Path(str(d.root))
    table = build_label_table(root)

    tag = str(getattr(d, "feature_tag", "") or "")
    if not tag:
        raise ValueError(
            "data.feature_tag is empty. It names the frozen backbone whose features this "
            "run reads and it enters the run id, so a blank tag would let two different "
            "feature sets share one run directory."
        )
    fid, features = _load_features(root, tag)

    wanted = table["frame_ids"]
    if len(fid) == len(wanted) and np.array_equal(fid, wanted):
        x = features
    else:
        pos = {f: i for i, f in enumerate(fid)}
        missing = [f for f in wanted if f not in pos]
        if missing:
            raise ValueError(
                f"the '{tag}' feature cache is missing {len(missing)} of the {len(wanted)} "
                f"annotated frames (e.g. {missing[:5]}). Re-run feature extraction over the "
                f"full annotated set rather than training on a silently smaller corpus."
            )
        x = features[[pos[f] for f in wanted]]

    is_val = table["split"] == 1
    official = [(np.flatnonzero(~is_val), np.flatnonzero(is_val))]

    return AffWild2AU(
        x,
        table["au"],
        table["subject_ids"],
        mask=table["mask"],
        sample_ids=wanted,
        n_classes=len(AFFWILD2_AUS),
        official_folds=official,
        meta={
            "au_names": list(AU_HEADER),
            "feature_tag": tag,
            "feature_dim": int(x.shape[1]),
            "n_identities": len(np.unique(table["subject_ids"])),
            "dropped": table["dropped"],
            "positive_rate": {
                name: round(float(table["au"][:, i][table["mask"][:, i]].mean()), 6)
                for i, name in enumerate(AU_HEADER)
            },
            "annotated_fraction": round(float(table["mask"].mean()), 6),
        },
    )


@register_dataset("affwild2_au_synthetic")
def _affwild2_au_synthetic(cfg) -> AffWild2AU:
    d = cfg.data
    rng = np.random.default_rng(int(cfg.train.seed))
    n_au = len(AFFWILD2_AUS)

    rates = np.array(
        [0.118, 0.050, 0.155, 0.267, 0.397, 0.344, 0.245, 0.028, 0.031, 0.026, 0.627, 0.074]
    )

    n_identities = int(d.n_subjects)
    per_identity = int(d.n_per_subject)
    dim = max(8, int(d.n_features))

    au_means = rng.normal(0, 1, size=(n_au, dim))
    identity_offset = rng.normal(0, 0.8, size=(n_identities, dim))

    xs, ys, ms, sids, splits, ids = [], [], [], [], [], []
    for s in range(n_identities):
        y = (rng.random((per_identity, n_au)) < rates).astype(np.int64)
        xs.append(y @ au_means + identity_offset[s] + rng.normal(0, 1.0, (per_identity, dim)))
        m = rng.random((per_identity, n_au)) > 0.02
        ys.append(np.where(m, y, 0))
        ms.append(m)
        sids.extend([f"syn{s:03d}"] * per_identity)
        splits.extend([int(s % 5 == 0)] * per_identity)
        ids.extend(f"syn{s:03d}/{j + 1}" for j in range(per_identity))

    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys)
    mask = np.concatenate(ms)
    split = np.asarray(splits, dtype=np.int64)
    is_val = split == 1
    official = [(np.flatnonzero(~is_val), np.flatnonzero(is_val))]

    return AffWild2AU(
        x,
        y,
        np.asarray(sids),
        mask=mask,
        sample_ids=np.asarray(ids),
        n_classes=n_au,
        official_folds=official,
        meta={
            "au_names": list(AU_HEADER),
            "feature_tag": "synthetic",
            "feature_dim": dim,
            "n_identities": n_identities,
            "dropped": {"no_frame": 0, "fully_unlabeled": 0, "videos_without_crops": []},
            "annotated_fraction": round(float(mask.mean()), 6),
        },
    )
