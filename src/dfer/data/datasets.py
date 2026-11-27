from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

DATASETS: dict[str, Callable[..., ArrayDataset]] = {}


def register_dataset(name: str) -> Callable:

    def deco(fn: Callable[..., ArrayDataset]) -> Callable[..., ArrayDataset]:
        if name in DATASETS:
            raise ValueError(f"Dataset '{name}' is already registered.")
        DATASETS[name] = fn
        return fn

    return deco


def build_dataset(cfg) -> ArrayDataset:
    name = cfg.data.name
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Registered: {sorted(DATASETS)}")
    return DATASETS[name](cfg)


def build_eval_dataset(cfg) -> ArrayDataset:
    name = str(getattr(cfg.predict, "eval_name", "") or "")
    if not name:
        raise ValueError(
            "cfg.predict.eval_name is empty; set it to a registered dataset "
            "(the external/unlabeled evaluation set) before `dfer predict --split external`."
        )
    if name not in DATASETS:
        raise KeyError(f"Unknown eval dataset '{name}'. Registered: {sorted(DATASETS)}")
    ds = DATASETS[name](cfg)
    if ds.labeled and getattr(ds, "_sample_ids", None) is None:
        raise ValueError(
            f"Eval dataset '{name}' is labelled but carries no sample_ids; a "
            f"submission cannot join predictions back to the challenge's rows. "
            f"Return sample_ids from the factory."
        )
    return ds


class ArrayDataset(Dataset):

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        subject_ids: np.ndarray | None = None,
        *,
        sample_ids: np.ndarray | None = None,
        n_classes: int | None = None,
    ) -> None:
        self.x = np.asanyarray(x, dtype=np.float32)
        n = len(self.x)
        self.y = None if y is None else np.asarray(y, dtype=np.int64)
        self.subject_ids = (
            np.zeros(n, dtype=np.int64) if subject_ids is None else np.asarray(subject_ids)
        )
        self._sample_ids = None if sample_ids is None else np.asarray(sample_ids)
        self._n_classes = None if n_classes is None else int(n_classes)

        lengths = {"x": n, "subjects": len(self.subject_ids)}
        if self.y is not None:
            lengths["y"] = len(self.y)
        if self._sample_ids is not None:
            lengths["sample_ids"] = len(self._sample_ids)
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Length mismatch: {lengths}")

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        label = -1 if self.y is None else int(self.y[i])
        return torch.from_numpy(self.x[i]), torch.tensor(label, dtype=torch.int64)

    @property
    def labeled(self) -> bool:
        return self.y is not None

    @property
    def sample_ids(self) -> np.ndarray:
        stored = getattr(self, "_sample_ids", None)
        return stored if stored is not None else np.arange(len(self))

    @property
    def n_features(self) -> int:
        return int(self.x.shape[1])

    @property
    def n_classes(self) -> int:
        stored = getattr(self, "_n_classes", None)
        if stored is not None:
            return stored
        if self.y is not None:
            return len(np.unique(self.y))
        raise ValueError(
            "n_classes is unknown: the dataset is unlabeled and no explicit "
            "n_classes was given. Set cfg.data.n_classes."
        )


@register_dataset("synthetic")
def _synthetic(cfg) -> ArrayDataset:
    d = cfg.data
    rng = np.random.default_rng(cfg.train.seed)

    n_subjects, n_per = int(d.n_subjects), int(d.n_per_subject)
    n_feat, n_cls = int(d.n_features), int(d.n_classes)

    class_means = rng.normal(0.0, 1.0, size=(n_cls, n_feat))
    subject_offsets = rng.normal(0.0, 0.8, size=(n_subjects, n_feat))

    xs, ys, sids = [], [], []
    for s in range(n_subjects):
        labels = rng.integers(0, n_cls, size=n_per)
        noise = rng.normal(0.0, 1.0, size=(n_per, n_feat))
        samples = class_means[labels] + subject_offsets[s] + noise
        xs.append(samples)
        ys.append(labels)
        sids.append(np.full(n_per, s))

    return ArrayDataset(
        np.concatenate(xs), np.concatenate(ys), np.concatenate(sids), n_classes=n_cls
    )


@register_dataset("synthetic_unlabeled")
def _synthetic_unlabeled(cfg) -> ArrayDataset:
    d = cfg.data
    rng = np.random.default_rng(int(cfg.train.seed) + 10_000)
    n = int(d.n_per_subject) * int(d.n_subjects)
    n_feat, n_cls = int(d.n_features), int(d.n_classes)

    class_means = rng.normal(0.0, 1.0, size=(n_cls, n_feat))
    labels = rng.integers(0, n_cls, size=n)
    x = class_means[labels] + rng.normal(0.0, 1.0, size=(n, n_feat))
    sample_ids = np.array([f"s{i:05d}" for i in range(n)])
    subject_ids = np.arange(n)
    return ArrayDataset(x, y=None, subject_ids=subject_ids, sample_ids=sample_ids, n_classes=n_cls)
