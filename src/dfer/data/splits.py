from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def subject_kfold(
    subject_ids: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    subject_ids = np.asarray(subject_ids)
    unique = np.unique(subject_ids)

    if len(unique) < n_folds:
        raise ValueError(
            f"Cannot build {n_folds} subject-independent folds from "
            f"{len(unique)} subjects. Reduce n_folds or add subjects."
        )

    rng = np.random.default_rng(seed)
    permuted = rng.permutation(unique)
    fold_subjects = np.array_split(permuted, n_folds)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for test_subjects in fold_subjects:
        test_mask = np.isin(subject_ids, test_subjects)
        test_idx = np.flatnonzero(test_mask)
        train_idx = np.flatnonzero(~test_mask)
        assert_no_subject_overlap(train_idx, test_idx, subject_ids)
        splits.append((train_idx, test_idx))
    return splits


def holdout_val_from_train(
    train_idx: np.ndarray,
    subject_ids: np.ndarray,
    val_frac: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    train_subjects = np.unique(subject_ids[train_idx])
    n_val = max(1, round(len(train_subjects) * val_frac))

    if len(train_subjects) - n_val < 1:
        raise ValueError(
            f"Not enough training subjects ({len(train_subjects)}) to hold out "
            f"{n_val} for validation."
        )

    rng = np.random.default_rng(seed)
    val_subjects = rng.permutation(train_subjects)[:n_val]

    val_mask = np.isin(subject_ids, val_subjects)
    new_val_idx = np.array([i for i in train_idx if val_mask[i]], dtype=int)
    new_train_idx = np.array([i for i in train_idx if not val_mask[i]], dtype=int)

    assert_no_subject_overlap(new_train_idx, new_val_idx, subject_ids)
    return new_train_idx, new_val_idx


def assert_no_subject_overlap(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    subject_ids: np.ndarray,
) -> None:
    train_subjects = set(np.unique(subject_ids[train_idx]).tolist())
    test_subjects = set(np.unique(subject_ids[test_idx]).tolist())
    overlap = train_subjects & test_subjects
    if overlap:
        raise AssertionError(
            f"Subject leakage: {sorted(overlap)} appear in BOTH train and test. "
            "Cross-subject evaluation is invalid."
        )


def split_summary(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    subject_ids: np.ndarray,
) -> dict[str, object]:
    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "train_subjects": sorted(np.unique(subject_ids[train_idx]).tolist()),
        "test_subjects": sorted(np.unique(subject_ids[test_idx]).tolist()),
    }


def identity_overlap(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    subject_ids: np.ndarray,
) -> dict[str, object]:
    train_s = set(np.unique(subject_ids[train_idx]).tolist())
    test_s = set(np.unique(subject_ids[test_idx]).tolist())
    shared = sorted(train_s & test_s)
    n_shared_samples = int(np.isin(subject_ids[test_idx], list(shared)).sum()) if shared else 0
    return {
        "n_train_identities": len(train_s),
        "n_test_identities": len(test_s),
        "n_shared_identities": len(shared),
        "shared_identity_fraction_of_test": (
            round(len(shared) / len(test_s), 4) if test_s else 0.0
        ),
        "shared_test_samples": n_shared_samples,
        "shared_identities": [str(s) for s in shared[:50]],
    }


def is_degenerate_grouping(subject_ids: np.ndarray) -> bool:
    subject_ids = np.asarray(subject_ids)
    return len(np.unique(subject_ids)) == len(subject_ids)


def resolve_folds(
    dataset,
    *,
    protocol: str,
    n_folds: int,
    seed: int,
    n_holdout_classes: int = 6,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, object]]:
    official = getattr(dataset, "official_folds", None)
    subject_ids = dataset.subject_ids

    if protocol == "auto":
        protocol = "official" if official else "subject_grouped"

    if protocol == "official":
        if not official:
            raise ValueError(
                f"protocol='official' but dataset '{type(dataset).__name__}' publishes no "
                f"folds. Use protocol='subject_grouped', or return official_folds from the "
                f"dataset factory."
            )
        if len(official) != n_folds:
            raise ValueError(
                f"dataset publishes {len(official)} official folds but cfg.data.n_folds="
                f"{n_folds}. The published protocol is not something to re-partition."
            )
        audit: dict[str, object] = {
            "protocol": "official",
            "identity_grouping_degenerate": is_degenerate_grouping(subject_ids),
            "folds": [identity_overlap(tr, te, subject_ids) for tr, te in official],
        }
        return list(official), audit

    if protocol == "subject_grouped":
        if is_degenerate_grouping(subject_ids):
            raise ValueError(
                "protocol='subject_grouped' but every sample carries a distinct identity, "
                "so grouping by it would guard nothing. Supply a real identity grouping "
                "(see the dataset's identity_map argument) or use protocol='official' and "
                "report the overlap it leaves."
            )
        folds = subject_kfold(subject_ids, n_folds=n_folds, seed=seed)
        return folds, {
            "protocol": "subject_grouped",
            "identity_grouping_degenerate": False,
            "folds": [identity_overlap(tr, te, subject_ids) for tr, te in folds],
        }

    if protocol == "compound_holdout":
        names = list((getattr(dataset, "meta", {}) or {}).get("class_names") or [])
        if not names:
            raise ValueError(
                "protocol='compound_holdout' needs the class vocabulary "
                "(dataset.meta['class_names']) to know which classes are compounds."
            )
        tr, te, held = compound_holdout_split(
            dataset.y, names, n_holdout=int(n_holdout_classes), seed=seed
        )
        return [(tr, te)], {
            "protocol": "compound_holdout",
            "identity_grouping_degenerate": is_degenerate_grouping(subject_ids),
            "holdout_classes": held,
            "holdout_class_names": [names[i] for i in held],
            "folds": [identity_overlap(tr, te, subject_ids)],
        }

    raise ValueError(
        f"Unknown split protocol '{protocol}'. Use 'official', 'subject_grouped', "
        f"'compound_holdout', or 'auto'."
    )


def compound_holdout_split(
    y: np.ndarray,
    class_names: Sequence[str],
    *,
    n_holdout: int = 6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    y = np.asarray(y)
    names = list(class_names)
    compounds = [i for i, n in enumerate(names) if "_" in n]
    present = {int(c) for c in np.unique(y)}

    rng = np.random.default_rng(seed)
    order = list(rng.permutation(compounds))
    holdout: list[int] = []
    for cand in order:
        if len(holdout) >= n_holdout or cand not in present:
            continue
        trial = set(holdout) | {int(cand)}
        retained = [i for i in range(len(names)) if i not in trial]
        covered: set[str] = set()
        for i in retained:
            covered.update(names[i].split("_"))
        if all(part in covered for part in names[cand].split("_")):
            holdout.append(int(cand))

    if len(holdout) < n_holdout:
        raise ValueError(
            f"only {len(holdout)} compound classes could be held out with every constituent "
            f"still covered by a retained class (asked for {n_holdout}). Lower n_holdout "
            f"rather than accepting a differently-shaped experiment."
        )

    holdout_set = set(holdout)
    test_idx = np.flatnonzero(np.isin(y, list(holdout_set)))
    train_idx = np.flatnonzero(~np.isin(y, list(holdout_set)))
    if len(test_idx) == 0 or len(train_idx) == 0:
        raise ValueError("compound holdout produced an empty split.")
    return train_idx, test_idx, sorted(holdout_set)
