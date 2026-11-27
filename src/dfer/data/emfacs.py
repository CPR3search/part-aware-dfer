from __future__ import annotations

import numpy as np

AFFWILD2_AUS: tuple[int, ...] = (1, 2, 4, 6, 7, 10, 12, 15, 23, 24, 25, 26)

VERIFIED_AUS: tuple[int, ...] = (1, 2, 4, 6, 10, 12, 25, 26)

EMFACS_RULES: dict[str, tuple[int, ...]] = {
    "happiness": (6, 12, 25),
    "sadness": (1, 4, 15),
    "fear": (1, 2, 4, 5, 20, 25),
    "anger": (4, 7, 23, 24),
    "surprise": (1, 2, 25, 26),
    "disgust": (9, 10, 15, 17),
    "contempt": (12, 14),
    "neutral": (),
}

EMFACS_UNCOVERED: tuple[str, ...] = ("anxiety", "helplessness", "disappointment")


def basic_names(label: str) -> list[str]:
    return label.split("_")


def basic_vocabulary(labels: list[str]) -> list[str]:
    singles = sorted({lab for lab in labels if "_" not in lab})
    known = set(singles)
    for lab in labels:
        unknown = [b for b in basic_names(lab) if b not in known]
        if unknown:
            raise ValueError(
                f"compound label '{lab}' decomposes into {unknown}, which are not "
                f"themselves labels in the vocabulary {singles}. The basic head and "
                f"the composition operator would be indexing different things."
            )
    return singles


def basic_matrix(labels: list[str], basics: list[str]) -> np.ndarray:
    index = {b: i for i, b in enumerate(basics)}
    m = np.zeros((len(labels), len(basics)), dtype=np.float32)
    for r, lab in enumerate(labels):
        for b in basic_names(lab):
            m[r, index[b]] = 1.0
    return m


def au_matrix(labels: list[str], aus: tuple[int, ...] = AFFWILD2_AUS) -> np.ndarray:
    col = {au: i for i, au in enumerate(aus)}
    m = np.zeros((len(labels), len(aus)), dtype=np.float32)
    for r, lab in enumerate(labels):
        for b in basic_names(lab):
            for au in EMFACS_RULES.get(b, ()):
                if au in col:
                    m[r, col[au]] = 1.0
    return m


def signature_matrix(
    labels: list[str],
    basics: list[str],
    aus: tuple[int, ...] = AFFWILD2_AUS,
    *,
    normalize: bool = True,
) -> np.ndarray:
    s = np.concatenate([basic_matrix(labels, basics), au_matrix(labels, aus)], axis=1)
    if normalize:
        norms = np.linalg.norm(s, axis=1, keepdims=True)
        s = np.divide(s, norms, out=np.zeros_like(s), where=norms > 0)
    return s


def emfacs_coverage(labels: list[str], aus: tuple[int, ...] = AFFWILD2_AUS) -> dict[str, object]:
    au_rows = au_matrix(labels, aus)
    covered = [b for b in EMFACS_RULES if EMFACS_RULES[b]]
    return {
        "au_set": list(aus),
        "emfacs_categories_with_rules": sorted(covered),
        "emfacs_categories_without_rules": [*sorted(EMFACS_UNCOVERED), "neutral"],
        "classes_with_no_au_prior": [
            lab for lab, row in zip(labels, au_rows, strict=True) if not row.any()
        ],
    }


def scramble_signature(signature: np.ndarray, seed: int = 0) -> np.ndarray:
    sig = np.asarray(signature, dtype=np.float32)
    n = sig.shape[0]
    distinct = np.unique(sig, axis=0).shape[0]
    if distinct < 2:
        raise ValueError(
            f"signature has {distinct} distinct row(s); permuting it changes nothing, so "
            f"the scrambled control would be identical to the real one and could not fail."
        )

    rng = np.random.default_rng(seed)
    for _ in range(1000):
        perm = rng.permutation(n)
        if not any(
            np.array_equal(sig[perm[i]], sig[i])
            for i in range(n)
            if np.unique(sig[np.all(sig == sig[i], axis=1)], axis=0).shape[0] == 1
            and int(np.all(sig == sig[i], axis=1).sum()) == 1
        ):
            return sig[perm]
    raise ValueError(
        "could not find a fixed-point-free permutation of the signature matrix."
    )
