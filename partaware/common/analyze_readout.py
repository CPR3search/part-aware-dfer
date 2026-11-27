from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from partaware.paths import WS
SRC = WS

from partaware.common import probe_token_head as P
from dfer.data.mafw import label_vocabulary, read_fold

from partaware.paths import DATA_ROOT as ROOT
HEADS = SRC / "weights" / "probe-heads"
TAG = "maedfer_vox2_aligned"
CORPORA = {"MAFW": 135179, "DFEW": 134151}
SEEDS, FOLDS, DROPOUT = (0, 1, 2), range(5), 0.1
DFEW_NAMES = {"1": "happy", "2": "sad", "3": "neutral", "4": "angry", "5": "surprise", "6": "disgust", "7": "fear"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_head(corpus, arm, budget, fold, seed, dim, n_classes):
    path = HEADS / f"{corpus}_{TAG}_{arm}_b{budget}_fold{fold}_seed{seed}.pt"
    rec = Path(str(path) + ".sha256")
    if rec.exists() and rec.read_text().split()[0] != sha256(path):
        raise SystemExit(f"sha256 mismatch: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    with torch.random.fork_rng(devices=[]):
        head, hidden = P.Heads.build(arm, dim, n_classes, budget, DROPOUT)
    if hidden != ck["hidden"]:
        raise SystemExit(f"{path.name}: rebuilt width {hidden} != saved {ck['hidden']}")
    head.load_state_dict(ck["state_dict"])
    return head.eval(), ck["uar"]


def recall(y, p, n):
    return np.array([float((p[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(n)])


def setsplit_parts(head, x):
    z = head.proj(x.reshape(x.shape[0], 4, 2, x.shape[-1]))
    z = torch.cat([z.mean(1), z.amax(1), z.std(1, unbiased=False)], dim=-1)
    return z, head.net


def main() -> None:
    torch.set_num_threads(8)
    out: dict = {"source_commit": None, "corpora": {}}
    try:
        import subprocess

        out["source_commit"] = subprocess.check_output(
            ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        pass
    for corpus, budget in CORPORA.items():
        d = P.token_dir(ROOT, TAG, corpus)
        tok = np.load(d / "tokens.npy")
        stems = [str(s) for s in np.load(d / "clip_ids.npy")]
        pos = {s: i for i, s in enumerate(stems)}
        if corpus == "DFEW":
            vocab = sorted({lab for k in FOLDS for r in P.dfew_fold(ROOT, k).values() for _, lab in r}, key=int)
            names = [DFEW_NAMES[v] for v in vocab]
            reader, key = (lambda k: P.dfew_fold(ROOT, k)), (lambda c: c)
        else:
            vocab = label_vocabulary(ROOT, 5, "single")
            names = [v.lower() for v in vocab]
            reader, key = (lambda k: read_fold(ROOT, k, "single")), (lambda c: Path(c).stem)
        index = {lab: i for i, lab in enumerate(vocab)}
        n = len(vocab)
        rec = {k: [] for k in ("pooled", "setsplit", "occ_upper", "occ_lower")}
        agree = {"upper_occluded": [], "lower_occluded": []}
        repro = []
        support = np.zeros(n)
        for fold in FOLDS:
            rows = reader(fold)

            def pack(part):
                idx = np.array([pos[key(c)] for c, _ in rows[part]])
                y = np.array([index[lab] for _, lab in rows[part]])
                return torch.from_numpy(tok[idx]).float(), y

            xtr, _ = pack("train")
            xte, yte = pack("test")
            support += np.bincount(yte, minlength=n)
            for seed in SEEDS:
                for arm in ("pooled", "setsplit"):
                    head, saved = load_head(corpus, arm, budget, fold, seed, tok.shape[-1], n)
                    with torch.no_grad():
                        pred = head(xte).argmax(1).numpy()
                    r = recall(yte, pred, n)
                    repro.append(abs(100 * np.nanmean(r) - saved))
                    rec[arm].append(r)
                    if arm != "setsplit":
                        continue
                    with torch.no_grad():
                        ztr, net = setsplit_parts(head, xtr)
                        zte, _ = setsplit_parts(head, xte)
                        mu = ztr.mean(0)
                        for b, name in ((0, "upper"), (1, "lower")):
                            z = zte.clone()
                            z[:, b] = mu[b]
                            p_occ = net(z.flatten(1)).argmax(1).numpy()
                            rec[f"occ_{name}"].append(recall(yte, p_occ, n))
                            agree[f"{name}_occluded"].append(float((p_occ == pred).mean()))
        worst = max(repro)
        if worst > 0.05:
            raise SystemExit(f"{corpus}: a reloaded head misses its saved UAR by {worst:.3f} points")
        arr = {k: np.stack(v) for k, v in rec.items()}
        out["corpora"][corpus] = {
            "classes": names,
            "test_support": support.astype(int).tolist(),
            "n_heads_per_arm": len(rec["setsplit"]),
            "max_abs_uar_reproduction_error": worst,
            "uar": {k: float(100 * np.nanmean(v)) for k, v in arr.items()},
            "recall_mean": {k: (100 * np.nanmean(v, 0)).tolist() for k, v in arr.items()},
            "recall_std": {k: (100 * np.nanstd(v, 0)).tolist() for k, v in arr.items()},
            "prediction_agreement_with_full": {k: float(100 * np.mean(v)) for k, v in agree.items()},
            "delta_mean": {
                "gain_over_pooled": (100 * np.nanmean(arr["setsplit"] - arr["pooled"], 0)).tolist(),
                "upper_occluded": (100 * np.nanmean(arr["occ_upper"] - arr["setsplit"], 0)).tolist(),
                "lower_occluded": (100 * np.nanmean(arr["occ_lower"] - arr["setsplit"], 0)).tolist(),
            },
            "delta_std": {
                "gain_over_pooled": (100 * np.nanstd(arr["setsplit"] - arr["pooled"], 0)).tolist(),
                "upper_occluded": (100 * np.nanstd(arr["occ_upper"] - arr["setsplit"], 0)).tolist(),
                "lower_occluded": (100 * np.nanstd(arr["occ_lower"] - arr["setsplit"], 0)).tolist(),
            },
        }
        c = out["corpora"][corpus]
        print(corpus, "repro err", round(worst, 4), {k: round(v, 2) for k, v in c["uar"].items()})
    dest = WS / "analysis" / "readout_analysis.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
