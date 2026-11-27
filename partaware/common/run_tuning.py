from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

from partaware.paths import WS

from partaware.training.controls import controls2 as C2
from partaware.training.controls import controls3 as C3
from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB

T = RL.T
DEV = "cuda"
DEFAULT = (T.LR, T.WD, T.EPOCHS)
GRID = list(itertools.product((3e-4, 1e-3, 3e-3), (0.05, 0.5), (30, 60, 120)))
ARMS = ("mean", "part", "ep")


def fit(enc, arm, xtr, ytr, b, seed, n, cfg):
    T.LR, T.WD, T.EPOCHS = cfg
    try:
        if arm == "ep":
            return C3.ep(xtr, ytr, b, seed, n, seed), (lambda t: t)
        if enc == "maedfer":
            if arm == "mean":
                return RL.train("pooled", C2.flat(xtr), ytr, b, seed, n, "ce", seed, DEV), C2.flat
            return RL.train("rows5", xtr, ytr, b, seed, n, "ce", seed, DEV), (lambda t: t)
        kind, R = ("pool", 0) if arm == "mean" else ("band", 4)
        return RB.train(kind, R, xtr, ytr, b, seed, seed, n, loss="ce"), (lambda t: t)
    finally:
        T.LR, T.WD, T.EPOCHS = DEFAULT


def score(h, f, xte, yte, n):
    views = xte if isinstance(xte, list) else [xte]
    p = C2.lp(h, views, f).argmax(1).cpu().numpy()
    y = yte.cpu().numpy()
    return RL.uar(y, p, n), 100 * float((p == y).mean())


def inner_split(y, frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    y = y.cpu().numpy()
    va = np.concatenate([rng.permutation(np.flatnonzero(y == c))[: int(round(frac * (y == c).sum()))] for c in np.unique(y)])
    tr = np.setdiff1d(np.arange(len(y)), va)
    return tr, np.sort(va)


def gen(enc, corpus):
    if enc == "maedfer":
        for s, seeds, d, n, b in RL.splits(corpus, "", views=False):
            yield s, seeds, d["rows"], n, b
    else:
        for s, seeds, W, n in RB.splits(corpus, enc):
            yield s, seeds, W, n, RB.budget_for(W[0].shape[-1], n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=("maedfer", "vjepa2", "pecore"), required=True)
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    args = ap.parse_args()
    dest = WS / "analysis" / f"tuning_{args.encoder}.json"
    out = json.loads(dest.read_text()) if dest.exists() else {"encoder": args.encoder, "grid": GRID, "default": DEFAULT, "corpora": {}}
    t0 = time.time()
    for corpus in args.corpora.split(","):
        rec = out["corpora"].setdefault(corpus, {})
        if "selected" not in rec:
            s, _, W, n, b = next(gen(args.encoder, corpus))
            tr, va = inner_split(W[1])
            xtr, ytr = W[0][tr], W[1][tr]
            xva, yva = W[0][va], W[1][va]
            sel = {}
            for arm in ARMS:
                rows = []
                for cfg in GRID:
                    h, f = fit(args.encoder, arm, xtr, ytr, b, 0, n, cfg)
                    rows.append((score(h, f, xva, yva, n)[0], cfg))
                best = max(r[0] for r in rows)
                tied = [c for u, c in rows if u == best]
                pick = tuple(DEFAULT) if tuple(DEFAULT) in map(tuple, tied) else min(tied, key=lambda c: c[2])
                sel[arm] = {"config": list(pick), "inner_uar": best, "grid_uar": [[u, list(c)] for u, c in rows]}
                print(args.encoder, corpus, arm, "selected", pick, f"{best:.2f}", f"({time.time() - t0:.0f}s)", flush=True)
            rec["selected"], rec["inner_split"] = sel, {"fold": int(s), "n_train": int(len(tr)), "n_val": int(len(va))}
            dest.write_text(json.dumps(out, indent=1))
        res = {a: {"uar": [], "war": [], "split": [], "seed": []} for a in ARMS}
        for s, seeds, W, n, b in gen(args.encoder, corpus):
            for seed in seeds:
                for arm in ARMS:
                    h, f = fit(args.encoder, arm, W[0], W[1], b, seed, n, tuple(rec["selected"][arm]["config"]))
                    u, w = score(h, f, W[2], W[3], n)
                    r = res[arm]
                    r["uar"].append(u), r["war"].append(w), r["split"].append(int(s)), r["seed"].append(int(seed))
                print(args.encoder, corpus, s, seed, " ".join(f"{a} {res[a]['uar'][-1]:.2f}" for a in ARMS), f"({time.time() - t0:.0f}s)", flush=True)
        rec["test"] = res
        dest.write_text(json.dumps(out, indent=1))
        print("SUMMARY", args.encoder, corpus, " ".join(f"{a} {np.mean(res[a]['uar']):.2f}" for a in ARMS), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
