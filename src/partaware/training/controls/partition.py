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
from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB

CONTIG = (0, 1, 2, 3)
INTER = (0, 2, 4, 6)


def canon(g):
    g = tuple(sorted(g))
    return g if 0 in g else tuple(sorted(set(range(8)) - set(g)))


CANDIDATES = sorted({canon(g) for g in itertools.combinations(range(8), 4)} - {canon(CONTIG), canon(INTER)})
assert len(CANDIDATES) == 33, len(CANDIDATES)


def random_group(seed):
    return CANDIDATES[int(np.random.default_rng(1000 + seed).integers(len(CANDIDATES)))]


def order(group):
    rest = tuple(r for r in range(8) if r not in group)
    return list(group) + list(rest)


def arms(xtr, ytr, xte, budget, seed, n):
    def band2(perm):
        h = RB.train("band", 2, xtr[:, :, perm], ytr, budget, seed, seed, n, loss="ce")
        return C2.lp(h, [xte[:, :, perm]])

    return {"pooled": C2.lp(RB.train("pool", 0, xtr, ytr, budget, seed, seed, n, loss="ce"), [xte]),
            "band1": C2.lp(RB.train("band", 1, xtr, ytr, budget, seed, seed, n, loss="ce"), [xte]),
            "band2": band2(order(CONTIG)),
            "band2_interleaved": band2(order(INTER)),
            "band2_random": band2(order(random_group(seed)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("vjepa2", "pecore"), required=True)
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    ap.add_argument("--limit-splits", type=int, default=0)
    a = ap.parse_args()
    tag = f"P9_{a.model}"
    dest = WS / "analysis" / f"partition_{tag}.json"
    out = json.loads(dest.read_text()) if dest.exists() and not a.limit_splits else {"model": a.model, "corpora": {}}
    out["random_groups"] = {}
    (WS / "analysis" / "preds9").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for corpus in a.corpora.split(","):
        res, preds, done = {}, {}, 0
        for split_id, seeds, (xtr, ytr, xte, yte), n in RB.splits(corpus, a.model):
            budget = RB.budget_for(xtr.shape[-1], n)
            y = yte.cpu().numpy()
            for seed in seeds:
                out["random_groups"][str(seed)] = list(random_group(seed))
                for k, l in arms(xtr, ytr, xte, budget, seed, n).items():
                    p = l.argmax(1).cpu().numpy()
                    r = res.setdefault(k, {"uar": [], "war": [], "split": [], "seed": []})
                    r["uar"].append(RL.uar(y, p, n)), r["war"].append(100 * float((p == y).mean()))
                    r["split"].append(int(split_id)), r["seed"].append(int(seed))
                    preds[f"{k}__split{split_id}__s{seed}"] = l.cpu().numpy().astype(np.float32)
                preds[f"y__split{split_id}"] = y
                done += 1
                print(tag, corpus, split_id, seed, " ".join(f"{k} {res[k]['uar'][-1]:.2f}" for k in res),
                      f"({time.time() - t0:.0f}s)", flush=True)
                if a.limit_splits and done >= a.limit_splits:
                    break
            if a.limit_splits and done >= a.limit_splits:
                break
        if a.limit_splits:
            continue
        out["corpora"][corpus] = res
        dest.write_text(json.dumps(out, indent=1))
        np.savez_compressed(WS / "analysis" / "preds9" / f"{tag}_{corpus}.npz", **preds)
        print(tag, corpus, " ".join(f"{k} {np.mean(r['uar']):.2f}" for k, r in res.items()), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
