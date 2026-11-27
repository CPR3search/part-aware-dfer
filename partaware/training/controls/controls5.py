from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch.nn as nn

from partaware.paths import WS

from partaware.training.controls import controls2 as C2
from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB
from partaware.common.run_pilots import mlp, sym


class BandAvgAfter(nn.Module):

    def __init__(self, h, n_classes, R, d):
        super().__init__()
        self.R = R
        self.w = nn.Linear(d, RB.R_PROJ)
        self.net = mlp(3 * RB.R_PROJ, h, n_classes)

    def forward(self, x):
        b, t, rows, d = x.shape
        z = self.w(x.reshape(b, t, self.R, rows // self.R, d).mean(3))
        return self.net(sym(z, 1).mean(1))


def arms(xtr, ytr, xte, budget, seed, n):
    def tr(kind, R):
        return RB.train(kind, R, xtr, ytr, budget, seed, seed, n, loss="ce")

    d = xtr.shape[-1]
    avg = C2.train_custom(lambda w: BandAvgAfter(w, n, 2, d), xtr, ytr, budget, seed, n, "ce", seed)
    return {"pooled": C2.lp(tr("pool", 0), [xte]), "band1": C2.lp(tr("band", 1), [xte]),
            "band2_avgafter": C2.lp(avg, [xte]), "band2": C2.lp(tr("band", 2), [xte])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("vjepa2", "pecore"), required=True)
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    ap.add_argument("--limit-splits", type=int, default=0)
    a = ap.parse_args()
    tag = f"A5_{a.model}"
    dest = WS / "analysis" / f"controls5_{tag}.json"
    out = json.loads(dest.read_text()) if dest.exists() and not a.limit_splits else {"model": a.model, "corpora": {}}
    (WS / "analysis" / "preds5").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for corpus in a.corpora.split(","):
        res, preds, done = {}, {}, 0
        for split_id, seeds, (xtr, ytr, xte, yte), n in RB.splits(corpus, a.model):
            budget = RB.budget_for(xtr.shape[-1], n)
            y = yte.cpu().numpy()
            for seed in seeds:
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
        np.savez_compressed(WS / "analysis" / "preds5" / f"{tag}_{corpus}.npz", **preds)
        print(tag, corpus, " ".join(f"{k} {np.mean(r['uar']):.2f}" for k, r in res.items()), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
