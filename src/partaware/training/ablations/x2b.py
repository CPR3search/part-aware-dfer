from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch.nn as nn

from partaware.paths import WS

from partaware.training.ablations import x as X
from partaware.common.stats_crema import crt, holm

OUT = X.OUT
CELLS = [(m, c) for m in ("vjepa2", "pecore") for c in ("MAFW", "DFEW")]


class R7Head(X.X2Head):
    def __init__(self, h, d, n_classes):
        nn.Module.__init__(self)
        self.arm = "R7"
        self.w = nn.Linear(d, X.R)
        self.net = X.mlp(6 * X.R, h, n_classes)

    def summaries(self, x):
        p = X.parts(x)
        return X.torch.cat([X.sym(self.w(p["ev"]), 1), X.sym(self.w(p["od"]), 1)], -1)


def run(model, corpus):
    ref = json.loads((OUT / f"x2_{model}_{corpus}.json").read_text())["results"]["R4"]
    stored = {(k, s): u for u, k, s in zip(ref["uar"], ref["split"], ref["seed"])}
    res, t0 = {}, time.time()
    for fold, seeds, tr, te, n in X.splits(corpus, model):
        xtr, ytr, _ = tr
        xte = te[0]
        y = te[1].cpu().numpy()
        d = xtr.shape[-1]
        B = X.budget(model, corpus, d, n)
        for seed in seeds:
            h4 = X.C2.train_custom(lambda w: X.X2Head(w, "R4", d, n), xtr, ytr, B, seed, n, "ce", seed)
            X.score(res, "R4", y, X.lp(h4, xte), fold, seed, n, h4)
            if abs(res["R4"]["uar"][-1] - stored[(int(fold), int(seed))]) > 1e-9:
                raise SystemExit(f"{model} {corpus} fold {fold} seed {seed}: R4 does not reproduce stored X2 R4")
            h7 = X.C2.train_custom(lambda w: R7Head(w, d, n), xtr, ytr, B, seed, n, "ce", seed)
            X.score(res, "R7", y, X.lp(h7, xte), fold, seed, n, h7)
            print(model, corpus, fold, seed, f"R4 {res['R4']['uar'][-1]:.2f} R7 {res['R7']['uar'][-1]:.2f}",
                  f"params {res['R4']['params'][-1]} {res['R7']['params'][-1]} budget {B} ({time.time() - t0:.0f}s)",
                  flush=True)
    (OUT / f"x2b_{model}_{corpus}.json").write_text(json.dumps(
        {"model": model, "corpus": corpus, "budget": B, "script_sha256": X.sha(Path(__file__)), "results": res,
         "seconds": time.time() - t0}, indent=1))


def stats():
    fam, out = {}, {}
    for model, corpus in CELLS:
        d = json.loads((OUT / f"x2b_{model}_{corpus}.json").read_text())["results"]
        x2 = json.loads((OUT / f"x2_{model}_{corpus}.json").read_text())["results"]
        cell = lambda r: np.array([np.mean([u for u, k in zip(r["uar"], r["split"]) if k == f]) for f in range(5)])
        assert sorted(zip(d["R7"]["split"], d["R7"]["seed"])) == [(k, s) for k in range(5) for s in (0, 1, 2)]
        e = {"abs": {"R1": float(np.mean(x2["R1"]["uar"])), "R4": float(np.mean(d["R4"]["uar"])),
                     "R7": float(np.mean(d["R7"]["uar"]))},
             "R4-R7": crt(cell(d["R4"]) - cell(d["R7"])), "R7-R1": crt(cell(d["R7"]) - cell(x2["R1"])),
             "params": {a: sorted(set(d[a]["params"])) for a in ("R4", "R7")}}
        fam[f"{model} {corpus}"] = e["R4-R7"]
        out[f"{model} {corpus}"] = e
    adj = holm({k: v["p"] for k, v in fam.items()})
    for k, v in fam.items():
        v["p_holm"], v["reliable"] = adj[k], adj[k] <= 0.05
    rel = [k for k, v in fam.items() if v["reliable"] and v["mean"] > 0]
    if rel:
        out["reading"] = "upper/lower split adds beyond two arbitrary row blocks in: " + ", ".join(rel)
    elif all(-1 < v["lo"] and v["hi"] < 1 for v in fam.values()):
        out["reading"] = "no evidence that the gain is specific to the upper/lower split"
    else:
        out["reading"] = "not resolved"
    (OUT / "x2b_stats.json").write_text(json.dumps(out, indent=1))
    for k in fam:
        e = out[k]
        print(f"{k}: R1 {e['abs']['R1']:.2f} R4 {e['abs']['R4']:.2f} R7 {e['abs']['R7']:.2f} | R4-R7 "
              f"{e['R4-R7']['mean']:+.2f} [{e['R4-R7']['lo']:+.2f},{e['R4-R7']['hi']:+.2f}] holm {e['R4-R7']['p_holm']:.3f}"
              f" | R7-R1 {e['R7-R1']['mean']:+.2f} [{e['R7-R1']['lo']:+.2f},{e['R7-R1']['hi']:+.2f}] | params {e['params']}")
    print("reading:", out["reading"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("vjepa2", "pecore"))
    ap.add_argument("--corpus", choices=("MAFW", "DFEW"))
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    stats() if a.stats else run(a.model, a.corpus)
