from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch.nn as nn

from partaware.paths import WS

from partaware.training.controls import controls2 as C2
from partaware.training.controls import controls3 as C3
from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB
from partaware.training.matched import ferv39k as T
from partaware.common.run_pilots import mlp, sym

OUT = WS / "analysis" / "paa"
SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class Whole(nn.Module):

    def __init__(self, h, n_classes, d, r, stats):
        super().__init__()
        self.stats = stats
        self.w = nn.Linear(d, r)
        self.net = mlp((3 if stats == "sym" else 1) * r, h, n_classes)

    def forward(self, x):
        z = self.w(x.mean(2))
        return self.net(sym(z, 1) if self.stats == "sym" else z.mean(1))


class PartsMean(nn.Module):

    def __init__(self, h, n_classes, d, R=2):
        super().__init__()
        self.R = R
        self.w = nn.Linear(d, RB.R_PROJ)
        self.net = mlp(RB.R_PROJ * R, h, n_classes)

    def forward(self, x):
        b, t, rows, d = x.shape
        z = self.w(x.reshape(b, t, self.R, rows // self.R, d).mean(3))
        return self.net(z.mean(1).flatten(1))


def nparams(h):
    return int(sum(p.numel() for p in h.parameters() if p.requires_grad))


def score(res, k, y, l, sp, seed, n, h):
    p = l.argmax(1).cpu().numpy()
    r = res.setdefault(k, {"uar": [], "split": [], "seed": [], "params": []})
    r["uar"].append(RL.uar(y, p, n)), r["split"].append(int(sp)), r["seed"].append(int(seed)), r["params"].append(nparams(h))


def cw(model):
    ref = json.loads((WS / "analysis" / f"controls5_A5_{model}.json").read_text())["corpora"]
    out, t0 = {"exp": "cw", "model": model, "script_sha256": SHA, "corpora": {}}, time.time()
    for corpus in ("MAFW", "DFEW", "FERv39k"):
        R0 = ref[corpus]["band2"]
        stored = {(s, e): u for u, s, e in zip(R0["uar"], R0["split"], R0["seed"])}
        res = {}
        for sp, seeds, (xtr, ytr, xte, yte), n in RB.splits(corpus, model):
            B = RB.budget_for(xtr.shape[-1], n)
            d = xtr.shape[-1]
            y = yte.cpu().numpy()
            for seed in seeds:
                h = RB.train("band", 2, xtr, ytr, B, seed, seed, n, loss="ce")
                score(res, "band2", y, C2.lp(h, [xte]), sp, seed, n, h)
                if abs(res["band2"]["uar"][-1] - stored[(int(sp), int(seed))]) > 1e-9:
                    raise SystemExit(f"{model} {corpus} split {sp} seed {seed}: band2 does not reproduce controls5")
                for k, fac in (("band1w", lambda w: Whole(w, n, d, 128, "sym")), ("band2m", lambda w: PartsMean(w, n, d)),
                               ("band1mw", lambda w: Whole(w, n, d, 128, "mean"))):
                    h = C2.train_custom(fac, xtr, ytr, B, seed, n, "ce", seed)
                    score(res, k, y, C2.lp(h, [xte]), sp, seed, n, h)
                print(model, corpus, sp, seed, " ".join(f"{k} {v['uar'][-1]:.2f}/{v['params'][-1]}" for k, v in res.items()),
                      f"B {B} ({time.time() - t0:.0f}s)", flush=True)
        out["corpora"][corpus] = res
    (OUT / f"r13_cw_{model}.json").write_text(json.dumps(out, indent=1))


def ce(model):
    from partaware.training import crema as RC

    stored = json.loads((OUT / f"crema_{model}.json").read_text())["results"]["ep"]
    st = {(s, e): u for u, s, e in zip(stored["uar"], stored["split"], stored["seed"])}
    n = 6
    d = 512 if model == "maedfer" else 1024
    budget = RB.budget_for(d, n)
    keys = ("region", "rows", "region", "rows") if model == "maedfer" else ("x",) * 4
    res, extra, t0 = {}, {}, time.time()

    def ens(data, seed, lr):
        T.LR = lr
        heads = []
        for i, k in enumerate(keys):
            xtr, ytr = data[k][0], data[k][1]
            heads.append((C3.ep(xtr, ytr, budget // 2, seed, n, seed + 1000 * i), k))
        T.LR = 1e-3
        return heads

    def lp(heads, data, part):
        import torch
        if part == "test":
            return torch.stack([C2.lp(h, data[k][2]) for h, k in heads]).mean(0)
        return torch.stack([C2.lp(h, [data[k][0][: len(data[k][1]) // (2 if model == "maedfer" else 1)]]) for h, k in heads]).mean(0)

    for fold, data, te in RC.splits(model):
        yte = next(iter(data.values()))[3].cpu().numpy()
        for seed in (0, 1, 2):
            if fold == 0 and seed == 0:
                h1 = ens(data, seed, 1e-3)
                u = RL.uar(yte, lp(h1, data, "test").argmax(1).cpu().numpy(), n)
                if abs(u - st[(0, 0)]) > 1e-9:
                    raise SystemExit(f"{model}: EP at lr 1e-3 does not reproduce the stored E-A run ({u} vs {st[(0, 0)]})")
                ytr = next(iter(data.values()))[1]
                ytr = ytr[: len(ytr) // (2 if model == "maedfer" else 1)].cpu().numpy()
                extra["train_uar_lr1e-3"] = RL.uar(ytr, lp(h1, data, "train").argmax(1).cpu().numpy(), n)
            h = ens(data, seed, 3e-4)
            u = RL.uar(yte, lp(h, data, "test").argmax(1).cpu().numpy(), n)
            r = res.setdefault("ep_lr3e-4", {"uar": [], "split": [], "seed": []})
            r["uar"].append(u), r["split"].append(int(fold)), r["seed"].append(int(seed))
            if fold == 0 and seed == 0:
                extra["train_uar_lr3e-4"] = RL.uar(ytr, lp(h, data, "train").argmax(1).cpu().numpy(), n)
            print(model, fold, seed, f"ep_lr3e-4 {u:.2f} (stored lr1e-3 {st[(fold, seed)]:.2f}) ({time.time() - t0:.0f}s)", flush=True)
    (OUT / f"r13_ce_{model}.json").write_text(json.dumps({"exp": "ce", "model": model, "script_sha256": SHA, "budget": budget,
                                                         "results": res, "extra": extra}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=("cw", "ce"), required=True)
    ap.add_argument("--model", choices=("maedfer", "vjepa2", "pecore"), required=True)
    a = ap.parse_args()
    cw(a.model) if a.exp == "cw" else ce(a.model)
