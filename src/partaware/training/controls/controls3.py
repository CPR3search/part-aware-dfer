from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from partaware.paths import WS

from partaware.training.controls import controls2 as C2
from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB

DEV = "cuda"


class EP(nn.Module):

    def __init__(self, do, n_classes, d, M=32):
        super().__init__()
        self.M, self.do = M, do
        self.q = nn.Parameter(0.02 * torch.randn(M, d))
        self.v = nn.Linear(d, M * do, bias=False)
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(M * do, n_classes)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        a = torch.softmax(x @ self.q.t(), dim=1)
        v = self.v(x).reshape(x.shape[0], x.shape[1], self.M, self.do)
        y = (a.unsqueeze(-1) * v).sum(1).flatten(1)
        return self.fc(self.drop(y))


def ep(x, y, budget, seed, n, init, M=32):
    d = x.shape[-1]
    return C2.train_custom(lambda w: EP(w, n, d, M), x, y, budget, seed, n, "ce", init)


def mae_arms(config, data, budget, seed, n):
    R, W = data["region"], data["rows"]
    if config == "C3":
        pooled = C2.lp(RL.train("pooled", R[0], R[1], budget, seed, n, "ce", seed, DEV), R[2])
        q = [C2.lp(ep(x[0], x[1], budget // 2, seed, n, seed + 1000 * i), x[2]) for i, x in enumerate((R, W, R, W))]
        return {"pooled": pooled, "quad_ep": torch.stack(q).mean(0)}
    return {
        "ep_region": C2.lp(ep(R[0], R[1], budget, seed, n, seed), R[2]),
        "ep_patch": C2.lp(ep(W[0], W[1], budget, seed, n, seed), W[2]),
        "ep4_region": C2.lp(ep(R[0], R[1], budget, seed, n, seed, M=4), R[2]),
    }


def vit_arms(xtr, ytr, xte, budget, seed, n):
    def tr(kind, Rb, b, init):
        return RB.train(kind, Rb, xtr, ytr, b, seed, init, n, loss="ce")

    out = {"pooled": C2.lp(tr("pool", 0, budget, seed), [xte]), "band2": C2.lp(tr("band", 2, budget, seed), [xte])}
    q, qp, qe = [], [], []
    for i, Rb in enumerate((2, 4, 2, 4)):
        init = seed + 1000 * i
        q.append(C2.lp(tr("band", Rb, budget // 2, init), [xte]))
        qp.append(C2.lp(tr("pool", 0, budget // 2, init), [xte]))
        qe.append(C2.lp(ep(xtr, ytr, budget // 2, seed, n, init), [xte]))
    out["quad"], out["quad_pooled"], out["quad_ep"] = (torch.stack(v).mean(0) for v in (q, qp, qe))
    out["ep"] = C2.lp(ep(xtr, ytr, budget, seed, n, seed), [xte])
    out["ep4"] = C2.lp(ep(xtr, ytr, budget, seed, n, seed, M=4), [xte])
    return out


def width_arms(xtr, ytr, xte, budget, seed, n):
    return {"pooled2x": C2.lp(RB.train("pool", 0, xtr, ytr, 2 * budget, seed, seed, n, loss="ce"), [xte])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=("C3", "S3", "V3", "W3"), required=True)
    ap.add_argument("--model", choices=("vjepa2", "pecore"), default=None, help="configs V3, W3")
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    ap.add_argument("--limit-splits", type=int, default=0, help="smoke test: stop after N (split, seed)")
    args = ap.parse_args()
    tag = args.config + (f"_{args.model}" if args.model else "")
    dest = WS / "analysis" / f"controls3_{tag}.json"
    out = json.loads(dest.read_text()) if dest.exists() and not args.limit_splits else {"config": args.config, "model": args.model, "corpora": {}}
    (WS / "analysis" / "preds3").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for corpus in args.corpora.split(","):
        res, preds, done = {}, {}, 0
        if args.config in ("V3", "W3"):
            gen = ((s, seeds, {"x": (xtr, ytr, xte, yte)}, n, RB.budget_for(xtr.shape[-1], n))
                   for s, seeds, (xtr, ytr, xte, yte), n in RB.splits(corpus, args.model))
        else:
            gen = RL.splits(corpus, "", views=args.config == "C3")
        for split_id, seeds, data, n, budget in gen:
            if args.config not in ("V3", "W3"):
                for k in data:
                    if not isinstance(data[k][2], list):
                        data[k] = (data[k][0], data[k][1], [data[k][2]], data[k][3])
                yte = data["region"][3].cpu().numpy()
            else:
                yte = data["x"][3].cpu().numpy()
            for seed in seeds:
                if args.config in ("V3", "W3"):
                    xtr, ytr, xte, _ = data["x"]
                    arms = (vit_arms if args.config == "V3" else width_arms)(xtr, ytr, xte, budget, seed, n)
                else:
                    arms = mae_arms(args.config, data, budget, seed, n)
                for a, l in arms.items():
                    p = l.argmax(1).cpu().numpy()
                    r = res.setdefault(a, {"uar": [], "war": [], "split": [], "seed": []})
                    r["uar"].append(RL.uar(yte, p, n)), r["war"].append(100 * float((p == yte).mean()))
                    r["split"].append(int(split_id)), r["seed"].append(int(seed))
                    preds[f"{a}__split{split_id}__s{seed}"] = l.cpu().numpy().astype(np.float32)
                preds[f"y__split{split_id}"] = yte
                done += 1
                print(tag, corpus, split_id, seed, " ".join(f"{a} {res[a]['uar'][-1]:.2f}" for a in res),
                      f"({time.time() - t0:.0f}s)", flush=True)
                if args.limit_splits and done >= args.limit_splits:
                    break
            if args.limit_splits and done >= args.limit_splits:
                break
        if args.limit_splits:
            print("smoke", corpus, {a: round(float(np.mean(r["uar"])), 2) for a, r in res.items()})
            continue
        out["corpora"][corpus] = res
        dest.write_text(json.dumps(out, indent=1))
        np.savez_compressed(WS / "analysis" / "preds3" / f"{tag}_{corpus}.npz", **preds)
        print(tag, corpus, " ".join(f"{a} {np.mean(r['uar']):.2f}/{np.mean(r['war']):.2f}" for a, r in res.items()),
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
