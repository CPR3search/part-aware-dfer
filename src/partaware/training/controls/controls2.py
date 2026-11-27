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

from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB
from partaware.training.matched import ferv39k as T
from partaware.common.run_pilots import build, mlp, sym

DEV = "cuda"
R_PROJ = 64


class AvgAfter(nn.Module):

    def __init__(self, h, n_classes, d):
        super().__init__()
        self.proj = nn.Linear(d, R_PROJ)
        self.net = mlp(3 * R_PROJ, h, n_classes)

    def forward(self, x):
        z = self.proj(x.reshape(x.shape[0], 4, 2, x.shape[-1]))
        return self.net(sym(z, 1).mean(1))


def train_custom(factory, xtr, ytr, budget, seed, n_classes, loss, init_seed):
    torch.manual_seed(init_seed)
    head, _ = build(factory, budget)
    head = head.to(DEV)
    off = 0.0
    if loss == "la":
        prior = torch.bincount(ytr, minlength=n_classes).float() / len(ytr)
        off = RL.TAU * torch.log(prior.clamp_min(1e-12)).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=T.LR, weight_decay=T.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T.EPOCHS)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    crit = nn.CrossEntropyLoss()
    for _ in range(T.EPOCHS):
        head.train()
        perm = torch.randperm(len(ytr), generator=g).to(DEV)
        for s in range(0, len(perm), T.BATCH):
            b = perm[s : s + T.BATCH]
            l = crit(head(xtr[b].float()) + off, ytr[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
        sched.step()
    return head.eval()


def flat(x):
    return x.reshape(x.shape[0], -1, x.shape[-1])


def lp(h, views, f=lambda t: t):
    with torch.no_grad():
        return torch.stack([torch.log_softmax(h(f(v).float()), -1) for v in views]).mean(0)


def mae_arms(config, data, budget, seed, n):
    loss = "la" if config == "L" else "ce"
    R, W = data["region"], data["rows"]
    out = {}
    if config in ("L", "C"):
        q, qp, qtm = [], [], []
        for i, (cache, kind) in enumerate((("region", "setsplit"), ("rows", "rows5"), ("region", "setsplit"), ("rows", "rows5"))):
            xtr, ytr, xte, _ = data[cache]
            q.append(lp(RL.train(kind, xtr, ytr, budget // 2, seed, n, loss, seed + 1000 * i, DEV), xte))
            qp.append(lp(RL.train("pooled", R[0], R[1], budget // 2, seed, n, loss, seed + 1000 * i, DEV), R[2]))
            if cache == "region":
                qtm.append(qp[-1])
            else:
                h = RL.train("pooled", flat(W[0]), W[1], budget // 2, seed, n, loss, seed + 1000 * i, DEV)
                qtm.append(lp(h, W[2], flat))
        out["quad"], out["quad_pooled"], out["quad_pooled_tm"] = (torch.stack(v).mean(0) for v in (q, qp, qtm))
        return out
    tr = lambda kind, x, b, init, f=lambda t: t: RL.train(kind, f(x[0]), x[1], b, seed, n, "ce", init, DEV)
    out["setsplit"] = lp(tr("setsplit", R, budget, seed), R[2])
    out["pooled"] = lp(tr("pooled", R, budget, seed), R[2])
    out["pair_part"] = (out["setsplit"] + lp(tr("setsplit", R, budget, seed + 1000), R[2])) / 2
    out["pair_pooled"] = (out["pooled"] + lp(tr("pooled", R, budget, seed + 1000), R[2])) / 2
    out["pair_pooled_tm"] = (out["pooled"] + lp(tr("pooled", W, budget, seed + 1000, flat), W[2], flat)) / 2
    d = R[0].shape[-1]
    h = train_custom(lambda w: AvgAfter(w, n, d), R[0], R[1], budget, seed, n, "ce", seed)
    out["avg_after"] = lp(h, R[2])
    out["patch_p1"] = lp(tr("rows1", W, budget, seed), W[2])
    out["patch_p5"] = lp(tr("rows5", W, budget, seed), W[2])
    return out


def vit_arms(xtr, ytr, xte, budget, seed, n):
    q, qp = [], []
    for i, R in enumerate((2, 4, 2, 4)):
        for kind, acc in (("band", q), ("pool", qp)):
            h = RB.train(kind, R if kind == "band" else 0, xtr, ytr, budget // 2, seed, seed + 1000 * i, n)
            with torch.no_grad():
                acc.append(torch.log_softmax(h(xte.float()), -1))
    return {"quad": torch.stack(q).mean(0), "quad_pooled": torch.stack(qp).mean(0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=("L", "C", "S", "V"), required=True)
    ap.add_argument("--model", choices=("vjepa2", "pecore"), default=None, help="config V only")
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    ap.add_argument("--limit-splits", type=int, default=0, help="smoke test: stop after N (split, seed)")
    args = ap.parse_args()
    tag = args.config + (f"_{args.model}" if args.model else "")
    dest = WS / "analysis" / f"controls2_{tag}.json"
    out = json.loads(dest.read_text()) if dest.exists() and not args.limit_splits else {"config": args.config, "model": args.model, "corpora": {}}
    (WS / "analysis" / "preds2").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for corpus in args.corpora.split(","):
        res, preds, done = {}, {}, 0
        if args.config == "V":
            gen = ((s, seeds, {"x": (xtr, ytr, xte, yte)}, n, RB.budget_for(xtr.shape[-1], n))
                   for s, seeds, (xtr, ytr, xte, yte), n in RB.splits(corpus, args.model))
        else:
            gen = RL.splits(corpus, "", views=args.config in ("L", "C"))
        for split_id, seeds, data, n, budget in gen:
            if args.config != "V":
                for k in data:
                    if not isinstance(data[k][2], list):
                        data[k] = (data[k][0], data[k][1], [data[k][2]], data[k][3])
                yte = data["region"][3].cpu().numpy()
            else:
                yte = data["x"][3].cpu().numpy()
            for seed in seeds:
                if args.config == "V":
                    xtr, ytr, xte, _ = data["x"]
                    arms = vit_arms(xtr, ytr, xte, budget, seed, n)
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
        np.savez_compressed(WS / "analysis" / "preds2" / f"{tag}_{corpus}.npz", **preds)
        print(tag, corpus, " ".join(f"{a} {np.mean(r['uar']):.2f}/{np.mean(r['war']):.2f}" for a, r in res.items()),
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
