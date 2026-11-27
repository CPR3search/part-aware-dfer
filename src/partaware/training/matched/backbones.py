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

from partaware.common import analyze_readout as A
from partaware.training.matched import ferv39k as T
from partaware.common.run_pilots import build, mlp, sym

P = A.P
DEV = "cuda"
R_PROJ, TAU = 64, 1.0


class Band(nn.Module):
    def __init__(self, h, n_classes, R, d):
        super().__init__()
        self.R = R
        self.w = nn.Linear(d, R_PROJ)
        self.net = mlp(3 * R_PROJ * R, h, n_classes)

    def forward(self, x):
        b, t, rows, d = x.shape
        z = self.w(x.reshape(b, t, self.R, rows // self.R, d).mean(3))
        return self.net(sym(z, 1).flatten(1))


class Pool(nn.Module):
    def __init__(self, h, n_classes, d):
        super().__init__()
        self.net = mlp(d, h, n_classes)

    def forward(self, x):
        return self.net(x.reshape(x.shape[0], -1, x.shape[-1]).mean(1))


def budget_for(d, n_classes):
    return 2 * d + 256 * (d + n_classes + 1) + n_classes


def train(kind, R, xtr, ytr, budget, seed, init_seed, n_classes, loss="la"):
    d = xtr.shape[-1]
    fac = (lambda h: Band(h, n_classes, R, d)) if kind == "band" else (lambda h: Pool(h, n_classes, d))
    torch.manual_seed(init_seed)
    head, _ = build(fac, budget)
    head = head.to(DEV)
    prior = torch.bincount(ytr, minlength=n_classes).float() / len(ytr)
    off = TAU * torch.log(prior.clamp_min(1e-12)) if loss == "la" else 0.0
    opt = torch.optim.AdamW(head.parameters(), lr=T.LR, weight_decay=T.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T.EPOCHS)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    for _ in range(T.EPOCHS):
        head.train()
        perm = torch.randperm(len(ytr), generator=g).to(DEV)
        for s0 in range(0, len(perm), T.BATCH):
            b = perm[s0 : s0 + T.BATCH]
            loss = nn.functional.cross_entropy(head(xtr[b].float()) + off, ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return head.eval()


def splits(corpus, model):
    tag = f"{model}_final_rows"
    if corpus == "FERv39k":
        tok, ids = T.load(tag)
        pos = {c: i for i, c in enumerate(ids)}
        xtr, ytr = T.pack(tok, pos, T.split("train"), "cpu")
        xte, yte = T.pack(tok, pos, T.split("test"), "cpu")
        yield 0, T.SEEDS, (xtr.half().to(DEV), ytr.to(DEV), xte.half().to(DEV), yte.to(DEV)), len(T.CLASSES)
        return
    d = P.token_dir(A.ROOT, tag, corpus)
    tok = np.load(d / "tokens.npy", mmap_mode="r")
    pos = {str(s): i for i, s in enumerate(np.load(d / "clip_ids.npy"))}
    if corpus == "DFEW":
        vocab = sorted({lab for f in A.FOLDS for r in P.dfew_fold(A.ROOT, f).values() for _, lab in r}, key=int)
        reader, key = (lambda f: P.dfew_fold(A.ROOT, f)), (lambda c: c)
    else:
        vocab = A.label_vocabulary(A.ROOT, 5, "single")
        reader, key = (lambda f: A.read_fold(A.ROOT, f, "single")), (lambda c: Path(c).stem)
    index = {lab: i for i, lab in enumerate(vocab)}
    for fold in A.FOLDS:
        rows = reader(fold)

        def pack(part):
            idx = np.array([pos[key(c)] for c, _ in rows[part]])
            y = torch.tensor([index[lab] for _, lab in rows[part]], device=DEV)
            return torch.from_numpy(np.ascontiguousarray(tok[idx])).to(DEV), y

        yield fold, A.SEEDS, (*pack("train"), *pack("test")), len(vocab)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("vjepa2", "pecore"))
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    args = ap.parse_args()
    dest = WS / "analysis" / f"backbones_{args.model}.json"
    out = json.loads(dest.read_text()) if dest.exists() else {"model": args.model, "corpora": {}}
    t0 = time.time()
    for corpus in args.corpora.split(","):
        arms = ("pooled", "pooled2x", "band2", "band4", "dual", "quad", "quad_pooled")
        res = {a: {"uar": [], "war": [], "split": [], "seed": []} for a in arms}
        for split_id, seeds, (xtr, ytr, xte, yte), n in splits(corpus, args.model):
            B = budget_for(xtr.shape[-1], n)
            y = yte.cpu().numpy()
            for seed in seeds:
                lp = {}

                def run(name, kind, R, budget, init):
                    h = train(kind, R, xtr, ytr, budget, seed, init, n)
                    with torch.no_grad():
                        lp[name] = torch.log_softmax(h(xte.float()), -1)

                run("pooled", "pool", 0, B, seed)
                run("pooled2x", "pool", 0, 2 * B, seed)
                run("band2", "band", 2, B, seed)
                run("band4", "band", 4, B, seed + 1000)
                lp["dual"] = (lp["band2"] + lp["band4"]) / 2
                q, qp = [], []
                for i, R in enumerate((2, 4, 2, 4)):
                    run(f"q{i}", "band", R, B // 2, seed + 1000 * i)
                    run(f"qp{i}", "pool", 0, B // 2, seed + 1000 * i)
                    q.append(lp[f"q{i}"]), qp.append(lp[f"qp{i}"])
                lp["quad"], lp["quad_pooled"] = torch.stack(q).mean(0), torch.stack(qp).mean(0)
                for a in arms:
                    p = lp[a].argmax(1).cpu().numpy()
                    r = res[a]
                    r["uar"].append(100 * float(np.mean([(p[y == c] == c).mean() for c in range(n) if (y == c).any()])))
                    r["war"].append(100 * float((p == y).mean()))
                    r["split"].append(split_id), r["seed"].append(seed)
        out["corpora"][corpus] = res
        dest.write_text(json.dumps(out, indent=1))
        print(args.model, corpus, " ".join(f"{a} {np.mean(r['uar']):.2f}/{np.mean(r['war']):.2f}" for a, r in res.items()),
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
