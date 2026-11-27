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

P = A.P
TAU = 1.0


def uar(y, p, n):
    return 100 * float(np.mean([(p[y == c] == c).mean() for c in range(n) if (y == c).any()]))


def train(kind, xtr, ytr, budget, seed, n_classes, loss, init_seed, device):
    torch.manual_seed(init_seed)
    head, _hidden = P.Heads.build(kind, xtr.shape[-1], n_classes, budget, T.DROPOUT)
    head = head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=T.LR, weight_decay=T.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T.EPOCHS)
    crit = nn.CrossEntropyLoss()
    offset = 0.0
    if loss == "la":
        prior = torch.bincount(ytr, minlength=n_classes).float() / len(ytr)
        offset = TAU * torch.log(prior.clamp_min(1e-12)).to(device)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    for _ in range(T.EPOCHS):
        head.train()
        perm = torch.randperm(len(ytr), generator=g).to(device)
        for s in range(0, len(perm), T.BATCH):
            b = perm[s : s + T.BATCH]
            l = crit(head(xtr[b].float()) + offset, ytr[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
        sched.step()
    return head.eval()


def splits(corpus, sfx, views=False):
    device = "cuda"
    if corpus == "FERv39k":
        vs = ["", "_v1", "_v2", "_v3"] if views else [sfx]
        data = {}
        for k in ("region", "rows"):
            tr_x, tr_y, te_x = [], None, []
            for v in vs:
                tok, ids = T.load("maedfer_vox2_aligned" + v + ("" if k == "region" else "_rows"))
                pos = {c: i for i, c in enumerate(ids)}
                xtr, ytr = T.pack(tok, pos, T.split("train"), "cpu")
                xte, yte = T.pack(tok, pos, T.split("test"), "cpu")
                cast = (lambda t: t.half()) if views else (lambda t: t)
                tr_x.append(cast(xtr)), te_x.append(cast(xte).to(device))
                tr_y = ytr if tr_y is None else torch.cat([tr_y, ytr])
            data[k] = (torch.cat(tr_x).to(device), tr_y.to(device), te_x, yte.to(device))
        yield 0, T.SEEDS, data, len(T.CLASSES), 134151
        return
    budget = A.CORPORA[corpus]
    vs = ([sfx] + (["_v1", "_v2", "_v3"] if corpus == "MAFW" else ["_v1"])) if views else [sfx]
    caches = {}
    for k in ("region", "rows"):
        caches[k] = []
        for v in vs:
            d = P.token_dir(A.ROOT, A.TAG + v + ("" if k == "region" else "_rows"), corpus)
            caches[k].append((np.load(d / "tokens.npy", mmap_mode="r"), {str(s): i for i, s in enumerate(np.load(d / "clip_ids.npy"))}))
    if corpus == "DFEW":
        vocab = sorted({lab for f in A.FOLDS for r in P.dfew_fold(A.ROOT, f).values() for _, lab in r}, key=int)
        reader, key = (lambda f: P.dfew_fold(A.ROOT, f)), (lambda c: c)
    else:
        vocab = A.label_vocabulary(A.ROOT, 5, "single")
        reader, key = (lambda f: A.read_fold(A.ROOT, f, "single")), (lambda c: Path(c).stem)
    index = {lab: i for i, lab in enumerate(vocab)}
    for fold in A.FOLDS:
        rows = reader(fold)
        data = {}
        for k, views_k in caches.items():
            def pack(part, tok, pos):
                idx = np.array([pos[key(c)] for c, _ in rows[part]])
                y = np.array([index[lab] for _, lab in rows[part]], dtype=np.int64)
                return torch.from_numpy(np.ascontiguousarray(tok[idx])), torch.from_numpy(y)
            if len(views_k) == 1:
                xtr, ytr = pack("train", *views_k[0])
                xte, yte = pack("test", *views_k[0])
                data[k] = (xtr.to(device).float(), ytr.to(device), xte.to(device).float(), yte.to(device))
            else:
                tr = [pack("train", *vk) for vk in views_k]
                te = [pack("test", *vk)[0].half().to(device) for vk in views_k]
                yte = pack("test", *views_k[0])[1]
                data[k] = (torch.cat([x.half() for x, _ in tr]).to(device), torch.cat([y for _, y in tr]).to(device), te, yte.to(device))
        yield fold, A.SEEDS, data, len(vocab), budget


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=("ce", "la"), default="ce")
    ap.add_argument("--tags", default="")
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    ap.add_argument("--layer-mean", action="store_true", help="post hoc: average the 4 layers of an _l4 cache (2048 -> 512)")
    ap.add_argument("--views", action="store_true", help="FERv39k: train on 4 views, average 4 test views")
    args = ap.parse_args()
    out = {"views": args.views, "loss": args.loss, "tau": TAU if args.loss == "la" else None, "tags": args.tags, "corpora": {}}
    t0 = time.time()
    for corpus in args.corpora.split(","):
        ARMS_OUT = ("pooled", "setsplit", "pooled2x", "dual", "quad", "quad_pooled")
        res = {a: {"uar": [], "war": [], "split": [], "seed": []} for a in ARMS_OUT}
        for split_id, seeds, data, n, budget in splits(corpus, args.tags, args.views):
            if args.layer_mean:
                def lm(x):
                    return x.reshape(*x.shape[:-1], 4, x.shape[-1] // 4).mean(-2)
                data = {k: (lm(v[0]), v[1], [lm(t) for t in v[2]] if isinstance(v[2], list) else lm(v[2]), v[3]) for k, v in data.items()}
            yte = data["region"][3].cpu().numpy()
            for k in data:
                if not isinstance(data[k][2], list):
                    data[k] = (data[k][0], data[k][1], [data[k][2]], data[k][3])
            for seed in seeds:
                logits = {}
                for arm, cache, kind, b in (("pooled", "region", "pooled", budget), ("setsplit", "region", "setsplit", budget),
                                            ("pooled2x", "region", "pooled", 2 * budget), ("rows5", "rows", "rows5", budget)):
                    xtr, ytr, xte, _ = data[cache]
                    h = train(kind, xtr, ytr, b, seed, n, args.loss, seed, "cuda")
                    with torch.no_grad():
                        logits[arm] = torch.stack([torch.log_softmax(h(v.float()), -1) for v in xte]).mean(0)
                logits["dual"] = (logits["setsplit"] + logits["rows5"]) / 2
                quad, quadp = [], []
                for i, (cache, kind) in enumerate((("region", "setsplit"), ("rows", "rows5"), ("region", "setsplit"), ("rows", "rows5"))):
                    xtr, ytr, xte, _ = data[cache]
                    h = train(kind, xtr, ytr, budget // 2, seed, n, args.loss, seed + 1000 * i, "cuda")
                    hp = train("pooled", data["region"][0], data["region"][1], budget // 2, seed, n, args.loss, seed + 1000 * i, "cuda")
                    with torch.no_grad():
                        quad.append(torch.stack([torch.log_softmax(h(v.float()), -1) for v in xte]).mean(0))
                        quadp.append(torch.stack([torch.log_softmax(hp(v.float()), -1) for v in data["region"][2]]).mean(0))
                logits["quad"] = torch.stack(quad).mean(0)
                logits["quad_pooled"] = torch.stack(quadp).mean(0)
                for arm in res:
                    p = logits[arm].argmax(1).cpu().numpy()
                    r = res[arm]
                    r["uar"].append(uar(yte, p, n)), r["war"].append(100 * float((p == yte).mean()))
                    r["split"].append(split_id), r["seed"].append(seed)
        out["corpora"][corpus] = res
        dest = WS / "analysis" / f"levers_{args.loss}{args.tags}{'_mean' if args.layer_mean else ''}{'_views' if args.views else ''}.json"
        if dest.exists():
            prev = json.loads(dest.read_text())
            prev["corpora"].update(out["corpora"])
            out["corpora"] = prev["corpora"]
        dest.write_text(json.dumps(out, indent=1))
        print(corpus, args.loss, args.tags or "-", " ".join(
            f"{a} {np.mean(r['uar']):.2f}/{np.mean(r['war']):.2f}" for a, r in res.items()), f"({time.time() - t0:.0f}s)", flush=True)
    dest = WS / "analysis" / f"levers_{args.loss}{args.tags}{'_mean' if args.layer_mean else ''}{'_views' if args.views else ''}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
