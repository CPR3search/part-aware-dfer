from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from partaware.paths import WS
SRC = WS

from partaware.common import probe_token_head as P

from partaware.paths import DATA_ROOT as ROOT
SPLITS = ROOT / "FERv39k" / "4_setups" / "All_scenes"
FA = "--aligned" in sys.argv[1:]
SFX = "_fa" if FA else ""
HEADS = WS / "weights" / ("ferv39k-fa-heads" if FA else "ferv39k-heads")
SEEDS = (0, 1, 2, 3, 4)
EPOCHS, LR, WD, BATCH, DROPOUT, BUDGET_HIDDEN = 60, 1e-3, 0.05, 128, 0.1, 256
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def split(part):
    rows = [ln.split() for ln in (SPLITS / f"{part}_All.csv").read_text().splitlines() if ln.strip()]
    return [(c, lab) for c, lab in rows]


def load(tag):
    d = P.token_dir(ROOT, tag, "FERv39k")
    return np.load(d / "tokens.npy", mmap_mode="r"), [str(s) for s in np.load(d / "clip_ids.npy")]


def pack(tok, pos, rows, device):
    idx = np.array([pos[c] for c, _ in rows])
    y = np.array([CLASSES.index(lab) for _, lab in rows], dtype=np.int64)
    return torch.from_numpy(np.ascontiguousarray(tok[idx])).to(device).float(), torch.from_numpy(y).to(device)


def train_head(kind, xtr, ytr, budget, seed, init_seed, device):
    torch.manual_seed(init_seed)
    head, hidden = P.Heads.build(kind, xtr.shape[-1], len(CLASSES), budget, DROPOUT)
    head = head.to(device)
    n_par = sum(p.numel() for p in head.parameters())
    if n_par > budget:
        raise SystemExit(f"{kind}: {n_par} > budget {budget}")
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    for _ in range(EPOCHS):
        head.train()
        perm = torch.randperm(len(ytr), generator=g).to(device)
        for s in range(0, len(perm), BATCH):
            b = perm[s : s + BATCH]
            loss = crit(head(xtr[b]), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return head.eval(), hidden, n_par


def scores(y, pred):
    rec = [float((pred[y == c] == c).mean()) for c in range(len(CLASSES))]
    return 100 * float(np.mean(rec)), 100 * float((pred == y).mean()), [100 * r for r in rec]


def save(head, name, meta):
    HEADS.mkdir(parents=True, exist_ok=True)
    p = HEADS / f"{name}.pt"
    torch.save({"state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, **meta}, p)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    Path(str(p) + ".sha256").write_text(f"{h}  {p.name}\n")
    return {"path": str(p.relative_to(WS)), "sha256": h}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, BUDGET_HIDDEN), nn.Linear(BUDGET_HIDDEN, len(CLASSES)))
    budget = sum(p.numel() for p in probe.parameters())
    tr, te = split("train"), split("test")
    caches = {"region": load("maedfer_vox2_aligned" + SFX), "rows": load("maedfer_vox2_aligned" + SFX + "_rows")}
    data = {}
    for name, (tok, ids) in caches.items():
        pos = {c: i for i, c in enumerate(ids)}
        data[name] = (*pack(tok, pos, tr, device), *pack(tok, pos, te, device))
    ytest = data["region"][3].cpu().numpy()
    print(f"[ferv39k] train {len(tr)} test {len(te)} budget {budget:,} device {device}", flush=True)

    singles = [
        ("pooled", "region", "pooled", 1),
        ("attnpool", "region", "attnpool", 1),
        ("setsplit_gated", "region", "setsplit_gated", 1),
        ("setsplit_nospace", "region", "setsplit_nospace", 1),
        ("setsplit", "region", "setsplit", 1),
        ("rows1", "rows", "rows1", 1),
        ("rows2", "rows", "rows2", 1),
        ("rows5", "rows", "rows5", 1),
        ("rows10", "rows", "rows10", 1),
        ("region_only_2x", "region", "setsplit", 2),
        ("rows_only_2x", "rows", "rows5", 2),
    ]
    out = {"budget": budget, "seeds": list(SEEDS), "classes": CLASSES, "n_train": len(tr), "n_test": len(te),
           "hyper": {"epochs": EPOCHS, "lr": LR, "weight_decay": WD, "batch": BATCH, "dropout": DROPOUT},
           "source_commit": subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip(),
           "arms": {}, "checkpoints": {}}
    t0 = time.time()
    for arm, cache, kind, mult in singles:
        xtr, ytr, xte, _ = data[cache]
        res = {"uar": [], "war": [], "recall": [], "params": None, "hidden": None}
        for seed in SEEDS:
            head, hidden, n_par = train_head(kind, xtr, ytr, budget * mult, seed, seed, device)
            with torch.no_grad():
                pred = head(xte).argmax(1).cpu().numpy()
            u, w, r = scores(ytest, pred)
            res["uar"].append(u), res["war"].append(w), res["recall"].append(r)
            res["params"], res["hidden"] = n_par, hidden
            out["checkpoints"][f"{arm}_seed{seed}"] = save(
                head, f"FERv39k{SFX}_{arm}_b{budget * mult}_seed{seed}",
                {"arm": kind, "cache": cache, "budget": budget * mult, "hidden": hidden, "seed": seed, "uar": u})
        out["arms"][arm] = res
        print(f"  {arm:<18} {np.mean(res['uar']):6.2f} +/- {np.std(res['uar'], ddof=1):.2f} UAR  "
              f"{np.mean(res['war']):6.2f} WAR  ({time.time() - t0:.0f}s)", flush=True)

    for arm, members in (("both_2x", [("region", "setsplit", 0), ("rows", "rows5", 0)]),
                         ("homog_region_2x", [("region", "setsplit", 0), ("region", "setsplit", 1000)])):
        res = {"uar": [], "war": [], "recall": []}
        for seed in SEEDS:
            logits = None
            for cache, kind, off in members:
                xtr, ytr, xte, _ = data[cache]
                head, _h, _n = train_head(kind, xtr, ytr, budget, seed, seed + off, device)
                with torch.no_grad():
                    lg = torch.log_softmax(head(xte), dim=-1)
                logits = lg if logits is None else logits + lg
            u, w, r = scores(ytest, (logits / len(members)).argmax(1).cpu().numpy())
            res["uar"].append(u), res["war"].append(w), res["recall"].append(r)
        out["arms"][arm] = res
        print(f"  {arm:<18} {np.mean(res['uar']):6.2f} +/- {np.std(res['uar'], ddof=1):.2f} UAR  "
              f"{np.mean(res['war']):6.2f} WAR", flush=True)

    dest = WS / "analysis" / f"ferv39k{SFX}_runs.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
