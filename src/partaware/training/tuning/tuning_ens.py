from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from partaware.paths import WS

from partaware.training.controls import controls2 as C2
from partaware.training.controls import controls3 as C3
from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB
from partaware.common.run_tuning import ARMS, DEFAULT, GRID, inner_split

T = RL.T
DEV = "cuda"


def member(enc, arm, i, data, b, seed, n):
    init = seed + 1000 * i
    if enc == "maedfer":
        k = ("region", "rows")[i % 2]
        if arm == "mean":
            R = data["region"]
            return RL.train("pooled", R[0], R[1], b // 2, seed, n, "ce", init, DEV), "region"
        if arm == "mean_tm":
            if i % 2 == 0:
                R = data["region"]
                return RL.train("pooled", R[0], R[1], b // 2, seed, n, "ce", init, DEV), "region"
            W = data["rows"]
            return RL.train("pooled", C2.flat(W[0]), W[1], b // 2, seed, n, "ce", init, DEV), "rows_flat"
        x = data[k]
        if arm == "ep":
            return C3.ep(x[0], x[1], b // 2, seed, n, init), k
        return RL.train(("setsplit", "rows5")[i % 2], x[0], x[1], b // 2, seed, n, "ce", init, DEV), k
    x = data["x"]
    if arm == "ep":
        return C3.ep(x[0], x[1], b // 2, seed, n, init), "x"
    kind, Rb = ("pool", 0) if arm == "mean" else ("band", (2, 4)[i % 2])
    return RB.train(kind, Rb, x[0], x[1], b // 2, seed, init, n, loss="ce"), "x"


def ensemble(enc, arm, data, b, seed, n, cfg, members=4):
    T.LR, T.WD, T.EPOCHS = cfg
    try:
        def score(h, k):
            return C2.lp(h, data["rows"][2], C2.flat) if k == "rows_flat" else C2.lp(h, data[k][2])
        return torch.stack([score(h, k) for h, k in (member(enc, arm, i, data, b, seed, n) for i in range(members))]).mean(0)
    finally:
        T.LR, T.WD, T.EPOCHS = DEFAULT


def gen(enc, corpus):
    if enc == "maedfer":
        for s, seeds, d, n, b in RL.splits(corpus, "", views=True):
            for k in d:
                if not isinstance(d[k][2], list):
                    d[k] = (d[k][0], d[k][1], [d[k][2]], d[k][3])
            yield s, seeds, d, n, b
    else:
        for s, seeds, (xtr, ytr, xte, yte), n in RB.splits(corpus, enc):
            yield s, seeds, {"x": (xtr, ytr, [xte], yte)}, n, RB.budget_for(xtr.shape[-1], n)


def inner_data(data):
    out = {}
    for k, (xtr, ytr, xte, _) in data.items():
        V = len(xte)
        N = len(ytr) // V
        tr, va = inner_split(ytr[:N])
        tri = np.concatenate([v * N + tr for v in range(V)])
        out[k] = (xtr[tri], ytr[tri], [xtr[v * N + va] for v in range(V)], ytr[va])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=("maedfer", "vjepa2", "pecore"), required=True)
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    ap.add_argument("--smoke", action="store_true", help="time one config per arm, write nothing")
    ap.add_argument("--arms", default=",".join(ARMS), help="arms to run; new arms are merged into the existing json")
    args = ap.parse_args()
    arms = tuple(args.arms.split(","))
    if "mean_tm" in arms and args.encoder != "maedfer":
        raise SystemExit("mean_tm is MAE-DFER only")
    dest = WS / "analysis" / f"tuning_ens_{args.encoder}.json"
    out = json.loads(dest.read_text()) if dest.exists() else {"encoder": args.encoder, "grid": GRID, "default": DEFAULT, "corpora": {}}
    (WS / "analysis" / "preds_tuning_ens").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for corpus in args.corpora.split(","):
        rec = out["corpora"].setdefault(corpus, {})
        todo = [a for a in arms if a not in rec.get("selected", {})]
        if todo or args.smoke:
            s, _, data, n, b = next(gen(args.encoder, corpus))
            inner = inner_data(data)
            yva = next(iter(inner.values()))[3].cpu().numpy()
            sel = {}
            for arm in (arms if args.smoke else todo):
                rows = []
                for cfg in (GRID[:1] if args.smoke else GRID):
                    l = ensemble(args.encoder, arm, inner, b, 0, n, cfg, members=2)
                    rows.append((RL.uar(yva, l.argmax(1).cpu().numpy(), n), cfg))
                best = max(r[0] for r in rows)
                tied = [c for u, c in rows if u == best]
                pick = tuple(DEFAULT) if tuple(DEFAULT) in map(tuple, tied) else min(tied, key=lambda c: c[2])
                sel[arm] = {"config": list(pick), "inner_uar": best, "grid_uar": [[u, list(c)] for u, c in rows]}
                print(args.encoder, corpus, arm, "selected", pick, f"{best:.2f}", f"({time.time() - t0:.0f}s)", flush=True)
            if args.smoke:
                continue
            rec.setdefault("selected", {}).update(sel)
            rec["inner_split"] = {"fold": int(s), "n_val": int(len(yva))}
            dest.write_text(json.dumps(out, indent=1))
        res = {a: {"uar": [], "war": [], "split": [], "seed": []} for a in arms}
        preds = {}
        for s, seeds, data, n, b in gen(args.encoder, corpus):
            yte = next(iter(data.values()))[3].cpu().numpy()
            preds[f"y__split{s}"] = yte
            for seed in seeds:
                for arm in arms:
                    l = ensemble(args.encoder, arm, data, b, seed, n, tuple(rec["selected"][arm]["config"]))
                    p = l.argmax(1).cpu().numpy()
                    r = res[arm]
                    r["uar"].append(RL.uar(yte, p, n)), r["war"].append(100 * float((p == yte).mean()))
                    r["split"].append(int(s)), r["seed"].append(int(seed))
                    preds[f"{arm}__split{s}__s{seed}"] = l.cpu().numpy().astype(np.float32)
                print(args.encoder, corpus, s, seed, " ".join(f"{a} {res[a]['uar'][-1]:.2f}" for a in arms), f"({time.time() - t0:.0f}s)", flush=True)
        rec.setdefault("test", {}).update(res)
        dest.write_text(json.dumps(out, indent=1))
        tag = "" if set(arms) == set(ARMS) else "_" + "_".join(arms)
        np.savez_compressed(WS / "analysis" / "preds_tuning_ens" / f"{args.encoder}_{corpus}{tag}.npz", **preds)
        print("SUMMARY", args.encoder, corpus, " ".join(f"{a} {np.mean(res[a]['uar']):.2f}" for a in arms), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
