from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

from partaware.paths import WS

from partaware.training.controls import controls2 as C2
from partaware.training.controls import controls3 as C3
from partaware.training.matched import levers as RL
from partaware.training.matched import backbones as RB
from partaware.training.tuning import tuning_ens as TE

DEV = "cuda"
ARMS = {"maedfer": ["part_P1", "part_P2", "part_P5", "part_P10", "ep_M4", "ep_M32"],
        "vjepa2": ["ep_M4", "ep_M32"], "pecore": ["ep_M4", "ep_M32"]}


def member(enc, arm, i, data, b, seed, n):
    init = seed + 1000 * i
    kind, v = arm.split("_")
    if enc == "maedfer":
        k = ("region", "rows")[i % 2]
        x = data[k]
        if kind == "ep":
            return C3.ep(x[0], x[1], b // 2, seed, n, init, M=int(v[1:])), k
        return RL.train(("setsplit", f"rows{v[1:]}")[i % 2], x[0], x[1], b // 2, seed, n, "ce", init, DEV), k
    x = data["x"]
    return C3.ep(x[0], x[1], b // 2, seed, n, init, M=int(v[1:])), "x"


def ensemble(enc, arm, data, b, seed, n):
    return torch.stack([C2.lp(h, data[k][2]) for h, k in (member(enc, arm, i, data, b, seed, n) for i in range(4))]).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("select", "test"), required=True)
    ap.add_argument("--encoder", default="maedfer,vjepa2,pecore")
    ap.add_argument("--arms", default="")
    ap.add_argument("--corpora", default="MAFW,DFEW,FERv39k")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "select":
        dest = WS / "analysis" / "pm_select.json"
        out = json.loads(dest.read_text()) if dest.exists() else {}
        for enc in a.encoder.split(","):
            if enc in out and not a.smoke:
                continue
            s, _, data, n, b = next(TE.gen(enc, "FERv39k"))
            inner = TE.inner_data(data)
            yva = next(iter(inner.values()))[3].cpu().numpy()
            rec = {}
            for arm in (ARMS[enc][:1] if a.smoke else ARMS[enc]):
                us = []
                for seed in ((0,) if a.smoke else (0, 1, 2)):
                    l = ensemble(enc, arm, inner, b, seed, n)
                    us.append(RL.uar(yva, l.argmax(1).cpu().numpy(), n))
                    print(enc, arm, seed, f"{us[-1]:.2f}", f"({time.time()-t0:.0f}s)", flush=True)
                rec[arm] = {"inner_uar": us, "mean": float(np.mean(us))}
            if a.smoke:
                print("SMOKE", rec); return
            out[enc] = {"arms": rec, "n_val": int(len(yva))}
            dest.write_text(json.dumps(out, indent=1))
        print("SELECT_DONE", flush=True)
        return
    for enc in a.encoder.split(","):
        arms = a.arms.split(",")
        dest = WS / "analysis" / f"pm_test_{enc}.json"
        out = json.loads(dest.read_text()) if dest.exists() else {"encoder": enc, "corpora": {}}
        (WS / "analysis" / "preds_pm").mkdir(parents=True, exist_ok=True)
        for corpus in a.corpora.split(","):
            res = {x: {"uar": [], "war": [], "split": [], "seed": []} for x in arms}
            preds = {}
            for s, seeds, data, n, b in TE.gen(enc, corpus):
                yte = next(iter(data.values()))[3].cpu().numpy()
                preds[f"y__split{s}"] = yte
                for seed in seeds:
                    for arm in arms:
                        l = ensemble(enc, arm, data, b, seed, n)
                        p = l.argmax(1).cpu().numpy(); r = res[arm]
                        r["uar"].append(RL.uar(yte, p, n)); r["war"].append(100 * float((p == yte).mean()))
                        r["split"].append(int(s)); r["seed"].append(int(seed))
                        preds[f"{arm}__split{s}__s{seed}"] = l.cpu().numpy().astype(np.float32)
                    print(enc, corpus, s, seed, " ".join(f"{x} {res[x]['uar'][-1]:.2f}" for x in arms), f"({time.time()-t0:.0f}s)", flush=True)
            out["corpora"].setdefault(corpus, {}).update(res)
            dest.write_text(json.dumps(out, indent=1))
            np.savez_compressed(WS / "analysis" / "preds_pm" / f"{enc}_{corpus}_{'_'.join(arms)}.npz", **preds)
            print("SUMMARY", enc, corpus, " ".join(f"{x} {np.mean(res[x]['uar']):.2f}" for x in arms), flush=True)
    print("TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
