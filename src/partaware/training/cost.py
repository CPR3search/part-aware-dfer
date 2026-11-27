from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from partaware.paths import WS

from partaware.common import analyze_readout as A
from partaware.caching import cache_crema as CC
from partaware.training.matched import backbones as RB
from partaware.training.controls import controls2 as C2
from partaware.training.controls import controls3 as C3
from partaware.training.matched import levers as RL

P, B, C = A.P, CC.B, CC.C
DEV = "cuda"
OUT = WS / "analysis" / "paa"
FOLD = 0
SEEDS = (0, 1, 2)
SCHEMES = ("part", "mean_tm", "ep")
CACHE_BS = {"maedfer": 32, "vjepa2": 8, "pecore": 4}
DFEW_DIR = A.ROOT / "DFEW" / "clip_224x224_16f"
torch.backends.cudnn.benchmark = False


def sync():
    torch.cuda.synchronize()


def env() -> dict:
    q = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    return {"gpu": q("nvidia-smi --query-gpu=name,driver_version,power.limit,persistence_mode,clocks.max.sm --format=csv,noheader"),
            "gpu_apps_before": q("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader"),
            "gpu_perf": q("nvidia-smi --query-gpu=pstate,power.draw,temperature.gpu --format=csv,noheader"),
            "cpu": q("lscpu | grep 'Model name' | sed 's/.*: *//'"), "cpu_governor": q("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "cudnn_benchmark": torch.backends.cudnn.benchmark, "workers": 0,
            "date": time.strftime("%Y-%m-%d %H:%M")}


def fold_rows():
    vocab = sorted({lab for f in A.FOLDS for r in P.dfew_fold(A.ROOT, f).values() for _, lab in r}, key=int)
    index = {lab: i for i, lab in enumerate(vocab)}
    rows = P.dfew_fold(A.ROOT, FOLD)
    return {p: ([c for c, _ in rows[p]], torch.tensor([index[l] for _, l in rows[p]], device=DEV)) for p in rows}, len(vocab)


def load_tag(tag, ids, half):
    d = P.token_dir(A.ROOT, tag, "DFEW")
    tok = np.load(d / "tokens.npy", mmap_mode="r")
    pos = {str(s): i for i, s in enumerate(np.load(d / "clip_ids.npy"))}
    x = torch.from_numpy(np.ascontiguousarray(tok[np.array([pos[c] for c in ids])]))
    assert torch.isfinite(x.float()).all()
    return (x.half() if half else x.float()).to(DEV)


def cached(model, rows):
    (tr, ytr), (te, yte) = rows["train"], rows["test"]
    if model == "vjepa2" or model == "pecore":
        t = f"{model}_final_rows"
        return {"x": (load_tag(t, tr, False), ytr, [load_tag(t, te, False)], yte)}
    data = {}
    for k, r in (("region", "region"), ("rows", "org")):
        tags = [CC.tags_mae()[(v, r)] for v in ("v0", "v1")]
        xtr = torch.cat([load_tag(t, tr, True) for t in tags])
        data[k] = (xtr, torch.cat([ytr] * 2), [load_tag(t, te, True) for t in tags], yte)
    return data


def train_scheme(model, scheme, data, budget, seed, n):
    heads = []
    if model == "maedfer":
        for i, (cache, kind) in enumerate((("region", "setsplit"), ("rows", "rows5"), ("region", "setsplit"), ("rows", "rows5"))):
            init = seed + 1000 * i
            xtr, ytr = data[cache][0], data[cache][1]
            if scheme == "part":
                heads.append((RL.train(kind, xtr, ytr, budget // 2, seed, n, "ce", init, DEV), cache, None))
            elif scheme == "mean_tm":
                f = None if cache == "region" else C2.flat
                heads.append((RL.train("pooled", xtr if f is None else f(xtr), ytr, budget // 2, seed, n, "ce", init, DEV), cache, f))
            else:
                heads.append((C3.ep(xtr, ytr, budget // 2, seed, n, init), cache, None))
    else:
        xtr, ytr = data["x"][0], data["x"][1]
        for i, Rb in enumerate((2, 4, 2, 4)):
            init = seed + 1000 * i
            h = {"part": lambda: RB.train("band", Rb, xtr, ytr, budget // 2, seed, init, n, loss="ce"),
                 "mean_tm": lambda: RB.train("pool", 0, xtr, ytr, budget // 2, seed, init, n, loss="ce"),
                 "ep": lambda: C3.ep(xtr, ytr, budget // 2, seed, n, init)}[scheme]()
            heads.append((h, "x", None))
    for h, _, _ in heads:
        h.eval()
    return heads


def ens(heads, toks):
    return torch.stack([C2.lp(h, toks[k], f or (lambda t: t)) for h, k, f in heads]).mean(0)


def nparams(heads):
    return int(sum(p.numel() for h, _, _ in heads for p in h.parameters() if p.requires_grad))


class Encoder:
    def __init__(self, model):
        self.model = model
        if model == "maedfer":
            self.m = CC.MAE(torch.device(DEV))
            self.nets = list(self.m.models.values())
        else:
            self.b = CC.Backbone(model, torch.device(DEV))
            self.nets = [self.b.model]

    def prep(self, frames):
        if self.model == "maedfer":
            return [torch.stack([CC.mae_prep(a[:, :, ::-1] if flip else a) for a in frames]).to(DEV) for flip in (False, True)]
        return [torch.stack([self.b.prep(a) for a in frames]).to(DEV)]

    def encode(self, xs):
        if self.model == "maedfer":
            out = {"region": [], "rows": []}
            for vi, x in enumerate(xs):
                for r, m in self.m.models.items():
                    self.m.cap[r].clear()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        m.forward_features(x)
                    arr = self.m.cap[r][0].numpy()
                    arr = P.regrid_org_tokens(arr) if r == "org" else arr
                    t = torch.from_numpy(arr.astype(np.float16 if vi == 1 else np.float32)).to(DEV)
                    out["region" if r == "region" else "rows"].append(t.half())
            return out
        bb, x = self.b, xs[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if self.model == "vjepa2":
                bb.model(x)
                t, h, w = 8, 16, 16
                f = bb.model.norm(bb.grab["last"]).float()
            else:
                b = x.shape[0]
                fr = x[:, :, ::2].permute(0, 2, 1, 3, 4).reshape(-1, 3, 336, 336)
                bb.model.forward_features(fr)
                npre = getattr(bb.model, "num_prefix_tokens", 1)
                t, h, w = 8, 24, 24
                f = bb.model.norm(bb.grab["last"])[:, npre:].float().reshape(b, t * h * w, -1)
        return {"x": [B.to_rows(f, t, h, w).half().float()]}

    def frozen_params(self):
        return int(sum(p.numel() for n in self.nets for p in n.parameters()))


def check_encoder(enc, model, ids):
    fr = [P.load_dfew_clip(DFEW_DIR / c, 16, 224) for c in ids]
    got = {k: [] for k in ("region", "rows", "x")}
    for s in range(0, len(fr), CACHE_BS[model]):
        o = enc.encode(enc.prep(fr[s:s + CACHE_BS[model]]))
        for k, v in o.items():
            got[k].append([t.float().cpu().numpy() for t in v])
    res = {}
    tags = {"x": [f"{model}_final_rows"]} if model != "maedfer" else \
        {"region": [CC.tags_mae()[(v, "region")] for v in ("v0", "v1")], "rows": [CC.tags_mae()[(v, "org")] for v in ("v0", "v1")]}
    for k, ts in tags.items():
        for vi, t in enumerate(ts):
            new = np.concatenate([g[vi] for g in got[k]])
            ref = load_tag(t, ids, False).cpu().numpy()
            res[t] = CC.compare(new, ref)
    if not all(v["ok"] for v in res.values()):
        raise SystemExit(f"encoder path differs from the stored DFEW cache: {res}")
    return res


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


def head_bench(heads_by_scheme, test_toks, order_rng, reps):
    out = {s: {b: [] for b in (1, 128)} for s in SCHEMES}
    for _ in range(reps):
        for s in order_rng.permutation(SCHEMES):
            for b in (1, 128):
                toks = {k: [v[:b].contiguous() for v in vs] for k, vs in test_toks.items()}
                for _ in range(20):
                    ens(heads_by_scheme[s], toks)
                sync()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                ts = []
                for _ in range(200):
                    t0 = time.perf_counter()
                    ens(heads_by_scheme[s], toks)
                    sync()
                    ts.append(time.perf_counter() - t0)
                ts = np.array(ts) * 1e3
                out[s][b].append({"median_ms": float(np.median(ts)), "p5_ms": float(np.percentile(ts, 5)),
                                  "p95_ms": float(np.percentile(ts, 95)), "throughput_clips_s": float(b / np.median(ts) * 1e3),
                                  "peak_extra_mb": (torch.cuda.max_memory_allocated() - base) / 2 ** 20})
    return out


def e2e(enc, heads_by_scheme, ids, bs, order_rng):
    order = list(order_rng.permutation(SCHEMES))
    rec = {"decode": [], "prep": [], "encoder": [], **{f"head_{s}": [] for s in SCHEMES}, "n": []}
    sync()
    torch.cuda.reset_peak_memory_stats()
    for s in range(0, len(ids), bs):
        t0 = time.perf_counter()
        fr = [P.load_dfew_clip(DFEW_DIR / c, 16, 224) for c in ids[s:s + bs]]
        t1 = time.perf_counter()
        xs = enc.prep(fr)
        sync()
        t2 = time.perf_counter()
        toks = enc.encode(xs)
        sync()
        t3 = time.perf_counter()
        rec["decode"].append(t1 - t0), rec["prep"].append(t2 - t1), rec["encoder"].append(t3 - t2), rec["n"].append(len(fr))
        for sc in order:
            a = time.perf_counter()
            ens(heads_by_scheme[sc], toks)
            sync()
            rec[f"head_{sc}"].append(time.perf_counter() - a)
    n = np.array(rec["n"])
    per = {k: float(np.sum(v) / n.sum() * 1e3) for k, v in rec.items() if k != "n"}
    out = {"order": order, "clips": int(n.sum()), "ms_per_clip": per, "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
    for sc in SCHEMES:
        out["ms_per_clip"][f"e2e_{sc}"] = per["decode"] + per["prep"] + per["encoder"] + per[f"head_{sc}"]
    if bs == 1:
        tot = np.array(rec["decode"]) + np.array(rec["prep"]) + np.array(rec["encoder"])
        out["bs1_clip_latency_ms"] = {sc: {"median": float(np.median((tot + np.array(rec[f"head_{sc}"])) * 1e3)),
                                           "p5": float(np.percentile((tot + np.array(rec[f"head_{sc}"])) * 1e3, 5)),
                                           "p95": float(np.percentile((tot + np.array(rec[f"head_{sc}"])) * 1e3, 95))}
                                      for sc in SCHEMES}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("maedfer", "vjepa2", "pecore"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--env", action="store_true")
    a = ap.parse_args()
    if a.env:
        print(json.dumps(env(), indent=1))
        return
    model, t_start = a.model, time.time()
    rng = np.random.default_rng(2027 + ("maedfer", "vjepa2", "pecore").index(model))
    res = {"model": model, "fold": "DFEW set_1", "env": env(), "script_sha256": CC.sha(Path(__file__)), "smoke": a.smoke}
    rows, n = fold_rows()
    test_ids = rows["test"][0]
    d = 512 if model == "maedfer" else 1024
    budget = RB.budget_for(d, n)
    res["budget"], res["n_test"] = budget, len(test_ids)
    seeds, reps = ((0,), 1) if a.smoke else (SEEDS, 3)
    e2e_ids = test_ids[:64] if a.smoke else test_ids

    data = cached(model, rows)
    yte = data[next(iter(data))][3].cpu().numpy()
    test_toks = {k: v[2] for k, v in data.items()}
    train, uar, keep = {s: [] for s in SCHEMES}, {s: [] for s in SCHEMES}, {}
    for seed in seeds:
        for s in rng.permutation(SCHEMES):
            sync()
            t0 = time.perf_counter()
            hs = train_scheme(model, s, data, budget, seed, n)
            sync()
            train[s].append(time.perf_counter() - t0)
            uar[s].append(RL.uar(yte, ens(hs, test_toks).argmax(1).cpu().numpy(), n))
            if seed == 0:
                keep[s] = hs
            print(model, "train", seed, s, f"{train[s][-1]:.1f}s uar {uar[s][-1]:.2f}", flush=True)
    res["train_seconds"] = train
    res["fold1_uar"] = uar
    res["trainable_params"] = {s: nparams(keep[s]) for s in SCHEMES}
    res["cache_layout"] = ({"region": "v0 (8,512) float32 + v1 (8,512) float16", "rows": "v0 (4,10,512) float32 + v1 float16"}
                           if model == "maedfer" else {"x": "(4,8,1024) float16"})
    res["cache_bytes_per_clip"] = ({"total": 8 * 512 * 6 + 40 * 512 * 6} if model == "maedfer" else {"total": 32 * 1024 * 2})
    del data
    torch.cuda.empty_cache()

    test_toks = {k: [t[:128].contiguous() for t in vs] for k, vs in test_toks.items()}
    res["head_inference"] = head_bench(keep, test_toks, rng, reps)
    res["head_flops_bs1"] = {s: flops(lambda s=s: ens(keep[s], {k: [t[:1] for t in vs] for k, vs in test_toks.items()}))
                             for s in SCHEMES}
    del test_toks
    torch.cuda.empty_cache()

    enc = Encoder(model)
    res["encoder_check"] = check_encoder(enc, model, test_ids[:32])
    res["frozen_params"] = enc.frozen_params()
    one = enc.prep([P.load_dfew_clip(DFEW_DIR / test_ids[0], 16, 224)])
    res["encoder_flops_bs1"] = flops(lambda: enc.encode(one))
    for _ in range(3):
        enc.encode(one)

    for c in e2e_ids:
        for f in (DFEW_DIR / c).glob("*.jpg"):
            f.read_bytes()
    res["e2e"] = {str(bs): [] for bs in (1, CACHE_BS[model])}
    for r in range(reps):
        for bs in (1, CACHE_BS[model]):
            o = e2e(enc, keep, e2e_ids, bs, rng)
            res["e2e"][str(bs)].append(o)
            print(model, "e2e rep", r, "bs", bs, {k: round(v, 2) for k, v in o["ms_per_clip"].items()},
                  f"peak {o['peak_mb']:.0f} MB", flush=True)
    res["seconds"] = time.time() - t_start
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"eb_{model}{'_smoke' if a.smoke else ''}.json").write_text(json.dumps(res, indent=1))
    print("wrote", f"eb_{model}{'_smoke' if a.smoke else ''}.json", f"{res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
