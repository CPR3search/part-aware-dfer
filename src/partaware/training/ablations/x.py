from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from partaware.paths import WS

from partaware.common import analyze_readout as A
from partaware.training.matched import backbones as RB
from partaware.training.controls import controls2 as C2
from partaware.training.controls import controls3 as C3
from partaware.training.matched import levers as RL
from partaware.common.run_pilots import build, mlp, sym

P = A.P
DEV = "cuda"
OUT = WS / "analysis" / "paa"
FREEZE = OUT / "x_freeze.json"
R = 64
DRAWS = 5


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def deps() -> dict:
    mods = sorted({Path(m.__file__).resolve() for m in list(sys.modules.values())
                   if getattr(m, "__file__", None) and __import__("partaware.paths", fromlist=["x"]).PKG_DIR in Path(m.__file__).resolve().parents})
    return {m.name: sha(m) for m in mods} | {"probe_token_head.py": sha(Path(P.__file__))}


def splits(corpus, model):
    tag = A.TAG if model == "maedfer" else f"{model}_final_rows"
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
            cids = [key(c) for c, _ in rows[part]]
            x = torch.from_numpy(np.ascontiguousarray(tok[np.array([pos[c] for c in cids])])).float()
            assert torch.isfinite(x).all()
            if model == "maedfer":
                x = x.reshape(x.shape[0], 4, 2, x.shape[-1])
            y = torch.tensor([index[lab] for _, lab in rows[part]], device=DEV)
            return x.to(DEV), y, cids

        yield fold, A.SEEDS, pack("train"), pack("test"), len(vocab)


def budget(model, corpus, d, n):
    return A.CORPORA[corpus] if model == "maedfer" else RB.budget_for(d, n)


def nparams(h) -> int:
    return int(sum(p.numel() for p in h.parameters() if p.requires_grad))


def lp(h, x):
    with torch.no_grad():
        return torch.log_softmax(h(x.float()), -1)


def score(res, arm, y, l, fold, seed, n, h=None):
    p = l.argmax(1).cpu().numpy()
    r = res.setdefault(arm, {"uar": [], "war": [], "split": [], "seed": [], "params": []})
    r["uar"].append(RL.uar(y, p, n)), r["war"].append(100 * float((p == y).mean()))
    r["split"].append(int(fold)), r["seed"].append(int(seed)), r["params"].append(nparams(h) if h is not None else None)


class FixedEP(nn.Module):

    def __init__(self, do, n_classes, d, N, M=32):
        super().__init__()
        self.M, self.do = M, do
        self.s = nn.Parameter(0.02 * torch.randn(N, M))
        self.v = nn.Linear(d, M * do, bias=False)
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(M * do, n_classes)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        a = torch.softmax(self.s, dim=0)
        v = self.v(x).reshape(x.shape[0], x.shape[1], self.M, self.do)
        return self.fc(self.drop((a[None, :, :, None] * v).sum(1).flatten(1)))


def coarse(x):
    return x.reshape(x.shape[0], x.shape[1], 2, x.shape[2] // 2, x.shape[-1]).mean(3)


def x1(tr, te, B, seed, n, res, extra, fold, y):
    xtr, ytr, _ = tr
    xte = te[0]
    d = xtr.shape[-1]
    ctr, cte = coarse(xtr), coarse(xte)
    w1 = build(lambda w: C3.EP(w, n, d, 32), B)[1]
    big = 10 ** 9
    arms = {
        "A1": (lambda w: C3.EP(w, n, d, 32), B, xtr, xte),
        "A2": (lambda w: C3.EP(w, n, d, 32), B, ctr, cte),
        "A3": (lambda w: FixedEP(w, n, d, 32), B, xtr, xte),
        "A3w": (lambda w: FixedEP(w1, n, d, 32), big, xtr, xte),
        "A5": (lambda w: FixedEP(w, n, d, 8), B, ctr, cte),
    }
    for arm, (fac, b, a_tr, a_te) in arms.items():
        h = C2.train_custom(fac, a_tr, ytr, b, seed, n, "ce", seed)
        score(res, arm, y, lp(h, a_te), fold, seed, n, h)
        if arm == "A1":
            with torch.no_grad():
                t = a_te.reshape(a_te.shape[0], -1, d)
                att = torch.softmax(t @ h.q.t(), dim=1).mean((0, 2))
            extra.setdefault("A1_row_mass", []).append(att.reshape(4, 8).sum(0).cpu().tolist())
    h = RB.train("band", 2, xtr, ytr, B, seed, seed, n, loss="ce")
    score(res, "A4", y, lp(h, xte), fold, seed, n, h)
    extra.setdefault("A1_value_width", []).append(int(w1))


def parts(x):
    if x.shape[2] == 2:
        return {"up": x[:, :, 0], "low": x[:, :, 1], "whole": x.mean(2)}
    h = x.shape[2] // 2
    return {"up": x[:, :, :h].mean(2), "low": x[:, :, h:].mean(2), "whole": x.mean(2),
            "ev": x[:, :, 0::2].mean(2), "od": x[:, :, 1::2].mean(2)}


class X2Head(nn.Module):
    def __init__(self, h, arm, d, n_classes):
        super().__init__()
        self.arm = arm
        self.w = nn.Linear(d, R)
        self.net = mlp((6 if arm in ("R4", "R5", "R6") else 3) * R, h, n_classes)

    def summaries(self, x):
        p = parts(x)
        z = {k: self.w(v) for k, v in p.items()}
        a = self.arm
        if a == "R1":
            return sym(z["whole"], 1)
        if a == "R2":
            return sym(z["up"], 1)
        if a == "R3":
            return sym(z["low"], 1)
        if a == "R4":
            return torch.cat([sym(z["up"], 1), sym(z["low"], 1)], -1)
        if a == "R5" or (a == "R6" and "ev" not in z):
            return torch.cat([sym(z["whole"], 1), sym(z["up"] - z["low"], 1)], -1)
        return torch.cat([sym(z["whole"], 1), sym(z["ev"] - z["od"], 1)], -1)

    def forward(self, x):
        return self.net(self.summaries(x))


def swap_sign(cids):
    return torch.tensor([int(hashlib.sha256(c.encode()).hexdigest(), 16) % 2 == 1 for c in cids], device=DEV)


def swapped(x, cids):
    s = swap_sign(cids)
    out = x.clone()
    out[s] = x[s].flip(2)
    return out


def var_ratio(h, xtr, ytr, n):
    with torch.no_grad():
        p = parts(xtr)
        su, sl = sym(h.w(p["up"]), 1), sym(h.w(p["low"]), 1)
        both = torch.cat([su, sl])
        mu, sd = both.mean(0), both.std(0).clamp_min(1e-6)
        su, sl = (su - mu) / sd, (sl - mu) / sd
        out = []
        for c in range(n):
            m = ytr == c
            if m.sum() < 2:
                out.append(None)
                continue
            between = (((su[m] - sl[m]) / 2) ** 2).mean()
            within = 0.5 * (su[m].var(0) + sl[m].var(0)).mean()
            out.append(float(between / within))
        between = (((su - sl) / 2) ** 2).mean()
        within = 0.5 * (su.var(0) + sl.var(0)).mean()
    return out, float(between / within)


def x2(model, tr, te, B, seed, n, res, extra, fold, y):
    xtr, ytr, ctr = tr
    xte, _, cte = te
    d = xtr.shape[-1]
    for arm in ("R1", "R2", "R3", "R4", "R5", "R6"):
        a_tr, a_te = (swapped(xtr, ctr), swapped(xte, cte)) if (arm == "R6" and model == "maedfer") else (xtr, xte)
        h = C2.train_custom(lambda w, arm=arm: X2Head(w, arm, d, n), a_tr, ytr, B, seed, n, "ce", seed)
        score(res, arm, y, lp(h, a_te), fold, seed, n, h)
        if arm == "R4":
            pc, overall = var_ratio(h, xtr, ytr, n)
            extra.setdefault("R4_var_ratio_per_class", []).append(pc)
            extra.setdefault("R4_var_ratio", []).append(overall)


def x3_build(model, d, n, B):
    with torch.random.fork_rng(devices=[]):
        if model == "maedfer":
            return P.Heads.build("setsplit", d, n, B, 0.1)[0]
        return build(lambda h: RB.Band(h, n, 2, d), B)[0]


def x3_parts(model, h, x):
    if model == "maedfer":
        z = h.proj(x)
    else:
        b, t, rows, d = x.shape
        z = h.w(x.reshape(b, t, 2, rows // 2, d).mean(3))
    return sym(z, 1), h.net


def x3(model, corpus, tr, te, B, seed, n, res, extra, fold, y, rng):
    xtr, ytr, _ = tr
    xte = te[0]
    d = xtr.shape[-1]
    if model == "maedfer":
        flat = lambda x: x.reshape(x.shape[0], 8, d)
        h = RL.train("setsplit", flat(xtr), ytr, B, seed, n, "ce", seed, DEV)
        l0 = lp(h, flat(xte))
    else:
        h = RB.train("band", 2, xtr, ytr, B, seed, seed, n, loss="ce")
        l0 = lp(h, xte)
    hd = OUT / "heads_x3"
    hd.mkdir(parents=True, exist_ok=True)
    f = hd / f"{model}_{corpus}_fold{fold}_seed{seed}.pt"
    torch.save({"state_dict": h.state_dict(), "budget": B, "n": n, "d": d}, f)
    Path(str(f) + ".sha256").write_text(sha(f) + "\n")
    h2 = x3_build(model, d, n, B).to(DEV)
    h2.load_state_dict(torch.load(f, map_location=DEV)["state_dict"])
    h2.eval()
    with torch.no_grad():
        ztr, net = x3_parts(model, h2, xtr)
        zte, _ = x3_parts(model, h2, xte)
        pred = net(zte.flatten(1)).argmax(1).cpu().numpy()
    if not np.array_equal(pred, l0.argmax(1).cpu().numpy()):
        raise SystemExit(f"x3 {model} {corpus} fold {fold} seed {seed}: reloaded head does not reproduce its predictions")
    score(res, "P2", y, l0, fold, seed, n, h)
    rec = {"full": A.recall(y, pred, n).tolist()}
    share0 = np.bincount(pred, minlength=n) / len(pred)
    with torch.no_grad():
        for b, name in ((0, "upper"), (1, "lower")):
            z = zte.clone()
            z[:, b] = ztr[:, b].mean(0)
            p = net(z.flatten(1)).argmax(1).cpu().numpy()
            rec[f"mean_{name}"] = A.recall(y, p, n).tolist()
            rec[f"mean_{name}_share"] = (np.bincount(p, minlength=n) / len(p) - share0).tolist()
            rs, ss = [], []
            for _ in range(DRAWS):
                idx = torch.from_numpy(rng.integers(0, len(ztr), len(zte))).to(DEV)
                z = zte.clone()
                z[:, b] = ztr[idx, b]
                p = net(z.flatten(1)).argmax(1).cpu().numpy()
                rs.append(A.recall(y, p, n)), ss.append(np.bincount(p, minlength=n) / len(p) - share0)
            rec[f"rand_{name}"] = np.nanmean(rs, 0).tolist()
            rec[f"rand_{name}_share"] = np.mean(ss, 0).tolist()
    extra.setdefault("replacement", []).append(dict(rec, split=int(fold), seed=int(seed)))
    extra.setdefault("class_counts", {})[str(fold)] = np.bincount(y, minlength=n).tolist()
    extra.setdefault("head_sha256", {})[f.name] = sha(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=("x1", "x2", "x3"))
    ap.add_argument("--model", choices=("maedfer", "vjepa2", "pecore"))
    ap.add_argument("--corpus", choices=("MAFW", "DFEW"))
    ap.add_argument("--limit-splits", type=int, default=0)
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    dp = deps()
    if a.freeze:
        if FREEZE.exists() and json.loads(FREEZE.read_text())["deps"] != dp:
            raise SystemExit("x: a different freeze record exists; remove it to freeze again")
        OUT.mkdir(parents=True, exist_ok=True)
        FREEZE.write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "deps": dp}, indent=1))
        print(json.dumps(dp, indent=1))
        return
    if not (a.exp and a.model and a.corpus):
        raise SystemExit("--exp, --model and --corpus required")
    if a.exp == "x1" and a.model == "maedfer":
        raise SystemExit("X1 is registered for V-JEPA 2 and PE-Core only")
    if not a.limit_splits and (not FREEZE.exists() or json.loads(FREEZE.read_text())["deps"] != dp):
        raise SystemExit("x: code differs from analysis/paa/x_freeze.json")
    res, extra, preds, t0, done = {}, {}, {}, time.time(), 0
    rng = np.random.default_rng(2027)
    for fold, seeds, tr, te, n in splits(a.corpus, a.model):
        y = te[1].cpu().numpy()
        B = budget(a.model, a.corpus, tr[0].shape[-1], n)
        preds[f"y__split{fold}"] = y
        for seed in seeds:
            if a.exp == "x1":
                x1(tr, te, B, seed, n, res, extra, fold, y)
            elif a.exp == "x2":
                x2(a.model, tr, te, B, seed, n, res, extra, fold, y)
            else:
                x3(a.model, a.corpus, tr, te, B, seed, n, res, extra, fold, y, rng)
            print(a.exp, a.model, a.corpus, fold, seed, " ".join(f"{k} {v['uar'][-1]:.2f}" for k, v in res.items()),
                  f"({time.time() - t0:.0f}s)", flush=True)
            done += 1
            if a.limit_splits and done >= a.limit_splits:
                break
        if a.limit_splits and done >= a.limit_splits:
            break
    sfx = "_smoke" if a.limit_splits else ""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.exp}_{a.model}_{a.corpus}{sfx}.json").write_text(json.dumps(
        {"exp": a.exp, "model": a.model, "corpus": a.corpus, "budget": B, "n_classes": n, "deps": dp,
         "results": res, "extra": extra, "seconds": time.time() - t0}, indent=1))


if __name__ == "__main__":
    main()
