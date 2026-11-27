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

P = A.P
DEV = "cuda"
EPOCHS, LR, WD, BATCH, DROPOUT, R_PROJ, TAU = 60, 1e-3, 0.05, 128, 0.1, 64, 1.0
D = 512
B_MAFW = 135179
INNER_SEEDS, HEAD_SEEDS, CONFIRM_SEED = (101, 102, 103), (0, 1, 2), 201


def sym(z, dim):
    return torch.cat([z.mean(dim), z.amax(dim), z.std(dim, unbiased=False)], dim=-1)


class Proj(nn.Module):

    def __init__(self, mode, r=R_PROJ):
        super().__init__()
        self.mode = mode
        if mode == "last":
            self.w = nn.Linear(D, r)
        elif mode in ("n1", "rep"):
            self.ws = nn.ModuleList(nn.Linear(D, r // 4) for _ in range(4))
        elif mode == "mix":
            self.a = nn.Parameter(torch.log(torch.tensor([0.1, 0.1, 0.1, 0.7])))
            self.w = nn.Linear(D, r)
        else:
            raise ValueError(mode)

    def forward(self, x):
        if self.mode == "last":
            return self.w(x[..., -D:])
        layers = x.reshape(*x.shape[:-1], 4, D)
        if self.mode == "n1":
            return torch.cat([w(layers[..., i, :]) for i, w in enumerate(self.ws)], -1)
        if self.mode == "rep":
            return torch.cat([w(layers[..., 3, :]) for w in self.ws], -1)
        wts = torch.softmax(self.a, 0)
        return self.w((layers * wts[:, None]).sum(-2))


def mlp(n_in, h, n_classes):
    return nn.Sequential(nn.LayerNorm(n_in), nn.Dropout(DROPOUT), nn.Linear(n_in, h), nn.GELU(), nn.Linear(h, n_classes))


class BandHead(nn.Module):

    def __init__(self, h, n_classes, R, region, mode="last", cov=False):
        super().__init__()
        self.R, self.region, self.cov = R, region, cov
        self.proj = Proj(mode)
        n_in = 3 * R_PROJ * R + (R_PROJ if cov else 0)
        self.net = mlp(n_in, h, n_classes)

    def summ(self, x):
        if self.region:
            x = x.reshape(x.shape[0], 4, 2, x.shape[-1])
        else:
            b, t, rows, d = x.shape
            x = x.reshape(b, t, self.R, rows // self.R, d).mean(3)
        z = self.proj(x)
        s = sym(z, 1).flatten(1)
        if self.cov:
            zc = z - z.mean(1, keepdim=True)
            s = torch.cat([s, (zc[:, :, 0] * zc[:, :, 1]).mean(1)], -1)
        return s

    def forward(self, x):
        return self.net(self.summ(x))


class Pooled(nn.Module):

    def __init__(self, h, n_classes, proj=None):
        super().__init__()
        self.proj = Proj(proj) if proj else None
        self.net = mlp(R_PROJ if proj else D, h, n_classes)

    def summ(self, x):
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        if self.proj is None:
            return x[..., -D:].mean(1)
        return self.proj(x).mean(1)

    def forward(self, x):
        return self.net(self.summ(x))


def build(factory, budget):
    lo, hi, best = 1, 8192, None
    with torch.random.fork_rng(devices=[]):
        while lo <= hi:
            mid = (lo + hi) // 2
            if sum(p.numel() for p in factory(mid).parameters()) <= budget:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
    if best is None:
        raise SystemExit("cannot fit budget")
    return factory(best), best


def load_cache(tag):
    d = P.token_dir(A.ROOT, tag, "MAFW")
    return np.load(d / "tokens.npy", mmap_mode="r"), {str(s): i for i, s in enumerate(np.load(d / "clip_ids.npy"))}


def strat_split(rows, seed, frac=0.2):
    rng = np.random.default_rng(seed)
    labs = np.array([lab for _, lab in rows])
    val = np.zeros(len(rows), bool)
    for lab in np.unique(labs):
        idx = np.flatnonzero(labs == lab)
        rng.shuffle(idx)
        val[idx[: max(1, int(round(frac * len(idx))))]] = True
    return [r for r, v in zip(rows, val) if not v], [r for r, v in zip(rows, val) if v]


VOCAB = None


def tensors(cache, rows, views=("",)):
    xs = []
    for v in views:
        tok, pos = CACHES[cache + v]
        idx = np.array([pos[Path(c).stem] for c, _ in rows])
        xs.append(torch.from_numpy(np.ascontiguousarray(tok[idx])).half().to(DEV))
    y = torch.tensor([VOCAB.index(lab) for _, lab in rows], device=DEV)
    return xs, y


CACHES: dict = {}


def train_member(spec, tr_rows, te_rows, seed, member, n_classes, views_train, views_test, epochs, mixup):
    cache, kind = spec["cache"], spec["kind"]
    if kind == "band":
        fac = lambda h: BandHead(h, n_classes, spec["R"], spec["region"], spec.get("mode", "last"), spec.get("cov", False))
    else:
        fac = lambda h: Pooled(h, n_classes, spec.get("proj"))
    torch.manual_seed(seed + 1000 * member)
    head, hidden = build(fac, spec["budget"])
    head = head.to(DEV)
    xtr_v, ytr = tensors(cache, tr_rows, views_train)
    xtr = torch.cat(xtr_v)
    ytr = ytr.repeat(len(views_train))
    xte_v, _ = tensors(cache, te_rows, views_test)
    prior = torch.bincount(ytr, minlength=n_classes).float() / len(ytr)
    offset = TAU * torch.log(prior.clamp_min(1e-12))
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    beta = torch.distributions.Beta(0.2, 0.2)
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(ytr), generator=g).to(DEV)
        for s0 in range(0, len(perm), BATCH):
            b = perm[s0 : s0 + BATCH]
            xb, yb = xtr[b].float(), ytr[b]
            if mixup and torch.rand(1, generator=g).item() < 0.5:
                sm = head.summ(xb)
                j = torch.randperm(len(b), generator=g).to(DEV)
                lam = beta.sample((len(b), 1)).to(DEV)
                logp = torch.log_softmax(head.net(lam * sm + (1 - lam) * sm[j]) + offset, -1)
                loss = -(lam[:, 0] * logp.gather(1, yb[:, None])[:, 0] + (1 - lam[:, 0]) * logp.gather(1, yb[j][:, None])[:, 0]).mean()
            else:
                loss = nn.functional.cross_entropy(head(xb) + offset, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    head.eval()
    with torch.no_grad():
        lp = torch.stack([torch.log_softmax(head(v.float()), -1) for v in xte_v]).mean(0)
    return lp, hidden, sum(p.numel() for p in head.parameters())


def scores(y, lp, n):
    p = lp.argmax(1).cpu().numpy()
    y = y.cpu().numpy()
    return 100 * float(np.mean([(p[y == c] == c).mean() for c in range(n) if (y == c).any()])), 100 * float((p == y).mean())


def region(budget, **kw):
    return {"cache": "region", "kind": "band", "R": 2, "region": True, "budget": budget, **kw}


def rows5(budget, **kw):
    return {"cache": "rows", "kind": "band", "R": 5, "region": False, "budget": budget, **kw}


def pooled(budget, cache="region", **kw):
    return {"cache": cache, "kind": "pooled", "budget": budget, **kw}


B = B_MAFW
L4 = {"region": "region_l4", "rows": "rows_l4"}
ARMS = {
    "inc": {"members": [region(B), rows5(B)]},
    "inc_pooled": {"members": [pooled(B)]},
    "p1_ep240": {"members": [region(B), rows5(B)], "epochs": 240},
    "p1_ep240_pooled": {"members": [pooled(B)], "epochs": 240},
    "p1_views": {"members": [region(B), rows5(B)], "views": True},
    "p1_views_pooled": {"members": [pooled(B)], "views": True},
    "p2_last_l4": {"members": [region(B, mode="last", cache=L4["region"]), rows5(B, mode="last", cache=L4["rows"])]},
    "p2_n1": {"members": [region(B, mode="n1", cache=L4["region"]), rows5(B, mode="n1", cache=L4["rows"])]},
    "p2_rep": {"members": [region(B, mode="rep", cache=L4["region"]), rows5(B, mode="rep", cache=L4["rows"])]},
    "p2_mix": {"members": [region(B, mode="mix", cache=L4["region"]), rows5(B, mode="mix", cache=L4["rows"])]},
    "p2_pooled_projlast": {"members": [pooled(B, cache=L4["region"], proj="last")]},
    "p2_pooled_n1": {"members": [pooled(B, cache=L4["region"], proj="n1")]},
    "p2_pooled_mix": {"members": [pooled(B, cache=L4["region"], proj="mix")]},
    "p3_mixup": {"members": [region(B), rows5(B)], "mixup": True},
    "p3_mixup_pooled": {"members": [pooled(B)], "mixup": True},
    "p4_cov": {"members": [region(B, cov=True), rows5(B)]},
    "p5_four": {"members": [region(B // 2), rows5(B // 2), region(B // 2), rows5(B // 2)]},
    "p5_four_pooled": {"members": [pooled(B // 2), pooled(B // 2), pooled(B // 2), pooled(B // 2)]},
    "combo": {"members": [region(B // 2), rows5(B // 2), region(B // 2), rows5(B // 2)], "views": True},
    "combo_pooled": {"members": [pooled(B // 2), pooled(B // 2), pooled(B // 2), pooled(B // 2)], "views": True},
}
PILOTS = {
    "inc": ["inc", "inc_pooled"],
    "p1": ["p1_ep240", "p1_ep240_pooled", "p1_views", "p1_views_pooled"],
    "p2": ["p2_last_l4", "p2_n1", "p2_rep", "p2_mix", "p2_pooled_projlast", "p2_pooled_n1", "p2_pooled_mix"],
    "p3": ["p3_mixup", "p3_mixup_pooled"],
    "p4": ["p4_cov"],
    "p5": ["p5_four", "p5_four_pooled"],
}


def need_caches(arms):
    tags = set()
    for a in arms:
        cfg = ARMS[a]
        for m in cfg["members"]:
            base = {"region": A.TAG, "rows": A.TAG + "_rows", "region_l4": A.TAG + "_l4", "rows_l4": A.TAG + "_l4_rows"}[m["cache"]]
            tags.add((m["cache"], base, ""))
            if cfg.get("views"):
                for v in ("_v1", "_v2", "_v3"):
                    vb = base.replace(A.TAG, A.TAG + v, 1)
                    tags.add((m["cache"], vb, v))
    for key, tag, v in tags:
        if key + v not in CACHES:
            CACHES[key + v] = load_cache(tag)


def run_arm(arm, tr_rows, te_rows, seed, n_classes):
    cfg = ARMS[arm]
    vt = ("", "_v1", "_v2", "_v3") if cfg.get("views") else ("",)
    lps, info = [], []
    for i, m in enumerate(cfg["members"]):
        lp, hidden, n_par = train_member(m, tr_rows, te_rows, seed, i, n_classes, vt, vt, cfg.get("epochs", EPOCHS), cfg.get("mixup", False))
        lps.append(lp)
        info.append({"hidden": hidden, "params": n_par})
    _, yte = tensors(cfg["members"][0]["cache"], te_rows)
    u, w = scores(yte, torch.stack(lps).mean(0), n_classes)
    return u, w, info


def main() -> None:
    global VOCAB
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilots", default="inc,p2,p3,p4,p5")
    ap.add_argument("--confirm", default="", help="comma list of arms to run on the confirmation split")
    ap.add_argument("--check", action="store_true", help="reproduce source SetSplit/pooled on official fold 0")
    args = ap.parse_args()
    VOCAB = A.label_vocabulary(A.ROOT, 5, "single")
    n = len(VOCAB)
    dest = WS / "analysis" / "pilots.json"
    out = json.loads(dest.read_text()) if dest.exists() else {"inner": {}, "confirm": {}}

    if args.check:
        need_caches(["inc", "inc_pooled"])
        rows = A.read_fold(A.ROOT, 0, "single")
        for arm, ref in (("inc_pooled", "pooled"), ("setsplit_only", "setsplit")):
            if arm == "setsplit_only":
                ARMS[arm] = {"members": [region(B)]}
            u, w, info = run_arm(arm, rows["train"], rows["test"], 0, n)
            print(f"[check] {arm}: UAR {u:.2f} (LA loss; CE-loss reference {ref}, fold 0, seed 0) {info}", flush=True)
        return

    t0 = time.time()
    fold0 = A.read_fold(A.ROOT, 0, "single")["train"]
    arms = [a for p in args.pilots.split(",") if p for a in PILOTS[p]]
    need_caches(arms)
    for arm in arms:
        res = out["inner"].setdefault(arm, {})
        for sp in INNER_SEEDS:
            tr, va = strat_split(fold0, sp)
            for seed in HEAD_SEEDS:
                key = f"{sp}_{seed}"
                if key in res:
                    continue
                u, w, info = run_arm(arm, tr, va, seed, n)
                res[key] = {"uar": u, "war": w, "members": info}
                dest.write_text(json.dumps(out, indent=1))
        mu = np.mean([v["uar"] for v in res.values()])
        mw = np.mean([v["war"] for v in res.values()])
        print(f"{arm:<20} inner UAR {mu:6.2f} WAR {mw:6.2f}  ({time.time() - t0:.0f}s)", flush=True)

    if args.confirm:
        fold1 = A.read_fold(A.ROOT, 1, "single")["train"]
        tr, va = strat_split(fold1, CONFIRM_SEED)
        for arm in args.confirm.split(","):
            need_caches([arm])
            res = out["confirm"].setdefault(arm, {})
            for seed in HEAD_SEEDS:
                if str(seed) in res:
                    continue
                u, w, info = run_arm(arm, tr, va, seed, n)
                res[str(seed)] = {"uar": u, "war": w, "members": info}
                dest.write_text(json.dumps(out, indent=1))
            print(f"[confirm] {arm:<20} UAR {np.mean([v['uar'] for v in res.values()]):6.2f}", flush=True)


if __name__ == "__main__":
    main()
