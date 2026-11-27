from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from partaware.paths import WS

from partaware.caching import cache_crema as CC
from partaware.training.matched import backbones as RB
from partaware.training.controls import controls2 as C2
from partaware.training.controls import controls3 as C3
from partaware.training.matched import levers as RL

DEV = "cuda"
OUT = WS / "analysis" / "paa"
SEEDS = (0, 1, 2)


def run_hash() -> str:
    h = hashlib.sha256()
    for f in ("crema.py", "backbones.py", "controls2.py", "controls3.py", "levers.py", "cache_crema.py"):
        h.update(next(__import__("partaware.paths", fromlist=["x"]).PKG_DIR.rglob(f)).read_bytes())
    return h.hexdigest()[:16]


FREEZE = OUT / "crema_freeze.json"
CACHE_TAGS = ["maedfer_vox2_aligned", "maedfer_vox2_aligned_rows", "maedfer_vox2_aligned_v1", "maedfer_vox2_aligned_v1_rows",
              "vjepa2_final_rows", "pecore_final_rows"]


def checkpoints() -> dict[str, Path]:
    _pe = __import__("partaware.paths", fromlist=["x"]).PECORE_CKPT
    pe = [Path(_pe)] if _pe else sorted(Path("~/.cache/huggingface/hub/models--timm--vit_pe_core_large_patch14_336.fb/snapshots").expanduser()
                .glob("*/*.safetensors"))
    assert len(pe) == 1, pe
    return {"maedfer": CC.C.WEIGHTS, "vjepa2": CC.B.VJEPA_CKPT, "pecore": pe[0].resolve()}


def provenance() -> dict:
    mods = sorted({Path(m.__file__).resolve() for m in list(sys.modules.values())
                   if getattr(m, "__file__", None) and __import__("partaware.paths", fromlist=["x"]).PKG_DIR in Path(m.__file__).resolve().parents})
    caches = {}
    for t in CACHE_TAGS:
        d = CC.P.token_dir(CC.DATA, t, "CREMA-D")
        caches[t] = {"tokens": CC.sha(d / "tokens.npy"), "ids": CC.sha(d / "clip_ids.npy")}
    return {"deps": {m.name: CC.sha(m) for m in mods}, "checkpoints": {k: CC.sha(v) for k, v in checkpoints().items()},
            "clips_jsonl": CC.sha(CC.CREMA / "clips.jsonl"), "folds": CC.sha(OUT / "crema_folds.json"),
            "cache_code": CC.code_hash(), "caches": caches}


def check_folds(cf_obj) -> None:
    ids = CC.crema_ids()
    actors = sorted({CC.actor_of(c) for c in ids})
    perm = np.random.default_rng(2027).permutation(len(actors))
    want, start = {}, 0
    for k, n in enumerate(CC.FOLD_SIZES):
        for j in perm[start:start + n]:
            want[str(actors[j])] = k
        start += n
    assert cf_obj["actor_fold"] == want, "actor_fold differs from the registered rule"
    cf = cf_obj["clip_fold"]
    assert sorted(cf) == ids, "clip_fold does not cover exactly the audited clips"
    assert all(cf[c] == want[str(CC.actor_of(c))] for c in ids), "clip_fold inconsistent with actor_fold"
    assert cf_obj["classes"] == CC.CLASSES
    for k in range(5):
        assert sum(v == k for v in want.values()) == CC.FOLD_SIZES[k]
        for part in ([c for c in ids if cf[c] == k], [c for c in ids if cf[c] != k]):
            assert {CC.label_of(c) for c in part} == set(range(6)), f"fold {k} lacks a class"


def load(tag):
    d = CC.P.token_dir(CC.DATA, tag, "CREMA-D")
    return np.load(d / "tokens.npy", mmap_mode="r"), [str(s) for s in np.load(d / "clip_ids.npy")]


def folds():
    f = OUT / "crema_folds.json"
    if CC.sha(f) != (OUT / "crema_folds.sha256").read_text().strip():
        raise SystemExit("fold manifest hash mismatch")
    obj = json.loads(f.read_text())
    check_folds(obj)
    return obj["clip_fold"]


def pack(tok, pos, ids, half=False):
    x = torch.from_numpy(np.ascontiguousarray(tok[[pos[c] for c in ids]]))
    assert torch.isfinite(x.float()).all()
    return (x.half() if half else x.float()).to(DEV)


def splits(model):
    cf = folds()
    allids = sorted(cf)
    y_all = {c: CC.label_of(c) for c in allids}
    if model == "maedfer":
        caches = {k: [load(CC.tags_mae()[(v, k2)]) for v in ("v0", "v1")] for k, k2 in (("region", "region"), ("rows", "org"))}
    else:
        caches = {"x": [load(f"{model}_final_rows")]}
    for vs in caches.values():
        for _, ids in vs:
            assert sorted(ids) == allids, "cache ids differ from the manifest"
    for fold in range(5):
        tr = [c for c in allids if cf[c] != fold]
        te = [c for c in allids if cf[c] == fold]
        assert not ({CC.actor_of(c) for c in tr} & {CC.actor_of(c) for c in te})
        ytr1 = torch.tensor([y_all[c] for c in tr], device=DEV)
        yte = torch.tensor([y_all[c] for c in te], device=DEV)
        data = {}
        for k, vs in caches.items():
            pos = [{c: i for i, c in enumerate(ids)} for _, ids in vs]
            if len(vs) == 1:
                data[k] = (pack(vs[0][0], pos[0], tr), ytr1, [pack(vs[0][0], pos[0], te)], yte)
            else:
                xtr = torch.cat([pack(t, p, tr, half=True) for (t, _), p in zip(vs, pos)])
                data[k] = (xtr, torch.cat([ytr1] * len(vs)), [pack(t, p, te, half=True) for (t, _), p in zip(vs, pos)], yte)
        yield fold, data, te


def nparams(h) -> int:
    return int(sum(p.numel() for p in h.parameters() if p.requires_grad))


def mae_arms(data, budget, seed, n, log):
    R, W = data["region"], data["rows"]
    q, qtm, qe = [], [], []
    for i, (cache, kind) in enumerate((("region", "setsplit"), ("rows", "rows5"), ("region", "setsplit"), ("rows", "rows5"))):
        init = seed + 1000 * i
        xtr, ytr, xte, _ = data[cache]
        h = RL.train(kind, xtr, ytr, budget // 2, seed, n, "ce", init, DEV)
        log.append({"arm": "part", "head": i, "kind": kind, "tokens": cache, "init": init, "params": nparams(h)})
        q.append(C2.lp(h, xte))
        if cache == "region":
            h = RL.train("pooled", R[0], R[1], budget // 2, seed, n, "ce", init, DEV)
            qtm.append(C2.lp(h, R[2]))
        else:
            h = RL.train("pooled", C2.flat(W[0]), W[1], budget // 2, seed, n, "ce", init, DEV)
            qtm.append(C2.lp(h, W[2], C2.flat))
        log.append({"arm": "mean_tm", "head": i, "kind": "pooled", "tokens": cache, "init": init, "params": nparams(h)})
        x = data[cache]
        h = C3.ep(x[0], x[1], budget // 2, seed, n, init)
        log.append({"arm": "ep", "head": i, "kind": "ep32", "tokens": cache, "init": init, "params": nparams(h)})
        qe.append(C2.lp(h, x[2]))
    return {"part": torch.stack(q).mean(0), "mean_tm": torch.stack(qtm).mean(0), "ep": torch.stack(qe).mean(0)}


def vit_arms(data, budget, seed, n, log):
    xtr, ytr, xte, _ = data["x"]
    q, qp, qe = [], [], []
    for i, Rb in enumerate((2, 4, 2, 4)):
        init = seed + 1000 * i
        for arm, kind, h, acc in (("part", f"band{Rb}", RB.train("band", Rb, xtr, ytr, budget // 2, seed, init, n, loss="ce"), q),
                                  ("mean_tm", "pool", RB.train("pool", 0, xtr, ytr, budget // 2, seed, init, n, loss="ce"), qp),
                                  ("ep", "ep32", C3.ep(xtr, ytr, budget // 2, seed, n, init), qe)):
            log.append({"arm": arm, "head": i, "kind": kind, "tokens": "final_rows", "init": init, "params": nparams(h)})
            acc.append(C2.lp(h, xte))
    return {"part": torch.stack(q).mean(0), "mean_tm": torch.stack(qp).mean(0), "ep": torch.stack(qe).mean(0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("maedfer", "vjepa2", "pecore"))
    ap.add_argument("--limit-splits", type=int, default=0)
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    e = json.loads((OUT / "extract_crema.json").read_text()) if (OUT / "extract_crema.json").exists() else {}
    if not e.get("complete") or e.get("code") != CC.code_hash():
        raise SystemExit("crema: extraction incomplete or produced by different caching code")
    folds()
    prov = provenance()
    if a.freeze:
        if FREEZE.exists() and json.loads(FREEZE.read_text())["provenance"] != prov:
            raise SystemExit("crema: a different freeze record exists; remove it to freeze again")
        CC.write_json(FREEZE, {"date": time.strftime("%Y-%m-%d %H:%M"), "provenance": prov})
        print(json.dumps(prov, indent=1))
        return
    if not a.model:
        raise SystemExit("--model required")
    if not FREEZE.exists() or json.loads(FREEZE.read_text())["provenance"] != prov:
        raise SystemExit("crema: code, checkpoints, folds or caches differ from analysis/paa/crema_freeze.json")
    n = len(CC.CLASSES)
    d = 512 if a.model == "maedfer" else 1024
    budget = RB.budget_for(d, n)
    assert budget == {512: 133894, 1024: 265990}[d]
    res = {k: {"uar": [], "war": [], "split": [], "seed": []} for k in ("part", "mean_tm", "ep")}
    preds, heads, t0, done = {}, [], time.time(), 0
    for fold, data, te in splits(a.model):
        yte = next(iter(data.values()))[3].cpu().numpy()
        preds[f"y__split{fold}"] = yte
        preds[f"ids__split{fold}"] = np.array(te)
        for seed in SEEDS:
            log = []
            arms = (mae_arms if a.model == "maedfer" else vit_arms)(data, budget, seed, n, log)
            heads += [dict(r, split=fold, seed=seed) for r in log]
            for k, lp in arms.items():
                p = lp.argmax(1).cpu().numpy()
                r = res[k]
                r["uar"].append(RL.uar(yte, p, n)), r["war"].append(100 * float((p == yte).mean()))
                r["split"].append(fold), r["seed"].append(seed)
                preds[f"{k}__split{fold}__s{seed}"] = lp.cpu().numpy().astype(np.float32)
            print(a.model, fold, seed, " ".join(f"{k} {res[k]['uar'][-1]:.2f}" for k in res), f"({time.time() - t0:.0f}s)", flush=True)
            done += 1
            if a.limit_splits and done >= a.limit_splits:
                break
        if a.limit_splits and done >= a.limit_splits:
            break
    sfx = "_smoke" if a.limit_splits else ""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preds_crema").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "preds_crema" / f"{a.model}{sfx}.npz", **preds)
    CC.write_json(OUT / f"crema_{a.model}{sfx}.json", {"model": a.model, "budget": budget, "n_classes": n, "classes": CC.CLASSES,
                                                       "code": run_hash(), "cache_code": CC.code_hash(), "provenance": prov,
                                                       "results": res, "heads": heads,
                                                       "seconds": time.time() - t0})


if __name__ == "__main__":
    main()
