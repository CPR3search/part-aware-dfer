from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from partaware.paths import WS

from partaware.caching import cache_backbones as B
from partaware.caching import cache_ferv39k as C
from partaware.caching import cache_multilayer as M

P = C.P
DATA = C.ROOT
CREMA = DATA / "CREMA-D" / "frames_16_face"
OUT = WS / "analysis" / "paa"
CLASSES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
FOLD_SIZES = [19, 18, 18, 18, 18]
GATE_N = 32
BS = {"mae_v0": 16, "mae_v1": 32, "vjepa2": 8, "pecore": 4}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_hash() -> str:
    h = hashlib.sha256()
    for f in ("cache_crema.py", "cache_backbones.py", "cache_ferv39k.py", "cache_multilayer.py"):
        h.update(next(__import__("partaware.paths", fromlist=["x"]).PKG_DIR.rglob(f)).read_bytes())
    return h.hexdigest()[:16]


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


def crema_ids() -> list[str]:
    return sorted(json.loads(line)["sample_id"] for line in (CREMA / "clips.jsonl").read_text().splitlines() if line.strip())


def label_of(cid: str) -> int:
    return CLASSES.index(cid.split("_")[2])


def actor_of(cid: str) -> int:
    return int(cid.split("_")[0])


def audit() -> None:
    man = {}
    for line in (CREMA / "clips.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["sample_id"] in man:
                raise SystemExit(f"duplicate id {r['sample_id']}")
            man[r["sample_id"]] = r
    ids = sorted(man)
    on_disk = sorted(p.stem for p in CREMA.glob("*.npy"))
    if on_disk != ids:
        raise SystemExit(f"npy files ({len(on_disk)}) do not match clips.jsonl ({len(ids)})")
    bad, kept_fallback, kept_partial, short = [], [], [], []
    labels, actors = {}, {}
    for cid in ids:
        npy, js = CREMA / f"{cid}.npy", CREMA / f"{cid}.json"
        if not js.exists():
            raise SystemExit(f"missing json {cid}")
        if sha(npy) != man[cid]["npy_sha256"] or sha(js) != man[cid]["json_sha256"]:
            raise SystemExit(f"hash mismatch {cid}")
        a = np.load(npy, mmap_mode="r")
        if a.shape != (16, 224, 224, 3) or a.dtype != np.uint8:
            raise SystemExit(f"bad array {cid} {a.shape} {a.dtype}")
        try:
            lab = label_of(cid)
        except ValueError:
            raise SystemExit(f"unparsable label {cid}")
        meta = json.loads(js.read_text())
        if meta.get("fallback"):
            kept_fallback.append(cid)
        if meta.get("valid_fraction", 1.0) < 1.0:
            kept_partial.append(cid)
        if meta.get("n_frames", 16) < 16:
            short.append((cid, meta.get("n_frames")))
        labels[CLASSES[lab]] = labels.get(CLASSES[lab], 0) + 1
        actors[actor_of(cid)] = actors.get(actor_of(cid), 0) + 1
    write_json(OUT / "crema_audit.json", {
        "n_clips": len(ids), "n_actors": len(actors), "clips_per_actor": [min(actors.values()), max(actors.values())],
        "labels": labels, "excluded": bad, "kept_fallback": kept_fallback, "kept_partial_detection": kept_partial,
        "kept_short_native": short, "code": code_hash(), "date": time.strftime("%Y-%m-%d %H:%M"), "passed": True})
    print("audit", len(ids), "clips", len(actors), "actors", labels, "fallback", len(kept_fallback),
          "partial", len(kept_partial), "short", short, flush=True)


def folds() -> None:
    au = json.loads((OUT / "crema_audit.json").read_text())
    assert au["passed"]
    ids = crema_ids()
    actors = sorted({actor_of(c) for c in ids})
    perm = np.random.default_rng(2027).permutation(len(actors))
    fold_of_actor, start = {}, 0
    for k, n in enumerate(FOLD_SIZES):
        for j in perm[start:start + n]:
            fold_of_actor[actors[j]] = k
        start += n
    assert start == len(actors) == 91
    clip_fold = {c: fold_of_actor[actor_of(c)] for c in ids}
    comp = []
    for k in range(5):
        te = [c for c in ids if clip_fold[c] == k]
        tr = [c for c in ids if clip_fold[c] != k]
        assert not ({actor_of(c) for c in te} & {actor_of(c) for c in tr})
        cte = [sum(label_of(c) == i for c in te) for i in range(6)]
        ctr = [sum(label_of(c) == i for c in tr) for i in range(6)]
        if min(cte) == 0 or min(ctr) == 0:
            raise SystemExit(f"fold {k} lacks a class; register a replacement before training")
        comp.append({"fold": k, "n_test": len(te), "n_actors": FOLD_SIZES[k], "test_class_counts": cte})
    obj = {"rule": "actors sorted; numpy default_rng(2027).permutation; sizes 19/18/18/18/18",
           "classes": CLASSES, "actor_fold": {str(a): k for a, k in fold_of_actor.items()}, "clip_fold": clip_fold,
           "composition": comp}
    write_json(OUT / "crema_folds.json", obj)
    (OUT / "crema_folds.sha256").write_text(sha(OUT / "crema_folds.json") + "\n")
    for c in comp:
        print(c, flush=True)


def mae_prep(a: np.ndarray) -> torch.Tensor:
    a = (a.astype(np.float32) / 255.0 - P.IMAGENET_MEAN) / P.IMAGENET_STD
    t = torch.from_numpy(np.ascontiguousarray(a)).permute(3, 0, 1, 2)
    return torch.nn.functional.interpolate(t, size=(C.INPUT, C.INPUT), mode="bilinear", align_corners=False)


class MAE:

    def __init__(self, device):
        self.models = {r: C.build(r, device) for r in ("region", "org")}
        self.cap = {r: [] for r in self.models}
        for r, m in self.models.items():
            m.norm.register_forward_hook(lambda _m, _i, o, r=r: self.cap[r].append(o.detach().float().cpu()))
        self.device = device

    def run(self, frames: list[np.ndarray], flip: bool) -> dict[str, np.ndarray]:
        bs = BS["mae_v1" if flip else "mae_v0"]
        out = {r: [] for r in self.models}
        for s in range(0, len(frames), bs):
            x = torch.stack([mae_prep(a[:, :, ::-1] if flip else a) for a in frames[s:s + bs]]).to(self.device)
            for r, m in self.models.items():
                self.cap[r].clear()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    m.forward_features(x)
                if len(self.cap[r]) != 1:
                    raise SystemExit(f"expected one norm call for {r}")
                arr = self.cap[r][0].numpy()
                arr = P.regrid_org_tokens(arr) if r == "org" else arr
                out[r].append(arr.astype(np.float16 if flip else np.float32))
        return {r: np.concatenate(v) for r, v in out.items()}


class Backbone:

    def __init__(self, name, device):
        self.name, self.device = name, device
        self.model = B.load_model(name, device)
        self.grab = {}
        self.model.blocks[B.MID].register_forward_hook(lambda _m, _i, o: self.grab.__setitem__("mid", o))
        self.model.blocks[-1].register_forward_hook(lambda _m, _i, o: self.grab.__setitem__("last", o))
        self.size = 256 if name == "vjepa2" else 336

    def prep(self, a: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(a).float().div(255).permute(3, 0, 1, 2)
        t = torch.nn.functional.interpolate(t.permute(1, 0, 2, 3), size=(self.size, self.size), mode="bilinear",
                                            align_corners=False).permute(1, 0, 2, 3)
        return (t - B.MEAN) / B.STD

    def run(self, frames: list[np.ndarray]) -> dict[str, np.ndarray]:
        bs, outs = BS[self.name], {"final": [], "b18": []}
        norm = self.model.norm
        for s in range(0, len(frames), bs):
            x = torch.stack([self.prep(a) for a in frames[s:s + bs]]).to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if self.name == "vjepa2":
                    self.model(x)
                    t, h, w = 8, 16, 16
                    feats = {k: norm(self.grab[k]).float() for k in ("mid", "last")}
                else:
                    b = x.shape[0]
                    fr = x[:, :, ::2].permute(0, 2, 1, 3, 4).reshape(-1, 3, 336, 336)
                    self.model.forward_features(fr)
                    npre = getattr(self.model, "num_prefix_tokens", 1)
                    t, h, w = 8, 24, 24
                    feats = {k: norm(self.grab[k])[:, npre:].float().reshape(b, t * h * w, -1) for k in ("mid", "last")}
            outs["b18"].append(B.to_rows(feats["mid"], t, h, w).cpu().numpy().astype(np.float16))
            outs["final"].append(B.to_rows(feats["last"], t, h, w).cpu().numpy().astype(np.float16))
        return {k: np.concatenate(v) for k, v in outs.items()}


def tags_mae():
    return {("v0", "region"): "maedfer_vox2_aligned", ("v0", "org"): "maedfer_vox2_aligned_rows",
            ("v1", "region"): "maedfer_vox2_aligned_v1", ("v1", "org"): "maedfer_vox2_aligned_v1_rows"}


def compare(new: np.ndarray, ref: np.ndarray) -> dict:
    n, r = new.astype(np.float64).reshape(len(new), -1), ref.astype(np.float64).reshape(len(ref), -1)
    rel = float(np.abs(n - r).mean() / np.abs(r).mean())
    cos = (n * r).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(r, axis=1))
    return {"rel_mae": rel, "min_cos": float(cos.min()), "ok": bool(rel < 0.01 and cos.min() > 0.999)}


def gate() -> None:
    stems, load = M.stems_and_loader("DFEW")
    ids = sorted(stems)[:GATE_N]
    ref_ids = list(np.load(P.token_dir(DATA, "maedfer_vox2_aligned", "DFEW") / "clip_ids.npy"))
    assert ref_ids[:GATE_N] == ids, "DFEW cache order differs from sorted ids"
    frames = [load(s) for s in ids]
    dev = torch.device("cuda")
    res = {}
    mae = MAE(dev)
    for v, flip in (("v0", False), ("v1", True)):
        out = mae.run(frames, flip)
        for r in ("region", "org"):
            tag = tags_mae()[(v, r)]
            ref = np.load(P.token_dir(DATA, tag, "DFEW") / "tokens.npy", mmap_mode="r")[:GATE_N]
            res[tag] = compare(out[r], ref)
    del mae
    torch.cuda.empty_cache()
    for name in ("vjepa2", "pecore"):
        bb = Backbone(name, dev)
        out = bb.run(frames)
        for k in ("final", "b18"):
            tag = f"{name}_{k}_rows"
            ref = np.load(P.token_dir(DATA, tag, "DFEW") / "tokens.npy", mmap_mode="r")[:GATE_N]
            res[tag] = compare(out[k], ref)
        del bb
        torch.cuda.empty_cache()
    passed = all(v["ok"] for v in res.values())
    write_json(OUT / "gate_crema.json", {"passed": passed, "tags": res, "n": GATE_N, "code": code_hash(),
                                         "date": time.strftime("%Y-%m-%d %H:%M")})
    for t, v in res.items():
        print(f"{t:32s} rel {v['rel_mae']:.5f} min cos {v['min_cos']:.6f} {'OK' if v['ok'] else 'FAIL'}", flush=True)
    print("GATE", "passed" if passed else "FAILED", flush=True)
    if not passed:
        sys.exit(3)


def save(tag: str, tok: np.ndarray, ids: list[str], limit) -> None:
    tag = tag + (f"_smoke{limit}" if limit else "")
    d = P.token_dir(DATA, tag, "CREMA-D")
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "tokens.tmp.npy", tok)
    os.replace(d / "tokens.tmp.npy", d / "tokens.npy")
    np.save(d / "clip_ids.npy", np.array(ids))
    print(f"[crema] {tag} {tok.shape} -> {d}", flush=True)


def extract(limit=None) -> None:
    cur = code_hash()
    for f in ("crema_audit.json", "gate_crema.json"):
        g = json.loads((OUT / f).read_text())
        if not g.get("passed") or g.get("code") != cur:
            raise SystemExit(f"{f}: not passed with the current code ({g.get('code')} vs {cur})")
    if sha(OUT / "crema_folds.json") != (OUT / "crema_folds.sha256").read_text().strip():
        raise SystemExit("fold manifest hash mismatch")
    ids = crema_ids()
    if limit:
        ids = ids[:: max(1, len(ids) // limit)][:limit]
    dev = torch.device("cuda")
    t0 = time.time()
    chunk = 512
    mae = MAE(dev)
    acc = {k: [] for k in tags_mae()}
    for s in range(0, len(ids), chunk):
        fr = [np.load(CREMA / f"{c}.npy") for c in ids[s:s + chunk]]
        for v, flip in (("v0", False), ("v1", True)):
            out = mae.run(fr, flip)
            for r in ("region", "org"):
                acc[(v, r)].append(out[r])
        print(f"    mae {min(s + chunk, len(ids))}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    for k, tag in tags_mae().items():
        save(tag, np.concatenate(acc[k]), ids, limit)
    del mae, acc
    torch.cuda.empty_cache()
    for name in ("vjepa2", "pecore"):
        bb = Backbone(name, dev)
        acc = {"final": [], "b18": []}
        for s in range(0, len(ids), chunk):
            fr = [np.load(CREMA / f"{c}.npy") for c in ids[s:s + chunk]]
            out = bb.run(fr)
            for k in acc:
                acc[k].append(out[k])
            print(f"    {name} {min(s + chunk, len(ids))}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
        for k in acc:
            save(f"{name}_{k}_rows", np.concatenate(acc[k]), ids, limit)
        del bb
        torch.cuda.empty_cache()
    if not limit:
        write_json(OUT / "extract_crema.json", {"complete": True, "code": cur, "n": len(ids),
                                                "date": time.strftime("%Y-%m-%d %H:%M"), "seconds": time.time() - t0})


if __name__ == "__main__":
    stage = sys.argv[1]
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    {"audit": audit, "folds": folds, "gate": gate, "extract": lambda: extract(lim)}[stage]()
