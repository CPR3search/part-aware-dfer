from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from partaware.paths import WS

from partaware.caching import cache_ferv39k as C
from partaware.caching import cache_multilayer as M

P = C.P
spec = importlib.util.spec_from_file_location("_ppv", __import__("partaware.paths", fromlist=["x"]).PREPROCESS_MAFW)
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def mafw_segment1(stem: str) -> np.ndarray:
    av = pp._require_av()
    root = C.ROOT / "MAFW"
    lms = pp.read_landmarks(root / "landmarks" / f"{stem}.txt")
    with av.open(str(root / "clips" / f"{stem}.mp4"), metadata_errors="ignore") as cont:
        frames = [f.to_ndarray(format="rgb24") for f in cont.decode(video=0)]
    n = len(frames)
    base = pp.sample_indices(n, 16).astype(float)
    step = (n - 1) / 15 if n > 1 else 0.0
    idx = np.clip(np.round(base + step / 2), 0, n - 1).astype(int)
    return np.stack([pp.align_face(frames[i], lms[min(i, len(lms) - 1)], 224) for i in idx])


def main() -> None:
    corpus = sys.argv[1]
    stems, load0 = M.stems_and_loader(corpus)
    views = {1: "flip0"} if corpus == "DFEW" else {1: "flip0", 2: "seg1", 3: "flip1"}
    device = torch.device("cuda")
    models = {r: C.build(r, device) for r in ("region", "org")}
    cap = {r: [] for r in models}
    for r, m in models.items():
        m.norm.register_forward_hook(lambda _m, _i, o, r=r: cap[r].append(o.detach().float().cpu()))
    outs = {v: {r: [] for r in models} for v in views}
    batch = {v: [] for v in views}

    def prep(a):
        a = (a.astype(np.float32) / 255.0 - P.IMAGENET_MEAN) / P.IMAGENET_STD
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(3, 0, 1, 2)
        return torch.nn.functional.interpolate(t, size=(C.INPUT, C.INPUT), mode="bilinear", align_corners=False)

    def flush(v):
        if not batch[v]:
            return
        x = torch.stack(batch[v]).to(device)
        for r, m in models.items():
            cap[r].clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                m.forward_features(x)
            arr = cap[r][0].numpy()
            outs[v][r].append((P.regrid_org_tokens(arr) if r == "org" else arr).astype(np.float16))
        batch[v].clear()

    failures = 0
    for i, s in enumerate(stems, 1):
        a0 = load0(s)
        seg1 = None
        if corpus == "MAFW":
            try:
                seg1 = mafw_segment1(s)
            except Exception:
                failures += 1
                seg1 = a0
        for v, kind in views.items():
            a = {"flip0": a0[:, :, ::-1], "seg1": seg1, "flip1": None if seg1 is None else seg1[:, :, ::-1]}[kind]
            batch[v].append(prep(a))
            if len(batch[v]) >= C.BATCH:
                flush(v)
        if i % 2000 == 0:
            print(f"    {i}/{len(stems)}  segment-1 fallbacks {failures}", flush=True)
    for v in views:
        flush(v)
    for v in views:
        for r, tag in (("region", f"maedfer_vox2_aligned_v{v}"), ("org", f"maedfer_vox2_aligned_v{v}_rows")):
            tok = np.concatenate(outs[v][r])
            d = P.token_dir(C.ROOT, tag, corpus)
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "tokens.npy", tok)
            np.save(d / "clip_ids.npy", np.array(stems))
            print(f"[views] {corpus} {tag} {tok.shape}", flush=True)
    print(f"[views] {corpus}: segment-1 fallbacks {failures}/{len(stems)}", flush=True)


if __name__ == "__main__":
    main()
