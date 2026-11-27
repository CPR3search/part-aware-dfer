from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from partaware.paths import WS

from partaware.caching import cache_ferv39k as C

P = C.P
VIEWS = {1: (0, True), 2: (1, False), 3: (1, True)}


def indices(n, segment):
    base = np.linspace(0, n - 1, 16)
    if segment == 1:
        base = base + (base[1] - base[0]) / 2 if n > 1 else base
    return np.clip(base.round().astype(int), 0, n - 1)


def main() -> None:
    ids = C.clip_ids()
    z = zipfile.ZipFile(C.ZIP)
    frames: dict[str, list[str]] = {}
    for n in z.namelist():
        if n.endswith(".jpg"):
            frames.setdefault(n[len("2_ClipsforFaceCrop/"):].rsplit("/", 1)[0], []).append(n)
    device = torch.device("cuda")
    models = {r: C.build(r, device) for r in ("region", "org")}
    captured = {r: [] for r in models}
    for r, m in models.items():
        m.norm.register_forward_hook(lambda _m, _i, o, r=r: captured[r].append(o.detach().float().cpu()))
    for view, (segment, flip) in VIEWS.items():
        out = {r: [] for r in models}
        batch = []

        def flush():
            if not batch:
                return
            x = torch.stack(batch).to(device)
            for r, m in models.items():
                captured[r].clear()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    m.forward_features(x)
                arr = captured[r][0].numpy()
                out[r].append((P.regrid_org_tokens(arr) if r == "org" else arr).astype(np.float16))
            batch.clear()

        for i, clip in enumerate(ids, 1):
            files = sorted(frames[clip], key=lambda n: int(Path(n).stem))
            a = np.stack([np.asarray(Image.open(io.BytesIO(z.read(files[k]))).convert("RGB").resize((224, 224)))
                          for k in indices(len(files), segment)])
            if flip:
                a = a[:, :, ::-1]
            a = (a.astype(np.float32) / 255.0 - P.IMAGENET_MEAN) / P.IMAGENET_STD
            t = torch.from_numpy(np.ascontiguousarray(a)).permute(3, 0, 1, 2)
            t = torch.nn.functional.interpolate(t, size=(C.INPUT, C.INPUT), mode="bilinear", align_corners=False)
            batch.append(t)
            if len(batch) >= C.BATCH:
                flush()
            if i % 5000 == 0:
                print(f"    view {view}: {i}/{len(ids)}", flush=True)
        flush()
        for r, tag in (("region", f"maedfer_vox2_aligned_v{view}"), ("org", f"maedfer_vox2_aligned_v{view}_rows")):
            tok = np.concatenate(out[r])
            d = P.token_dir(C.ROOT, tag, "FERv39k")
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "tokens.npy", tok)
            np.save(d / "clip_ids.npy", np.array(ids))
            print(f"[views] {tag} {tok.shape}", flush=True)


if __name__ == "__main__":
    main()
