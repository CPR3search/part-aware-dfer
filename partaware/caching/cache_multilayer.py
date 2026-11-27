from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from partaware.paths import WS

from partaware.caching import cache_ferv39k as C

P = C.P
LAYERS = (12, 13, 14, 15)
BATCH = 24


def stems_and_loader(corpus):
    root = C.ROOT
    if corpus == "MAFW":
        from dfer.data.mafw import read_fold

        clips = {Path(c).stem for k in range(5) for r in read_fold(root, k, "single").values() for c, _ in r}
        d = root / "MAFW" / "frames" / "16f_224px_aligned"
        return sorted(clips), lambda s: np.load(d / f"{s}.npy")
    if corpus == "DFEW":
        d = root / "DFEW" / "clip_224x224_16f"
        return P.dfew_clip_ids(root, 5), lambda s: P.load_dfew_clip(d / s, 16, 224)
    ids = C.clip_ids()
    z = zipfile.ZipFile(C.ZIP)
    frames: dict[str, list[str]] = {}
    for n in z.namelist():
        if n.endswith(".jpg"):
            frames.setdefault(n[len("2_ClipsforFaceCrop/"):].rsplit("/", 1)[0], []).append(n)

    def load(clip):
        from PIL import Image

        files = sorted(frames[clip], key=lambda n: int(Path(n).stem))
        idx = np.linspace(0, len(files) - 1, 16).round().astype(int)
        return np.stack([np.asarray(Image.open(io.BytesIO(z.read(files[k]))).convert("RGB").resize((224, 224))) for k in idx])

    return ids, load


def main() -> None:
    corpus = sys.argv[1]
    stems, load = stems_and_loader(corpus)
    device = torch.device("cuda")
    model = C.build("region", device)
    nt, nh, nw = model.lg_num_region_size
    t, h, w = model.lg_region_size
    grabbed: dict[int, torch.Tensor] = {}
    for li in LAYERS:
        model.blocks[li].register_forward_hook(lambda _m, _i, o, li=li: grabbed.__setitem__(li, o.detach()))
    region_out, rows_out, batch = [], [], []

    def flush():
        if not batch:
            return
        grabbed.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.forward_features(torch.stack(batch).to(device))
            b = len(batch)
            reg, org = [], []
            for li in LAYERS:
                x = model.norm(rearrange(grabbed[li], "(b n) s c -> b n s c", b=b))
                reg.append(x[:, :, 0])
                org.append(rearrange(x[:, :, 1:], "b n s c -> b (n s) c"))
            reg = torch.cat(reg, -1).float().cpu().numpy()
            org = torch.cat(org, -1).float().cpu().numpy()
        region_out.append(reg.astype(np.float16))
        rows_out.append(P.regrid_org_tokens(org).astype(np.float16))
        batch.clear()

    for i, s in enumerate(stems, 1):
        a = (load(s).astype(np.float32) / 255.0 - P.IMAGENET_MEAN) / P.IMAGENET_STD
        x = torch.from_numpy(np.ascontiguousarray(a)).permute(3, 0, 1, 2)
        x = torch.nn.functional.interpolate(x, size=(C.INPUT, C.INPUT), mode="bilinear", align_corners=False)
        batch.append(x)
        if len(batch) >= BATCH:
            flush()
        if i % 2000 == 0:
            print(f"    {i}/{len(stems)}", flush=True)
    flush()
    for arr, tag in ((region_out, "maedfer_vox2_aligned_l4"), (rows_out, "maedfer_vox2_aligned_l4_rows")):
        tok = np.concatenate(arr)
        d = P.token_dir(C.ROOT, tag, corpus)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "tokens.npy", tok)
        np.save(d / "clip_ids.npy", np.array(stems))
        print(f"[l4] {corpus} {tok.shape} -> {d}", flush=True)


if __name__ == "__main__":
    main()
