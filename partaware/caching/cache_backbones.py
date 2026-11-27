from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from partaware.paths import WS

from partaware.caching import cache_multilayer as M

P = M.P
from partaware.paths import VJEPA2_HUB as HUB
from partaware.paths import VJEPA2_CKPT as VJEPA_CKPT
MID = 17
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


def load_model(name, device):
    if name == "vjepa2":
        enc, _pred = torch.hub.load(str(HUB), "vjepa2_vit_large", source="local", pretrained=False, num_frames=16)
        sd = torch.load(VJEPA_CKPT, map_location="cpu", weights_only=False)["target_encoder"]
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        res = enc.load_state_dict(sd, strict=False)
        bad = [k for k in res.unexpected_keys if "pos_embed" not in k]
        if res.missing_keys or bad:
            raise SystemExit(f"V-JEPA 2 weights: missing {res.missing_keys[:3]} unexpected {bad[:3]}")
        return enc.eval().to(device)
    import timm

    m = timm.create_model("vit_pe_core_large_patch14_336", pretrained=True, num_classes=0)
    return m.eval().to(device)


def to_rows(x, t, h, w, n_groups=4, n_rows=8):
    b, _, c = x.shape
    x = x.reshape(b, t, h, w, c).mean(3)
    x = x.reshape(b, n_groups, t // n_groups, h, c).mean(2)
    return x.reshape(b, n_groups, n_rows, h // n_rows, c).mean(3)


def main() -> None:
    name, corpus = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    stems, load = M.stems_and_loader(corpus)
    stems = stems[:limit] if limit else stems
    device = torch.device("cuda")
    model = load_model(name, device)
    blocks = model.blocks
    norm = model.norm
    grab = {}
    blocks[MID].register_forward_hook(lambda _m, _i, o: grab.__setitem__("mid", o))
    blocks[-1].register_forward_hook(lambda _m, _i, o: grab.__setitem__("last", o))
    outs = {"final": [], "b18": []}
    batch = []
    bs = 8 if name == "vjepa2" else 4

    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if name == "vjepa2":
                model(x)
                t, h, w = 8, 16, 16
                feats = {k: norm(grab[k]).float() for k in ("mid", "last")}
            else:
                b = x.shape[0]
                frames = x[:, :, ::2].permute(0, 2, 1, 3, 4).reshape(-1, 3, 336, 336)
                model.forward_features(frames)
                npre = getattr(model, "num_prefix_tokens", 1)
                t, h, w = 8, 24, 24
                feats = {k: norm(grab[k])[:, npre:].float().reshape(b, t * h * w, -1) for k in ("mid", "last")}
        outs["b18"].append(to_rows(feats["mid"], t, h, w).cpu().numpy().astype(np.float16))
        outs["final"].append(to_rows(feats["last"], t, h, w).cpu().numpy().astype(np.float16))
        batch.clear()

    size = 256 if name == "vjepa2" else 336
    t0 = time.time()
    for i, s in enumerate(stems, 1):
        a = torch.from_numpy(load(s)).float().div(255).permute(3, 0, 1, 2)
        a = torch.nn.functional.interpolate(a.permute(1, 0, 2, 3), size=(size, size), mode="bilinear",
                                            align_corners=False).permute(1, 0, 2, 3)
        batch.append((a - MEAN) / STD)
        if len(batch) >= bs:
            flush()
        if i % 2000 == 0:
            print(f"    {i}/{len(stems)}  {time.time() - t0:.0f}s", flush=True)
    flush()
    for k in ("final", "b18"):
        tok = np.concatenate(outs[k])
        tag = f"{name}_{k}_rows" + (f"_smoke{limit}" if limit else "")
        d = P.token_dir(M.C.ROOT, tag, corpus)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "tokens.npy", tok)
        np.save(d / "clip_ids.npy", np.array(stems))
        print(f"[{name}] {corpus} {k}: {tok.shape} -> {d}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
