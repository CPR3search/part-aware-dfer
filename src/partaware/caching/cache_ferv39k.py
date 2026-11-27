from __future__ import annotations

import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from partaware.paths import WS
SRC = WS

from partaware.common import probe_token_head as P

from partaware.paths import DATA_ROOT as ROOT
from partaware.paths import FERV39K_ZIP as ZIP
SPLITS = ROOT / "FERv39k" / "4_setups" / "All_scenes"
from partaware.paths import MAEDFER_CODE as CODE
from partaware.paths import MAEDFER_CKPT as WEIGHTS
N_FRAMES, SIZE, INPUT, BATCH = 16, 224, 160, 32


def clip_ids() -> list[str]:
    ids = set()
    for part in ("train", "test"):
        for line in (SPLITS / f"{part}_All.csv").read_text().splitlines():
            if line.strip():
                ids.add(line.split()[0])
    return sorted(ids)


def build(readout: str, device):
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pp", __import__("partaware.paths", fromlist=["x"]).PREPROCESS_MAFW)
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    if readout == "region":
        model, _e, _u = pp._build_maedfer(CODE, WEIGHTS, device)
        return model
    kw = dict(pp.MAEDFER_BUILD)
    kw["lg_classify_token_type"] = "org"
    sys.path.insert(0, str(CODE))
    import modeling_finetune as mf

    model = mf.vit_base_dim512_no_depth_patch16_160(**kw)
    st = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    st = st.get("model", st)
    enc = {k[len("encoder."):]: v for k, v in st.items() if k.startswith("encoder.")}
    miss, _ = model.load_state_dict(enc, strict=False)
    real = [k for k in miss if not k.startswith(("head.", "fc_norm."))]
    if real:
        raise SystemExit(f"{len(real)} encoder tensors missing (e.g. {real[:3]})")
    return model.eval().to(device)


def main() -> None:
    aligned = "--aligned" in sys.argv[1:]
    ids = clip_ids()
    pp = None
    if aligned:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_pp2", __import__("partaware.paths", fromlist=["x"]).PREPROCESS_MAFW)
        pp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pp)
        K = np.load(WS / "analysis" / "ferv39k_kps.npz")
        if [str(x) for x in K["ids"]] != ids:
            raise SystemExit("keypoint file does not match the split's clip list")
        kps, has_face = K["kps"], K["detected"].any(1)
        dst = pp.ARCFACE_5PT_112 * (SIZE / 112.0)
        print(f"[ferv39k] aligned mode: {int(has_face.sum())}/{len(ids)} clips have landmarks", flush=True)
    z = zipfile.ZipFile(ZIP)
    frames: dict[str, list[str]] = {}
    for n in z.namelist():
        if n.endswith(".jpg"):
            clip = n[len("2_ClipsforFaceCrop/"):].rsplit("/", 1)[0]
            frames.setdefault(clip, []).append(n)
    missing = [c for c in ids if c not in frames]
    if missing:
        raise SystemExit(f"{len(missing)} split clips not in the zip, e.g. {missing[:3]}")
    print(f"[ferv39k] {len(ids)} clips", flush=True)

    device = torch.device("cuda")
    models = {r: build(r, device) for r in ("region", "org")}
    captured: dict[str, list] = {r: [] for r in models}
    for r, m in models.items():
        m.norm.register_forward_hook(lambda _m, _i, o, r=r: captured[r].append(o.detach().float().cpu()))
    out = {r: [] for r in models}
    batch: list[torch.Tensor] = []

    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(device)
        for r, m in models.items():
            captured[r].clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                m.forward_features(x)
            if len(captured[r]) != 1:
                raise SystemExit(f"expected one norm call per batch for {r}")
            arr = captured[r][0].numpy().astype(np.float32)
            out[r].append(P.regrid_org_tokens(arr) if r == "org" else arr)
        batch.clear()

    t0 = time.time()
    for i, clip in enumerate(ids, 1):
        files = sorted(frames[clip], key=lambda n: int(Path(n).stem))
        idx = np.linspace(0, len(files) - 1, N_FRAMES).round().astype(int)
        a = np.empty((N_FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
        for j, k in enumerate(idx):
            im = Image.open(io.BytesIO(z.read(files[k]))).convert("RGB")
            if aligned and has_face[i - 1]:
                m = np.vstack([pp.umeyama(kps[i - 1, j], dst), [0, 0, 1]])
                inv = np.linalg.inv(m)[:2]
                im = im.transform((SIZE, SIZE), Image.AFFINE, tuple(inv.ravel()), resample=Image.BILINEAR)
            if im.size != (SIZE, SIZE):
                im = im.resize((SIZE, SIZE), Image.BILINEAR)
            a[j] = np.asarray(im)
        a = (a.astype(np.float32) / 255.0 - P.IMAGENET_MEAN) / P.IMAGENET_STD
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(3, 0, 1, 2)
        t = torch.nn.functional.interpolate(t, size=(INPUT, INPUT), mode="bilinear", align_corners=False)
        batch.append(t)
        if len(batch) >= BATCH:
            flush()
        if i % 2000 == 0:
            print(f"    {i}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    flush()

    sfx = "_fa" if aligned else ""
    for r, tag in (("region", "maedfer_vox2_aligned" + sfx), ("org", "maedfer_vox2_aligned" + sfx + "_rows")):
        tok = np.concatenate(out[r])
        d = P.token_dir(ROOT, tag, "FERv39k")
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "tokens.npy", tok)
        np.save(d / "clip_ids.npy", np.array(ids))
        print(f"[ferv39k] {r}: {tok.shape} -> {d}", flush=True)


if __name__ == "__main__":
    main()
