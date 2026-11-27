from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def token_dir(root: Path, tag: str, corpus: str = "MAFW") -> Path:
    return root / corpus / "features" / f"{tag}_tokens"


def dfew_clip_ids(root: Path, n_folds: int = 5) -> list[str]:
    import csv

    ids: set[str] = set()
    for part in ("train", "test"):
        for k in range(1, n_folds + 1):
            f = root / "DFEW" / f"{part}(single-labeled)" / f"set_{k}.csv"
            with open(f) as fh:
                for row in csv.DictReader(fh):
                    ids.add(row["video_name"].strip().zfill(5))
    return sorted(ids)


def dfew_fold(root: Path, fold: int) -> dict[str, list[tuple[str, str]]]:
    import csv

    out = {}
    for part in ("train", "test"):
        f = root / "DFEW" / f"{part}(single-labeled)" / f"set_{fold + 1}.csv"
        rows = []
        with open(f) as fh:
            for r in csv.DictReader(fh):
                rows.append((r["video_name"].strip().zfill(5), r["label"].strip()))
        out[part] = rows
    return out


def load_dfew_clip(clip_dir: Path, n_frames: int, size: int) -> np.ndarray:
    from PIL import Image

    files = sorted(clip_dir.glob("*.jpg"), key=lambda q: int(q.stem))
    if len(files) != n_frames:
        raise SystemExit(f"{clip_dir} has {len(files)} frames, expected {n_frames}")
    out = np.empty((n_frames, size, size, 3), dtype=np.uint8)
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        out[i] = np.asarray(im)
    return out


def regrid_org_tokens(tok: np.ndarray) -> np.ndarray:
    b, n, c = tok.shape
    if n != 800:
        raise SystemExit(f"expected 800 'org' tokens, got {n}; the readout is not 'org'")
    x = tok.reshape(b, 4, 2, 1, 2, 5, 10, c)
    x = x.transpose(0, 1, 4, 2, 5, 3, 6, 7)
    x = x.reshape(b, 8, 10, 10, c)
    x = x.mean(3)
    return x.reshape(b, 4, 2, 10, c).mean(2)


def stage_cache(args) -> None:
    import importlib.util

    import torch

    from dfer.data.mafw import read_fold

    spec = importlib.util.spec_from_file_location(
        "_pp", Path(__file__).resolve().parent / "preprocess_mafw.py"
    )
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)

    root = Path(args.root)
    if args.corpus == "DFEW":
        stems = dfew_clip_ids(root, args.n_folds)
    else:
        clips: set[str] = set()
        for task in ("single", "compound"):
            for k in range(args.n_folds):
                for rows in read_fold(root, k, task).values():
                    clips.update(c for c, _ in rows)
        stems = sorted(Path(c).stem for c in clips)
    print(f"[cache] {args.corpus}: {len(stems)} clips", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if getattr(args, "readout", None) == "org":
        import torch as _t

        kw = dict(pp.MAEDFER_BUILD)
        kw["lg_classify_token_type"] = "org"
        sys.path.insert(0, str(Path(args.code_dir).expanduser()))
        import modeling_finetune as mf

        model = mf.vit_base_dim512_no_depth_patch16_160(**kw)
        ck = _t.load(Path(args.weights).expanduser(), map_location="cpu", weights_only=False)
        st = ck.get("model", ck)
        enc = {k[len("encoder.") :]: v for k, v in st.items() if k.startswith("encoder.")}
        miss, _ = model.load_state_dict(enc, strict=False)
        real = [k for k in miss if not k.startswith(("head.", "fc_norm."))]
        if real:
            raise SystemExit(f"{len(real)} encoder tensors missing (e.g. {real[:3]})")
        model.eval().to(device)
        print(f"[cache] readout=org, missing encoder tensors: {len(real)}", flush=True)
    else:
        model, _epoch, _unexp = pp._build_maedfer(
            Path(args.code_dir), Path(args.weights).expanduser(), device
        )
    captured: list = []
    model.norm.register_forward_hook(lambda _m, _i, o: captured.append(o.detach().float().cpu()))

    frames_dir = root / "MAFW" / "frames" / f"{args.n_frames}f_{args.size}px_aligned"
    dfew_dir = root / "DFEW" / "clip_224x224_16f"
    out, batch = [], []

    def flush():
        if not batch:
            return
        captured.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.forward_features(torch.stack(batch).to(device))
        if len(captured) != 1:
            raise SystemExit(f"expected one `norm` call per batch, saw {len(captured)}")
        arr = captured[0].numpy().astype(np.float32)
        out.append(regrid_org_tokens(arr) if getattr(args, "rowmode", False) else arr)
        batch.clear()

    for i, stem in enumerate(stems, 1):
        raw = (
            load_dfew_clip(dfew_dir / stem, args.n_frames, args.size)
            if args.corpus == "DFEW"
            else np.load(frames_dir / f"{stem}.npy")
        )
        a = raw.astype(np.float32) / 255.0
        a = (a - IMAGENET_MEAN) / IMAGENET_STD
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(3, 0, 1, 2)
        if t.shape[-1] != args.input_size:
            t = torch.nn.functional.interpolate(
                t, size=(args.input_size, args.input_size), mode="bilinear", align_corners=False
            )
        batch.append(t)
        if len(batch) >= args.batch_size:
            flush()
        if i % 1000 == 0:
            print(f"    {i}/{len(stems)}", flush=True)
    flush()

    tok = np.concatenate(out)
    d = token_dir(
        Path(args.root),
        args.tag + ("_rows" if getattr(args, "rowmode", False) else ""),
        args.corpus,
    )
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "tokens.npy", tok)
    np.save(d / "clip_ids.npy", np.array(stems))
    print(f"[cache] {tok.shape} -> {d}/tokens.npy")

    if getattr(args, "rowmode", False) or args.corpus != "MAFW":
        print("[cache] no pooled reference cache for this corpus; consistency check skipped")
        return

    pooled = np.load(root / "MAFW" / "features" / args.tag / "features.npz")
    ids = [Path(str(c)).stem for c in pooled["clip_ids"]]
    pos = {s: i for i, s in enumerate(stems)}
    take = np.array([pos[s] for s in ids])
    mean_tok = tok[take].mean(1)
    ref = pooled["features"]
    cos = float(
        (mean_tok * ref).sum(1).mean()
        / (np.linalg.norm(mean_tok, axis=1) * np.linalg.norm(ref, axis=1)).mean()
    )
    print(
        f"[cache] consistency vs the pooled cache: mean cosine {cos:.4f} "
        f"(fc_norm is applied after the mean, so this is a direction check, not equality)"
    )


def regrid_fmae_tokens(tok, grid: int, n_groups: int):
    n_tok = tok.shape[1]
    if n_tok != 1 + grid * grid:
        raise SystemExit(f"expected {1 + grid * grid} tokens (CLS + {grid}x{grid}), got {n_tok}")
    x = tok[:, 1:, :]
    t, _, c = x.shape
    x = x.reshape(t, grid, grid, c).mean(2)
    if t % n_groups:
        raise SystemExit(f"{t} frames does not divide into {n_groups} temporal groups")
    return x.reshape(n_groups, t // n_groups, grid, c).mean(1)


def regrid_grid_tokens(x, n_groups: int):
    t, h, _w, c = x.shape
    if t % n_groups:
        raise SystemExit(f"{t} frames does not divide into {n_groups} temporal groups")
    return x.mean(2).reshape(n_groups, t // n_groups, h, c).mean(1)


def stage_cache_swin(args) -> None:
    import timm
    import torch

    from dfer.data.mafw import read_fold

    root = Path(args.root)
    if args.corpus == "DFEW":
        stems = dfew_clip_ids(root, args.n_folds)
    else:
        clips: set[str] = set()
        for task in ("single", "compound"):
            for k in range(args.n_folds):
                for rows in read_fold(root, k, task).values():
                    clips.update(c for c, _ in rows)
        stems = sorted(Path(c).stem for c in clips)
    print(f"[swin] {args.corpus}: {len(stems)} clips", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(
        args.swin_model, pretrained=True, features_only=True, out_indices=(args.swin_stage,)
    )
    model.eval().to(device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    cfg = model.pretrained_cfg
    mean = np.array(cfg["mean"], dtype=np.float32)
    std = np.array(cfg["std"], dtype=np.float32)
    print(
        f"[swin] {args.swin_model} stage {args.swin_stage}; norm mean={mean} std={std}", flush=True
    )

    frames_dir = root / "MAFW" / "frames" / f"{args.n_frames}f_{args.size}px_aligned"
    dfew_dir = root / "DFEW" / "clip_224x224_16f"
    out = []
    for i, stem in enumerate(stems, 1):
        raw = (
            load_dfew_clip(dfew_dir / stem, args.n_frames, args.size)
            if args.corpus == "DFEW"
            else np.load(frames_dir / f"{stem}.npy")
        )
        a = (raw.astype(np.float32) / 255.0 - mean) / std
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feat = model(t.to(device))[0].float().cpu().numpy()
        if feat.ndim != 4:
            raise SystemExit(f"expected (T, H, W, C) from features_only, got {feat.shape}")
        out.append(regrid_grid_tokens(feat, args.n_groups))
        if i % 500 == 0:
            print(f"    {i}/{len(stems)}", flush=True)

    tok = np.stack(out)
    d = token_dir(Path(args.root), f"swin_s{args.swin_stage}_rows", args.corpus)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "tokens.npy", tok)
    np.save(d / "clip_ids.npy", np.array(stems))
    print(f"[swin] {tok.shape} -> {d}/tokens.npy")


def stage_cache_fmae(args) -> None:
    import importlib.util

    import torch

    from dfer.data.mafw import read_fold

    spec = importlib.util.spec_from_file_location(
        "_ppa", Path(__file__).resolve().parent / "preprocess_affwild2.py"
    )
    ppa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ppa)

    root = Path(args.root)
    if args.corpus == "DFEW":
        stems = dfew_clip_ids(root, args.n_folds)
    else:
        clips: set[str] = set()
        for task in ("single", "compound"):
            for k in range(args.n_folds):
                for rows in read_fold(root, k, task).values():
                    clips.update(c for c, _ in rows)
        stems = sorted(Path(c).stem for c in clips)
    print(f"[fmae] {args.corpus}: {len(stems)} clips", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ppa._build_fmae(
        Path(args.fmae_code), Path(args.fmae_weights).expanduser(), args.fmae_size, device
    )
    if getattr(model, "global_pool", False):
        raise SystemExit(
            "FMAE built with global_pool=True: it deletes `norm` and pre-pool "
            "tokens are unreachable. Build it with global_pool=False."
        )
    captured: list = []
    model.norm.register_forward_hook(lambda _m, _i, o: captured.append(o.detach().float().cpu()))

    grid = args.size // 16
    frames_dir = root / "MAFW" / "frames" / f"{args.n_frames}f_{args.size}px_aligned"
    dfew_dir = root / "DFEW" / "clip_224x224_16f"
    out = []
    for i, stem in enumerate(stems, 1):
        raw = (
            load_dfew_clip(dfew_dir / stem, args.n_frames, args.size)
            if args.corpus == "DFEW"
            else np.load(frames_dir / f"{stem}.npy")
        )
        a = raw.astype(np.float32) / 255.0
        a = (a - ppa.IMAGENET_MEAN) / ppa.IMAGENET_STD
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)
        captured.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.forward_features(t.to(device))
        if len(captured) != 1:
            raise SystemExit(f"expected one `norm` call per clip, saw {len(captured)}")
        out.append(regrid_fmae_tokens(captured[0].numpy().astype(np.float32), grid, args.n_groups))
        if i % 500 == 0:
            print(f"    {i}/{len(stems)}", flush=True)

    tok = np.stack(out)
    d = token_dir(Path(args.root), f"fmae_{args.fmae_size}_rows", args.corpus)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "tokens.npy", tok)
    np.save(d / "clip_ids.npy", np.array(stems))
    print(f"[fmae] {tok.shape} -> {d}/tokens.npy")


def stage_cache_rows(args) -> None:
    args.readout = "org"
    args.rowmode = True
    stage_cache(args)


def identity_clash(prev: dict, out: dict, fields) -> list[str]:
    return [k for k in fields if prev.get(k) is not None and prev.get(k) != out.get(k)]


class BudgetTooSmall(Exception):
    pass


class Heads:

    @staticmethod
    def build(kind: str, dim: int, n_classes: int, budget: int, dropout: float):
        import torch
        import torch.nn as nn

        class Pooled(nn.Module):
            def __init__(self, h):
                super().__init__()
                self.net = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Dropout(dropout),
                    nn.Linear(dim, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                return self.net(x.mean(1))

        class AttnPool(nn.Module):
            def __init__(self, h):
                super().__init__()
                self.score = nn.Linear(dim, 1)
                self.net = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Dropout(dropout),
                    nn.Linear(dim, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                w = torch.softmax(self.score(x), dim=1)
                return self.net((w * x).sum(1))

        class TokenAttn(nn.Module):
            def __init__(self, h):
                super().__init__()
                self.ln = nn.LayerNorm(dim)
                self.attn = nn.MultiheadAttention(dim, num_heads=1, batch_first=True)
                self.net = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Dropout(dropout),
                    nn.Linear(dim, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = self.ln(x)
                a, _ = self.attn(z, z, z, need_weights=False)
                return self.net((x + a).mean(1))


        def grid(x):
            return x.reshape(x.shape[0], 4, 2, x.shape[-1])

        def sym(x, dim):
            return torch.cat([x.mean(dim), x.amax(dim), x.std(dim, unbiased=False)], dim=-1)

        class SetSplit(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.proj = nn.Linear(dim, r)
                self.net = nn.Sequential(
                    nn.LayerNorm(6 * r),
                    nn.Dropout(dropout),
                    nn.Linear(6 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = self.proj(grid(x))
                z = sym(z, 1)
                return self.net(z.flatten(1))

        class GridMix(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.mt = nn.Parameter(torch.eye(4) + 0.01 * torch.randn(4, 4))
                self.ms = nn.Parameter(torch.eye(2) + 0.01 * torch.randn(2, 2))
                self.proj = nn.Linear(dim, r)
                self.net = nn.Sequential(
                    nn.LayerNorm(2 * r),
                    nn.Dropout(dropout),
                    nn.Linear(2 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = self.proj(grid(x))
                z = torch.einsum("ij,bjsr->bisr", self.mt, z)
                z = torch.einsum("ij,btjr->btir", self.ms, z)
                return self.net(z.mean(1).flatten(1))

        class LoRAttn(nn.Module):

            def __init__(self, h, r=16):
                super().__init__()
                self.q, self.k = nn.Linear(dim, r, bias=False), nn.Linear(dim, r, bias=False)
                self.v, self.o = nn.Linear(dim, r, bias=False), nn.Linear(r, dim, bias=False)
                self.scale = r**-0.5
                self.ln = nn.LayerNorm(dim)
                self.net = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Dropout(dropout),
                    nn.Linear(dim, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = self.ln(x)
                a = torch.softmax(self.q(z) @ self.k(z).transpose(1, 2) * self.scale, dim=-1)
                return self.net((x + self.o(a @ self.v(z))).mean(1))

        class LatePool(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.proj = nn.Linear(dim, r)
                self.net = nn.Sequential(
                    nn.LayerNorm(3 * r),
                    nn.Dropout(dropout),
                    nn.Linear(3 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = sym(self.proj(grid(x)), 1)
                return 0.5 * (self.net(z[:, 0]) + self.net(z[:, 1]))

        class EarlySplit(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.proj = nn.Linear(dim, r)
                self.collapse = nn.Linear(6 * r, 3 * r)
                self.net = nn.Sequential(
                    nn.LayerNorm(3 * r),
                    nn.Dropout(dropout),
                    nn.Linear(3 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = sym(self.proj(grid(x)), 1).flatten(1)
                return self.net(self.collapse(z))

        class SetSplitHalfOnly(nn.Module):

            def __init__(self, h, r=64, mode="diff"):
                super().__init__()
                self.mode = mode
                self.proj = nn.Linear(dim, r)
                self.net = nn.Sequential(
                    nn.LayerNorm(3 * r),
                    nn.Dropout(dropout),
                    nn.Linear(3 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = sym(self.proj(grid(x)), 1)
                top, bot = z[:, 0], z[:, 1]
                return self.net(top - bot if self.mode == "diff" else 0.5 * (top + bot))

        class SetSplitNoSpace(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.proj = nn.Linear(dim, r)
                self.net = nn.Sequential(
                    nn.LayerNorm(3 * r),
                    nn.Dropout(dropout),
                    nn.Linear(3 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                z = self.proj(grid(x)).mean(2)
                return self.net(sym(z, 1))

        class SetSplitOrdered(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.proj = nn.Linear(dim, r)
                self.net = nn.Sequential(
                    nn.LayerNorm(8 * r),
                    nn.Dropout(dropout),
                    nn.Linear(8 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                return self.net(self.proj(grid(x)).flatten(1))

        class SetSplitGated(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.proj = nn.Linear(dim, r)
                self.score = nn.Linear(dim, 1)
                self.net = nn.Sequential(
                    nn.LayerNorm(2 * r),
                    nn.Dropout(dropout),
                    nn.Linear(2 * r, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                g = grid(x)
                w = torch.softmax(self.score(g), dim=1)
                z = (w * self.proj(g)).sum(1)
                return self.net(z.flatten(1))

        class SetSplitClassWt(nn.Module):

            def __init__(self, h, r=64):
                super().__init__()
                self.proj = nn.Linear(dim, r)
                self.ln = nn.LayerNorm(3 * r)
                self.drop = nn.Dropout(dropout)
                self.trunk = nn.Sequential(nn.Linear(3 * r, h), nn.GELU())
                self.cls = nn.Linear(h, n_classes)
                self.alpha = nn.Parameter(torch.zeros(n_classes))

            def forward(self, x):
                z = self.proj(grid(x))
                z = sym(z, 1)
                s = self.cls(self.trunk(self.drop(self.ln(z))))
                a = torch.sigmoid(self.alpha)
                return (1 - a) * s[:, 0] + a * s[:, 1]

        class RowBands(nn.Module):

            def __init__(self, h, r=64, groups=2):
                super().__init__()
                self.g = groups
                self.proj = nn.Linear(dim, r)
                self.net = nn.Sequential(
                    nn.LayerNorm(3 * r * groups),
                    nn.Dropout(dropout),
                    nn.Linear(3 * r * groups, h),
                    nn.GELU(),
                    nn.Linear(h, n_classes),
                )

            def forward(self, x):
                b, t, rows, d = x.shape
                if rows % self.g:
                    raise SystemExit(
                        f"rows{self.g} needs the row count to divide evenly, but this cache has "
                        f"{rows} rows. Bands would straddle unequal numbers of rows and the "
                        f"comparison across arms would no longer be like-for-like."
                    )
                z = self.proj(x.reshape(b, t, self.g, rows // self.g, d).mean(3))
                return self.net(sym(z, 1).flatten(1))

        import functools

        named = {
            "setsplit_gated": SetSplitGated,
            "setsplit_classwt": SetSplitClassWt,
            "pooled": Pooled,
            "attnpool": AttnPool,
            "tokenattn": TokenAttn,
            "setsplit": SetSplit,
            "gridmix": GridMix,
            "loraattn": LoRAttn,
            "setsplit_nospace": SetSplitNoSpace,
            "late_pool": LatePool,
            "early_split": EarlySplit,
            "setsplit_diffonly": functools.partial(SetSplitHalfOnly, mode="diff"),
            "setsplit_meanonly": functools.partial(SetSplitHalfOnly, mode="mean"),
            "setsplit_ordered": SetSplitOrdered,
        }
        m_rows = re.fullmatch(r"rows(\d+)", kind)
        if m_rows:
            cls = functools.partial(RowBands, groups=int(m_rows.group(1)))
        elif kind in named:
            cls = named[kind]
        else:
            raise SystemExit(f"unknown arm {kind!r}; known: {sorted(named)} or rows<N>")
        lo, hi, best = 1, 8192, None
        with torch.random.fork_rng(devices=[]):
            while lo <= hi:
                mid = (lo + hi) // 2
                n = sum(p.numel() for p in cls(mid).parameters() if p.requires_grad)
                if n <= budget:
                    best, lo = mid, mid + 1
                else:
                    hi = mid - 1
        if best is None:
            floor = sum(p.numel() for p in cls(1).parameters() if p.requires_grad)
            raise BudgetTooSmall(
                f"arm {kind!r} cannot fit the matched budget of {budget:,} parameters: even at "
                f"hidden width 1 it needs {floor:,} (the attention block alone is ~4*d^2). Raise "
                f"--budget-hidden, or drop this arm from --arms; do NOT report it as matched."
            )
        model = cls(best)
        n_final = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n_final > budget:
            raise SystemExit(f"solver returned {n_final:,} > budget {budget:,} for {kind!r}")
        return model, best


def uar(y, p, n_classes):
    r = [float((p[y == c] == c).mean()) for c in range(n_classes) if (y == c).any()]
    return float(np.mean(r))


def stage_train(args) -> None:
    import torch
    import torch.nn as nn

    from dfer.data.mafw import label_vocabulary, read_fold

    root = Path(args.root)
    d = token_dir(root, args.tag, args.corpus)
    tok = np.load(d / "tokens.npy")
    stems = [str(s) for s in np.load(d / "clip_ids.npy")]
    pos = {s: i for i, s in enumerate(stems)}
    if args.corpus == "DFEW":
        vocab = sorted(
            {
                lab
                for k in range(args.n_folds)
                for rows in dfew_fold(root, k).values()
                for _, lab in rows
            },
            key=int,
        )
        fold_reader = lambda k: dfew_fold(root, k)
        key = lambda c: c
    else:
        vocab = label_vocabulary(root, args.n_folds, args.task)
        fold_reader = lambda k: read_fold(root, k, args.task)
        key = lambda c: Path(c).stem
    index = {lab: i for i, lab in enumerate(vocab)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] {args.corpus} tokens {tok.shape} | {len(vocab)} classes | {device}", flush=True)
    if tok.ndim == 4:
        print("[train] row-resolved cache: only the rows* arms are valid here", flush=True)

    import torch.nn as _nn

    if args.budget_hidden is None:
        raise SystemExit(
            "--budget-hidden is required for --stage train: it names the matched parameter "
            "budget (256 reproduces the pooled head every earlier arm in this project used)."
        )
    probe = _nn.Sequential(
        _nn.LayerNorm(tok.shape[-1]),
        _nn.Linear(tok.shape[-1], args.budget_hidden),
        _nn.Linear(args.budget_hidden, len(vocab)),
    )
    budget = sum(p.numel() for p in probe.parameters())
    print(f"[train] matched parameter budget: {budget:,}", flush=True)

    results: dict[str, list[float]] = {}
    cannot_fit: dict[str, str] = {}
    checkpoints: dict[str, dict[str, str]] = {}
    for kind in args.arms.split(","):
        try:
            with torch.random.fork_rng(devices=[]):
                Heads.build(kind, tok.shape[-1], len(vocab), budget, args.dropout)
        except BudgetTooSmall as exc:
            cannot_fit[kind] = str(exc)
            print(f"  {kind:<10} CANNOT FIT the {budget:,}-parameter budget; recorded, skipped")
            continue
        per_fold = []
        for fold in range(args.n_folds):
            rows = fold_reader(fold)

            def pack(part, rows=rows):
                idx = np.array([pos[key(c)] for c, _ in rows[part]])
                y = np.array([index[lab] for _, lab in rows[part]], dtype=np.int64)
                return torch.from_numpy(tok[idx]).to(device), torch.from_numpy(y).to(device)

            xtr, ytr = pack("train")
            xte, yte = pack("test")

            torch.manual_seed(args.seed)
            head, hidden = Heads.build(kind, tok.shape[-1], len(vocab), budget, args.dropout)
            head = head.to(device)
            n_par = sum(p.numel() for p in head.parameters())
            opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            crit = nn.CrossEntropyLoss()
            g = torch.Generator(device="cpu")
            g.manual_seed(args.seed)
            for _ in range(args.epochs):
                head.train()
                perm = torch.randperm(len(ytr), generator=g).to(device)
                for s in range(0, len(perm), args.batch):
                    b = perm[s : s + args.batch]
                    loss = crit(head(xtr[b]), ytr[b])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sched.step()
            head.eval()
            with torch.no_grad():
                pred = head(xte).argmax(1).cpu().numpy()
            per_fold.append(100 * uar(yte.cpu().numpy(), pred, len(vocab)))
            if args.save_heads:
                ck = Path(args.save_heads) / (
                    f"{args.corpus}_{args.tag}_{kind}_b{budget}_fold{fold}_seed{args.seed}.pt"
                )
                ck.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
                        "arm": kind,
                        "corpus": args.corpus,
                        "task": args.task,
                        "tag": args.tag,
                        "budget": budget,
                        "hidden": hidden,
                        "fold": fold,
                        "seed": args.seed,
                        "n_classes": len(vocab),
                        "uar": per_fold[-1],
                    },
                    ck,
                )
                digest = hashlib.sha256(ck.read_bytes()).hexdigest()
                ck.with_suffix(".pt.sha256").write_text(f"{digest}  {ck.name}\n")
                checkpoints[f"{kind}_fold{fold}"] = {"path": str(ck), "sha256": digest}
        results[kind] = per_fold
        a = np.array(per_fold)
        print(
            f"  {kind:<10} hidden {hidden:<5} params {n_par:>7,}  "
            f"UAR "
            + " ".join(f"{v:5.2f}" for v in per_fold)
            + f"   mean {a.mean():6.2f} +/- {a.std(ddof=1):.2f}",
            flush=True,
        )

    out = {
        "corpus": args.corpus,
        "task": args.task,
        "budget": budget,
        "per_fold": results,
        "cannot_fit": cannot_fit,
        "seed": args.seed,
        "tag": args.tag,
        "checkpoints": checkpoints,
    }

    def contrast(a_name: str, b_name: str) -> None:
        dd = np.array(results[a_name]) - np.array(results[b_name])
        se = dd.std(ddof=1) / np.sqrt(len(dd))
        lo, hi = dd.mean() - 2.776 * se, dd.mean() + 2.776 * se
        out[f"{a_name}_minus_{b_name}"] = {
            "mean": float(dd.mean()),
            "ci": [float(lo), float(hi)],
            "folds_up": int((dd > 0).sum()),
            "n_folds": len(dd),
        }
        print(
            f"  {a_name + ' - ' + b_name:<22} {dd.mean():+6.2f} +/- {dd.std(ddof=1):.2f}  "
            f"95% CI [{lo:+.2f}, {hi:+.2f}]  folds up {int((dd > 0).sum())}/{len(dd)}"
        )

    order = [k for k in args.arms.split(",") if k in results]
    ref = "pooled" if "pooled" in results else order[0]
    if len(order) > 1:
        print(f"\npaired against `{ref}` (t_.975,4 = 2.776):")
        for k in order:
            if k != ref:
                contrast(k, ref)
        adjacent = [(order[i], order[i - 1]) for i in range(1, len(order)) if order[i - 1] != ref]
        if adjacent:
            print("adjacent rungs:")
            for a, b in adjacent:
                contrast(a, b)
    dest = Path(args.out)
    if dest.exists() and not args.force:
        prev = json.loads(dest.read_text())
        ident = ("corpus", "task", "budget")
        if identity_clash(prev, out, ident):
            was = {k: prev.get(k) for k in ident}
            now = {k: out.get(k) for k in ident}
            raise SystemExit(
                f"{dest} already holds a DIFFERENT run: {was} vs {now}.\n"
                f"Overwriting it would destroy the only copy of that result -- this is exactly how "
                f"four rows of the R0 capacity sweep were lost. Pass a distinct --out (include the "
                f"budget in the name), or --force if you really mean to discard it."
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[train] -> {args.out}")


def stage_ensemble(args) -> None:
    import torch
    import torch.nn as nn

    from dfer.data.mafw import label_vocabulary, read_fold

    root = Path(args.root)
    if args.ens_set == "cross":
        MEMBERS = {
            "maedfer": ("maedfer_vox2_aligned_rows", "rows2"),
            "fmae": ("fmae_base_rows", "rows7"),
            "swin": ("swin_s2_rows", "rows14"),
        }
        ARMS = {
            "solo_maedfer": ["maedfer"],
            "solo_fmae": ["fmae"],
            "pair": ["maedfer", "fmae"],
            "trio": ["maedfer", "fmae", "swin"],
        }
    elif args.ens_set == "structure":
        MEMBERS = {
            "region": ("maedfer_vox2_aligned", "setsplit"),
            "rows": ("maedfer_vox2_aligned_rows", "rows5"),
        }
        ARMS = {
            "RR": ["region", "region"],
            "PP": ["rows", "rows"],
            "RP": ["region", "rows"],
        }
    else:
        MEMBERS = {
            "region": ("maedfer_vox2_aligned", "setsplit"),
            "rows": ("maedfer_vox2_aligned_rows", "rows5"),
        }
        ARMS = {
            "region_only": ["region"],
            "rows_only": ["rows"],
            "both": ["region", "rows"],
        }

    cache = {}
    for name, (tag, _arm) in MEMBERS.items():
        d = token_dir(root, tag, args.corpus)
        tok = np.load(d / "tokens.npy")
        ids = [str(x) for x in np.load(d / "clip_ids.npy")]
        cache[name] = (tok, ids)
    ref = next(iter(cache.values()))[1]
    for name, (_t, ids) in cache.items():
        if ids != ref:
            raise SystemExit(
                f"clip ordering differs for {name}; logits cannot be combined per clip"
            )
    pos = {c: i for i, c in enumerate(ref)}
    print(f"[ens] {len(ref)} clips, {len(cache)} encoders, identical ordering verified", flush=True)

    if args.corpus == "DFEW":
        vocab = sorted(
            {
                lab
                for k in range(args.n_folds)
                for rows in dfew_fold(root, k).values()
                for _, lab in rows
            },
            key=int,
        )
        fold_reader = lambda k: dfew_fold(root, k)
        key = lambda c: c
    else:
        vocab = label_vocabulary(root, args.n_folds, args.task)
        fold_reader = lambda k: read_fold(root, k, args.task)
        key = lambda c: Path(c).stem
    index = {lab: i for i, lab in enumerate(vocab)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total = args.budget_total
    results: dict[str, list[float]] = {}

    for arm, members in ARMS.items():
        per_member = total // len(members)
        per_fold = []
        for fold in range(args.n_folds):
            rows = fold_reader(fold)

            def pack(part, name, rows=rows):
                tok, _ = cache[name]
                idx = np.array([pos[key(c)] for c, _ in rows[part]])
                y = np.array([index[lab] for _, lab in rows[part]], dtype=np.int64)
                return torch.from_numpy(tok[idx]).to(device), torch.from_numpy(y).to(device)

            logits, yte_ref = None, None
            for mi, name in enumerate(members):
                xtr, ytr = pack("train", name)
                xte, yte = pack("test", name)
                torch.manual_seed(args.seed + (1000 * mi if args.ens_set == "structure" else 0))
                head, _h = Heads.build(
                    MEMBERS[name][1], xtr.shape[-1], len(vocab), per_member, args.dropout
                )
                head = head.to(device)
                opt = torch.optim.AdamW(
                    head.parameters(), lr=args.lr, weight_decay=args.weight_decay
                )
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
                crit = nn.CrossEntropyLoss()
                g = torch.Generator(device="cpu")
                g.manual_seed(args.seed)
                for _ in range(args.epochs):
                    head.train()
                    perm = torch.randperm(len(ytr), generator=g).to(device)
                    for b0 in range(0, len(perm), args.batch):
                        b = perm[b0 : b0 + args.batch]
                        loss = crit(head(xtr[b]), ytr[b])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    sched.step()
                head.eval()
                with torch.no_grad():
                    lg = torch.log_softmax(head(xte), dim=-1)
                logits = lg if logits is None else logits + lg
                yte_ref = yte
            pred = (logits / len(members)).argmax(1).cpu().numpy()
            per_fold.append(100 * uar(yte_ref.cpu().numpy(), pred, len(vocab)))
        results[arm] = per_fold
        a = np.array(per_fold)
        print(
            f"  {arm:<14} {len(members)} x {per_member:>7,}  "
            + " ".join(f"{v:5.2f}" for v in per_fold)
            + f"   mean {a.mean():6.2f} +/- {a.std(ddof=1):.2f}",
            flush=True,
        )

    out = {
        "corpus": args.corpus,
        "task": args.task,
        "budget": total,
        "seed": args.seed,
        "tag": "ensemble",
        "per_fold": results,
        "cannot_fit": {},
        "checkpoints": {},
        "members": {k: {"tag": v[0], "arm": v[1]} for k, v in MEMBERS.items()},
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[ens] -> {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=("cache", "cache-rows", "cache-fmae", "cache-swin", "train", "ensemble"),
        required=True,
    )
    p.add_argument("--root", default="data")
    p.add_argument("--corpus", default="MAFW", choices=("MAFW", "DFEW"))
    p.add_argument("--tag", default="maedfer_vox2_aligned")
    p.add_argument("--task", default="single")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--arms", default="pooled,attnpool,tokenattn")
    p.add_argument("--n-frames", type=int, default=16)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--input-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", default="weights/maedfer_vox2_pretrain.pth")
    p.add_argument("--code-dir", default="~/.cache/dfer/MAE-DFER")
    p.add_argument(
        "--budget-hidden",
        type=int,
        default=None,
        help="fix the matched budget to a pooled head of this hidden width (256 = the historical head)",
    )
    p.add_argument("--fmae-weights", default="weights/FMAE_ViT_base.pth")
    p.add_argument("--fmae-code", default="~/.cache/dfer/FMAE-IAT")
    p.add_argument("--fmae-size", default="base", choices=("base", "large"))
    p.add_argument("--swin-model", default="swin_base_patch4_window7_224.ms_in1k")
    p.add_argument("--swin-stage", type=int, default=2, help="0-3; 2 is the 14x14 grid")
    p.add_argument("--n-groups", type=int, default=4, help="temporal groups in the rows cache")
    p.add_argument(
        "--ens-set",
        default="cross",
        choices=("cross", "readout", "structure"),
        help="cross = different encoders (R16); readout = two readouts of one (R17)",
    )
    p.add_argument(
        "--budget-total",
        type=int,
        default=135179,
        help="TOTAL trainable budget, split evenly across ensemble members",
    )
    p.add_argument("--out", default="analysis/token-head-probe.json")
    p.add_argument(
        "--force", action="store_true", help="overwrite an --out holding a different run"
    )
    p.add_argument(
        "--save-heads",
        default=None,
        metavar="DIR",
        help="write each trained head plus a .sha256 sidecar here (invariant 6)",
    )
    args = p.parse_args()
    {
        "cache": stage_cache,
        "cache-rows": stage_cache_rows,
        "cache-fmae": stage_cache_fmae,
        "cache-swin": stage_cache_swin,
        "train": stage_train,
        "ensemble": stage_ensemble,
    }[args.stage](args)


if __name__ == "__main__":
    main()
