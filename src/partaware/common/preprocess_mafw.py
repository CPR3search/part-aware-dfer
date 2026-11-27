#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MAFW = "MAFW"


def _require_av():
    try:
        import av
    except ImportError as exc:
        raise SystemExit(
            "PyAV is required to decode MAFW clips. Add it to the project "
            "(`uv add av`) or run this stage in an environment that has it."
        ) from exc
    return av


def read_face_boxes(path: Path) -> np.ndarray:
    boxes = []
    for i, line in enumerate(path.read_text().splitlines()):
        if i % 2:
            continue
        parts = line.split()
        if len(parts) == 4:
            boxes.append([float(v) for v in parts])
    if not boxes:
        raise ValueError(f"no face boxes in {path}; the landmark file is not the expected format.")
    return np.asarray(boxes, dtype=np.float32)


ARCFACE_5PT_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def read_landmarks(path: Path) -> np.ndarray:
    pts = []
    for i, line in enumerate(path.read_text().splitlines()):
        if i % 2 == 0:
            continue
        vals = [float(v) for v in line.split()]
        if len(vals) != 136:
            raise ValueError(
                f"{path}:{i + 1} has {len(vals)} landmark values, expected 136 (68 points). "
                f"The alignment target depends on the iBUG-68 ordering."
            )
        pts.append(np.asarray(vals, dtype=np.float64).reshape(68, 2))
    if not pts:
        raise ValueError(f"no landmarks in {path}")
    return np.stack(pts)


def five_points(lm68: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            lm68[36:42].mean(0),
            lm68[42:48].mean(0),
            lm68[30],
            lm68[48],
            lm68[54],
        ]
    )


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src_m, dst_m = src.mean(0), dst.mean(0)
    src_d, dst_d = src - src_m, dst - dst_m
    cov = dst_d.T @ src_d / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[1, 1] = -1
    rot = u @ sign @ vt
    var = (src_d**2).sum() / len(src)
    scale = 1.0 if var == 0 else (d * np.diag(sign)).sum() / var
    m = np.zeros((2, 3))
    m[:, :2] = scale * rot
    m[:, 2] = dst_m - scale * rot @ src_m
    return m


def align_face(frame: np.ndarray, lm68: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    dst = ARCFACE_5PT_112 * (size / 112.0)
    m = umeyama(five_points(lm68), dst)
    full = np.vstack([m, [0, 0, 1]])
    inv = np.linalg.inv(full)[:2]
    out = Image.fromarray(frame).transform(
        (size, size), Image.AFFINE, tuple(inv.ravel()), resample=Image.BILINEAR
    )
    return np.asarray(out)


def crop_box(frame: np.ndarray, box: np.ndarray, margin: float = 0.15) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, int(x1 - mw)), max(0, int(y1 - mh))
    x2, y2 = min(w, int(x2 + mw)), min(h, int(y2 + mh))
    if x2 <= x1 or y2 <= y1:
        return frame
    return frame[y1:y2, x1:x2]


def sample_indices(n_available: int, n_wanted: int) -> np.ndarray:
    if n_available <= 0:
        raise ValueError("clip has no decodable frames.")
    return np.linspace(0, n_available - 1, num=n_wanted).round().astype(int)


def decode_clip(
    path: Path,
    boxes: np.ndarray | None,
    n_frames: int,
    size: int,
    landmarks: np.ndarray | None = None,
) -> np.ndarray:
    av = _require_av()
    from PIL import Image

    with av.open(str(path), metadata_errors="ignore") as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    if not frames:
        raise ValueError(f"{path} decoded to zero frames.")

    picked = sample_indices(len(frames), n_frames)
    out = np.empty((n_frames, size, size, 3), dtype=np.uint8)
    for slot, idx in enumerate(picked):
        img = frames[idx]
        if landmarks is not None and len(landmarks):
            out[slot] = align_face(img, landmarks[min(idx, len(landmarks) - 1)], size)
            continue
        if boxes is not None and len(boxes):
            img = crop_box(img, boxes[min(idx, len(boxes) - 1)])
        out[slot] = np.asarray(
            Image.fromarray(img).resize((size, size), Image.BILINEAR), dtype=np.uint8
        )
    return out


def clip_list(root: Path, task: str, n_folds: int) -> list[str]:
    from dfer.data.mafw import read_fold

    clips: set[str] = set()
    for k in range(n_folds):
        for rows in read_fold(root, k, task).values():
            clips.update(c for c, _ in rows)
    return sorted(clips)


def stage_frames(args) -> None:
    root = Path(args.root)
    clips = clip_list(root, args.task, args.n_folds)
    src = root / MAFW / "clips"
    lm = root / MAFW / "landmarks"
    suffix = "_aligned" if args.align else ""
    out = root / MAFW / "frames" / f"{args.n_frames}f_{args.size}px{suffix}"
    out.mkdir(parents=True, exist_ok=True)

    failures: list[tuple[str, str]] = []
    for i, clip in enumerate(clips, 1):
        dest = out / f"{Path(clip).stem}.npy"
        if dest.exists() and not args.overwrite:
            continue
        boxes, lms = None, None
        lm_path = lm / f"{Path(clip).stem}.txt"
        if lm_path.exists():
            boxes = read_face_boxes(lm_path)
            if args.align:
                try:
                    lms = read_landmarks(lm_path)
                except ValueError as exc:
                    failures.append((clip, f"landmarks unusable for alignment: {exc!r}"[:200]))
                    continue
        elif not args.allow_uncropped:
            failures.append((clip, "no landmark file; pass --allow-uncropped to use full frames"))
            continue
        try:
            np.save(dest, decode_clip(src / clip, boxes, args.n_frames, args.size, lms))
        except Exception as exc:
            failures.append((clip, repr(exc)[:200]))
        if i % 500 == 0:
            print(f"  {i}/{len(clips)} clips", flush=True)

    print(f"[frames] {len(clips) - len(failures)}/{len(clips)} clips -> {out}")
    if failures:
        report = out / "failures.json"
        report.write_text(json.dumps(dict(failures), indent=2) + "\n")
        raise SystemExit(
            f"{len(failures)} clips failed; see {report}. The cache must cover the whole "
            f"protocol or the loader will refuse it, which is the intended behaviour."
        )


MAEDFER_DEFAULT_CODE = "~/.cache/dfer/MAE-DFER"

MAEDFER_BUILD = dict(
    num_classes=1,
    all_frames=16,
    tubelet_size=2,
    depth=16,
    attn_type="local_global",
    lg_region_size=(2, 5, 10),
    lg_first_attn_type="self",
    lg_classify_token_type="region",
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_maedfer(code_dir: Path, weights: Path, device):
    import torch

    code_dir = Path(code_dir).expanduser()
    if not (code_dir / "modeling_finetune.py").exists():
        raise SystemExit(
            f"MAE-DFER code not found at {code_dir}.\n"
            f"  git clone https://github.com/sunlicai/MAE-DFER.git {code_dir}\n"
            f"(MIT licensed; it is imported, not vendored, and its commit is recorded.)"
        )
    try:
        import einops
        import timm
    except ImportError as exc:
        raise SystemExit(
            "The MAE-DFER encoder needs `timm` and `einops`, which are not core "
            "dependencies of this project because only this stage uses them:\n"
            "  uv sync --extra features"
        ) from exc

    sys.path.insert(0, str(code_dir))
    import modeling_finetune as mf

    model = mf.vit_base_dim512_no_depth_patch16_160(**MAEDFER_BUILD)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    encoder = {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")}
    if not encoder:
        raise SystemExit(
            f"{weights} has no `encoder.*` tensors; this is not a MAE-DFER checkpoint."
        )

    missing, unexpected = model.load_state_dict(encoder, strict=False)
    real_missing = [k for k in missing if not k.startswith(("head.", "fc_norm."))]
    if real_missing:
        raise SystemExit(
            f"{len(real_missing)} encoder tensors in the model are absent from {weights.name} "
            f"(e.g. {real_missing[:4]}). The build kwargs and the checkpoint disagree, so the "
            f"encoder would be partly randomly initialised and the features silently useless."
        )
    model.eval().to(device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model, ckpt.get("epoch"), sorted(unexpected)


def stage_features(args) -> None:
    import torch
    import torch.nn.functional as F

    if args.backbone != "maedfer":
        raise SystemExit(
            f"backbone {args.backbone!r} is not wired. Only 'maedfer' is, and its exact "
            f"build was verified against the checkpoint. Adding another means verifying "
            f"its own load the same way -- never trusting strict=False."
        )
    root = Path(args.root)
    frames_dir = (
        root
        / MAFW
        / "frames"
        / f"{args.n_frames}f_{args.size}px{'_aligned' if args.aligned else ''}"
    )
    if not frames_dir.is_dir():
        raise SystemExit(f"no frame cache at {frames_dir}; run the `frames` stage first.")

    clips = clip_list(root, args.task, args.n_folds)
    stems = [Path(c).stem for c in clips]
    missing = [c for c in stems if not (frames_dir / f"{c}.npy").exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(clips)} protocol clips are not in the frame cache "
            f"(e.g. {missing[:5]}). Extracting features for a subset would train the head "
            f"on a silently smaller corpus."
        )

    weights = Path(args.weights).expanduser()
    if not weights.exists():
        raise SystemExit(f"checkpoint not found: {weights}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[features] hashing {weights.name} ...", flush=True)
    weights_sha = _sha256(weights)
    model, ckpt_epoch, unexpected = _build_maedfer(Path(args.code_dir), weights, device)
    print(f"[features] encoder loaded on {device}; checkpoint epoch {ckpt_epoch}", flush=True)

    out = root / MAFW / "features" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    feats: list[np.ndarray] = []
    batch: list[torch.Tensor] = []

    def flush():
        if not batch:
            return
        with torch.no_grad():
            feats.append(
                model.forward_features(torch.stack(batch).to(device)).float().cpu().numpy()
            )
        batch.clear()

    for i, stem in enumerate(stems, 1):
        a = np.load(frames_dir / f"{stem}.npy").astype(np.float32) / 255.0
        a = (a - IMAGENET_MEAN) / IMAGENET_STD
        t = torch.from_numpy(a).permute(3, 0, 1, 2)
        if t.shape[-1] != args.input_size:
            t = F.interpolate(
                t, size=(args.input_size, args.input_size), mode="bilinear", align_corners=False
            )
        batch.append(t)
        if len(batch) >= args.batch_size:
            flush()
        if i % 500 == 0:
            print(f"  {i}/{len(stems)} clips", flush=True)
    flush()

    features = np.concatenate(feats).astype(np.float32)
    if len(features) != len(stems):
        raise SystemExit(f"encoded {len(features)} clips but the protocol has {len(stems)}.")
    np.savez(out / "features.npz", clip_ids=np.array(clips), features=features)

    from importlib.metadata import version as _v

    prov = {
        "backbone": "MAE-DFER vit_base_dim512_no_depth_patch16_160 (LGI-Former)",
        "pretraining": "VoxCeleb2, self-supervised (NOT a MAFW fine-tuned checkpoint)",
        "weights_file": weights.name,
        "weights_sha256": weights_sha,
        "checkpoint_epoch": ckpt_epoch,
        "build_kwargs": {
            k: list(v) if isinstance(v, tuple) else v for k, v in MAEDFER_BUILD.items()
        },
        "unexpected_ckpt_tensors": unexpected,
        "code_repo": "https://github.com/sunlicai/MAE-DFER (MIT)",
        "code_commit": _git_commit(Path(args.code_dir).expanduser()),
        "input": {
            "frames": args.n_frames,
            "cached_px": args.size,
            "model_px": args.input_size,
            "resize": "bilinear, align_corners=False",
        },
        "normalisation": {
            "mean": IMAGENET_MEAN.tolist(),
            "std": IMAGENET_STD.tolist(),
            "source": "MAE-DFER datasets.py (IMAGENET_DEFAULT)",
        },
        "feature_dim": int(features.shape[1]),
        "n_clips": len(features),
        "versions": {m: _v(m) for m in ("torch", "timm", "einops", "numpy")},
        "device": device.type,
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"[features] {len(features)} x {features.shape[1]} -> {out}/features.npz")
    print(f"[features] weights sha256 {weights_sha[:16]}...  provenance -> {out}/provenance.json")


def _git_commit(repo: Path) -> str | None:
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return None


def stage_au(args) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dfer.config.loader import load_config
    from dfer.data.emfacs import AFFWILD2_AUS, VERIFIED_AUS
    from dfer.models.registry import build_model
    from dfer.utils.checkpointing import load_checkpoint
    from preprocess_affwild2 import IMAGENET_MEAN, IMAGENET_STD, _build_fmae

    root = Path(args.root)
    frames_dir = (
        root
        / MAFW
        / "frames"
        / f"{args.n_frames}f_{args.size}px{'_aligned' if args.aligned else ''}"
    )
    if not frames_dir.is_dir():
        raise SystemExit(f"no frame cache at {frames_dir}; run the `frames` stage first.")

    clips = clip_list(root, args.task, args.n_folds)
    stems = [Path(c).stem for c in clips]
    missing = [c for c in stems if not (frames_dir / f"{c}.npy").exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(clips)} protocol clips are not in the frame cache "
            f"(e.g. {missing[:5]}); the AU cache must cover the whole protocol."
        )

    run = Path(args.detector_run)
    for required in ("config.yaml", "checkpoint_best.pt"):
        if not (run / required).exists():
            raise SystemExit(f"detector run {run} is missing {required}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb_weights = Path(args.weights).expanduser()
    print(f"[au] hashing {bb_weights.name} and the detector checkpoint ...", flush=True)
    bb_sha = _sha256(bb_weights)
    det_sha = _sha256(run / "checkpoint_best.pt")

    encoder = _build_fmae(Path(args.code_dir), bb_weights, args.backbone_size, device)
    cfg = load_config(run / "config.yaml")
    head = build_model(cfg, n_features=encoder.embed_dim, n_classes=len(AFFWILD2_AUS))
    load_checkpoint(run / "checkpoint_best.pt", model=head, map_location=device)
    head.eval().to(device)

    keep = [AFFWILD2_AUS.index(n) for n in VERIFIED_AUS]
    print(
        f"[au] detector emits {len(AFFWILD2_AUS)} AUs; keeping the {len(keep)} verified: "
        f"{[f'AU{n}' for n in VERIFIED_AUS]}",
        flush=True,
    )

    out = root / MAFW / "au" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    store = out / "au.npy"
    au_mm = np.lib.format.open_memmap(
        store,
        mode="w+",
        dtype=np.float32,
        shape=(len(stems), args.n_frames, len(VERIFIED_AUS)),
    )

    batch, idx = [], []

    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(device)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    f = encoder.forward_features(x)
            else:
                f = encoder.forward_features(x)
            p = torch.sigmoid(head(f.float())).cpu().numpy()
        p = p.reshape(len(idx), args.n_frames, len(AFFWILD2_AUS))[:, :, keep]
        for k, row in zip(idx, p, strict=True):
            au_mm[k] = row
        batch.clear()
        idx.clear()

    per_batch = max(1, args.batch_size // args.n_frames)
    for i, stem in enumerate(stems):
        a = np.load(frames_dir / f"{stem}.npy").astype(np.float32) / 255.0
        a = (a - IMAGENET_MEAN) / IMAGENET_STD
        t = torch.from_numpy(a).permute(0, 3, 1, 2)
        if t.shape[-1] != args.input_size:
            t = torch.nn.functional.interpolate(
                t, size=(args.input_size, args.input_size), mode="bilinear", align_corners=False
            )
        batch.extend(list(t))
        idx.append(i)
        if len(idx) >= per_batch:
            flush()
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(stems)} clips", flush=True)
    flush()
    au_mm.flush()
    np.save(out / "clip_ids.npy", np.asarray(clips))

    prov = {
        "stage": "au",
        "detector_run": str(run),
        "detector_checkpoint_sha256": det_sha,
        "backbone_weights": bb_weights.name,
        "backbone_weights_sha256": bb_sha,
        "au_columns": [f"AU{n}" for n in VERIFIED_AUS],
        "au_column_order_is_authoritative": True,
        "detector_emitted": [f"AU{n}" for n in AFFWILD2_AUS],
        "dropped": [f"AU{n}" for n in AFFWILD2_AUS if n not in VERIFIED_AUS],
        "why_dropped": "did not clear the cross-corpus check",
        "per_frame": True,
        "n_frames": args.n_frames,
        "n_clips": len(stems),
        "values": "sigmoid probabilities, NOT thresholded",
        "domain_note": (
            "the detector was trained on Aff-Wild2 cropped_aligned faces; MAFW frames are "
            "cropped with MAFW's own shipped boxes, so a cropping/alignment shift is present "
            "and unquantified"
        ),
        "device": device.type,
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"[au] {len(stems)} x {args.n_frames} x {len(VERIFIED_AUS)} -> {store}")
    print(f"[au] provenance -> {out}/provenance.json")


def stage_identities(args) -> None:
    raise SystemExit(
        "Deriving the identity grouping needs a face-recognition embedding, which is a model\n"
        "decision with its own provenance (name, weights sha256, clustering threshold) and a\n"
        "validation of its own: a grouping nobody checked is not a guard.\n"
        "Write it here, emitting {clip: identity} JSON for every clip in the protocol, then\n"
        "point data.identity_map at it and run protocol=subject_grouped for the leakage\n"
        "read-out. Until then the pilot reports MAFW's official clip-level protocol and the\n"
        "overlap it leaves, which the runner already measures and records."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", default="data", help="dataset root (default: data)")
    parser.add_argument("--task", default="compound", choices=("compound", "single"))
    parser.add_argument("--n-folds", type=int, default=5)
    sub = parser.add_subparsers(dest="stage", required=True)

    f = sub.add_parser("frames", help="decode + face-crop + sample frames")
    f.add_argument("--n-frames", type=int, default=16)
    f.add_argument("--size", type=int, default=224)
    f.add_argument("--overwrite", action="store_true")
    f.add_argument(
        "--align",
        action="store_true",
        help="similarity-align to the canonical 5-point template using the shipped 68 "
        "landmarks, instead of a plain box crop; writes to a separate *_aligned cache",
    )
    f.add_argument(
        "--allow-uncropped",
        action="store_true",
        help="use full frames for clips with no shipped face box, instead of failing",
    )
    f.set_defaults(func=stage_frames)

    x = sub.add_parser("features", help="frozen-encoder features from cached frames")
    x.add_argument("--backbone", default="maedfer", choices=("maedfer",))
    x.add_argument("--tag", required=True)
    x.add_argument("--weights", default="weights/maedfer_vox2_pretrain.pth")
    x.add_argument("--code-dir", default=MAEDFER_DEFAULT_CODE)
    x.add_argument("--n-frames", type=int, default=16)
    x.add_argument("--size", type=int, default=224, help="the CACHED frame size")
    x.add_argument("--aligned", action="store_true", help="read the *_aligned frame cache")
    x.add_argument("--input-size", type=int, default=160, help="what the backbone wants")
    x.add_argument("--batch-size", type=int, default=16)
    x.set_defaults(func=stage_features)

    a = sub.add_parser("au", help="AU activations per frame from a trained detector")
    a.add_argument("--tag", required=True)
    a.add_argument("--detector-run", required=True)
    a.add_argument("--weights", default="weights/FMAE_ViT_large.pth")
    a.add_argument("--backbone-size", default="large", choices=("base", "large", "small"))
    a.add_argument("--code-dir", default="~/.cache/dfer/FMAE-IAT")
    a.add_argument("--n-frames", type=int, default=16)
    a.add_argument("--size", type=int, default=224, help="the CACHED frame size")
    a.add_argument("--aligned", action="store_true", help="read the *_aligned frame cache")
    a.add_argument("--input-size", type=int, default=224)
    a.add_argument("--batch-size", type=int, default=256)
    a.set_defaults(func=stage_au)

    i = sub.add_parser("identities", help="derive the identity grouping MAFW does not ship")
    i.add_argument("--out", required=True)
    i.set_defaults(func=stage_identities)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
