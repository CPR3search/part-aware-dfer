import os
from pathlib import Path

_here = Path(__file__).resolve()
_repo = _here.parents[2]
WS = Path(os.environ.get("PARTAWARE_ROOT", _repo if (_repo / "src" / "partaware").is_dir() else Path.cwd())).resolve()
PKG_DIR = _here.parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", WS / "data")).expanduser()
WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", WS / "weights")).expanduser()
MAEDFER_CKPT = Path(os.environ.get("MAEDFER_CKPT", WEIGHTS_DIR / "maedfer_vox2_pretrain.pth")).expanduser()
MAEDFER_CODE = Path(os.environ.get("MAEDFER_CODE", "~/.cache/dfer/MAE-DFER")).expanduser()
FERV39K_ZIP = Path(os.environ.get("FERV39K_ZIP", DATA_ROOT / "FERv39k" / "2_ClipsforFaceCrop.zip")).expanduser()
VJEPA2_HUB = Path(os.environ.get(
    "VJEPA2_HUB", "~/.cache/torch/hub/facebookresearch_vjepa2_204698b45b3712590f06245fbfba32d3be539812")).expanduser()
VJEPA2_CKPT = Path(os.environ.get("VJEPA2_CKPT", WEIGHTS_DIR / "vjepa2" / "vitl.pt")).expanduser()
PECORE_CKPT = os.environ.get("PECORE_CKPT")
PREPROCESS_MAFW = PKG_DIR / "common" / "preprocess_mafw.py"
