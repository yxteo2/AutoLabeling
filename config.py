from pathlib import Path
from typing import Set


# Allowed image extensions
ALLOWED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# Base project directory
BASE_DIR = Path(__file__).resolve().parent


# Model configuration paths (update these to match your environment)
DINO_CONFIG_PATH = Path(r"C:\yuxuan\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py")
DINO_CHECKPOINT_PATH = Path(r"C:\yuxuan\GroundingDINO\groundingdino_swint_ogc.pth")


SAM2_CONFIG_PATH = Path(r"C:\yuxuan\GroundingDINO\sam2_repo\sam2\configs\sam2\sam2_hiera_l.yaml")
SAM2_CHECKPOINT_PATH = Path(r"C:\yuxuan\GroundingDINO\checkpoints\sam2_hiera_large.pt")