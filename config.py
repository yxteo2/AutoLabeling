from pathlib import Path
from typing import Set

# -----------------------------------------------------------------------------
# File & folder configuration
# -----------------------------------------------------------------------------

# Base directory (folder where this project lives)
BASE_DIR = Path(__file__).resolve().parent

# Where uploaded images and annotation JSON live.
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

# -----------------------------------------------------------------------------
# Grounding DINO configuration
# -----------------------------------------------------------------------------

# Update these to match your local GroundingDINO installation
DINO_CONFIG_PATH = Path(
    r"C:\yuxuan\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py"
)
DINO_CHECKPOINT_PATH = Path(
    r"C:\yuxuan\GroundingDINO\groundingdino_swint_ogc.pth"
)

# -----------------------------------------------------------------------------
# SAM 2 configuration
# -----------------------------------------------------------------------------
# Use the smaller SAM 2 "hiera_s" model to reduce VRAM usage.
# Make sure these paths exist on your machine.
SAM2_CONFIG_PATH = Path(
    r"C:\yuxuan\GroundingDINO\sam2_repo\sam2\configs\sam2\sam2_hiera_s.yaml"
)
SAM2_CHECKPOINT_PATH = Path(
    r"C:\yuxuan\GroundingDINO\checkpoints\sam2_hiera_small.pt"
)
