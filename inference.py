# ============================
# inference.py
# ============================

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable

import numpy as np
import torch
from PIL import Image

from config import (
    ALLOWED_EXTENSIONS,
    DINO_CHECKPOINT_PATH,
    DINO_CONFIG_PATH,
    SAM2_CHECKPOINT_PATH,
    SAM2_CONFIG_PATH,
)
from models import Annotation, ProcessedImage
from utils import pil_to_base64

try:
    import supervision as sv
    from groundingdino.util.inference import load_model, predict
    import groundingdino.datasets.transforms as T
    
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError as exc:
    raise ImportError(
        "Required ML libraries not found. Ensure 'groundingdino', 'sam2', "
        "'supervision', and 'torch' are installed."
    ) from exc


logger = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info("ðŸš€ Running on device: %s", DEVICE)

# Global model instances
dino_model: Any = None
sam2_predictor: Any = None
CURRENT_DINO_CHECKPOINT: Optional[Path] = None


def _load_grounding_dino(checkpoint_path: Optional[str] = None) -> None:
    global dino_model, CURRENT_DINO_CHECKPOINT

    checkpoint = Path(checkpoint_path) if checkpoint_path else DINO_CHECKPOINT_PATH

    if not checkpoint.exists():
        logger.error("Grounding DINO checkpoint not found at: %s", checkpoint)
        return

    try:
        logger.info("Loading Grounding DINO from: %s", checkpoint)
        dino_model = load_model(
            model_config_path=str(DINO_CONFIG_PATH),
            model_checkpoint_path=str(checkpoint),
            device=DEVICE,
        )
        CURRENT_DINO_CHECKPOINT = checkpoint
        logger.info("âœ… Grounding DINO loaded.")
    except Exception:
        logger.exception("Error loading Grounding DINO")
        dino_model = None


def _load_sam2() -> None:
    global sam2_predictor

    if not SAM2_CHECKPOINT_PATH.exists():
        logger.error("SAM 2 checkpoint not found at: %s", SAM2_CHECKPOINT_PATH)
        return

    try:
        logger.info("Loading SAM 2...")
        sam2_model = build_sam2(
            str(SAM2_CONFIG_PATH),
            str(SAM2_CHECKPOINT_PATH),
            device=DEVICE,
        )
        sam2_predictor = SAM2ImagePredictor(sam2_model)
        logger.info("âœ… SAM 2 loaded.")
    except Exception:
        logger.exception("Error loading SAM 2")
        sam2_predictor = None


def _load_models() -> None:
    """Load all global models once at import time."""
    _load_grounding_dino()
    _load_sam2()


_load_models()


def set_active_model_path(checkpoint_path: Optional[str]) -> None:
    """
    Switch to a different DINO checkpoint (e.g., fine-tuned model).
    Pass None to revert to default.
    """
    global dino_model
    if checkpoint_path:
        logger.info("Switching DINO model to: %s", checkpoint_path)
        _load_grounding_dino(checkpoint_path)
    else:
        logger.info("Reverting DINO model to default")
        _load_grounding_dino()


def list_image_files(folder: str) -> List[str]:
    return sorted(
        f
        for f in os.listdir(folder)
        if Path(f).suffix.lower() in ALLOWED_EXTENSIONS
    )


def run_grounded_dino_sam(
    image: Image.Image, 
    prompt: str,
    progress_callback: Optional[Callable[[str], None]] = None
) -> Dict[str, Any]:
    """
    Runs Grounding DINO -> SAM 2.
    Handles multi-class prompts (e.g., "cat, dog" -> "cat . dog").
    
    Args:
        image: PIL Image
        prompt: Detection prompt
        progress_callback: Optional callback for progress updates
    """
    if progress_callback:
        progress_callback("Initializing models...")
    
    if not dino_model or not sam2_predictor:
        logger.error("Models not loaded.")
        return {
            "annotated_image": image.convert("RGB"),
            "annotations": [],
            "image_size": image.size,
        }

    class_names = [c.strip() for c in (prompt or "").split(",") if c.strip()]
    if not class_names:
        class_names = ["object"]
    
    caption = " . ".join(class_names)

    if progress_callback:
        progress_callback("Preparing image for DINO...")

    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image_tensor, _ = transform(image.convert("RGB"), None)

    if progress_callback:
        progress_callback("Running Grounding DINO...")

    with torch.inference_mode():
        boxes, logits, phrases = predict(
            model=dino_model,
            image=image_tensor,
            caption=caption,
            box_threshold=0.35,
            text_threshold=0.25,
            device=DEVICE
        )

    w, h = image.size
    
    boxes_cxcywh = boxes * torch.Tensor([w, h, w, h])
    boxes_xyxy = boxes_cxcywh.clone()
    boxes_xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
    boxes_xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
    boxes_xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
    boxes_xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
    
    class_ids = []
    for phrase in phrases:
        match_idx = 0
        for i, name in enumerate(class_names):
            if name.lower() == phrase.lower() or name.lower() in phrase.lower():
                match_idx = i
                break
        class_ids.append(match_idx)

    detections = sv.Detections(
        xyxy=boxes_xyxy.numpy(),
        confidence=logits.numpy(),
        class_id=np.array(class_ids)
    )

    if len(detections) == 0:
        if progress_callback:
            progress_callback("No detections found")
        return {
            "annotated_image": image,
            "annotations": [],
            "image_size": (w, h),
        }

    if progress_callback:
        progress_callback("Running SAM 2 for segmentation...")

    image_np = np.array(image.convert("RGB"))
    sam2_predictor.set_image(image_np)
    
    masks, scores, _ = sam2_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=detections.xyxy,
        multimask_output=False,
    )
    
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    
    detections.mask = masks > 0.0

    if progress_callback:
        progress_callback("Rendering results...")

    box_annotator = sv.BoxAnnotator()
    mask_annotator = sv.MaskAnnotator()

    annotated_frame = image_np.copy()
    annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)
    annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)

    anns: List[Annotation] = []
    
    for i in range(len(detections)):
        xyxy = detections.xyxy[i]
        mask = detections.mask[i] if detections.mask is not None else None
        confidence = detections.confidence[i] if detections.confidence is not None else 1.0
        cid = detections.class_id[i] if detections.class_id is not None else 0
        
        label_name = class_names[cid] if cid < len(class_names) else "object"

        anns.append(Annotation(
            label=label_name,
            score=float(confidence),
            bbox=[float(x) for x in xyxy],
            mask=mask.astype(np.uint8) if mask is not None else None
        ))

    if progress_callback:
        progress_callback("Complete")

    return {
        "annotated_image": Image.fromarray(annotated_frame),
        "annotations": anns,
        "image_size": (w, h),
    }


def load_images_without_inference(folder: str) -> List[ProcessedImage]:
    """Load images from folder without running any inference."""
    processed: List[ProcessedImage] = []
    if not os.path.isdir(folder):
        return processed
        
    image_files = list_image_files(folder)
    logger.info("Loading %d images (no inference) from %s", len(image_files), folder)

    for filename in image_files:
        filepath = Path(folder) / filename
        try:
            img = Image.open(filepath).convert("RGB")
            img_size = img.size
            b64 = pil_to_base64(img)

            processed.append(ProcessedImage(
                filename=filename,
                image_b64=b64,
                annotations=[],
                is_annotated=False,
                image_size=img_size,
            ))
        except Exception:
            logger.exception("Error reading image %s", filepath)

    return processed


def process_images_with_inference(
    folder: str,
    prompt: str,
    model_checkpoint: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None
) -> List[ProcessedImage]:
    """
    Process all images in a folder with DINO + SAM 2 inference.
    
    Args:
        folder: Path to image folder
        prompt: Detection prompt
        model_checkpoint: Optional path to fine-tuned model checkpoint
        progress_callback: Optional callback(current_idx, total, status_msg)
    """
    processed: List[ProcessedImage] = []
    if not os.path.isdir(folder):
        return processed

    # Switch to fine-tuned model if provided
    if model_checkpoint:
        set_active_model_path(model_checkpoint)

    image_files = list_image_files(folder)
    logger.info("Processing %d images with prompt '%s'", len(image_files), prompt)

    for idx, filename in enumerate(image_files, start=1):
        filepath = Path(folder) / filename
        try:
            img = Image.open(filepath).convert("RGB")
            status_msg = f"[{idx}/{len(image_files)}] {filename}"
            logger.info(status_msg)
            
            if progress_callback:
                progress_callback(idx, len(image_files), f"Loading: {filename}")

            res = run_grounded_dino_sam(img, prompt)
            
            annotations = res["annotations"]
            is_annotated = len(annotations) > 0

            processed.append(ProcessedImage(
                filename=filename,
                image_b64=pil_to_base64(res["annotated_image"]),
                annotations=annotations,
                is_annotated=is_annotated,
                image_size=res["image_size"],
            ))
            
            if progress_callback:
                progress_callback(idx, len(image_files), f"Completed: {filename}")
                
        except Exception:
            logger.exception("Error processing image %s", filepath)
            if progress_callback:
                progress_callback(idx, len(image_files), f"Error: {filename}")

    logger.info("Completed processing %d images", len(processed))
    return processed