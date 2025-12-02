# app.py

import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from threading import Lock, Thread

import numpy as np
from flask import Flask, render_template, request, jsonify

from config import BASE_DIR
from exporters import export_labels
from inference import (
    load_images_without_inference,
    process_images_with_inference,
    run_grounded_dino_sam,
    sam2_predictor,
)
from models import ProcessedImage
from utils import pil_to_base64
from train_dino import FineTuner

# Basic logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

# Flask application
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

SESSION_FILE_NAME = "_annotations_session.json"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Global fine-tune training state
training_state: Dict[str, Any] = {
    "running": False,
    "status": "idle",
    "last_checkpoint": None,
    "error": None,
}
training_lock = Lock()


# ---------------------------------------------------------------------
# Session helpers (store annotations to disk per folder)
# ---------------------------------------------------------------------
def get_session_path(folder: Path) -> Path:
    return folder / SESSION_FILE_NAME


def load_session_annotations(folder: Path) -> List[Dict]:
    """Load session annotations from folder/_annotations_session.json."""
    session_path = get_session_path(folder)
    if not session_path.is_file():
        return []
    try:
        with session_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to read session file %s: %s", session_path, exc)
        return []


def save_session_annotations(folder: Path, images_data: List[Dict]) -> None:
    """Save annotations to folder/_annotations_session.json."""
    session_path = get_session_path(folder)
    try:
        with session_path.open("w", encoding="utf-8") as f:
            json.dump(images_data, f, indent=2)
        logger.info("Session annotations saved to %s", session_path)
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to write session file %s: %s", session_path, exc)


def processed_images_to_session_data(
    processed_images: List[ProcessedImage],
) -> List[Dict[str, Any]]:
    """
    Convert ProcessedImage objects to a JSON-safe list for session storage.
    We keep: filename, size, is_annotated, annotations (bbox only), and image_b64.
    """
    session_data: List[Dict[str, Any]] = []
    for img in processed_images:
        w, h = img.image_size
        session_data.append(
            {
                "filename": img.filename,
                "image_size": [int(w), int(h)],
                "is_annotated": bool(img.is_annotated),
                "image_b64": img.image_b64,
                "annotations": [
                    {
                        "label": getattr(ann, "label", ""),
                        "score": float(getattr(ann, "score", 1.0)),
                        "bbox": [
                            float(x) for x in getattr(ann, "bbox", [0.0, 0.0, 0.0, 0.0])
                        ],
                    }
                    for ann in (img.annotations or [])
                ],
            }
        )
    return session_data


def list_image_files(folder: Path) -> List[str]:
    return sorted(
        p.name
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )


def session_to_processed_images(
    folder: Path, session_images_data: List[Dict]
) -> List[ProcessedImage]:
    """
    Convert session dicts back to ProcessedImage for gallery display.
    Uses stored image_b64. If missing, falls back to original image.
    """
    from PIL import Image

    processed: List[ProcessedImage] = []

    for item in session_images_data:
        filename = item.get("filename", "")
        image_b64 = item.get("image_b64", "")
        img_size = item.get("image_size") or [0, 0]
        is_annotated = bool(item.get("is_annotated"))
        annotations = item.get("annotations") or []

        # Fallback: if image_b64 missing (old session), encode from disk
        if not image_b64 and filename:
            img_path = folder / filename
            try:
                img = Image.open(img_path).convert("RGB")
                image_b64 = pil_to_base64(img)
                logger.info("Backfilled image_b64 for %s", filename)
            except Exception as exc:
                logger.exception("Failed to load image %s for backfill: %s", img_path, exc)
                image_b64 = ""

        if len(img_size) != 2:
            img_size = [0, 0]

        processed.append(
            ProcessedImage(
                filename=filename,
                image_b64=image_b64,
                annotations=annotations,  # list[dict]; template only uses |length
                is_annotated=is_annotated,
                image_size=tuple(img_size),
            )
        )

    return processed


def render_image_with_boxes(folder: Path, filename: str, annotations: List[Dict]) -> str:
    """
    Render bounding boxes on top of the original image and return base64 JPEG.
    This is used so the gallery shows updated boxes (from human edits).
    """
    from PIL import Image, ImageDraw

    img_path = folder / filename
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for ann in annotations:
        bbox = ann.get("bbox") or [0, 0, 0, 0]
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=(56, 189, 248), width=3)

    image_b64 = pil_to_base64(img)
    return image_b64


def _run_finetune_thread(folder: Path, prompt: str, epochs: int = 5, batch_size: int = 2) -> None:
    """Background thread to fine-tune Grounding DINO on this folder."""
    global training_state
    try:
        with training_lock:
            training_state.update(
                {
                    "running": True,
                    "status": "running",
                    "error": None,
                }
            )
        logger.info("Starting fine-tune on folder=%s prompt=%s", folder, prompt)
        tuner = FineTuner(
            dataset_folder=str(folder),
            prompt=prompt,
            output_dir=str(folder / "_checkpoints"),
        )
        checkpoint = tuner.fine_tune(num_epochs=epochs, batch_size=batch_size)
        logger.info("Fine-tune completed, checkpoint=%s", checkpoint)
        with training_lock:
            training_state.update(
                {
                    "running": False,
                    "status": "completed",
                    "last_checkpoint": str(checkpoint) if checkpoint else None,
                }
            )
    except Exception as exc:
        logger.exception("Fine-tune failed")
        with training_lock:
            training_state.update(
                {
                    "running": False,
                    "status": "error",
                    "error": str(exc),
                }
            )


# ---------------------------------------------------------------------
# Main gallery page
# ---------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    folder = request.args.get("folder", "").strip()
    prompt = request.args.get("prompt", "").strip()
    action = request.args.get("action", "").strip()
    export_format = request.args.get("export_format", "").strip()
    export_type = request.args.get("export_type", "").strip()

    processed_images: List[ProcessedImage] = []
    error_msg = ""
    success_msg = ""
    session_images_data: List[Dict] = []

    if folder:
        folder_path = Path(folder)
        if not folder_path.is_dir():
            error_msg = f"Folder not found: {folder_path}"
        else:
            try:
                # Always load session if it exists
                session_images_data = load_session_annotations(folder_path)

                # -------- Run Inference --------
                if action == "run" and prompt:
                    processed_images = process_images_with_inference(
                        str(folder_path), prompt
                    )

                    # Save results into session file for later editing/export
                    images_data = processed_images_to_session_data(processed_images)
                    save_session_annotations(folder_path, images_data)
                    session_images_data = images_data

                # -------- Export Labels --------
                elif action == "export":
                    if not (export_format and export_type and prompt):
                        error_msg = (
                            "Please provide a prompt, export type, and label format "
                            "before exporting."
                        )
                        processed_images = load_images_without_inference(
                            str(folder_path)
                        )
                    else:
                        logger.info(
                            "Export requested: format=%s, type=%s, prompt=%s",
                            export_format,
                            export_type,
                            prompt,
                        )

                        # If we have session annotations, use them; otherwise run inference once.
                        images_data = load_session_annotations(folder_path)
                        if not images_data:
                            logger.info(
                                "No session annotations found; running inference for export..."
                            )
                            processed_images = process_images_with_inference(
                                str(folder_path), prompt
                            )
                            images_data = processed_images_to_session_data(
                                processed_images
                            )
                            save_session_annotations(folder_path, images_data)
                            session_images_data = images_data
                        else:
                            # For display, reconstruct ProcessedImage objects from session
                            processed_images = session_to_processed_images(
                                folder_path, images_data
                            )
                            session_images_data = images_data

                        # Export using current session annotations (which may include human edits)
                        try:
                            export_labels(
                                str(folder_path),
                                images_data,
                                export_format,
                                export_type,
                                prompt,
                            )

                            labels_folder = folder_path.parent / "labels"
                            if export_format == "coco":
                                success_msg = (
                                    f"✅ Labels exported to "
                                    f"{labels_folder / 'annotations.json'}"
                                )
                            else:
                                success_msg = (
                                    f"✅ Labels exported to {labels_folder} "
                                    f"(one .txt per image)"
                                )
                        except Exception as exc:
                            logger.exception("Error exporting labels")
                            error_msg = f"Error exporting labels: {exc}"

                # -------- Just load images (no inference) --------
                else:
                    # If we already have session annotations (from a previous run),
                    # use them so the gallery shows annotated previews.
                    if session_images_data:
                        processed_images = session_to_processed_images(
                            folder_path, session_images_data
                        )
                    else:
                        processed_images = load_images_without_inference(str(folder_path))

            except Exception as exc:  # pragma: no cover - high-level safety net
                logger.exception("Error processing folder %s", folder_path)
                error_msg = f"Error processing folder: {exc}"

    # Determine if we have any annotations from either processed_images or session file
    has_any_annotations = any(
        img.is_annotated for img in processed_images
    ) or any(img.get("is_annotated") for img in session_images_data)

    return render_template(
        "index.html",
        folder=folder,
        prompt=prompt,
        images=processed_images,
        error=error_msg,
        success_msg=success_msg,
        is_annotated=has_any_annotations,
    )


# ---------------------------------------------------------------------
# Single-image editor page
# ---------------------------------------------------------------------
@app.route("/edit", methods=["GET"])
def edit():
    folder = request.args.get("folder", "").strip()
    filename = request.args.get("filename", "").strip()
    prompt = request.args.get("prompt", "").strip()

    if not folder or not filename:
        return "Missing folder or filename", 400

    folder_path = Path(folder)
    img_path = folder_path / filename

    if not img_path.is_file():
        return f"Image not found: {img_path}", 404

    from PIL import Image

    img = Image.open(img_path).convert("RGB")
    image_width, image_height = img.size
    # default background: raw image
    image_b64 = pil_to_base64(img)

    # Load annotations from session file if present
    session_images_data = load_session_annotations(folder_path)
    annotations: List[Dict] = []
    for item in session_images_data:
        if item.get("filename") == filename:
            annotations = item.get("annotations", [])
            # if we have an annotated image in session, use it as background
            if item.get("image_b64"):
                image_b64 = item["image_b64"]
            break

    # If no existing annotations for this image but we have a prompt, run inference
    if not annotations and prompt:
        logger.info(
            "No session annotations for %s; running single-image inference.", filename
        )
        res = run_grounded_dino_sam(img, prompt)
        annotations = [
            {
                "label": ann.label,
                "score": float(ann.score),
                "bbox": [float(x) for x in ann.bbox],
            }
            for ann in res["annotations"]
        ]

        # Use the annotated image from the inference result as background
        image_b64 = pil_to_base64(res["annotated_image"])

        # Update session file with this image's annotations/background
        updated = False
        for item in session_images_data:
            if item.get("filename") == filename:
                item["annotations"] = annotations
                item["is_annotated"] = bool(annotations)
                item["image_b64"] = image_b64
                updated = True
                break

        if not updated:
            session_images_data.append(
                {
                    "filename": filename,
                    "image_size": [image_width, image_height],
                    "is_annotated": bool(annotations),
                    "annotations": annotations,
                    "image_b64": image_b64,
                }
            )

        save_session_annotations(folder_path, session_images_data)

    annotations_json = json.dumps(annotations)

    return render_template(
        "edit.html",
        folder=folder,
        filename=filename,
        prompt=prompt,
        image_b64=image_b64,
        image_width=image_width,
        image_height=image_height,
        annotations_json=annotations_json,
    )


# ---------------------------------------------------------------------
# API endpoint to save edited annotations
# ---------------------------------------------------------------------
@app.route("/api/save_annotations", methods=["POST"])
def save_annotations():
    data = request.get_json(force=True)

    folder = (data.get("folder") or "").strip()
    filename = (data.get("filename") or "").strip()
    annotations = data.get("annotations", [])

    if not folder or not filename:
        return jsonify({"status": "error", "message": "Missing folder or filename"}), 400

    folder_path = Path(folder)
    if not folder_path.is_dir():
        return jsonify({"status": "error", "message": "Invalid folder"}), 400

    session_images_data = load_session_annotations(folder_path)

    # Try to find existing image entry
    updated = False
    for item in session_images_data:
        if item.get("filename") == filename:
            item["annotations"] = annotations
            item["is_annotated"] = bool(annotations)
            updated = True
            break

    # If this image wasn't in session yet, add it with minimal info
    if not updated:
        from PIL import Image

        img_path = folder_path / filename
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except Exception:
            width = height = 0

        session_images_data.append(
            {
                "filename": filename,
                "image_size": [width, height],
                "is_annotated": bool(annotations),
                "annotations": annotations,
            }
        )

    save_session_annotations(folder_path, session_images_data)

    logger.info("Saved %d annotations for %s", len(annotations), filename)
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------
# API endpoint to auto-segment a bounding box
# ---------------------------------------------------------------------
@app.route("/api/segment_box", methods=["POST"])
def segment_box():
    """Auto-segment a user-drawn bounding box using SAM 2."""
    data = request.get_json(force=True)

    folder = (data.get("folder") or "").strip()
    filename = (data.get("filename") or "").strip()
    bbox = data.get("bbox") or [0, 0, 0, 0]

    if not folder or not filename:
        return jsonify({"status": "error", "message": "Missing folder or filename"}), 400

    folder_path = Path(folder)
    if not folder_path.is_dir():
        return jsonify({"status": "error", "message": "Invalid folder"}), 400

    img_path = folder_path / filename
    if not img_path.is_file():
        return jsonify({"status": "error", "message": "Image not found"}), 400

    if sam2_predictor is None:
        return jsonify({"status": "error", "message": "SAM2 model not loaded"}), 500

    from PIL import Image

    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img)

    x1, y1, x2, y2 = [float(v) for v in bbox]

    sam2_predictor.set_image(img_np)
    masks, scores, _ = sam2_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=np.array([[x1, y1, x2, y2]]),
        multimask_output=False,
    )

    if masks.ndim == 4:
        masks = masks.squeeze(1)

    if masks.shape[0] == 0:
        return jsonify({"status": "error", "message": "No mask returned"}), 500

    mask = masks[0] > 0.0

    from io import BytesIO
    import base64
    from PIL import Image as PILImage

    mask_img = (mask.astype(np.uint8) * 255)
    mask_pil = PILImage.fromarray(mask_img)
    buf = BytesIO()
    mask_pil.save(buf, format="PNG")
    buf.seek(0)
    mask_b64 = base64.b64encode(buf.read()).decode("utf-8")

    # Update session file with this mask if possible
    session_images_data = load_session_annotations(folder_path)
    annotations = []
    for item in session_images_data:
        if item.get("filename") == filename:
            annotations = item.get("annotations") or []
            break

    image_b64 = pil_to_base64(img)
    if annotations:
        bboxes_only = []
        for ann in annotations:
            bbox_ann = ann.get("bbox") or [0, 0, 0, 0]
            bboxes_only.append(
                {
                    "label": ann.get("label", ""),
                    "score": float(ann.get("score", 1.0)),
                    "bbox": [float(v) for v in bbox_ann],
                }
            )
        image_b64 = render_image_with_boxes(folder_path, filename, bboxes_only)

        for item in session_images_data:
            if item.get("filename") == filename:
                if 0 <= data.get("annotation_index", -1) < len(annotations):
                    idx = data["annotation_index"]
                    item["annotations"][idx]["mask_b64"] = mask_b64
                item["image_b64"] = image_b64
                break

        save_session_annotations(folder_path, session_images_data)

    return jsonify(
        {
            "status": "ok",
            "mask_b64": mask_b64,
            "image_b64": image_b64,
        }
    )


# ---------------------------------------------------------------------
# Fine-tune API endpoints
# ---------------------------------------------------------------------
@app.route("/api/fine_tune", methods=["POST"])
def api_fine_tune():
    data = request.get_json(force=True)
    folder = (data.get("folder") or "").strip()
    prompt = (data.get("prompt") or "").strip()
    epochs = int(data.get("epochs") or 5)
    batch_size = int(data.get("batch_size") or 2)

    if not folder or not prompt:
        return jsonify({"status": "error", "message": "Folder and prompt are required"}), 400

    folder_path = Path(folder)
    if not folder_path.is_dir():
        return jsonify({"status": "error", "message": "Invalid folder"}), 400

    with training_lock:
        if training_state.get("running"):
            return jsonify({"status": "busy", "message": "Fine-tuning already running"}), 400
        training_state.update(
            {
                "running": True,
                "status": "starting",
                "error": None,
                "last_checkpoint": None,
            }
        )

    # Start background thread
    t = Thread(
        target=_run_finetune_thread,
        args=(folder_path, prompt, epochs, batch_size),
        daemon=True,
    )
    t.start()
    return jsonify({"status": "ok"})


@app.route("/api/fine_tune_status", methods=["GET"])
def api_fine_tune_status():
    with training_lock:
        return jsonify(training_state)


if __name__ == "__main__":  # pragma: no cover - script entry point
    app.run(host="127.0.0.1", port=5000, debug=False)
