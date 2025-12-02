# exporters.py

import json
import logging
import os
import base64
import io
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional

from utils import bbox_to_yolo, mask_to_polygon, mask_to_yolo_segmentation

logger = logging.getLogger(__name__)

def _decode_mask(ann: Dict) -> Optional[np.ndarray]:
    """
    Helper to retrieve mask from annotation dict.
    Handles both raw 'mask' (numpy) and 'mask_b64' (string).
    """
    # 1. If it's already a numpy array (fresh inference)
    if "mask" in ann and isinstance(ann["mask"], np.ndarray):
        return ann["mask"]
    
    # 2. If it's a base64 string (loaded from session JSON)
    if "mask_b64" in ann and ann["mask_b64"]:
        try:
            image_data = base64.b64decode(ann["mask_b64"])
            pil_image = Image.open(io.BytesIO(image_data))
            # Convert to binary numpy mask
            return np.array(pil_image) > 0 
        except Exception as e:
            logger.warning(f"Failed to decode mask_b64: {e}")
            return None
            
    return None

def _build_label_mapping(images_data: List[Dict], prompt: str) -> Dict[str, int]:
    """
    Build a mapping from label string -> class_id (int).
    Priority is given to the 'prompt' string order (e.g., 'cat, dog' -> cat=0, dog=1).
    """
    # 1. Parse user prompt to establish fixed ID order
    if prompt:
        prompt_classes = [c.strip() for c in prompt.split(",") if c.strip()]
    else:
        prompt_classes = []
    
    # 2. Collect all other labels actually found in the annotations
    found_labels = set()
    for img in images_data:
        for ann in img.get("annotations", []):
            if ann.get("label"):
                found_labels.add(ann["label"])
    
    label_to_id = {}
    current_id = 0
    
    # Priority A: Prompt classes (preserves user order)
    for lbl in prompt_classes:
        label_to_id[lbl] = current_id
        current_id += 1
        
    # Priority B: Any extra found labels (sorted alphabetically)
    for lbl in sorted(found_labels):
        if lbl not in label_to_id:
            label_to_id[lbl] = current_id
            current_id += 1
            
    return label_to_id


def export_coco(labels_folder: str, images_data: List[Dict], export_type: str, prompt: str):
    """Export in COCO format to a single JSON file (multi-category)."""
    print(f"   🔹 COCO Export - Type: {export_type}")
    print(f"      Total images: {len(images_data)}")

    # Build label -> category_id mapping
    label_to_id = _build_label_mapping(images_data, prompt)

    coco_data = {
        "info": {
            "description": f"Grounded SAM 2 {export_type} annotations",
            "version": "1.0",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": cid, "name": lbl} for lbl, cid in label_to_id.items()
        ],
    }

    annotation_id = 1
    total_annotations = 0

    for img_idx, img_data in enumerate(images_data):
        if not img_data["is_annotated"] or not img_data["annotations"]:
            print(f"      [{img_idx}] {img_data['filename']}: SKIPPED (no annotations)")
            continue

        # Safety check for image size
        width, height = img_data.get("image_size", [0, 0])
        if width <= 0 or height <= 0:
            logger.warning(f"Skipping {img_data['filename']} due to invalid size {width}x{height}")
            continue

        print(
            f"      [{img_idx}] {img_data['filename']}: "
            f"{len(img_data['annotations'])} objects"
        )

        img_entry = {
            "id": img_idx,
            "file_name": img_data["filename"],
            "width": width,
            "height": height,
        }
        coco_data["images"].append(img_entry)

        for ann_idx, ann in enumerate(img_data["annotations"]):
            bbox = ann.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox
            w_box = x2 - x1
            h_box = y2 - y1
            label = ann.get("label") or prompt
            cat_id = label_to_id.get(label, 0)

            # Retrieve mask using helper
            mask = _decode_mask(ann)
            has_mask = mask is not None

            print(
                f"        Annotation {ann_idx}: label={label}, "
                f"cat_id={cat_id}, bbox={bbox}, has_mask={has_mask}"
            )

            ann_entry = {
                "id": annotation_id,
                "image_id": img_idx,
                "category_id": cat_id,
                "bbox": [x1, y1, w_box, h_box],
                "area": w_box * h_box,
                "iscrowd": 0,
            }

            # Only add segmentation if export type is segmentation AND mask exists
            if export_type == "segmentation" and has_mask:
                try:
                    polygons = mask_to_polygon(mask)
                    ann_entry["segmentation"] = polygons
                    print(f"          Added segmentation with {len(polygons)} polygons")
                except Exception as e:
                    logger.warning("Failed to extract polygon from mask: %s", e)
                    ann_entry["segmentation"] = [[]]

            coco_data["annotations"].append(ann_entry)
            total_annotations += 1
            annotation_id += 1

    output_file = os.path.join(labels_folder, "annotations.json")
    with open(output_file, "w") as f:
        json.dump(coco_data, f, indent=2)

    print(f"      ✅ Saved: {output_file}")
    print(
        f"      Total: {len(coco_data['images'])} images, "
        f"{total_annotations} annotations, "
        f"{len(coco_data['categories'])} categories"
    )
    return output_file


def export_yolo(labels_folder: str, images_data: List[Dict], export_type: str, prompt: str):
    """Export in YOLO format with one .txt file per image (multi-class)."""
    print(f"   🔹 YOLO Export - Type: {export_type}")

    os.makedirs(labels_folder, exist_ok=True)

    # Build label -> class_id mapping
    label_to_id = _build_label_mapping(images_data, prompt)
    print(f"   Classes Map: {label_to_id}")
    
    # Save classes.txt for reference
    with open(os.path.join(labels_folder, "classes.txt"), "w") as f:
        # Create list ordered by ID
        id_to_label = {v: k for k, v in label_to_id.items()}
        for i in range(len(id_to_label)):
            f.write(f"{id_to_label.get(i, 'unknown')}\n")

    exported_count = 0
    for img_data in images_data:
        if not img_data["is_annotated"] or not img_data["annotations"]:
            continue
            
        # Safety check for image size
        img_width, img_height = img_data.get("image_size", [0, 0])
        if img_width <= 0 or img_height <= 0:
            logger.warning(f"Skipping {img_data['filename']} due to invalid size {img_width}x{img_height}")
            continue

        base_name = os.path.splitext(img_data["filename"])[0]
        label_file = os.path.join(labels_folder, f"{base_name}.txt")

        print(
            f"      Processing: {img_data['filename']} -> {base_name}.txt "
            f"({len(img_data['annotations'])} annotations)"
        )

        try:
            with open(label_file, "w") as f:
                for ann in img_data["annotations"]:
                    label = ann.get("label") or prompt
                    class_id = label_to_id.get(label, 0)
                    
                    # Retrieve mask using helper
                    mask = _decode_mask(ann)

                    if export_type == "detection":
                        bbox = ann.get("bbox", [0, 0, 0, 0])
                        yolo_bbox = bbox_to_yolo(bbox, img_width, img_height)
                        line = f"{class_id} {' '.join(map(str, yolo_bbox))}\n"
                        f.write(line)
                        exported_count += 1

                    elif export_type == "segmentation":
                        # Only export segmentation if mask exists
                        if mask is not None:
                            try:
                                seg_coords = mask_to_yolo_segmentation(
                                    mask, img_width, img_height
                                )
                                if seg_coords:
                                    line = f"{class_id} {' '.join(map(str, seg_coords))}\n"
                                    f.write(line)
                                    exported_count += 1
                            except Exception as e:
                                logger.warning("Failed to extract segmentation: %s", e)
                        else:
                            # Fallback to detection bbox if no mask is found
                            logger.warning(f"No mask for {label}, falling back to bbox")
                            bbox = ann.get("bbox", [0, 0, 0, 0])
                            yolo_bbox = bbox_to_yolo(bbox, img_width, img_height)
                            line = f"{class_id} {' '.join(map(str, yolo_bbox))}\n"
                            f.write(line)
                            exported_count += 1

            print(f"        ✅ Created: {label_file}")
        except Exception as e:
            print(f"        ❌ Error creating {label_file}: {e}")
            raise

    print(f"      ✅ YOLO export completed. Exported {exported_count} annotations")


def export_labels(
    folder: str,
    images_data: List[Dict],
    export_format: str,
    export_type: str,
    prompt: str,
) -> None:
    """Entry point for exporting labels in COCO or YOLO format."""
    folder_path = Path(folder)
    labels_folder = folder_path.parent / "labels"

    logger.info("Exporting labels from folder: %s", folder_path)
    logger.info("Target labels folder: %s", labels_folder)

    try:
        labels_folder.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.exception("Failed to create labels folder: %s", exc)
        raise

    logger.info("Images to export: %d", len(images_data))

    if export_format == "coco":
        export_coco(str(labels_folder), images_data, export_type, prompt)
    elif export_format == "yolo":
        export_yolo(str(labels_folder), images_data, export_type, prompt)
    else:
        raise ValueError(f"Unsupported export format: {export_format}")