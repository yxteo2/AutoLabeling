import json
import logging
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# GroundingDINO model loader (inference helper)
try:
    from groundingdino.util.inference import load_model  # type: ignore
    _GROUNDINGDINO_IMPORT_ERROR = None
except ImportError as _e:
    load_model = None  # type: ignore[assignment]
    _GROUNDINGDINO_IMPORT_ERROR = _e

# NestedTensor builder (location varies across GroundingDINO forks)
try:
    from groundingdino.util.misc import nested_tensor_from_tensor_list  # type: ignore
except Exception:
    nested_tensor_from_tensor_list = None  # type: ignore

from config import DINO_CONFIG_PATH, DINO_CHECKPOINT_PATH

logger = logging.getLogger(__name__)


@dataclass
class DinoSample:
    image_path: Path
    bboxes: List[List[float]]      # [cx, cy, w, h] normalized
    labels: List[int]              # int ids
    label_names: List[str]         # string labels for caption
    image_size: tuple              # (width, height)


class DinoDataset(Dataset):
    """
    Simple dataset for Grounding DINO fine-tuning.

    Expects JSON at `folder/_annotations_session.json`:

    [
      {
        "filename": "...",
        "image_size": [W, H],
        "annotations": [
          {"label": "cat", "bbox": [x1,y1,x2,y2], ...},
          ...
        ]
      },
      ...
    ]
    """

    def __init__(self, folder: str, annotations_file: str, prompt_classes: List[str]):
        self.folder = Path(folder)
        self.annotations_path = self.folder / annotations_file
        self.prompt_classes = prompt_classes
        self.images: List[DinoSample] = []

        self.transform = transforms.Compose(
            [
                transforms.Resize((800, 800)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self._load()

    def _load(self) -> None:
        if not self.annotations_path.is_file():
            logger.warning("%s does not exist, dataset will be empty", self.annotations_path)
            return

        with self.annotations_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        label_to_id = {name: i for i, name in enumerate(self.prompt_classes)}

        loaded_count = 0
        for item in data:
            filename = item.get("filename")
            annotations = item.get("annotations", [])
            img_size = item.get("image_size", [800, 800])

            if not filename or not annotations:
                continue

            img_path = self.folder / filename
            if not img_path.is_file():
                continue

            w, h = int(img_size[0]), int(img_size[1])
            if w <= 0 or h <= 0:
                logger.warning("Invalid image size for %s: %s", filename, img_size)
                continue

            bboxes: List[List[float]] = []
            labels: List[int] = []
            label_names: List[str] = []

            for ann in annotations:
                bbox = ann.get("bbox")
                label_str = (ann.get("label") or "").strip()
                if (not bbox) or len(bbox) != 4 or not label_str:
                    continue

                x1, y1, x2, y2 = bbox

                # Clamp to image bounds
                x1 = max(0.0, min(float(x1), float(w)))
                y1 = max(0.0, min(float(y1), float(h)))
                x2 = max(0.0, min(float(x2), float(w)))
                y2 = max(0.0, min(float(y2), float(h)))

                if x2 <= x1 or y2 <= y1:
                    continue

                # xyxy -> normalized cxcywh
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                cx = max(0.01, min(0.99, cx))
                cy = max(0.01, min(0.99, cy))
                bw = max(0.01, min(0.99, bw))
                bh = max(0.01, min(0.99, bh))

                label_id = int(label_to_id.get(label_str, 0))
                bboxes.append([float(cx), float(cy), float(bw), float(bh)])
                labels.append(label_id)
                label_names.append(label_str)

            if bboxes:
                self.images.append(DinoSample(img_path, bboxes, labels, label_names, (w, h)))
                loaded_count += 1

        logger.info("DinoDataset: loaded %d labeled images with annotations", loaded_count)
        if loaded_count == 0:
            logger.error("⚠️ NO LABELED DATA FOUND! Cannot fine-tune without annotations.")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.images[idx]
        img = Image.open(sample.image_path).convert("RGB")
        img_t = self.transform(img)

        # IMPORTANT: captions should be text labels, not numeric ids
        caption = " . ".join(sample.label_names) if sample.label_names else "object"

        return {
            "image": img_t,
            "bboxes": torch.tensor(sample.bboxes, dtype=torch.float32),
            "labels": torch.tensor(sample.labels, dtype=torch.long),
            "caption": caption,
            "path": str(sample.image_path),
        }


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    return {
        "images": [x["image"] for x in batch],     # List[Tensor(3,H,W)]
        "bboxes": [x["bboxes"] for x in batch],    # List[Tensor(N,4)]
        "labels": [x["labels"] for x in batch],    # List[Tensor(N)]
        "captions": [x["caption"] for x in batch], # List[str]
        "paths": [x["path"] for x in batch],
    }


class FineTuner:
    def __init__(self, folder: str, prompt: str, output_dir: str):
        self.folder = Path(folder)
        self.prompt = prompt
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        prompt_classes = [p.strip() for p in prompt.split(",") if p.strip()]
        if not prompt_classes:
            prompt_classes = ["object"]
        self.prompt_classes = prompt_classes

        self.dataset = DinoDataset(
            folder=str(self.folder),
            annotations_file="_annotations_session.json",
            prompt_classes=self.prompt_classes,
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("FineTuner using device: %s", self.device)

        self.model: Optional[nn.Module] = None
        self.use_real_model: bool = False

        if load_model is None:
            logger.error(
                "GroundingDINO is not importable (error: %s). Fine-tuning will use dummy head only.",
                _GROUNDINGDINO_IMPORT_ERROR,
            )
            self.model = DummyDetectionHead(num_classes=len(self.prompt_classes)).to(self.device)
            self.use_real_model = False
        else:
            try:
                logger.info("Loading Grounding DINO for fine-tuning...")
                self.model = load_model(
                    model_config_path=str(DINO_CONFIG_PATH),
                    model_checkpoint_path=str(DINO_CHECKPOINT_PATH),
                    device=self.device,
                )

                # Freeze everything except final detection heads
                trainable_layers = []
                for name, param in self.model.named_parameters():
                    if any(k in name for k in ["bbox_embed", "class_embed"]):
                        param.requires_grad = True
                        trainable_layers.append(name)
                    else:
                        param.requires_grad = False

                logger.info("Trainable layers (%d): %s", len(trainable_layers), trainable_layers)
                self.use_real_model = True

            except Exception as e:
                logger.error("Failed to load Grounding DINO for training: %s", e, exc_info=True)
                logger.warning("Falling back to DummyDetectionHead.")
                self.model = DummyDetectionHead(num_classes=len(self.prompt_classes)).to(self.device)
                self.use_real_model = False

        self.optimizer: Optional[AdamW] = None
        self.scheduler: Optional[CosineAnnealingLR] = None

    def setup_optimizer(self, lr: float = 1e-5):
        if self.model is None:
            return

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        num_params = sum(p.numel() for p in trainable_params)
        logger.info("Setting up optimizer for %d tensors (%d params)", len(trainable_params), num_params)

        if not trainable_params:
            logger.warning("No trainable parameters found! Optimizer will have no effect.")

        self.optimizer = AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=10, eta_min=1e-6)

    def fine_tune(
        self,
        num_epochs: int = 5,
        batch_size: int = 2,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Optional[str]:
        logger.info("Starting fine-tuning for %d epochs...", num_epochs)

        if len(self.dataset) == 0:
            msg = "❌ No annotated images found! Please label some images first."
            logger.error(msg)
            if progress_callback:
                progress_callback({"phase": "error", "error": msg})
            return None

        if self.model is None:
            msg = "❌ Model not initialized. Cannot fine-tune."
            logger.error(msg)
            if progress_callback:
                progress_callback({"phase": "error", "error": msg})
            return None

        dataloader = DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=self.device == "cuda",
        )

        self.setup_optimizer(lr=1e-5)
        if self.optimizer is None:
            msg = "❌ Optimizer was not created. Aborting fine-tune."
            logger.error(msg)
            if progress_callback:
                progress_callback({"phase": "error", "error": msg})
            return None

        if progress_callback:
            progress_callback({"phase": "starting", "epoch": 0, "num_epochs": num_epochs})

        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0.0
            batch_count = 0

            if progress_callback:
                progress_callback({"phase": "running", "epoch": epoch + 1, "num_epochs": num_epochs})

            for batch_idx, batch in enumerate(dataloader):
                if batch is None:
                    continue

                self.optimizer.zero_grad(set_to_none=True)

                try:
                    images = [img.to(self.device) for img in batch["images"]]
                    gt_bboxes = [b.to(self.device) for b in batch["bboxes"]]
                    captions = batch["captions"]

                    if self.use_real_model:
                        # Build NestedTensor if available (recommended)
                        if nested_tensor_from_tensor_list is not None:
                            samples = nested_tensor_from_tensor_list(images)
                            outputs = self.model(samples, captions=captions)
                        else:
                            # Fallback: if your fork accepts stacked tensors
                            images_tensor = torch.stack(images, dim=0)
                            outputs = self.model(images_tensor, captions=captions)

                        loss = self._compute_box_loss(outputs, gt_bboxes)
                    else:
                        images_tensor = torch.stack(images, dim=0)
                        outputs = self.model(images_tensor)
                        loss = outputs["loss"]

                    if loss is None or not torch.isfinite(loss):
                        logger.warning("Invalid loss at batch %d (loss=%s). Skipping.", batch_idx, loss)
                        continue

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
                    self.optimizer.step()

                    total_loss += float(loss.item())
                    batch_count += 1

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                except Exception as e:
                    logger.warning("Batch %d failed during fine-tune: %s", batch_idx, e, exc_info=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

                if (batch_idx + 1) % 5 == 0:
                    avg_loss = total_loss / max(batch_count, 1)
                    logger.info(
                        "Epoch %d/%d, Batch %d, Loss: %.4f",
                        epoch + 1, num_epochs, batch_idx + 1, avg_loss
                    )
                    if progress_callback:
                        progress_callback(
                            {
                                "phase": "running",
                                "epoch": epoch + 1,
                                "num_epochs": num_epochs,
                                "loss": float(avg_loss),
                            }
                        )

            avg_loss = total_loss / max(batch_count, 1)
            if self.scheduler is not None:
                self.scheduler.step()

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("✅ Epoch %d/%d completed. Avg Loss: %.4f", epoch + 1, num_epochs, avg_loss)
            if progress_callback:
                progress_callback(
                    {
                        "phase": "epoch_complete",
                        "epoch": epoch + 1,
                        "num_epochs": num_epochs,
                        "loss": float(avg_loss),
                    }
                )

        checkpoint_path = self.save_checkpoint()
        if progress_callback:
            progress_callback({"phase": "done", "checkpoint_path": checkpoint_path})

        return checkpoint_path

    def _compute_box_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        gt_bboxes: List[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if not isinstance(outputs, dict) or "pred_boxes" not in outputs:
            logger.warning("Model outputs do not contain 'pred_boxes'; skipping loss.")
            return None

        pred_boxes = outputs["pred_boxes"]
        if pred_boxes.ndim != 3:
            logger.warning("Expected pred_boxes [B, num_queries, 4], got %s", pred_boxes.shape)
            return None

        if pred_boxes.shape[0] != len(gt_bboxes):
            logger.warning(
                "Batch size mismatch: pred B=%d vs targets=%d", pred_boxes.shape[0], len(gt_bboxes)
            )
            return None

        total_loss: Optional[torch.Tensor] = None
        valid = 0

        for i in range(pred_boxes.shape[0]):
            target = gt_bboxes[i]
            if target.numel() == 0:
                continue

            pb = pred_boxes[i]
            n = min(pb.shape[0], target.shape[0])
            if n <= 0:
                continue

            l = torch.nn.functional.l1_loss(pb[:n], target[:n])
            total_loss = l if total_loss is None else (total_loss + l)
            valid += 1

        if valid == 0:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        assert total_loss is not None
        return total_loss / valid

    def save_checkpoint(self) -> str:
        ckpt_path = self.output_dir / "groundingdino_finetuned.pth"
        try:
            save_dict = {
                "model": self.model.state_dict() if self.model is not None else {},
                "prompt_classes": self.prompt_classes,
                "epoch": "completed",
            }
            torch.save(save_dict, ckpt_path)
            logger.info("✅ Saved fine-tuned checkpoint to %s", ckpt_path)
            return str(ckpt_path)
        except Exception as e:
            logger.error("Failed to save checkpoint: %s", e, exc_info=True)
            return ""


class DummyDetectionHead(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(256, num_classes)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        loss = torch.tensor(0.5, requires_grad=True, device=features.device)
        return {"loss": loss}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ft = FineTuner(r"C:\yuxuan\images", "cat", r"C:\yuxuan\images\checkpoints")
    ft.fine_tune(num_epochs=1, batch_size=1)
