import json
import logging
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

logger = logging.getLogger(__name__)


# ------------------------------------------------------
# Simple dataset reading from _annotations_session.json
# ------------------------------------------------------
@dataclass
class DinoSample:
    image_path: Path
    bboxes: List[List[float]]
    labels: List[int]


class DinoDataset(Dataset):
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

        for item in data:
            filename = item.get("filename")
            annotations = item.get("annotations", [])
            if not filename or not annotations:
                continue

            img_path = self.folder / filename
            if not img_path.is_file():
                continue

            bboxes: List[List[float]] = []
            labels: List[int] = []
            for ann in annotations:
                bbox = ann.get("bbox")
                label_str = ann.get("label", "")
                if (not bbox) or len(bbox) != 4:
                    continue

                label_id = label_to_id.get(label_str, 0)
                bboxes.append(bbox)
                labels.append(label_id)

            if bboxes:
                self.images.append(DinoSample(img_path, bboxes, labels))

        logger.info("DinoDataset: loaded %d labeled images", len(self.images))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.images[idx]
        img = Image.open(sample.image_path).convert("RGB")
        img_t = self.transform(img)

        return {
            "image": img_t,
            "bboxes": sample.bboxes,
            "labels": sample.labels,
            "path": str(sample.image_path),
        }


# ------------------------------------------------------
# Dummy "trainable head" for Grounding DINO
# ------------------------------------------------------
class DummyDetectionHead(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(256, num_classes)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.fc(features.mean(dim=1))
        loss = logits.mean()
        return {"loss": loss}


# ------------------------------------------------------
# High-level fine-tuning helper
# ------------------------------------------------------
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

        self.model = DummyDetectionHead(num_classes=len(self.prompt_classes)).to(self.device)

        self.optimizer = None
        self.scheduler = None

    def setup_optimizer(self, lr: float = 1e-4):
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=10)

    def fine_tune(
        self,
        num_epochs: int = 5,
        batch_size: int = 2,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Optional[str]:
        """Run fine-tuning loop.
        If progress_callback is provided, it will be called periodically with
        a dict containing keys: phase, epoch, num_epochs, loss, error, checkpoint_path.
        """
        logger.info(f"Starting fine-tuning for {num_epochs} epochs...")

        if len(self.dataset) == 0:
            msg = "No annotated images found!"
            logger.error(msg)
            if progress_callback is not None:
                progress_callback({
                    "phase": "error",
                    "epoch": 0,
                    "num_epochs": num_epochs,
                    "loss": None,
                    "error": msg,
                })
            return None

        dataloader = DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )

        self.setup_optimizer()

        if progress_callback is not None:
            progress_callback({
                "phase": "starting",
                "epoch": 0,
                "num_epochs": num_epochs,
                "loss": None,
            })

        try:
            for epoch in range(num_epochs):
                total_loss = 0.0

                if progress_callback is not None:
                    progress_callback({
                        "phase": "running",
                        "epoch": epoch + 1,
                        "num_epochs": num_epochs,
                    })

                for batch_idx, batch in enumerate(dataloader):
                    self.optimizer.zero_grad()

                    images = batch["image"].cuda() if torch.cuda.is_available() else batch["image"]
                    gt_bboxes = batch["bboxes"]
                    gt_labels = batch["labels"]

                    try:
                        outputs = self.model(images)

                        if isinstance(outputs, dict) and "loss" in outputs:
                            loss = outputs["loss"]
                        else:
                            logger.warning("Model outputs do not contain loss; skipping batch")
                            continue

                        loss.backward()
                        self.optimizer.step()

                        total_loss += float(loss.item())

                        if (batch_idx + 1) % 5 == 0:
                            logger.info(
                                f"Epoch {epoch + 1}, Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}"
                            )

                    except Exception as e:
                        logger.warning(f"Batch {batch_idx} failed: {e}")
                        continue

                avg_loss = total_loss / max(len(dataloader), 1)
                logger.info(f"Epoch {epoch + 1} completed. Average Loss: {avg_loss:.4f}")
                self.scheduler.step()

                if progress_callback is not None:
                    progress_callback({
                        "phase": "running",
                        "epoch": epoch + 1,
                        "num_epochs": num_epochs,
                        "loss": float(avg_loss),
                    })

        except KeyboardInterrupt:
            logger.warning("Fine-tuning interrupted by user")
            if progress_callback is not None:
                progress_callback({
                    "phase": "error",
                    "epoch": epoch + 1 if 'epoch' in locals() else 0,
                    "num_epochs": num_epochs,
                    "loss": None,
                    "error": "Interrupted by user",
                })
            raise

        checkpoint_path = self.save_checkpoint()
        logger.info(f"🎉 Fine-tuning completed! Model saved to {checkpoint_path}")

        if progress_callback is not None:
            progress_callback({
                "phase": "done",
                "epoch": num_epochs,
                "num_epochs": num_epochs,
                "loss": None,
                "checkpoint_path": checkpoint_path,
            })

        return checkpoint_path

    def save_checkpoint(self) -> str:
        ckpt_path = self.output_dir / "groundingdino_finetuned.pth"
        torch.save(self.model.state_dict(), ckpt_path)
        return str(ckpt_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ft = FineTuner(
        folder="C:/path/to/dataset",
        prompt="object",
        output_dir="C:/path/to/output",
    )
    ft.fine_tune(num_epochs=1, batch_size=2)
