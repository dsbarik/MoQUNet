import json
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def get_ckpt_dir(cfg) -> Path:
    """Centralized logic for determining the checkpoint directory."""
    model_name = getattr(cfg.model, "name", "unknown_model")
    n_qubits = getattr(cfg.model, "n_qubits", None)
    layers = getattr(cfg.model, "layers", None)
    if (
        cfg.model.family in ["quantum", "hybrid"]
        and n_qubits is not None
        and layers is not None
    ):
        run_folder = f"{model_name}_{n_qubits}q_{layers}l"
    else:
        run_folder = model_name

    run_folder = run_folder + f"_{cfg.data.img_size}"

    return Path("checkpoints") / cfg.project.name / cfg.model.family / run_folder


class CheckpointManager:
    def __init__(self, cfg) -> None:
        self.ckpt_dir = get_ckpt_dir(cfg)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.ckpt_metric = "dice"
        self.best_score = 0.0
        self.best_epoch = 0
        self.start_epoch = 0

        self.history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": []}

        self._load_metadata()

    def _load_metadata(self):
        summary_file = self.ckpt_dir / "training_summary.json"
        if summary_file.exists():
            with open(summary_file, "r") as f:
                data = json.load(f)
                self.best_score = data.get("best_score", 0.0)
                self.best_epoch = data.get("best_epoch", 0)
                logger.info(
                    f"Loaded metadata: Best {self.ckpt_metric} is {self.best_score:.4f} at Epoch {self.best_epoch}"
                )

    def load_ckpt(self, model, optimizer, device, scheduler=None):
        last_path = self.ckpt_dir / "last_checkpoint.pth"
        if not last_path.exists():
            return 0

        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info("Optimizer state loaded successfully.")
        except Exception as e:
            logger.warning(f"Optimizer load failed (starting fresh): {e}")

        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                logger.info("Scheduler state loaded successfully.")
            except Exception as e:
                logger.warning(f"Scheduler load failed (resetting): {e}")

        self.history = checkpoint.get("history", self.history)
        self.start_epoch = checkpoint.get("epoch", 0) + 1
        logger.info(f"Resuming run from Epoch {self.start_epoch}")

        return self.start_epoch

    def save_model(self, model, optimizer, epoch, val_metrics, scheduler=None):
        current_score = val_metrics.get(self.ckpt_metric, 0.0)
        if isinstance(current_score, torch.Tensor):
            current_score = current_score.item()

        last_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "score": current_score,
            "history": self.history,
        }

        if scheduler is not None:
            last_state["scheduler_state_dict"] = scheduler.state_dict()

        torch.save(last_state, self.ckpt_dir / "last_checkpoint.pth")

        is_best = current_score > self.best_score
        if is_best:
            self.best_score = current_score
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.ckpt_dir / "best_model.pth")
            logger.info(f"Saved new best model to {self.ckpt_dir.name}/")

        clean_metrics = {
            k: (v.item() if isinstance(v, torch.Tensor) else v)
            for k, v in val_metrics.items()
        }

        summary = {
            "last_epoch": epoch,
            "last_score": current_score,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "metric_type": self.ckpt_metric,
            "current_metrics": clean_metrics,
        }

        with open(self.ckpt_dir / "training_summary.json", "w") as f:
            json.dump(summary, f, indent=4)
