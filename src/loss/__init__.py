import torch.nn as nn

from .diceloss import CombinedDiceFocalLoss, DiceLoss, FocalTverskyLoss


def build_loss(cfg, pos_weight=None):
    loss_name = cfg.train.loss.name.lower()

    # Extract the averaging mode (default to 'macro' if not specified in config)
    avg_mode = getattr(cfg.project, "averaging", "macro")

    if loss_name == "dice":
        return DiceLoss(
            smooth=getattr(cfg.train.loss, "smooth", 1e-6), averaging=avg_mode
        )

    elif loss_name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    elif loss_name == "focal_tversky":
        return FocalTverskyLoss(
            alpha=getattr(cfg.train.loss, "alpha", 0.7),
            beta=getattr(cfg.train.loss, "beta", 0.3),
            gamma=getattr(cfg.train.loss, "gamma", 1.33),  # 4/3
            smooth=getattr(cfg.train.loss, "smooth", 1e-6),
            averaging=avg_mode,
        )

    # ─── SOTA Grandmaster Addition 2.0 ───
    elif loss_name == "dice_focal":
        return CombinedDiceFocalLoss(
            dice_weight=getattr(cfg.train.loss, "dice_weight", 1.0),
            focal_weight=getattr(cfg.train.loss, "focal_weight", 1.0),
            alpha=getattr(cfg.train.loss, "alpha", 0.7),
            beta=getattr(cfg.train.loss, "beta", 0.3),  # Added missing beta
            gamma=getattr(
                cfg.train.loss, "gamma", 1.33
            ),  # Adjusted default to 4/3 to match FT
            smooth=getattr(cfg.train.loss, "smooth", 1e-6),
            averaging=avg_mode,
        )

    else:
        raise KeyError(
            f"Loss function '{loss_name}' is not supported. "
            "Try 'combined', 'dice', 'bce', 'focal_tversky', or 'dice_focal'."
        )


__all__ = [
    "DiceLoss",
    "CombinedLoss",
    "FocalTverskyLoss",
    "CombinedDiceFocalLoss",
    "build_loss",
]
