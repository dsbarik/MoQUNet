import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, averaging: str = "macro"):
        super().__init__()
        self.smooth = smooth
        self.averaging = averaging.lower()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        if self.averaging == "macro":
            batch_size = probs.size(0)
            probs = probs.view(batch_size, -1)
            targets = targets.view(batch_size, -1)

            # TP, FP, FN per image
            tp = (probs * targets).sum(dim=1)
            fp = (probs * (1.0 - targets)).sum(dim=1)
            fn = ((1.0 - probs) * targets).sum(dim=1)

            # Dice = 2TP / (2TP + FP + FN)
            dice_score = (2.0 * tp + self.smooth) / (2.0 * tp + fp + fn + self.smooth)
            return 1.0 - dice_score.mean()

        else:  # micro
            probs = probs.view(-1)
            targets = targets.view(-1)

            # Global TP, FP, FN
            tp = (probs * targets).sum()
            fp = (probs * (1.0 - targets)).sum()
            fn = ((1.0 - probs) * targets).sum()

            dice_score = (2.0 * tp + self.smooth) / (2.0 * tp + fp + fn + self.smooth)
            return 1.0 - dice_score


class FocalTverskyLoss(nn.Module):
    def __init__(
        self,
        alpha=0.7,
        beta=0.3,
        gamma=4.0 / 3.0,
        smooth=1e-6,
        averaging: str = "macro",
    ):
        super().__init__()
        self.alpha = alpha  # Weight of False Negatives
        self.beta = beta  # Weight of False Positives
        self.gamma = gamma  # Focal parameter
        self.smooth = smooth
        self.averaging = averaging.lower()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        if self.averaging == "macro":
            batch_size = probs.size(0)
            probs = probs.view(batch_size, -1)
            targets = targets.view(batch_size, -1)

            tp = (probs * targets).sum(dim=1)
            fp = ((1.0 - targets) * probs).sum(dim=1)
            fn = (targets * (1.0 - probs)).sum(dim=1)

            tversky_index = (tp + self.smooth) / (
                tp + self.alpha * fn + self.beta * fp + self.smooth
            )

            # Clamp for numerical stability before applying fractional exponent
            base = torch.clamp(1.0 - tversky_index, min=1e-6)
            focal_tversky = base ** (1.0 / self.gamma)
            return focal_tversky.mean()

        else:  # micro
            probs = probs.view(-1)
            targets = targets.view(-1)

            tp = (probs * targets).sum()
            fp = ((1.0 - targets) * probs).sum()
            fn = (targets * (1.0 - probs)).sum()

            tversky_index = (tp + self.smooth) / (
                tp + self.alpha * fn + self.beta * fp + self.smooth
            )

            base = torch.clamp(1.0 - tversky_index, min=1e-6)
            return base ** (1.0 / self.gamma)


class CombinedDiceFocalLoss(nn.Module):
    def __init__(
        self,
        dice_weight=0.5,
        focal_weight=0.5,
        alpha=0.7,  # Tversky FN weight (standard for medical is higher FN penalty)
        beta=0.3,  # Tversky FP weight
        gamma=4.0 / 3.0,
        smooth=1e-6,
        averaging: str = "macro",
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        self.averaging = averaging.lower()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        if self.averaging == "macro":
            batch_size = probs.size(0)
            probs = probs.view(batch_size, -1)
            targets = targets.view(batch_size, -1)

            tp = (probs * targets).sum(dim=1)
            fp = (probs * (1.0 - targets)).sum(dim=1)
            fn = ((1.0 - probs) * targets).sum(dim=1)

            dice_score = (2.0 * tp + self.smooth) / (2.0 * tp + fp + fn + self.smooth)
            dice_loss = (1.0 - dice_score).mean()

            tversky_index = (tp + self.smooth) / (
                tp + (self.alpha * fn) + (self.beta * fp) + self.smooth
            )
            base = torch.clamp(1.0 - tversky_index, min=1e-6)
            focal_tversky_loss = (base ** (1.0 / self.gamma)).mean()

        else:  # micro
            probs = probs.view(-1)
            targets = targets.view(-1)

            tp = (probs * targets).sum()
            fp = (probs * (1.0 - targets)).sum()
            fn = ((1.0 - probs) * targets).sum()

            dice_score = (2.0 * tp + self.smooth) / (2.0 * tp + fp + fn + self.smooth)
            dice_loss = 1.0 - dice_score

            tversky_index = (tp + self.smooth) / (
                tp + (self.alpha * fn) + (self.beta * fp) + self.smooth
            )
            base = torch.clamp(1.0 - tversky_index, min=1e-6)
            focal_tversky_loss = base ** (1.0 / self.gamma)

        return (self.dice_weight * dice_loss) + (self.focal_weight * focal_tversky_loss)
