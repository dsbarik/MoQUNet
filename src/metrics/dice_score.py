import torch
from torchmetrics import Metric


class DiceScore(Metric):
    def __init__(self, threshold=0.5, eps=1e-7):
        super().__init__()
        self.threshold = threshold
        self.eps = eps

        self.add_state("intersection", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("union", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        # Convert logits/probabilities → binary
        preds = (preds > self.threshold).float()

        # Flatten to handle any shape (e.g., N,C,H,W)
        preds = preds.view(-1)
        target = target.view(-1)

        intersection = torch.sum(preds * target)
        union = torch.sum(preds) + torch.sum(target)

        self.intersection += intersection
        self.union += union

    def compute(self):
        return (2 * self.intersection + self.eps) / (self.union + self.eps)
