import logging
import time

import torch
from thop import profile as thop_profile
from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import (
    BinaryRecall,  # This is your Sensitivity
    BinarySpecificity,
)

logger = logging.getLogger(__name__)


class MedicalDice(Metric):
    def __init__(self, threshold=0.5, epsilon=1e-6, average="macro"):
        super().__init__()
        self.threshold = threshold
        self.epsilon = epsilon
        self.average = average.lower()

        assert self.average in ["macro", "micro"], "average must be 'macro' or 'micro'"

        # --- States for MACRO (Per-Image, Per-Channel) ---
        self.add_state(
            "macro_dice_sum", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state(
            "total_evaluations", default=torch.tensor(0), dist_reduce_fx="sum"
        )

        # --- States for MICRO (Global Pixels) ---
        self.add_state(
            "micro_intersection", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state(
            "micro_cardinality", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        preds = (preds > self.threshold).float()
        target = target.float()

        if self.average == "macro":
            batch_size = preds.size(0)
            num_channels = preds.size(1)

            # FIXED: Use reshape instead of view to handle non-contiguous memory
            preds = preds.reshape(batch_size, num_channels, -1)
            target = target.reshape(batch_size, num_channels, -1)

            intersection = (preds * target).sum(dim=2)
            cardinality = preds.sum(dim=2) + target.sum(dim=2)

            dice = (2.0 * intersection + self.epsilon) / (cardinality + self.epsilon)

            self.macro_dice_sum += dice.sum()
            self.total_evaluations += batch_size * num_channels

        elif self.average == "micro":
            # FIXED: Use reshape instead of view
            preds = preds.reshape(-1)
            target = target.reshape(-1)

            self.micro_intersection += (preds * target).sum()
            self.micro_cardinality += preds.sum() + target.sum()

    def compute(self):
        if self.average == "macro":
            if self.total_evaluations == 0:
                return torch.tensor(0.0)
            return self.macro_dice_sum / self.total_evaluations
        else:
            return (2.0 * self.micro_intersection + self.epsilon) / (
                self.micro_cardinality + self.epsilon
            )


class MedicalIoU(Metric):
    def __init__(self, threshold=0.5, epsilon=1e-6, average="macro"):
        super().__init__()
        self.threshold = threshold
        self.epsilon = epsilon
        self.average = average.lower()

        assert self.average in ["macro", "micro"], "average must be 'macro' or 'micro'"

        # --- States for MACRO (Per-Image, Per-Channel) ---
        self.add_state("macro_iou_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state(
            "total_tumor_evaluations", default=torch.tensor(0), dist_reduce_fx="sum"
        )

        # --- States for MICRO (Global Pixels) ---
        self.add_state(
            "micro_intersection", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("micro_union", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        preds = (preds > self.threshold).float()
        target = target.float()

        if self.average == "macro":
            batch_size = preds.size(0)
            num_channels = preds.size(1)

            # FIXED: Use reshape instead of view
            preds = preds.reshape(batch_size, num_channels, -1)
            target = target.reshape(batch_size, num_channels, -1)

            intersection = (preds * target).sum(dim=2)
            cardinality = preds.sum(dim=2) + target.sum(dim=2)
            union = cardinality - intersection

            iou = (intersection + self.epsilon) / (union + self.epsilon)

            tumor_mask = target.sum(dim=2) > 0

            if tumor_mask.any():
                self.macro_iou_sum += iou[tumor_mask].sum()
                self.total_tumor_evaluations += tumor_mask.sum()

        elif self.average == "micro":
            # FIXED: Use reshape instead of view
            preds = preds.reshape(-1)
            target = target.reshape(-1)

            if target.sum() > 0:
                intersection = (preds * target).sum()
                cardinality = preds.sum() + target.sum()
                union = cardinality - intersection

                self.micro_intersection += intersection
                self.micro_union += union

    def compute(self):
        if self.average == "macro":
            if self.total_tumor_evaluations == 0:
                return torch.tensor(0.0)
            return self.macro_iou_sum / self.total_tumor_evaluations
        else:
            if self.micro_union == 0:
                return torch.tensor(0.0)
            return (self.micro_intersection + self.epsilon) / (
                self.micro_union + self.epsilon
            )


def build_metrics(threshold: float = 0.5, average: str = "macro"):
    """
    Pass 'macro' or 'micro' to change how the metrics are calculated.
    """
    return MetricCollection({
        "dice": MedicalDice(threshold=threshold, average=average),
        "iou": MedicalIoU(threshold=threshold, average=average),
        "sensitivity": BinaryRecall(threshold=threshold),
        "specificity": BinarySpecificity(threshold=threshold),
    })


# ══════════════════════════════════════════════════════════════════════════════
# ── Computational Profiling Metrics ──────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════


def memory_footprint_mb(model: torch.nn.Module) -> float:
    """
    Computes the total memory footprint of a model in megabytes.
    Includes both learnable parameters AND persistent buffers (e.g. BatchNorm
    running_mean / running_var).
    """
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_mb = (param_bytes + buffer_bytes) / (1024**2)
    return total_mb


def compute_gflops(
    model: torch.nn.Module,
    input_size: tuple,
    device: torch.device = torch.device("cpu"),
) -> float:
    """
    Estimates the GFLOPs (Giga Floating-Point Operations) of a single forward
    pass through the model using `thop`.

    Parameters
    ----------
    model      : The PyTorch model to profile.
    input_size : Full tensor shape including batch dim, e.g. (1, 4, 240, 240).
    device     : Device to run the profiling on.

    Returns
    -------
    gflops : float — operations expressed in billions (10^9).
    """
    model.eval()
    dummy = torch.randn(*input_size, device=device)

    try:
        flops, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        gflops = flops / 1e9
    except Exception as e:
        logger.warning(f"GFLOP profiling failed ({e}); returning 0.0")
        gflops = 0.0
    finally:
        # thop injects total_ops / total_params as persistent buffers into
        # every module — remove them so they don't pollute the state_dict
        # and break checkpoint loading.
        for m in model.modules():
            for attr in ("total_ops", "total_params"):
                if hasattr(m, attr):
                    delattr(m, attr)
                    if attr in m._buffers:
                        del m._buffers[attr]

    return gflops


def measure_inference_time(
    model: torch.nn.Module,
    input_size: tuple,
    device: torch.device = torch.device("cpu"),
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> dict:
    """
    Measures average inference latency with proper warm-up.

    Parameters
    ----------
    model       : The PyTorch model to benchmark.
    input_size  : Full tensor shape including batch dim, e.g. (1, 4, 240, 240).
    device      : Device to benchmark on.
    warmup_runs : Number of initial forward passes to stabilize caches / JIT.
    timed_runs  : Number of timed forward passes to average over.

    Returns
    -------
    dict with keys:
        avg_ms  — mean inference time in milliseconds
        std_ms  — standard deviation in milliseconds
        fps     — frames (images) per second at batch-size 1
    """
    model.eval()
    dummy = torch.randn(*input_size, device=device)

    # ── Warm-up phase ────────────────────────────────────────────────────
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy)

    # Sync GPU / MPS before timing
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    # ── Timed phase ──────────────────────────────────────────────────────
    timings = []
    with torch.no_grad():
        for _ in range(timed_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()

            t0 = time.perf_counter()
            _ = model(dummy)

            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()

            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000)  # convert to ms

    import numpy as np

    timings_arr = np.array(timings)
    avg_ms = float(timings_arr.mean())
    std_ms = float(timings_arr.std())
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {"avg_ms": avg_ms, "std_ms": std_ms, "fps": fps}
