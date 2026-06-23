from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history: dict, save_dir=None):
    """
    Generates and displays standard ML training curves dynamically.

    Args:
        history (dict): Dictionary containing lists of epoch-wise metrics.
    """
    # If the run crashed before finishing a single epoch, don't try to plot
    if not history or not history["train_loss"]:
        print("No history to plot.")
        return

    epochs = range(1, len(history["train_loss"]) + 1)

    # ─── 1. Loss Curve ───
    plt.figure(figsize=(10, 5))
    plt.plot(
        epochs, history["train_loss"], label="Train Loss", color="blue", linewidth=2
    )
    plt.plot(epochs, history["val_loss"], label="Val Loss", color="red", linewidth=2)

    plt.title("Training & Validation Loss", fontsize=14, pad=15)
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()

    # Pause code execution and show the plot
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fname = Path(save_dir) / "loss_curve.png"
        plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()

    # ─── 2. Metrics Curve ───
    if "val_dice" in history and "val_iou" in history:
        plt.figure(figsize=(10, 5))
        plt.plot(
            epochs,
            history["val_dice"],
            label="Val Dice",
            color="green",
            linewidth=2,
            marker="o",
            markersize=4,
        )
        plt.plot(
            epochs,
            history["val_iou"],
            label="Val IoU",
            color="purple",
            linewidth=2,
            marker="s",
            markersize=4,
        )

        plt.title("Validation Metrics", fontsize=14, pad=15)
        plt.xlabel("Epochs", fontsize=12)
        plt.ylabel("Score", fontsize=12)
        plt.ylim(0.0, 1.05)  # Dice and IoU are strictly between 0 and 1
        plt.legend(fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()

        # Pause code execution and show the second plot
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            fname = Path(save_dir) / "dice_curve.png"
            plt.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close()


def visualise_segmentation(
    img,
    gt_mask_raw,
    gt_mask_label,
    pred_mask,
    prob_map,
    pred_metrics=None,
    title: str = "",
    save_dir=None,
):
    """
    5-panel segmentation figure.
    [Input] [GT Raw] [GT Label] [Probability Map] [Prediction Overlay]
    """
    bg = "#0b0f1a"
    fig, axes = plt.subplots(1, 5, figsize=(25, 5), facecolor=bg)

    def _style(ax, t):
        ax.set_title(t, color="#e2e8f0", fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2d3748")
        ax.set_facecolor(bg)

    axes[0].imshow(img, cmap="bone")
    _style(axes[0], "Input")

    axes[1].imshow(gt_mask_raw, cmap="hot", vmin=0, vmax=1)
    _style(axes[1], "GT (pixel-level)")

    axes[2].imshow(gt_mask_label, cmap="hot", vmin=0, vmax=1)
    _style(axes[2], "GT (patch-label)")

    im = axes[3].imshow(prob_map, cmap="plasma", vmin=0, vmax=1)
    cb = plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    cb.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=7)
    cb.outline.set_edgecolor("#2d3748")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#94a3b8")
    _style(axes[3], "Probability Map")

    overlay = np.stack([img - img.min()] * 3, axis=-1)
    overlay = (overlay / (overlay.max() + 1e-8)).astype(np.float32)
    overlay[pred_mask > 0, 0] = 1.0
    overlay[pred_mask > 0, 1] = 0.2
    overlay[pred_mask > 0, 2] = 0.2
    missed = (gt_mask_raw > 0) & (pred_mask == 0)  # ← compare against pixel GT
    overlay[missed, 0] = 0.0
    overlay[missed, 1] = 0.9
    overlay[missed, 2] = 0.9
    axes[4].imshow(np.clip(overlay, 0, 1))
    _style(axes[4], "Overlay  Red=pred  Cyan=missed")

    fig.suptitle(title, color="#a78bfa", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))

    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fname = Path(save_dir) / f"seg_{title.replace(' ', '_')}.png"
        plt.savefig(fname, dpi=300, bbox_inches="tight", facecolor=bg)

    plt.show()
    plt.close(fig)


def visualise_multimodal_segmentation(
    img,  # (C, H, W) or (H, W)
    gt_mask,
    pred_mask,
    prob_map,
    modality_names=None,
    title: str = "",
    save_dir=None,
):
    """
    Multimodal segmentation figure.
    [Mod 1]...[Mod N] [GT] [Prob Map] [Predicted Mask]
    """
    bg = "#0b0f1a"
    num_modalities = img.shape[0] if len(img.shape) == 3 else 1
    total_panels = num_modalities + 3
    fig, axes = plt.subplots(
        1, total_panels, figsize=(4 * total_panels, 4), facecolor=bg
    )

    if not isinstance(axes, (np.ndarray, list)):
        axes = [axes]

    def _style(ax, t):
        ax.set_title(t, color="#e2e8f0", fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2d3748")
        ax.set_facecolor(bg)

    # ─── THE MULTICHANNEL FIX ───
    # If masks are (3, H, W), transpose them to (H, W, 3) so Matplotlib
    # renders them natively as RGB images (WT=Red, TC=Green, ET=Blue).
    is_multi_mask = len(gt_mask.shape) == 3 and gt_mask.shape[0] == 3

    if is_multi_mask:
        gt_mask_disp = np.transpose(gt_mask, (1, 2, 0))
        pred_mask_disp = np.transpose(pred_mask, (1, 2, 0))
        # For the probability map, take the max probability across channels
        # so we can still plot a 2D heatmap with a colorbar!
        prob_map_disp = np.max(prob_map, axis=0)
    else:
        gt_mask_disp = gt_mask
        pred_mask_disp = pred_mask
        prob_map_disp = prob_map

    # 1. Plot Input Modalities
    if modality_names is None:
        modality_names = [f"Modality {c + 1}" for c in range(num_modalities)]

    if num_modalities == 1:
        mod = img[0] if len(img.shape) == 3 else img
        axes[0].imshow(mod, cmap="bone")
        _style(axes[0], modality_names[0])
    else:
        for c in range(num_modalities):
            axes[c].imshow(img[c], cmap="bone")
            name = modality_names[c] if c < len(modality_names) else f"Modality {c + 1}"
            _style(axes[c], name)

    # 2. Plot Ground Truth (Remove cmap if it's an RGB image)
    if is_multi_mask:
        axes[num_modalities].imshow(gt_mask_disp)  # R=WT, G=TC, B=ET
    else:
        axes[num_modalities].imshow(gt_mask_disp, cmap="hot", vmin=0, vmax=1)
    _style(axes[num_modalities], "GT Mask (RGB)")

    # 3. Plot Probability Map (Always 2D now thanks to np.max)
    im = axes[num_modalities + 1].imshow(prob_map_disp, cmap="plasma", vmin=0, vmax=1)
    cb = plt.colorbar(im, ax=axes[num_modalities + 1], fraction=0.046, pad=0.04)
    cb.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=7)
    cb.outline.set_edgecolor("#2d3748")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#94a3b8")
    _style(axes[num_modalities + 1], "Max Probability Map")

    # 4. Plot Prediction
    if is_multi_mask:
        axes[num_modalities + 2].imshow(pred_mask_disp)
    else:
        axes[num_modalities + 2].imshow(pred_mask_disp, cmap="hot", vmin=0, vmax=1)
    _style(axes[num_modalities + 2], "Predicted Mask (RGB)")

    fig.suptitle(title, color="#a78bfa", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))

    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        safe_title = "".join([c if c.isalnum() else "_" for c in title])
        fname = Path(save_dir) / f"seg_multi_{safe_title}.png"
        plt.savefig(fname, dpi=300, bbox_inches="tight", facecolor=bg)

    plt.show()
    plt.close(fig)


def apply_hierarchical_layering(mask_3d):
    """
    Forces strict topological layering with a high-contrast diverging palette.
    WT (Bottom) -> TC (Middle) -> ET (Top).
    mask_3d shape: (3, H, W)
    Returns an RGB image (H, W, 3)
    """
    H, W = mask_3d.shape[1], mask_3d.shape[2]
    rgb = np.zeros((H, W, 3), dtype=np.float32)

    WT, TC, ET = mask_3d[0], mask_3d[1], mask_3d[2]

    # ─── HIGH CONTRAST DIVERGING PALETTE ───

    # Layer 1: Whole Tumor (WT) -> Deep Sky Blue [0.1, 0.5, 0.9]
    # A cool, receding color that establishes the broad tumor boundary
    # without overpowering the inner structures.
    rgb[WT > 0] = [0.1, 0.5, 0.9]

    # Layer 2: Tumor Core (TC) -> Bright Coral/Orange [0.95, 0.4, 0.2]
    # A warm color that diverges completely from the blue, pulling the core forward.
    rgb[TC > 0] = [0.95, 0.4, 0.2]

    # Layer 3: Enhancing Tumor (ET) -> Electric Yellow [0.95, 0.9, 0.1]
    # The highest luminance color. It acts as a visual highlighter,
    # ensuring even 5-pixel ET islands pop instantly against the Coral TC.
    rgb[ET > 0] = [0.95, 0.9, 0.1]

    return rgb


def save_individual_segmentations(
    img,  # (C, H, W) or (H, W)
    gt_mask,
    pred_mask,
    prob_map,
    modality_names,
    save_dir,
    img_name="",
    slice_num=None,
):
    """
    Saves the components of a segmentation separately into a given directory structure.
    Automatically handles both single-channel and 3-channel (WT, TC, ET) masks.
    """
    patient_dir = Path(save_dir) / "_".join(img_name.split("_")[:-1])
    if slice_num is not None:
        patient_dir = patient_dir / f"slice_{slice_num:03d}"

    patient_dir.mkdir(parents=True, exist_ok=True)

    num_modalities = img.shape[0] if len(img.shape) == 3 else 1

    # ─── 1. SAVE INPUT MODALITIES ───
    if num_modalities == 1:
        mod = img[0] if len(img.shape) == 3 else img
        mod_name = modality_names[0] if modality_names else "Modality_1"
        plt.imsave(patient_dir / f"input_{mod_name}.png", mod, cmap="bone")
    else:
        for c in range(num_modalities):
            name = (
                modality_names[c]
                if modality_names and c < len(modality_names)
                else f"Modality_{c + 1}"
            )
            plt.imsave(patient_dir / f"input_{name}.png", img[c], cmap="bone")

    # ─── 2. DETERMINE MASK FORMAT (Single vs Multi-Channel) ───
    is_multi_mask = len(gt_mask.shape) == 3 and gt_mask.shape[0] == 3

    # ─── 3. SAVE MASKS & PROBABILITY MAP ───
    if is_multi_mask:
        # USE STRICT HIERARCHICAL LAYERING
        gt_layered = apply_hierarchical_layering(gt_mask)
        pred_layered = apply_hierarchical_layering(pred_mask)

        # Collapse Prob Map to 2D for the heatmap (Max probability across channels)
        prob_2d = np.max(prob_map, axis=0)

        plt.imsave(patient_dir / "ground_truth.png", gt_layered)
        plt.imsave(patient_dir / "prediction.png", pred_layered)
        plt.imsave(
            patient_dir / "probability_map.png", prob_2d, cmap="plasma", vmin=0, vmax=1
        )

    else:
        # Standard Single-Channel Saving
        plt.imsave(
            patient_dir / "ground_truth.png", gt_mask, cmap="hot", vmin=0, vmax=1
        )
        plt.imsave(
            patient_dir / "prediction.png", pred_mask, cmap="hot", vmin=0, vmax=1
        )
        plt.imsave(
            patient_dir / "probability_map.png", prob_map, cmap="plasma", vmin=0, vmax=1
        )
