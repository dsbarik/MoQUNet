import gc
import logging

import numpy as np
import torch
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm.auto import tqdm

from src.data import build_datasets, get_dataset_stats, get_loaders, get_test_loader
from src.loss import build_loss
from src.models import build_model
from src.utils.checkpoint import CheckpointManager, get_ckpt_dir
from src.utils.logger import log_config
from src.utils.metrics import (
    build_metrics,
    compute_gflops,
    measure_inference_time,
    memory_footprint_mb,
)
from src.utils.visualize import plot_training_history, save_individual_segmentations

from .trainer import Trainer

logger = logging.getLogger(__name__)


def get_device(model_family: str):
    """Smart device selector based on model family."""
    if model_family in {"quantum", "hybrid"}:
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def count_parameters(model):
    # Total parameters (Everything)
    total_params = sum(p.numel() for p in model.parameters())

    # Trainable parameters (Only weights being updated by the optimizer)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total_params, trainable_params


def train(cfg):

    log_config(cfg=cfg)

    np.random.seed(cfg.project.seed)
    torch.manual_seed(cfg.project.seed)

    device = getattr(cfg.project, "device", None)
    if device is not None:
        device = torch.device(device)
    else:
        device = get_device(cfg.model.family)
    logger.info(f"Initializing pipeline on device: [bold yellow]{device}[/]")

    # 1. Data Setup
    train_dset, val_dset, test_dset = build_datasets(cfg=cfg)
    train_loader, val_loader = get_loaders(
        train_dset, val_dset, batch_size=cfg.train.batch_size
    )
    test_loader = get_test_loader(test_dset, batch_size=cfg.train.batch_size)

    raw_pos_weight = get_dataset_stats(train_dset)
    pw_tensor = torch.tensor([raw_pos_weight], dtype=torch.float32).to(device)

    # 2. Model & Loss Setup
    model = build_model(cfg=cfg).to(device)
    criterion = build_loss(cfg=cfg, pos_weight=pw_tensor)
    metrics = build_metrics(threshold=cfg.train.threshold, average=cfg.project.average)

    # Using Adam with weight decay (Effectively AdamW, matching your reference)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.train.lr,
        weight_decay=1e-3,
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=20,
        T_mult=1,
        eta_min=5e-4,
    )

    trainer = Trainer(
        model, criterion, optimizer, device=device, metrics=metrics, cfg=cfg
    )
    ckpt_manager = CheckpointManager(cfg)

    start_epoch = ckpt_manager.load_ckpt(model, optimizer, device, scheduler=scheduler)

    tot_params, trainable_params = count_parameters(model)
    logger.info(
        f"[bold green]Total Parameters: {tot_params} | Trainable Parameters: {trainable_params}"
    )

    # ── Computational Profiling ───────────────────────────────────────────
    if cfg.data.name == "multimodal":
        in_channels = (
            len(cfg.data.img_suffix) if isinstance(cfg.data.img_suffix, list) else 1
        )
    else:
        in_channels = 1
    input_size = (1, in_channels, cfg.data.img_size, cfg.data.img_size)

    mem_mb = memory_footprint_mb(model)
    gflops = compute_gflops(model, input_size=input_size, device=device)
    timing = measure_inference_time(model, input_size=input_size, device=device)

    logger.info(
        f"[bold cyan]🔬 Model Profiling | "
        f"Memory: {mem_mb:.2f} MB | "
        f"GFLOPs: {gflops:.4f} | "
        f"Inference: {timing['avg_ms']:.2f} ± {timing['std_ms']:.2f} ms | "
        f"FPS: {timing['fps']:.1f}[/]"
    )

    logger.info("Starting training phase.")
    epoch_iterator = tqdm(
        range(start_epoch, cfg.train.epochs),
        desc="Training",
        dynamic_ncols=True,
    )

    for epoch in epoch_iterator:
        current_seed = cfg.project.seed + epoch

        torch.manual_seed(current_seed)
        np.random.seed(current_seed)

        tr_loss = trainer.train_epoch(train_loader)
        vl_loss, vl_metrics = trainer.validate_epoch(val_loader)

        val_dice = vl_metrics.get("dice", torch.tensor(0.0)).item()
        val_iou = vl_metrics.get("iou", torch.tensor(0.0)).item()

        # Extract the current learning rate
        current_lr = optimizer.param_groups[0]["lr"]

        # Update Managed History
        ckpt_manager.history["train_loss"].append(tr_loss)
        ckpt_manager.history["val_loss"].append(vl_loss)
        ckpt_manager.history["val_dice"].append(val_dice)
        ckpt_manager.history["val_iou"].append(val_iou)

        # Update Progress Bar with the LR
        epoch_iterator.set_postfix({
            "Tr_Loss": f"{tr_loss:.4f}",
            "Vl_Loss": f"{vl_loss:.4f}",
            "Dice": f"{val_dice:.4f}",
            "LR": f"{current_lr:.2e}",
        })

        scheduler.step()

        if val_dice > ckpt_manager.best_score:
            logger.info(
                f"🌟 [bold yellow]Epoch {epoch + 1:03d} | New Best Dice: {val_dice:.4f}[/] "
                f"| Tr: {tr_loss:.4f} | Vl: {vl_loss:.4f} | LR: {current_lr:.2e}"
            )

        # Save State
        ckpt_manager.save_model(model, optimizer, epoch, vl_metrics, scheduler)

        gc.collect()

    logger.info(
        f"[bold green]Training complete! Best validation Dice score: {ckpt_manager.best_score:.4f}[/]"
    )

    if cfg.project.plot:
        # Plot Continuous History
        logger.info("Generating training curves...")
        plot_training_history(
            ckpt_manager.history, save_dir=get_ckpt_dir(cfg) / "plots"
        )

    # ══════════════════════════════════════════════════════════════════════
    # ── Test Evaluation Phase (held-out test set) ────────────────────────
    # ══════════════════════════════════════════════════════════════════════
    best_model_dir = get_ckpt_dir(cfg)
    best_model_path = best_model_dir / "best_model.pth"

    if best_model_path.exists():
        logger.info("Loading best model for test evaluation...")
        best_model_state = torch.load(best_model_path)
        trainer.model.load_state_dict(best_model_state)

        logger.info("[bold cyan]Evaluating on held-out TEST set...[/]")
        test_loss, test_metrics = trainer.test_epoch(test_loader)

        test_dice = test_metrics.get("dice", torch.tensor(0.0)).item()
        test_iou = test_metrics.get("iou", torch.tensor(0.0)).item()
        test_sens = test_metrics.get("sensitivity", torch.tensor(0.0)).item()
        test_spec = test_metrics.get("specificity", torch.tensor(0.0)).item()

        logger.info(
            f"[bold green]📊 Test Results | "
            f"Loss: {test_loss:.4f} | "
            f"Dice: {test_dice:.4f} | "
            f"IoU: {test_iou:.4f} | "
            f"Sensitivity: {test_sens:.4f} | "
            f"Specificity: {test_spec:.4f}[/]"
        )

        logger.info("Computing metrics for each image in test set...")
        test_results = []

        for idx in tqdm(
            range(len(test_dset)), desc="Image-wise Test", dynamic_ncols=True
        ):
            _, gt_raw, _, pred_mask, prob_map, pred_metrics_i, slice_num = (
                trainer.predict_image(test_dset, idx, cfg)
            )

            val_dice_mean = pred_metrics_i.get("dice", torch.tensor(0.0)).item()
            val_iou_mean = pred_metrics_i.get("iou", torch.tensor(0.0)).item()
            val_sens = pred_metrics_i.get("sensitivity", torch.tensor(0.0)).item()
            val_spec = pred_metrics_i.get("specificity", torch.tensor(0.0)).item()

            gt_pixels = gt_raw.sum()

            # ─── THE MULTICHANNEL INJECTION ───
            # Calculate Dice and Pixel counts specifically for WT, TC, and ET
            smooth = 1e-6
            channel_dice = [0.0, 0.0, 0.0]
            channel_pixels = [0, 0, 0]

            is_multi = len(gt_raw.shape) == 3 and gt_raw.shape[0] == 3

            if is_multi:
                for c in range(3):
                    intersection = (pred_mask[c] * gt_raw[c]).sum()
                    union = pred_mask[c].sum() + gt_raw[c].sum()

                    # Only calculate Dice if the GT mask actually has this tumor type
                    if gt_raw[c].sum() > 0:
                        c_dice = (2.0 * intersection + smooth) / (union + smooth)
                    else:
                        # If no tumor of this type exists, score is 1.0 if perfectly clean, 0.0 if false positive
                        c_dice = 1.0 if pred_mask[c].sum() == 0 else 0.0

                    channel_dice[c] = c_dice
                    channel_pixels[c] = gt_raw[c].sum()

            test_results.append({
                "idx": idx,
                "dice": val_dice_mean,  # Kept for standard sorting
                "iou": val_iou_mean,
                "sensitivity": val_sens,
                "specificity": val_spec,
                "gt_pixels": gt_pixels,
                "dice_wt": channel_dice[0],
                "dice_tc": channel_dice[1],
                "dice_et": channel_dice[2],
                "gt_pixels_wt": channel_pixels[0],
                "gt_pixels_tc": channel_pixels[1],
                "gt_pixels_et": channel_pixels[2],
                "img_path": test_dset.data_pairs[idx][0],
                "slice_num": slice_num,
            })

        # Sort by mean dice and iou descending
        test_results.sort(key=lambda x: (x["dice"], x["iou"]), reverse=True)

        # Generate plots
        import matplotlib.pyplot as plt
        import pandas as pd
        import seaborn as sns

        df = pd.DataFrame(test_results)

        # Print summary statistics
        logger.info("[bold cyan]── Test Metrics Summary ──[/]")
        summary = (
            df[
                [
                    "dice",
                    "iou",
                    "sensitivity",
                    "specificity",
                    "dice_wt",
                    "dice_tc",
                    "dice_et",
                ]
            ]
            .describe()
            .T[["mean", "std", "50%", "min", "max"]]
            .rename(columns={"50%": "median"})
        )
        for metric_name, row in summary.iterrows():
            logger.info(
                f"[bold green]{metric_name.upper()}:[/] "
                f"Mean: {row['mean']:.4f} "
                f"| Std: {row['std']:.4f} "
                f"| Median: {row['median']:.4f} "
                f"| Min: {row['min']:.4f} "
                f"| Max: {row['max']:.4f}"
            )

        if not cfg.project.plot:
            del train_loader
            del val_loader
            del test_loader
            del model
            del optimizer
            del trainer

            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

            gc.collect()

            return

        plot_dir = get_ckpt_dir(cfg) / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)

        # ─── 1. General Metrics Box Plot ───
        plt.figure(figsize=(10, 6))
        sns.boxplot(data=df[["dice", "iou", "sensitivity", "specificity"]])
        plt.title("Overall Test Metrics")
        plt.ylim(-0.05, 1.05)
        plt.savefig(plot_dir / "test_metrics_overall_boxplot.png", dpi=300)
        plt.close()

        if is_multi:
            # Melt the dataframe to plot the channels side-by-side
            df_regions = df.melt(
                value_vars=["dice_wt", "dice_tc", "dice_et"],
                var_name="Tumor Region",
                value_name="Dice Score",
            )

            # Rename for cleaner plotting
            df_regions["Tumor Region"] = df_regions["Tumor Region"].map({
                "dice_wt": "Whole Tumor (WT)",
                "dice_tc": "Tumor Core (TC)",
                "dice_et": "Enhancing Tumor (ET)",
            })

            plt.figure(figsize=(10, 6))
            sns.boxplot(
                x="Tumor Region",
                y="Dice Score",
                data=df_regions,
                hue="Tumor Region",  # <--- Add this
                palette="Set2",
                legend=False,  # <--- Add this so it doesn't print a redundant legend
            )
            plt.title("Dice Scores by Biological Region")
            plt.ylim(-0.05, 1.05)
            plt.grid(True, axis="y", linestyle="--", alpha=0.7)
            plt.savefig(plot_dir / "test_metrics_by_region_boxplot.png", dpi=300)
        plt.close()

        plt.figure(figsize=(10, 6))
        sns.violinplot(data=df[["dice", "iou", "sensitivity", "specificity"]], cut=0)
        plt.title("Overall Test Metrics Distribution")
        plt.ylim(-0.05, 1.05)
        plt.savefig(plot_dir / "test_metrics_violinplot.png", dpi=300)
        plt.close()

        modality_names = []
        img_suffixes = getattr(cfg.data, "img_suffix", [".tif"])
        if isinstance(img_suffixes, str):
            img_suffixes = [img_suffixes]

        for idx_s, suf in enumerate(img_suffixes):
            clean_name = suf.split(".")[0].replace("_", "").upper()
            if not clean_name:
                clean_name = f"Modality {idx_s + 1}"
            modality_names.append(clean_name)

        logger.info(
            "Generating segmentation visualisations grouped by 0.05 Mean Dice bins..."
        )

        import math

        for r in test_results:
            try:
                img, gt_raw, gt_label, pred, prob, pred_metrics, slice_num = (
                    trainer.predict_image(test_dset, r["idx"], cfg)
                )

                img_path_source = r["img_path"]
                visual_path = (
                    img_path_source[0]
                    if isinstance(img_path_source, list)
                    else img_path_source
                )
                img_name = visual_path.name

                dice_score = r["dice"]
                bin_lo = min(math.floor(dice_score * 20) / 20, 0.95)
                bin_hi = bin_lo + 0.05
                sub_dir = plot_dir / f"dice_{bin_lo:.2f}_to_{bin_hi:.2f}"
                sub_dir.mkdir(parents=True, exist_ok=True)

                save_individual_segmentations(
                    img,
                    gt_raw,
                    pred,
                    prob,
                    modality_names=modality_names,
                    save_dir=sub_dir,
                    img_name=img_name,
                    slice_num=r["slice_num"],
                )
            except Exception:
                logger.exception(f"Visualisation failed for test index {r['idx']}.")
    else:
        logger.warning(
            "[bold red]⚠️ best_model.pth not found — skipping test evaluation.[/]"
        )

    del train_loader
    del val_loader
    del test_loader
    del model
    del optimizer
    del trainer

    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
