import gc

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


class Trainer:
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        device=torch.device("cpu"),
        metrics=None,
        cfg=None,
    ):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.cfg = cfg

        self.metrics = metrics
        if self.metrics is not None:
            self.metrics = self.metrics.to(self.device)

    def train_epoch(self, dataloader):
        self.model.train()
        running_loss = 0.0

        pbar = tqdm(dataloader, desc="Training", leave=False, dynamic_ncols=True)

        for step, (inputs, labels) in enumerate(pbar, 1):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device).float()

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.train.grad_clip
            )

            for param in self.model.parameters():
                if param in self.optimizer.state:
                    for key, value in self.optimizer.state[param].items():
                        # If the optimizer state's device doesn't match the parameter's
                        # current device (e.g., MPS vs CPU), move it to match.
                        if (
                            isinstance(value, torch.Tensor)
                            and value.device != param.device
                        ):
                            self.optimizer.state[param][key] = value.to(param.device)
            # ══════════════════════════════════════════════════════════════

            self.optimizer.step()

            running_loss += loss.item()

            pbar.set_postfix({"loss": f"{running_loss / step:.4f}"})

        gc.collect()
        return running_loss / len(dataloader)

    def validate_epoch(self, dataloader):
        self.model.eval()
        running_loss = 0.0

        pbar = tqdm(dataloader, desc="Validating", leave=False, dynamic_ncols=True)

        with torch.no_grad():
            for step, (inputs, labels) in enumerate(pbar, 1):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).float()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()

                # Calculate metrics safely
                if self.metrics is not None:
                    probs = torch.sigmoid(outputs)
                    # tqdm.write(
                    #     f"Prob Min: {probs.min().item():.4f} | Prob Max: {probs.max().item():.4f}"
                    # )
                    self.metrics.update(probs, labels.long())

                pbar.set_postfix({"loss": f"{running_loss / step:.4f}"})

        epoch_loss = running_loss / len(dataloader)

        epoch_metrics = {}
        if self.metrics is not None:
            epoch_metrics = self.metrics.compute()
            self.metrics.reset()

        gc.collect()
        return epoch_loss, epoch_metrics

    def test_epoch(self, dataloader):
        """Evaluate the model on the held-out test set."""
        self.model.eval()
        running_loss = 0.0

        pbar = tqdm(dataloader, desc="Testing", leave=False, dynamic_ncols=True)

        with torch.no_grad():
            for step, (inputs, labels) in enumerate(pbar, 1):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).float()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()

                if self.metrics is not None:
                    probs = torch.sigmoid(outputs)
                    self.metrics.update(probs, labels.long())

                pbar.set_postfix({"loss": f"{running_loss / step:.4f}"})

        epoch_loss = running_loss / len(dataloader)

        epoch_metrics = {}
        if self.metrics is not None:
            epoch_metrics = self.metrics.compute()
            self.metrics.reset()

        gc.collect()
        return epoch_loss, epoch_metrics

    @torch.no_grad()
    def predict_image(self, dataset, idx: int, cfg):
        if self.metrics is not None:
            self.metrics.reset()

        self.model.eval()
        img_path, gt_path = dataset.data_pairs[idx]

        gt_mask_raw = None
        img_raw = None

        if cfg.data.name == "patch":
            # 1. Manual Loading
            img_raw_temp = dataset._read_image(img_path).astype(np.float32)
            img_min, img_max = img_raw_temp.min(), img_raw_temp.max()
            img_norm = (
                (img_raw_temp - img_min) / (img_max - img_min)
                if img_max > img_min
                else np.zeros_like(img_raw_temp)
            )

            # Predict and Stitch (You can add TTA inside the stitcher later if needed)
            prob_map_tensor = self._predict_and_stitch_patches(img_norm, cfg)
            prob_map = prob_map_tensor.numpy()

            # Apply morphological cleanup to the stitched output
            prob_map_tensor_gpu = (
                prob_map_tensor.unsqueeze(0).unsqueeze(0).to(self.device)
            )
            clean_mask_tensor = self._morphological_cleanup(
                prob_map_tensor_gpu, threshold=cfg.train.threshold
            )
            pred_mask = clean_mask_tensor.cpu().squeeze().numpy()

            gt_mask_raw = dataset._read_image(gt_path, is_mask=True)
            gt_for_metrics = torch.tensor(gt_mask_raw).long().unsqueeze(0)

        elif cfg.data.name in {"image", "multimodal"}:
            X, y = dataset[idx]  # (C, H, W), (1, H, W)
            image_tensor = X.unsqueeze(0).to(self.device)

            prob_map_tensor = self.predict_with_tta(image_tensor)
            prob_map = prob_map_tensor.cpu().squeeze().numpy()  # (H, W)

            pred_mask = (prob_map > cfg.train.threshold).astype(np.float32)

            gt_for_metrics = y.long()  # (1, H, W)
            gt_mask_raw = y.cpu().squeeze().numpy()
            img_raw = X.cpu().numpy()

        # --- SHARED POST-PROCESSING ---
        if gt_mask_raw is None:
            gt_mask_raw = dataset._read_image(gt_path, is_mask=True)
        visual_img_path = img_path[0] if isinstance(img_path, list) else img_path
        if img_raw is None:
            img_raw = dataset._read_image(visual_img_path).astype(np.float32)

        slice_num = getattr(dataset, "last_target_z", None)

        image_metrics = {}
        if self.metrics is not None:
            if cfg.data.name == "patch":
                # Patch mode might still be 2D, handle accordingly
                pred_tensor = (
                    torch.tensor(prob_map).unsqueeze(0).unsqueeze(0).to(self.device)
                )
            else:
                # Use the existing tensor: prob_map_tensor is already (1, C, H, W)
                pred_tensor = prob_map_tensor.to(self.device)

            target_tensor = gt_for_metrics.unsqueeze(0).to(
                self.device
            )  # Makes it (1, C, H, W)

            self.metrics.update(pred_tensor, target_tensor)
            image_metrics = self.metrics.compute()

        return (
            img_raw,
            gt_mask_raw,
            gt_for_metrics.squeeze().numpy(),
            pred_mask,  # The cleaned-up, thresholded mask
            prob_map,  # The raw, averaged probabilities
            image_metrics,
            slice_num,
        )

    def predict_with_tta(self, image):
        """
        Runs the image through the model 3 times (Normal, H-Flip, V-Flip)
        and averages the probabilities to smooth out false positives.
        """
        # 1. Original prediction
        pred_orig = torch.sigmoid(self.model(image))

        # 2. Horizontal Flip prediction
        img_hf = torch.flip(image, dims=[3])
        pred_hf = torch.sigmoid(self.model(img_hf))
        pred_hf_rev = torch.flip(pred_hf, dims=[3])  # Flip it back to align

        # 3. Vertical Flip prediction
        img_vf = torch.flip(image, dims=[2])
        pred_vf = torch.sigmoid(self.model(img_vf))
        pred_vf_rev = torch.flip(pred_vf, dims=[2])  # Flip it back to align

        # Average the probabilities
        return (pred_orig + pred_hf_rev + pred_vf_rev) / 3.0

    def _morphological_cleanup(self, pred_probs, threshold=0.5, kernel_size=3):
        """
        Applies morphological erosion followed by dilation.
        Supports multi-channel outputs via grouped convolutions.
        """
        # Binarize the predictions
        binary_mask = (pred_probs > threshold).float()

        # Get dynamic channel count (e.g., 3 for WT, TC, ET)
        B, C, H, W = binary_mask.shape

        # Create a kernel for EACH channel: (out_channels, in_channels/groups, kH, kW)
        kernel = torch.ones((C, 1, kernel_size, kernel_size), device=pred_probs.device)
        padding = kernel_size // 2
        pixels_per_kernel = kernel_size * kernel_size

        # 1. Erosion: Shrinks all tumors. groups=C processes each tumor type independently.
        eroded = F.conv2d(binary_mask, kernel, padding=padding, groups=C)
        # It only survives if the entire kernel was full (sum == k*k)
        eroded = (eroded == pixels_per_kernel).float()

        # 2. Dilation: Re-expands the surviving tumors back to original borders.
        dilated = F.conv2d(eroded, kernel, padding=padding, groups=C)
        dilated = (dilated > 0).float()

        return dilated

    @torch.no_grad()
    def _predict_and_stitch_patches(self, img_norm, cfg, internal_batch_size=256):
        """
        Manually slices the 2D image, skips background, and stitches results.
        """
        p = cfg.data.patch_size
        s = getattr(cfg.train, "stride", p)  # Uses your single prediction stride
        h, w = img_norm.shape

        active_patches = []
        active_coords = []

        # 1. Manual Slicing & Background Filtering
        for y_coord in range(0, h - p + 1, s):
            for x_coord in range(0, w - p + 1, s):
                patch = img_norm[y_coord : y_coord + p, x_coord : x_coord + p]

                # If patch has brain tissue (not pure black)
                if np.max(patch) > 0.01:
                    # Flatten and L2 Normalize for Amplitude Embedding
                    flattened = patch.flatten()
                    norm = np.linalg.norm(flattened)
                    flattened = (
                        flattened / norm
                        if norm > 1e-8
                        else np.full_like(flattened, 1.0 / np.sqrt(p**2))
                    )

                    active_patches.append(flattened)
                    active_coords.append((y_coord, x_coord))

        # 2. Results Containers
        prob_map_tensor = torch.zeros((h, w))
        count_map = torch.zeros((h, w))

        # 3. Batch Predict only the active tissue
        if active_patches:
            active_patches_tensor = torch.tensor(
                np.array(active_patches), dtype=torch.float32
            )

            all_probs = []
            for i in range(0, len(active_patches), internal_batch_size):
                batch = active_patches_tensor[i : i + internal_batch_size].to(
                    self.device
                )
                logits = self.model(batch)
                all_probs.append(torch.sigmoid(logits).cpu().squeeze(-1))

            probs = torch.cat(all_probs) if len(all_probs) > 1 else all_probs[0]
            if probs.dim() == 0:
                probs = probs.unsqueeze(0)

            # 4. Stitching back into the 2D map
            for idx, (y, x) in enumerate(active_coords):
                patch_prob = probs[idx]
                prob_map_tensor[y : y + p, x : x + p] += patch_prob
                count_map[y : y + p, x : x + p] += 1

        # Avoid div-by-zero on black corners
        count_map[count_map == 0] = 1
        return prob_map_tensor / count_map
