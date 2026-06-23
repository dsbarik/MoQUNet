import albumentations as A
import nibabel as nib
import numpy as np
import torch

from src.data.registry import register_dataset

from .base import BaseBrainDataset


@register_dataset("multimodal")
class MultiModalDataset(BaseBrainDataset):
    def __init__(self, cfg, is_train=True, **kwargs):
        # Initialize the untouched base class
        super().__init__(cfg, is_train=is_train, **kwargs)

        self.img_size = cfg.data.img_size
        self.target_region = cfg.data.target_region

        # ─── DYNAMIC AUGMENTATION PIPELINES ───
        # Albumentations natively handles (H, W, Channels) arrays seamlessly.
        self.train_transform = A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.3),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
        ])

        self.val_transform = A.Compose([
            A.Resize(self.img_size, self.img_size),
        ])

    def __getitem__(self, idx):
        # 1. Unpack the pure builder tuple
        # modality_paths is now a guaranteed list: [flair_path, t1_path, t1ce_path, t2_path]
        modality_paths, gt_path = self.data_pairs[idx]

        # 2. Load Ground Truth to determine Biased Z-Sampling
        gt_vol = nib.load(str(gt_path)).get_fdata()

        if self.target_region == "WT" or self.target_region == "ALL":
            target_mask_vol = gt_vol > 0
        elif self.target_region == "TC":
            target_mask_vol = np.logical_or(gt_vol == 1, gt_vol == 4)
        elif self.target_region == "ET":
            target_mask_vol = gt_vol == 4
        else:
            target_mask_vol = gt_vol > 0

        if self.is_train:
            active_slices = np.any(target_mask_vol > 0, axis=(0, 1))
            valid_z = np.where(active_slices)[0]

            if len(valid_z) > 0:
                # 90% chance for a tumor slice, 10% chance for a healthy slice
                if torch.rand(1).item() < 0.9:
                    target_z = np.random.choice(valid_z)
                else:
                    target_z = np.random.randint(0, gt_vol.shape[2])
            else:
                target_z = gt_vol.shape[2] // 2
        else:
            is_test = getattr(self, "is_test", False)
            if is_test:
                active_slices = np.any(target_mask_vol > 0, axis=(0, 1))
                valid_z = np.where(active_slices)[0]
                if len(valid_z) > 0:
                    # Deterministic slice with the maximum target tumor area for test
                    tumor_areas = np.sum(target_mask_vol > 0, axis=(0, 1))
                    target_z = np.argmax(tumor_areas)
                else:
                    target_z = gt_vol.shape[2] // 2
            else:
                # Deterministic middle slice for validation
                target_z = gt_vol.shape[2] // 2

        self.last_target_z = int(target_z)

        # 3. Extract 2D Slices for ALL Modalities
        slices = []
        for mod_path in modality_paths:
            vol = nib.load(str(mod_path)).get_fdata()
            # Extract the specific Z-slice (handle both 3D and 4D NIfTI formats)
            s = vol[:, :, target_z] if vol.ndim == 3 else vol[:, :, target_z, 0]
            slices.append(s)

        # Stack into a single multi-channel array: Shape becomes (H, W, C)
        img = np.stack(slices, axis=-1)

        # Extract the Ground Truth mask
        gt = gt_vol[:, :, target_z]

        # 4. Binarize Ground Truth (Whole Tumor Configuration)
        if self.target_region == "ALL":
            wt = (gt > 0).astype(np.float32)
            tc = np.logical_or(gt == 1, gt == 4).astype(np.float32)
            et = (gt == 4).astype(np.float32)
            gt = np.stack([wt, tc, et], axis=-1)
        if self.target_region == "WT":
            # Whole Tumor: Labels 1, 2, 4 (Everything > 0)
            gt = (gt > 0).astype(np.float32)
        elif self.target_region == "TC":
            # Tumor Core: Labels 1 and 4
            gt = np.logical_or(gt == 1, gt == 4).astype(np.float32)
        elif self.target_region == "ET":
            # Enhancing Tumor: Label 4 only
            gt = (gt == 4).astype(np.float32)
        else:
            gt = (gt > 0).astype(np.float32)  # Fallback to WT

        # 5. Independent Channel Normalization & Skull Stripping
        for c in range(img.shape[-1]):
            channel = img[:, :, c]

            # Normalize each channel by its own statistics
            if channel.std() > 1e-6:
                img[:, :, c] = (channel - channel.mean()) / channel.std()
            else:
                img[:, :, c] = 0.0

        img = img.astype(np.float32)

        # 6. Albumentations (Handles Resize + Elastic Augmentations on all channels at once)
        transform = self.train_transform if self.is_train else self.val_transform
        augmented = transform(image=img, mask=gt)
        img = augmented["image"]
        gt = augmented["mask"]

        # 7. Tensor Conversion
        # PyTorch Conv2d expects inputs in (Channels, Height, Width) format.
        # We permute the image from (H, W, C) to (C, H, W).
        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)

        if self.target_region == "ALL":
            # (H, W, C) -> (C, H, W)
            gt = torch.tensor(gt, dtype=torch.float32).permute(2, 0, 1)
        else:
            # The mask is currently (H, W). We add the channel dim to make it (1, H, W).
            gt = torch.tensor(gt, dtype=torch.float32).unsqueeze(0)

        return img, gt
