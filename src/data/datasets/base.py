from pathlib import Path
from typing import List, Tuple

import cv2
import nibabel as nib
import numpy as np
import tifffile
from torch.utils.data import Dataset


class BaseBrainDataset(Dataset):
    def __init__(self, cfg, data_pairs: List[Tuple[Path, Path]], is_train=True):
        self.data_pairs = data_pairs
        self.img_size = cfg.data.img_size
        self.remove_skull = getattr(cfg.data, "remove_skull", False)
        self.target_region = cfg.data.target_region
        self.is_train = is_train

        if not data_pairs:
            raise ValueError("data_pairs cannot be empty.")

    def __len__(self):
        return len(self.data_pairs)

    def _read_image(self, img_path, is_mask=False):
        path_str = str(img_path).lower()
        if path_str.endswith(".nii") or path_str.endswith(".nii.gz"):
            img = self._read_nifti(img_path)
        else:
            img = self._read_standard_2d(img_path)

        if img is None:
            raise ValueError(f"Unable to read the file at: {str(img_path)}")

        img = img.squeeze()

        if is_mask:
            if self.target_region == "WT":
                # Whole Tumor: Labels 1, 2, 4 (Everything > 0)
                img = (img > 0).astype(np.float32)
            elif self.target_region == "TC":
                # Tumor Core: Labels 1 and 4
                img = np.logical_or(img == 1, img == 4).astype(np.float32)
            elif self.target_region == "ET":
                # Enhancing Tumor: Label 4 only
                img = (img == 4).astype(np.float32)
            else:
                img = (img > 0).astype(np.float32)  # Fallback to WT

        interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        img = cv2.resize(
            img, (self.img_size, self.img_size), interpolation=interpolation
        )

        return img

    def _read_standard_2d(self, path):
        path_str = str(path).lower()

        if path_str.endswith(".tif") or path_str.endswith(".tiff"):
            img = tifffile.imread(str(path))
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"cv2 failed to read: {path_str}")

        return img

    def _read_nifti(self, path):
        img = nib.load(str(path)).get_fdata()

        if img.ndim == 3:
            mid_z = img.shape[2] // 2
            img = img[:, :, mid_z]
        elif img.ndim == 4:  # Some BraTS files have a 4th channel dimension
            mid_z = img.shape[2] // 2
            img = img[:, :, mid_z, 0]

        return img

    def compute_pos_weight(self):
        total_tumour_pixels = 0
        total_bg_pixels = 0

        for _, gt_path in self.data_pairs:
            mask = self._read_image(gt_path, is_mask=True)

            tumour_pixels = np.sum(mask)
            total_pixels = mask.size

            total_tumour_pixels += tumour_pixels
            total_bg_pixels += total_pixels - tumour_pixels

        return total_bg_pixels / max(total_tumour_pixels, 1)
