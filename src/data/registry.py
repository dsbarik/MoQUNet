from pathlib import Path

import numpy as np

_DATASETS = {}


def register_dataset(name):
    """Decorator to automatically register dataset classes."""

    def decorator(cls):
        _DATASETS[name.lower()] = cls
        return cls

    return decorator


def pair_dataset_files(img_dir: Path, gt_dir: Path, img_suffix, gt_suffix):
    """Dynamically pairs images and masks using suffix replacement and fallback logic."""

    # 1. Normalize inputs so they are always lists (handles strings from YAML gracefully)
    img_suffixes = [img_suffix] if isinstance(img_suffix, str) else img_suffix
    gt_suffixes = [gt_suffix] if isinstance(gt_suffix, str) else gt_suffix

    # 2. Grab all images that match ANY of the image suffixes
    img_files = []
    for suf in img_suffixes:
        img_files.extend(list(img_dir.rglob(f"*{suf}")))

    img_files = sorted(img_files)

    if not img_files:
        raise ValueError(
            f"Could not find any files ending with {img_suffixes} in {img_dir}"
        )

    data_pairs = []
    missing_masks = 0

    # 3. Hunt for the matching mask with Fallback Logic
    for img_path in img_files:
        # Figure out which image suffix matched this specific file
        matched_img_suf = next(s for s in img_suffixes if img_path.name.endswith(s))
        base_name = img_path.name[: -len(matched_img_suf)]

        # Determine relative path to support nested patient folders
        rel_dir = img_path.parent.relative_to(img_dir)

        gt_found = False

        # ─── THE FALLBACK LOOP ───
        for g_suf in gt_suffixes:
            expected_gt_name = f"{base_name}{g_suf}"
            gt_path = gt_dir / rel_dir / expected_gt_name

            if gt_path.exists():
                data_pairs.append((img_path, gt_path))
                gt_found = True
                break  # Stop looking! We found the mask.

        if not gt_found:
            missing_masks += 1

    if missing_masks > 0:
        print(
            f"⚠️ Warning: Found {len(img_files)} images, but {missing_masks} were missing masks!"
        )

    if not data_pairs:
        raise ValueError(
            "Zero valid image-mask pairs were found! Check your directories and suffixes."
        )

    return data_pairs


def pair_multimodal_files(img_dir: Path, gt_dir: Path, img_suffixes, gt_suffix):
    """Dynamically bundles modalities by anchoring on the ground-truth masks."""

    # 1. Normalize suffixes safely
    if hasattr(img_suffixes, "__iter__") and not isinstance(img_suffixes, str):
        img_suffixes = list(img_suffixes)
    else:
        img_suffixes = [img_suffixes]

    g_suf = (
        gt_suffix[0]
        if (hasattr(gt_suffix, "__iter__") and not isinstance(gt_suffix, str))
        else gt_suffix
    )

    data_pairs = []
    missing_patients = 0

    img_dir_path = Path(img_dir)
    gt_dir_path = Path(gt_dir)

    # 2. ─── YOUR LOGIC: Anchor strictly on the segmentation masks ───
    # rglob digs through every subfolder recursively
    mask_files = list(gt_dir_path.rglob(f"*{g_suf}"))

    if not mask_files:
        raise ValueError(
            f"Could not find ANY masks ending with {g_suf} in {gt_dir_path}"
        )

    # 3. Reconstruct paths relative to the mask
    for gt_path in sorted(mask_files):
        # Slice off the gt_suffix to get the pure patient ID (safer than .replace())
        # Example: "BraTS2021_00000_seg.nii.gz" -> "BraTS2021_00000"
        patient_id = gt_path.name[: -len(g_suf)]

        # Capture the relative folder structure so it works even if images are nested differently
        rel_dir = gt_path.parent.relative_to(gt_dir_path)

        # Build the exact modality paths
        mod_paths = [
            img_dir_path / rel_dir / f"{patient_id}{suf}" for suf in img_suffixes
        ]

        # Strict validation
        if all(p.exists() for p in mod_paths):
            data_pairs.append((mod_paths, gt_path))
        else:
            missing_patients += 1

            if missing_patients == 1:
                print(
                    f"\n[DEBUG] Validation failed for patient anchored at mask: {gt_path.name}"
                )
                for p in mod_paths:
                    print(f"  Expected Image: {p.name} -> Exists? {p.exists()}")

    if missing_patients > 0:
        print(
            f"⚠️ Warning: Skipped {missing_patients} patient folders due to missing modalities."
        )

    if not data_pairs:
        raise ValueError(
            "Zero valid multimodal pairs found! Check your terminal above for the [DEBUG] output."
        )

    return data_pairs


def build_datasets(cfg):
    dataset_name = getattr(cfg.data, "name", "patch").lower()

    if dataset_name not in _DATASETS:
        raise KeyError(
            f"Dataset '{dataset_name}' not found. Available datasets: {list(_DATASETS.keys())}"
        )

    # Convert paths to pathlib objects
    img_dir = Path(cfg.data.img_dir)
    gt_dir = Path(cfg.data.gt_dir)
    img_suffix = getattr(cfg.data, "img_suffix", ".tif")
    gt_suffix = getattr(cfg.data, "gt_suffix", ".tif")

    # 1. Route to the correct matcher
    if dataset_name == "multimodal":
        data_pairs = pair_multimodal_files(img_dir, gt_dir, img_suffix, gt_suffix)
    else:
        data_pairs = pair_dataset_files(img_dir, gt_dir, img_suffix, gt_suffix)

    # 2. Safely sort (handling both lists and single paths for x[0])
    def sort_key(x):
        first_img = x[0][0] if isinstance(x[0], list) else x[0]
        return int(first_img.parent.name.split("_")[-1])

    data_pairs = sorted(data_pairs, key=sort_key)

    print(f"Total {len(data_pairs)} images")

    # if cfg.data.n_images is not None:
    #     data_pairs = data_pairs[: cfg.data.n_images]

    # 3. Split securely — n_images is the TOTAL budget (train + val + test)
    test_size = getattr(cfg.train, "test_size", 0.2)
    n_images = cfg.data.n_images
    n_test = max(1, int(n_images * test_size))
    n_val = n_test
    n_train = n_images - n_val - n_test

    assert len(data_pairs) >= n_images, (
        f"Need at least {n_images} patients, but only found {len(data_pairs)}."
    )

    # Shuffle ALL patients with a fixed seed, then carve disjoint splits
    np.random.seed(cfg.project.seed)
    np.random.shuffle(data_pairs)

    tr_pairs = data_pairs[:n_train]
    vl_pairs = data_pairs[n_train : n_train + n_val]
    ts_pairs = data_pairs[n_train + n_val : n_train + n_val + n_test]

    print(
        f"\nDataset Split -> Train: {len(tr_pairs)} images | Val: {len(vl_pairs)} images | Test: {len(ts_pairs)} images"
    )

    # 4. Instantiate datasets
    dataset_cls = _DATASETS[dataset_name]
    train_dataset = dataset_cls(cfg, data_pairs=tr_pairs, is_train=True)
    val_dataset = dataset_cls(cfg, data_pairs=vl_pairs, is_train=False)
    ts_dataset = dataset_cls(cfg, data_pairs=ts_pairs, is_train=False)
    ts_dataset.is_test = True

    return train_dataset, val_dataset, ts_dataset
