from torch.utils.data import DataLoader


def get_dataset_stats(train_dataset):
    if hasattr(train_dataset, "compute_pos_weight"):
        pos_weight = train_dataset.compute_pos_weight()
        return pos_weight

    print("Warning: Dataset has no 'compute_pos_weight' method. Defaulting to 1.0")
    return 1.0


def get_loaders(train_ds, val_ds, batch_size=1):
    collate_fn = getattr(train_ds, "collate_fn", None)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=8,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=8,
        persistent_workers=True,
    )

    return train_loader, val_loader


def get_test_loader(test_ds, batch_size=1):
    collate_fn = getattr(test_ds, "collate_fn", None)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=8,
        persistent_workers=True,
    )
    return test_loader
