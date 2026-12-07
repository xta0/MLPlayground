"""CelebA loaders for pixel-space DiT training with the DDPM objective.

Each batch contains images shaped [B, 3, 64, 64] in [-1, 1] and attribute
targets shaped [B, 40]. Unconditional training uses ``for images, _ in loader``;
the noise-prediction target is created by the diffusion process, not the dataset.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.datasets.utils import check_integrity, download_url, extract_archive


class CelebA(datasets.CelebA):
    """Use the FU Berlin mirror with torchvision's file checksums."""

    mirror = "https://ftp.mi.fu-berlin.de/pub/cmb-data/celeba/"

    def download(self):
        if self._check_integrity():
            return

        folder = Path(self.root) / self.base_folder
        folder.mkdir(parents=True, exist_ok=True)
        images = folder / "img_align_celeba"
        archive_name = "img_align_celeba.zip"

        # Publish only verified files and fully extracted images so a retry
        # can reuse completed work.
        with TemporaryDirectory(dir=folder) as temporary:
            staging = Path(temporary)
            for _, md5, filename in self.file_list:
                if filename == archive_name and images.is_dir():
                    continue
                destination = folder / filename
                if not check_integrity(destination, md5):
                    download_url(self.mirror + filename, staging, filename, md5)
                    (staging / filename).replace(destination)

            if not images.is_dir():
                extract_archive(folder / archive_name, staging)
                try:
                    (staging / images.name).rename(images)
                except OSError:
                    if not images.is_dir():
                        raise


def build_transform(train=False, image_size=64):
    """Match DDPM preprocessing; augment only training images."""
    if image_size <= 0:
        raise ValueError("image_size must be positive")

    # Aligned CelebA images are 178x218. Preserve the same face crop as DDPM.
    steps = [
        transforms.CenterCrop(178),
        transforms.Resize((image_size, image_size), antialias=True),
    ]
    if train:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    steps.extend([
        transforms.ToTensor(),
        # Map RGB values from [0, 1] to [-1, 1].
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return transforms.Compose(steps)


def create_data_loader(
    batch_size=64,
    num_workers=4,
    *,
    split="train",
    root="./data",
    download=False,
    image_size=64,
    max_samples=0,
    subset_seed=42,
    pin_memory=False,
    drop_last=False,
):
    """Load an official CelebA split: ``train``, ``valid``, or ``test``.

    ``root`` is the directory containing ``celeba/``, not ``celeba/`` itself.
    Reuse the DDPM data with ``root="../ddpm/data"`` when running from dit/.
    Pass ``download=True`` to fetch missing files from the FU Berlin mirror.

    Set ``max_samples`` to a positive number for a reproducible random subset,
    or leave it at zero to use the entire split. ``subset_seed`` controls subset
    membership; training order and random flips still change between epochs.
    Enable ``pin_memory`` when appropriate for CUDA training on DGX Spark.
    """
    if split not in {"train", "valid", "test"}:
        raise ValueError("split must be 'train', 'valid', or 'test'")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if max_samples < 0:
        raise ValueError("max_samples must be non-negative")

    training = split == "train"
    dataset = CelebA(
        root=root,
        split=split,
        # Keep a collatable target, even though unconditional DiT ignores it.
        # An empty target_type would return None and break default collation.
        target_type="attr",
        transform=build_transform(train=training, image_size=image_size),
        download=download,
    )

    if max_samples > 0:
        generator = torch.Generator().manual_seed(subset_seed)
        indices = torch.randperm(len(dataset), generator=generator)
        indices = indices[:min(max_samples, len(dataset))].tolist()
        dataset = Subset(dataset, indices)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def prepare_data(
    batch_size=64,
    num_workers=4,
    *,
    root="./data",
    download=False,
    image_size=64,
    max_train_samples=0,
    subset_seed=42,
    pin_memory=False,
):
    """Return loaders for the official training and validation splits.

    Attribute tensors are still returned within each batch. There is no
    CIFAR-style class-name list; use ``train_loader, val_loader = prepare_data()``.
    The official test split remains separate for final evaluation.
    """
    train_loader = create_data_loader(
        batch_size,
        num_workers,
        split="train",
        root=root,
        download=download,
        image_size=image_size,
        max_samples=max_train_samples,
        subset_seed=subset_seed,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = create_data_loader(
        batch_size,
        num_workers,
        split="valid",
        root=root,
        download=download,
        image_size=image_size,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Download and extract CelebA.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Directory that will contain celeba/ (default: ./data).",
    )
    root = parser.parse_args().data_root.expanduser().resolve()
    CelebA(root=root, split="all", download=True)
    print(f"CelebA is ready in {root / 'celeba'}")


if __name__ == "__main__":
    main()
