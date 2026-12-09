import argparse
import json
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageDraw

from dit.diffusion import Diffusion
from dit.model import DiT


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare real CelebA images with samples from a DDPM checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        default="models/dit-384-p2-full-ema/ckpt.pt",
    )
    parser.add_argument("--weights", choices=("auto", "raw", "ema"), default="auto")
    parser.add_argument("--dataset-path", default="data")
    parser.add_argument(
        "--split",
        choices=("train", "valid", "test"),
        default="train",
        help="Official CelebA split from which to draw the real images.",
    )
    parser.add_argument(
        "--output",
        help="Defaults to a grid named for the checkpoint and weights in results/<run>/.",
    )
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--image-size", type=int, help="Must match the trained image size.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--device",
        default=("cuda" if torch.cuda.is_available() else
                 "mps" if torch.backends.mps.is_available() else "cpu"),
    )
    return parser.parse_args()


def load_real_images(dataset_path, split, image_size, num_samples, seed):
    # Use the same deterministic crop and resize as training, but omit random
    # flipping and [-1, 1] normalization so the grid shows natural RGB images.
    transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.CenterCrop(178),
            torchvision.transforms.Resize(
                (image_size, image_size),
                antialias=True,
            ),
            torchvision.transforms.ToTensor(),
        ]
    )
    dataset = torchvision.datasets.CelebA(
        root=dataset_path,
        split=split,
        target_type="attr",
        transform=transform,
        download=False,
    )

    # A private generator makes real-image selection reproducible without
    # consuming randomness from the diffusion sampler.
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:num_samples]
    return torch.stack([dataset[index.item()][0] for index in indices])


def load_model(checkpoint, device, model_config, weights):
    if weights == "ema" and "ema_model" not in checkpoint:
        raise ValueError("This checkpoint contains only raw training weights.")
    weights_key = "ema_model" if weights != "raw" and "ema_model" in checkpoint else "model"
    model = DiT(model_config)
    model.load_state_dict(checkpoint[weights_key])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model, weights_key


def tensor_grid_to_image(images, columns):
    grid = torchvision.utils.make_grid(
        images,
        nrow=columns,
        padding=2,
    )
    pixels = grid.clamp(0, 1).mul(255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(pixels, mode="RGB")


def combine_grids(real_grid, generated_grid, split, weights_key):
    header_height = 28
    section_gap = 8
    width = max(real_grid.width, generated_grid.width)
    height = (
        header_height
        + real_grid.height
        + section_gap
        + header_height
        + generated_grid.height
    )

    comparison = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(comparison)
    draw.text((8, 8), f"Real CelebA {split} images", fill="black")
    comparison.paste(real_grid, (0, header_height))

    generated_header_y = header_height + real_grid.height + section_gap
    label = "EMA" if weights_key == "ema_model" else "training"
    draw.text((8, generated_header_y + 8), f"Generated with {label} weights", fill="black")
    comparison.paste(generated_grid, (0, generated_header_y + header_height))
    return comparison


def main():
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if args.columns <= 0:
        raise ValueError("columns must be positive")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config_path = Path(__file__).parent / "dit" / "config.json"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config")
    if config is None:
        # The original 256-wide, four-head checkpoints predate embedded configs.
        config = json.loads(config_path.read_text())
        config["model"].update(hidden_size=256, num_heads=4, patch_size=4)
    image_size = config["model"]["image_size"]
    if args.image_size is not None and args.image_size != image_size:
        raise ValueError(f"This DiT expects --image-size {image_size}")

    real_images = load_real_images(
        args.dataset_path,
        args.split,
        image_size,
        args.num_samples,
        args.seed,
    )

    device = torch.device(args.device)
    model, weights_key = load_model(checkpoint, device, config["model"], args.weights)
    schedule = config["diffusion"]
    diffusion = Diffusion(
        img_size=image_size,
        noise_steps=schedule["noise_steps"],
        beta_start=schedule["beta_start"],
        beta_end=schedule["beta_end"],
        device=device,
    )

    generated_images, _ = diffusion.sample(model, args.num_samples, seed=args.seed)
    generated_images = generated_images.float().div(255)

    real_grid = tensor_grid_to_image(real_images, args.columns)
    generated_grid = tensor_grid_to_image(generated_images, args.columns)
    comparison = combine_grids(real_grid, generated_grid, args.split, weights_key)

    output_path = (Path(args.output) if args.output else Path("results") / checkpoint_path.parent.name
                   / f"{checkpoint_path.stem}-{weights_key}-real-vs-generated.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.save(output_path)
    print(f"Loaded {weights_key} weights from epoch {checkpoint['epoch']}")
    print(f"Saved comparison to {output_path}")


if __name__ == "__main__":
    main()
