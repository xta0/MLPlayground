"""Train a pixel-space DiT on CelebA with the DDPM noise objective."""


import argparse
import copy
import json
import os
import shutil
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path

from dit.data import prepare_data
from dit.ema import EMA
from dit.model import DiT
from dit.diffusion import Diffusion
from dit.utils import save_images

def setup_logging(run_name):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs(os.path.join("models", run_name), exist_ok=True)
    os.makedirs(os.path.join("results", run_name), exist_ok=True)

def save_milestone(completed_epoch, global_step, latest, run_name, training_config, diffusion, model, ema_model, recover=False):
    sample_every = training_config.get("sample_every", 1)
    if completed_epoch % training_config.get("checkpoint_every", sample_every) == 0:
        checkpoint_dir = latest.parent
        temporary = latest.with_suffix(".tmp")
        milestone = checkpoint_dir / f"step-{global_step}.pt"
        # Keep this epoch's checkpoint when the next epoch replaces latest.
        if not recover or not milestone.exists():
            shutil.copyfile(latest, temporary)
            temporary.replace(milestone)
    if completed_epoch % sample_every == 0:
        for label, denoiser in (("raw", model), ("ema", ema_model)):
            path = Path("results") / run_name / f"step-{global_step}-{label}.png"
            if recover and path.exists():
                continue
            images, _ = diffusion.sample(
                denoiser,
                training_config["sample_count"],
                seed=training_config["sample_seed"],
            )
            pending = path.with_suffix(".tmp.png")
            save_images(images, pending, nrow=4)
            pending.replace(path)


def train(configs, run_name, resume=False):
    latest = Path("models") / run_name / "ckpt.pt"
    checkpoint = None
    if resume:
        if not latest.is_file():
            raise FileNotFoundError(f"No completed epoch checkpoint at {latest}")
        checkpoint = torch.load(latest, map_location="cpu")
        output_schedule = {key: configs["training"][key] for key in ("sample_every", "checkpoint_every")
                           if key in configs["training"]}
        configs = checkpoint["config"]
        configs["training"].update(output_schedule)
    print("Training with the following configuration:")
    print(json.dumps(configs, indent=4))
    
    model_config = configs["model"]
    training_config = configs["training"]
    diffusion_config = configs["diffusion"]

    setup_logging(run_name)
    default_device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    device = training_config.get("device", default_device)
    logging.info(f"Using device: {device}")

    image_size = model_config["image_size"]
    batch_size = training_config.get("batch_size", 12)
    train_loader, _ = prepare_data(
        batch_size=batch_size,
        max_train_samples=training_config["max_train_samples"],
        subset_seed=training_config["subset_seed"],
        image_size=image_size
    )
    if len(train_loader) == 0:
        raise ValueError(
            "The DataLoader has no batches. Check the dataset path or use a "
            "batch size no larger than the dataset when drop_last=True."
        )

    model = DiT(model_config).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    ema = EMA(training_config["ema_decay"], training_config["ema_warmup_steps"])
    optimizer = optim.AdamW(model.parameters(), lr=training_config.get("lr", 1e-4))
    mse = nn.MSELoss()
    diffusion = Diffusion(
        noise_steps=diffusion_config.get("noise_steps", 1000),
        beta_start=diffusion_config.get("beta_start", 1e-4),
        beta_end=diffusion_config.get("beta_end", 0.02),
        img_size=image_size,
        device=device,
    )

    batches_per_epoch = len(train_loader)
    total_epochs = training_config["epochs"]
    start_epoch = global_step = 0
    if resume:
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        ema.step = checkpoint["ema_step"]
        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]
        del checkpoint
        print(f"Restored {latest} at epoch {start_epoch}, step {global_step}.")
        save_milestone(start_epoch, global_step, latest, run_name, training_config,
                       diffusion, model, ema_model, recover=True)
        if start_epoch >= total_epochs:
            print(f"Training already completed all {total_epochs} epochs.")
            return

    logger = SummaryWriter(log_dir=os.path.join("runs", run_name),
                           purge_step=global_step if resume else None)
    logging.info(
        f"Training on {len(train_loader.dataset)} images for "
        f"epochs {start_epoch + 1}-{total_epochs} with "
        f"{batches_per_epoch} batches per epoch."
    )

    try:
        for epoch in range(start_epoch, total_epochs):
            model.train()
            logging.info(f"Starting epoch {epoch + 1}...")

            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{total_epochs}",
            )

            for batch_index, (images, _) in enumerate(pbar):
                images = images.to(device)
                batch_size = images.shape[0]

                """
                Each image receives an integer timestep sampled uniformly from [1, noise_steps - 1].
                If the batch size is 4, t could be:

                tensor([734, 82, 451, 963])
                """

                t = diffusion.sample_timesteps(batch_size)
                x_t, noise = diffusion.add_noise(images, t)

                optimizer.zero_grad(set_to_none=True)
                predicted_noise = model(x_t, t)
                loss = mse(predicted_noise, noise)
                loss.backward()
                optimizer.step()
                ema.update(ema_model, model)
                loss_value = loss.item()
                pbar.set_postfix(loss=f"{loss_value:.4f}")
                logger.add_scalar("Loss/train", loss_value, global_step)
                global_step += 1

            # Save the completed epoch before sampling so an interruption in
            # sample generation cannot discard the epoch's training progress.
            checkpoint = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "ema_step": ema.step,
                "config": configs,
                "optimizer": optimizer.state_dict(),
                "loss": loss_value,
                "global_step": global_step,
            }
            temporary = latest.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(latest)

            save_milestone(epoch + 1, global_step, latest, run_name, training_config, diffusion, model, ema_model)
    finally:
        logger.close()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the most recent completed epoch in models/dit-384-p2-full-ema.")
    args = parser.parse_args()
    with open("dit/config.json", "r") as f:
        configs = json.load(f)
    train(configs, run_name="dit-384-p2-full-ema", resume=args.resume)


if __name__ == "__main__":
    main()
