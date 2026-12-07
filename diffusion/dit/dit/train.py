"""Inspect a CelebA batch before building the DiT training loop."""


import json
import os
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datetime import  datetime

from dit.data import prepare_data
from dit.model import DiT
from dit.diffusion import Diffusion
from dit.utils import save_images

def setup_logging(run_name):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs(os.path.join("models", run_name), exist_ok=True)
    os.makedirs(os.path.join("results", run_name), exist_ok=True)

def train(configs, run_name):
    print("Training with the following configuration:")
    print(json.dumps(configs, indent=4))
    
    model_config = configs["model"]
    training_config = configs["training"]
    diffusion_config = configs["diffusion"]

    setup_logging(run_name)
    device = training_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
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
    optimizer = optim.AdamW(model.parameters(), lr=training_config.get("lr", 1e-4))
    mse = nn.MSELoss()
    diffusion = Diffusion(
        noise_steps=diffusion_config.get("noise_steps", 1000),
        beta_start=diffusion_config.get("beta_start", 1e-4),
        beta_end=diffusion_config.get("beta_end", 0.02),
        img_size=image_size,
        device=device,
    )

    logger = SummaryWriter(log_dir=os.path.join("runs", run_name))
    batches_per_epoch = len(train_loader)

    start_epoch = 0
    global_step = 0
    epocs = training_config.get("epochs", 1)

    if start_epoch >= epocs:
        raise ValueError(
            f"Checkpoint has completed {start_epoch} epochs, but --epochs is "
            f"{epocs}. Set --epochs higher than {start_epoch}."
        )

    logging.info(
        f"Training on {len(train_loader.dataset)} images for "
        f"epochs {start_epoch + 1}-{epocs} with "
        f"{batches_per_epoch} batches per epoch."
    )

    try:
        for epoch in range(start_epoch, epocs):
            model.train()
            logging.info(f"Starting epoch {epoch + 1}...")

            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{epocs}",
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
                loss_value = loss.item()
                pbar.set_postfix(loss=f"{loss_value:.4f}")
                logger.add_scalar("Loss/train", loss_value, global_step)
                global_step += 1

            # Save the completed epoch before sampling so an interruption in
            # sample generation cannot discard the epoch's training progress.
            checkpoint = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss": loss_value,
                "global_step": global_step,
            }
            torch.save(
                checkpoint,
                os.path.join("models", run_name, "ckpt.pt"),
            )

            if (epoch + 1) % training_config.get("sample_every", 1) == 0:
                sampled_images, _ = diffusion.sample(
                    # Sampling from averaged weights is generally more stable
                    # than sampling from the latest, noisier training weights.
                    model,
                    num_samples=training_config.get("sample_count", 4),
                )
                save_images(
                    sampled_images,
                    os.path.join(
                        "results",
                        run_name,
                        f"{epoch + 1}.jpg",
                    ),
                )
    finally:
        logger.close()



def main():
    with open("dit/config.json", "r") as f:
        configs = json.load(f)


    run_name = f"dit-{datetime.now():%Y%m%d-%H%M%S-%f}"
    train(configs, run_name=run_name)


if __name__ == "__main__":
    main()
