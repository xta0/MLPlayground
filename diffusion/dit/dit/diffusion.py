import torch
import logging
import numpy as np

class Diffusion:
    def __init__(
        self,
        noise_steps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        img_size=64,
        device="cuda",
    ):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device

        self.beta = self.prepare_noise_schedule().to(device)  # [1000]
        self.alpha = 1.0 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def add_noise(self, x0, t):
        """
        x_t = sqrt(alpha_hat) * x_0 + sqrt(1 - alpha_hat) * epsilon
        """
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t]).view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t]).view(-1, 1, 1, 1)
        epsilon = torch.randn_like(x0)
        return sqrt_alpha_hat * x0 + sqrt_one_minus_alpha_hat * epsilon, epsilon

    def denoise_and_add_noise(self, x, t, predicted_noise, z):
        """
        Take one reverse-diffusion step and inject noise with variance beta_t.
        """
        alpha = self.alpha[t].view(-1, 1, 1, 1).to(self.device)
        alpha_hat = self.alpha_hat[t].view(-1, 1, 1, 1).to(self.device)
        beta = self.beta[t].view(-1, 1, 1, 1).to(self.device)

        return (
            1
            / torch.sqrt(alpha)
            * (x - (1 - alpha) / torch.sqrt(1 - alpha_hat) * predicted_noise)
            + torch.sqrt(beta) * z
        )

    def sample_timesteps(self, n):
        return torch.randint(
            low=0, high=self.noise_steps, size=(n,), device=self.device
        )

    def sample(
        self,
        model,
        num_samples,
        save_intermediate=False,
        save_rate=20,
        *,
        seed=None,
    ):
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if save_intermediate and save_rate <= 0:
            raise ValueError("save_rate must be positive")

        logging.info(f"Sampling {num_samples} new images....")

        was_training = model.training
        model.eval()

        # Match the reference sampler's CPU initial draw and on-device step noise.
        # Private generators keep comparison grids independent of training RNG.
        initial_rng = step_rng = None
        if seed is not None:
            initial_rng = torch.Generator().manual_seed(seed)
            step_rng = initial_rng if torch.device(self.device).type == "cpu" else (
                torch.Generator(device=self.device).manual_seed(seed)
            )

        with torch.no_grad():
            x = torch.randn(
                num_samples, 3, self.img_size, self.img_size, generator=initial_rng
            ).to(self.device)

            # Intermediate states are useful for visualizing denoising, but
            # copying them to CPU every few steps is unnecessary during normal
            # training-time sampling.
            intermediate = [x.cpu().numpy()] if save_intermediate else []

            for i in range(self.noise_steps - 1, 0, -1):
                if i % 100 == 0:
                    logging.info(f"Sampling timestep {i:3d}")

                t = torch.full(
                    (num_samples,),
                    i,
                    device=self.device,
                    dtype=torch.long,
                )
                predicted_noise = model(x, t)

                # sample a random noise to inject back into the image, except for the last step
                z = (torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=step_rng)
                     if i > 1 else torch.zeros_like(x))

                x = self.denoise_and_add_noise(x, t, predicted_noise, z)

                if save_intermediate and (i % save_rate == 0 or i < 8):
                    intermediate.append(x.detach().cpu().numpy())

        if was_training:
            model.train()

        x = (x.clamp(-1, 1) + 1) / 2
        x = (x * 255).type(torch.uint8)

        stacked_intermediate = np.stack(intermediate) if save_intermediate else None
        return x, stacked_intermediate
