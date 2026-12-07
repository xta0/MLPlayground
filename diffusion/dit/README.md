# CelebA DiT 

This project explores replacing the CelebA DDPM’s U-Net with a Diffusion Transformer. The architecture note traces a noisy 64×64 RGB image through the proposed denoiser, from patch embedding and timestep conditioning to the DDPM sampling update. [CelebA DiT architecture notes](ARCHITECTURE.md)

## Dataset

Run this command to download and extract aligned CelebA into `./data/celeba`.
The downloader uses the university mirror and verifies the files against
torchvision's checksums. [FU Berlin mirror](https://ftp.mi.fu-berlin.de/pub/cmb-data/celeba/)

```sh
uv run python -m dit.data
```

Pass `--data-root /path/to/data` to use a different directory. To reuse the
dataset from the sibling DDPM project, pass `--data-root ../ddpm/data`.

## Which architecture are we tracing?

The worked example uses the proposed **64×64 RGB baseline**, with 4×4 patches, width 256, eight blocks, and four attention heads. The checkout currently implements the CelebA loader and patch projection. The transformer stack, output head, training loop, and DiT sampling entry point are planned. The sibling DDPM project supplies the reference diffusion equations and sampling loop.

| Quantity | Current model config | Proposed baseline used below |
|---|---:|---:|
| Image side | 32 | 64 |
| Patch side | 4 | 4 |
| Patch grid / tokens | 8×8 / 64 | 16×16 / 256 |
| Hidden width / heads / width per head | 48 / 4 / 12 | 256 / 4 / 64 |
| Blocks / MLP inner width | 4 / 192 | 8 / 1024 |
| Predicted RGB values per patch | 48 | 48 |

The loader already defaults to 64×64. The current patch convolution can accept that resolution, but its config-derived patch count is 64. A position table built from that count would disagree with the 256 tokens actually emitted. Use one image-size setting for preprocessing, positions, and unpatchifying. The current config's ten-class field comes from the classifier design. The unconditional DiT uses the diffusion timestep as its sole condition. [Current configuration](dit/config.json) · [Patch projection](dit/model.py) · [Data pipeline](dit/data.py)

### Commands available today

```sh
uv run python -m dit.data    # Download or reuse CelebA
uv run python -m dit.train   # Inspect one training batch and the split sizes
```

The second command currently ends after printing batch statistics. [Current entry point](dit/train.py)

## Generation at a glance

| Component | Input → output | Frequency during generation |
|---|---|---|
| DDPM initializer | Seeded Gaussian draw → noisy RGB image | Once per sample batch |
| Image patch embedding | Noisy RGB → sequence of patch features | Once per denoising step |
| Timestep embedding | Integer step → global noise-level features | Once per denoising step |
| DiT stack | Patch features + time features → updated patch features | Eight blocks per step |
| Output head | Patch features → predicted RGB noise | Once per step |
| DDPM update | Current pixels + predicted noise + scheduled randomness → next pixels | Once per step |
| Image export | Final pixels → displayable RGB | Once at the end |

For a single generated face, the complete sampling path is:

```text
Gaussian noise [1, 3, 64, 64]
    │
    ▼
Current noisy RGB image x_t                       Current integer timestep t [1]
    │                                                         │
    ▼                                                         ▼
4×4 patch projection + 2D positions                 Sinusoidal features + MLP
[1, 256 patches, 256 features]                      c [1, 256 features]
    │                                                         │
    └──► DiT block 1  ◄───────────────────────────────────────┤
              ↓                                               │
         DiT blocks 2–7 ◄─────────────────────────────────────┤
              ↓                                               │
         DiT block 8  ◄───────────────────────────────────────┤
              ↓                                               │
         Final adaptive normalization ◄───────────────────────┘
              ↓
         Linear(256 → 48) → unpatchify → predicted noise [1, 3, 64, 64]
              ↓
         DDPM updates x_t → x_(t-1) → feed the new image into the next step
              ↓
         After the final step: clamp, rescale, export RGB
```

The running image already lives in pixel space. A single image follows one prediction branch, and the timestep enters through adaptive normalization. All sequence positions belong to image patches. This accounts for the differences from the Transfusion trace, which also has prompt prefill, cached text, guidance branches, and a latent decoder.

## 1. Images become patch tokens

A training image starts as an aligned CelebA portrait. The loader center-crops to 178×178, resizes to 64×64, applies random horizontal flips during training, and maps RGB into approximately [−1, 1]. It also returns 40 binary attributes, which this denoising objective ignores. At inference the starting tensor comes directly from Gaussian noise.

```text
[B, 3, 64, 64]       current image
  Conv2d(3 → 256, kernel_size=4, stride=4)
[B, 256, 16, 16]     256 learned features at each grid position
  flatten spatial axes, then transpose
[B, 256, 256]        [batch, patch index, feature index]
  add fixed 2D sine/cosine positions [1, 256, 256]
[B, 256, 256]        input to block 1
```

Each patch starts with 4×4×3 = 48 RGB measurements. The same learned projection encodes all 256 patches. In row-major order, token 0 comes from the top-left patch, token 1 from its right neighbor, and token 16 from the patch directly below it. The two 256s in the token tensor are independent choices: changing the patch size changes the sequence length, and changing model width changes the feature count. [Implemented patch embedding](dit/model.py) · [Meta's spatial embeddings](https://github.com/facebookresearch/DiT/blob/main/models.py#L243-L267)

## 2. Time determines how the blocks process the image

For a batch of two faces during training, the model might receive timestep indices [734, 82]. Each index describes the noise level of its own image. During sampling, all faces in a batch normally take the same current step.

```text
t [B] → sinusoidal encoding [B, 256]
      → Linear(256 → 256) → SiLU → Linear(256 → 256)
      → c [B, 256]
```

Compute c once per model call. Each of the eight blocks has its own learned projection from that common vector to six modulation vectors. This lets different layers respond differently to the same noise level. Spatial positions tell the network **where** a patch is; the timestep describes **how noisy** the image is. [Reference timestep embedder](https://github.com/facebookresearch/DiT/blob/main/models.py#L21-L56)

## 3. Inside one DiT block

The input x has shape [B, 256 patches, 256 features]. A SiLU followed by Linear(256 → 1536) maps c to six feature vectors. Each becomes [B, 1, 256] for broadcasting across patches. The first three control the attention branch, the other three control the feed-forward branch.

```text
h = LayerNorm(x) × (1 + scale_attn) + shift_attn
x = x + gate_attn × SelfAttention(h)

h = LayerNorm(x) × (1 + scale_mlp) + shift_mlp
x = x + gate_mlp × MLP(h)
```

**Attention mixes patches.** Each head derives queries, keys, and values from the modulated image features. With four standard attention heads, each has 64 features. Every image patch can read every image patch, including itself.

| One attention head calculation, shown for all heads | Shape |
|---|---|
| Q, K, V after projection and head split, each | [B, 4, 256, 64] |
| Q × Kᵀ divided by √64 | [B, 4, 256, 256] |
| Softmax across keys, then weighted sum of V | [B, 4, 256, 64] |
| Merge heads, then output projection | [B, 256, 256] |

The score shape describes the mathematical operation. An optimized attention kernel can compute the result without storing the entire score tensor. Image features change after every DDPM update, so the model computes fresh image Q, K, and V on each call.

**The MLP mixes features within each patch.** Its path is Linear(256 → 1024), GELU, then Linear(1024 → 256). Its weights are shared across patches. Both residual additions preserve shape, so the eighth block still returns [B, 256, 256].

**Zero initialization controls the starting behavior.** The final linear projection that generates each block's modulation vectors starts at zero. Consequently each new block initially passes its input through exactly. The final noise projection is also zero-initialized, so the whole model initially predicts zero noise. The output head learns first; gradients can then reach the earlier stack. [Reference block](https://github.com/facebookresearch/DiT/blob/main/models.py#L87-L107) · [Initialization](https://github.com/facebookresearch/DiT/blob/main/models.py#L161-L191)

## 4. Patch predictions become a noise image

The final head uses c to predict a shift and scale for one last LayerNorm. A learned linear projection then predicts 48 signed numbers per patch. These are noise estimates for 16 RGB pixel locations.

```text
[B, 256 tokens, 256 features]
  time-modulated LayerNorm → Linear(256 → 48)
[B, 256 tokens, 48 predictions]
  reshape into [batch, grid_row, grid_col, patch_row, patch_col, channel]
[B, 16, 16, 4, 4, 3]
  permute into [batch, channel, grid_row, patch_row, grid_col, patch_col]
[B, 3, 16, 4, 16, 4]
  merge grid and patch axes
[B, 3, 64, 64]      predicted noise ε̂
```

Unpatchifying is a fixed rearrangement. The predicted noise stays unbounded because its training target is Gaussian. Clamping is appropriate when converting the final sampled image for display. [Reference output head and unpatchify](https://github.com/facebookresearch/DiT/blob/main/models.py#L192-L221)

## 5. Training versus generation

**Training uses one sampled step per image.** The clean training face x₀ supplies supervision. Draw a timestep t and Gaussian ε, and form the noisy example directly:

```text
α_t = 1 − β_t
ᾱ_t = product of α values through step t

x_t = √ᾱ_t × x₀ + √(1 − ᾱ_t) × ε
ε̂   = DiT(x_t, t)
loss = mean((ε̂ − ε)²)
```

After the optimizer updates the model, update the EMA weights used for sample generation. The initial expected MSE is approximately 1 because a zero-initialized model predicts zero against unit-variance noise. [Local DDPM training step](../ddpm/ddpm.py#L278) · [Local EMA](../ddpm/ema.py)

**Generation repeatedly estimates noise and updates pixels.** The local DDPM schedule has 1,000 β values increasing linearly from 0.0001 to 0.02. Its current sampler loops from index 999 down through 1, giving **999 model calls**, each traversing all eight blocks. Training samples indices 0 through 999. These exact endpoints describe the current sibling implementation.

```text
ε̂ = DiT(x_t, t)
mean = (x_t − β_t × ε̂ / √(1 − ᾱ_t)) / √α_t
x_next = mean + √β_t × z
```

The sampler draws fresh Gaussian z on intermediate steps and uses zero on the last step. It then clamps to [−1, 1], maps to [0, 1], and converts to 8-bit RGB. The trained model supplies the noise estimate; the sampler owns the update and its randomness. [Reference sampler for this project](../ddpm/ddpm.py#L56)

## Where the design comes from

| Source | Piece used in this design |
|---|---|
| Local ViT | Strided-convolution patch projection, pre-norm residual structure, GELU MLP |
| Local image2text | Batched multi-head attention over the complete image patch sequence |
| Meta DiT | Fixed 2D positions, timestep MLP, adaLN-Zero blocks, modulated spatial output head |
| Local DDPM | Pixel-space noise target, fixed variance, reverse update, EMA sampling |

Meta's 256-pixel reference model runs diffusion on a 32×32 four-channel VAE latent. Its 2×2 latent patches give 256 tokens. Our 64×64 RGB design reaches the same 256-token count with 4×4 pixel patches. Meta's default also predicts variance and uses class conditioning. Here three output channels and a timestep-only condition fit the local DDPM interface directly. [Meta model](https://github.com/facebookresearch/DiT/blob/main/models.py) · [Local ViT](../../vit/src/vit.py) · [Local captioner](../../image2text/image2text/image_captioner.py)
