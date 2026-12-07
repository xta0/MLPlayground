import torch
import torch.nn as nn
import math

class PatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_size = config["image_size"]
        self.patch_size = config["patch_size"]
        self.num_channels = config["in_channels"]
        self.hidden_size = config["hidden_size"]
        self.num_patches = (self.image_size // self.patch_size) ** 2

        # output_size = (image_size - patch_size) / stride + 1
        self.conv2d = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, x):
        x = self.conv2d(x)  # (1, 3, 64, 64) -> (1, 256, 16, 16) 
        x = x.flatten(2)  # flatten spatial dimensions: (1, 256, 16, 16) -> (1, 256, 256)
        x = x.transpose(1, 2)  # (1, 256, 256) -> (1, 256, 256)
        return x

class PositionalEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_patches = (config["image_size"] // config["patch_size"]) ** 2
        self.hidden_size = config["hidden_size"]
        self.position_embeddings = nn.Parameter(torch.zeros(1, self.num_patches, self.hidden_size))

    def forward(self, x):
        return x + self.position_embeddings

class SinusoidalPosEmb(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config["hidden_size"]

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiTBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.num_attention_heads = config["num_heads"]
        self.attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=self.num_attention_heads,
            dropout=0.0,
            batch_first=True
        )
        d = self.hidden_size
        mlp_dim = 4 * d
        self.mlp = nn.Sequential(
            nn.Linear(d, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, d)
        )
        # The original DiT paper uses adaLN-zero technique for conditioning with timestep embeddings
        d = self.hidden_size
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, c):
        # x -> [B, patches, D]
        # c -> [B, D]
        params = self.modulation(c).unsqueeze(1)  # [B, 1, 6 * D]
        shift_a, scale_a,gate_a, shift_m, scale_m, gate_m = params.chunk(6, dim=-1)

        # Multi-head self-attention block
        h = self.norm1(x) * (scale_a + 1) + shift_a
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out * gate_a

        # MLP block
        h = self.norm2(x) * (scale_m + 1) + shift_m
        mlp_out = self.mlp(h)
        x = x + gate_m * mlp_out
        return x

class DiT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.patch_size = config["patch_size"]
        self.channel = config["in_channels"]
        self.patch_embeddings = PatchEmbeddings(config)
        self.pos_embed = PositionalEmbedding(config)

        d = self.hidden_size

        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(config),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d)
        )
        depth = config["depth"]
        self.blocks = nn.ModuleList([DiTBlock(config) for _ in range(depth)])
        
        p = self.patch_size
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.output_proj = nn.Linear(d, p * p * self.channel)
        for layer in (self.final_modulation[-1], self.output_proj):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, c):
        x = self.pos_embed(self.patch_embeddings(x))
        c = self.time_emb(c)
        for dit_block in self.blocks:
            x = dit_block(x, c)
        shift, scale = self.final_modulation(c).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (scale + 1) + shift 
        x = self.output_proj(x) # [1, 256, 256] -> [1, 256, 4 * 4 * 3 = 48]
        x = self.unpatchify(x) # [1, 256, 48] -> [ 1, 3, 64, 64]
        return x

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.channel
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs
