"""DeepEncoder vision stack for Baidu Unlimited-SVG (SAM-ViT-B + CLIP-L-14 + MlpProjector).

Pure PyTorch + comfy.ops implementation with zero extra dependencies:
  - SAM-ViT-B (12 blocks, window=14, global attention at layers 2/5/8/11 with decomposed 2D
    relative positional bias, neck + two stride-2 3x3 conv downsamplers -> 32x32x1024 for 2048px)
  - CLIP-L-14 (24 blocks, 16 heads, quick_gelu, consumes SAM feature map directly as patch tokens)
  - Linear projector (2048 -> 1280) fusing [CLIP_patch_tokens, SAM_tokens]

Memory optimization:
  At 2048x2048 input resolution, SAM's 4 global attention layers attend over 128x128 = 16,384 tokens.
  Materializing the full (B, 12, 16384, 16384) relative position bias would allocate ~6.4 GB in bf16.
  We chunk SDPA over query blocks of 1024 tokens, keeping peak bias memory under ~400 MB with
  mathematically identical output.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops


def _cast_param(param: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return comfy.ops.cast_to_input(param, x, copy=False)


# ---------------------------------------------------------------------------
# SAM-ViT-B (with 16x -> 64x downsampling neck + net_2 + net_3)
# ---------------------------------------------------------------------------


def get_abs_pos_sam(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    dtype = abs_pos.dtype
    src_size = abs_pos.size(1)
    if src_size != tgt_size:
        old_pos_embed = abs_pos.permute(0, 3, 1, 2).to(torch.float32)
        new_pos_embed = F.interpolate(
            old_pos_embed,
            size=(tgt_size, tgt_size),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        ).to(dtype)
        return new_pos_embed.permute(0, 2, 3, 1)
    return abs_pos


def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: Tuple[int, int],
    hw: Tuple[int, int],
) -> torch.Tensor:
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        dtype = rel_pos.dtype
        rel_pos_resized = F.interpolate(
            rel_pos.to(torch.float32).reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        ).to(dtype)
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: Tuple[int, int],
    k_size: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh).reshape(B, q_h * q_w, k_h, 1)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw).reshape(B, q_h * q_w, 1, k_w)
    return rel_h, rel_w


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(num_channels, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        w = _cast_param(self.weight, x)
        b = _cast_param(self.bias, x)
        return w[:, None, None] * x + b[:, None, None]


class SAMMLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.lin1 = ops.Linear(embedding_dim, mlp_dim, bias=True, device=device, dtype=dtype)
        self.lin2 = ops.Linear(mlp_dim, embedding_dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.gelu(self.lin1(x)))


class SAMAttention(nn.Module):
    """SAM multi-head attention with decomposed 2D relative positional bias and query-chunked global SDPA."""

    GLOBAL_Q_CHUNK = 1024

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = True,
        use_rel_pos: bool = True,
        input_size: Optional[Tuple[int, int]] = None,
        device=None,
        dtype=None,
        ops=comfy.ops.manual_cast,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = ops.Linear(dim, dim * 3, bias=qkv_bias, device=device, dtype=dtype)
        self.proj = ops.Linear(dim, dim, bias=True, device=device, dtype=dtype)
        self.use_rel_pos = use_rel_pos
        if use_rel_pos:
            assert input_size is not None
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim, device=device, dtype=dtype))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        N = H * W
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, num_heads, N, head_dim)

        if self.use_rel_pos:
            rel_h, rel_w = add_decomposed_rel_pos(
                q.reshape(B * self.num_heads, N, -1),
                _cast_param(self.rel_pos_h, q),
                _cast_param(self.rel_pos_w, q),
                (H, W),
                (H, W),
            )
            rel_h = rel_h.view(B, self.num_heads, N, H, 1)
            rel_w = rel_w.view(B, self.num_heads, N, 1, W)

            if N > self.GLOBAL_Q_CHUNK * 2:
                out = torch.empty_like(q)
                step = self.GLOBAL_Q_CHUNK
                for start in range(0, N, step):
                    end = min(start + step, N)
                    bias = (rel_h[:, :, start:end] + rel_w[:, :, start:end]).reshape(
                        B, self.num_heads, end - start, N
                    )
                    out[:, :, start:end] = F.scaled_dot_product_attention(
                        q[:, :, start:end], k, v, attn_mask=bias
                    )
                x = out
            else:
                attn_bias = (rel_h + rel_w).reshape(B, self.num_heads, N, N)
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        else:
            x = F.scaled_dot_product_attention(q, k, v)

        x = x.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)


class SAMBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        use_rel_pos: bool = True,
        window_size: int = 0,
        input_size: Optional[Tuple[int, int]] = None,
        device=None,
        dtype=None,
        ops=comfy.ops.manual_cast,
    ):
        super().__init__()
        self.norm1 = ops.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
        self.attn = SAMAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            input_size=input_size if window_size == 0 else (window_size, window_size),
            device=device,
            dtype=dtype,
            ops=ops,
        )
        self.norm2 = ops.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
        self.mlp = SAMMLPBlock(dim, int(dim * mlp_ratio), device=device, dtype=dtype, ops=ops)
        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class SAMPatchEmbed(nn.Module):
    def __init__(
        self,
        kernel_size: Tuple[int, int] = (16, 16),
        stride: Tuple[int, int] = (16, 16),
        in_chans: int = 3,
        embed_dim: int = 768,
        device=None,
        dtype=None,
        ops=comfy.ops.manual_cast,
    ):
        super().__init__()
        self.proj = ops.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class ImageEncoderViT(nn.Module):
    """SAM-ViT-B encoder with neck + net_2 + net_3 downsamplers (total spatial stride = 64)."""

    def __init__(
        self,
        img_size: int = 1024,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        out_chans: int = 256,
        window_size: int = 14,
        global_attn_indexes: Tuple[int, ...] = (2, 5, 8, 11),
        device=None,
        dtype=None,
        ops=comfy.ops.manual_cast,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_embed = SAMPatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
            device=device,
            dtype=dtype,
            ops=ops,
        )
        grid = img_size // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, grid, grid, embed_dim, device=device, dtype=dtype))

        self.blocks = nn.ModuleList(
            [
                SAMBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    use_rel_pos=True,
                    window_size=window_size if i not in global_attn_indexes else 0,
                    input_size=(grid, grid),
                    device=device,
                    dtype=dtype,
                    ops=ops,
                )
                for i in range(depth)
            ]
        )

        self.neck = nn.Sequential(
            ops.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(out_chans, eps=1e-6, device=device, dtype=dtype),
            ops.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(out_chans, eps=1e-6, device=device, dtype=dtype),
        )
        self.net_2 = ops.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False, device=device, dtype=dtype)
        self.net_3 = ops.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x + get_abs_pos_sam(_cast_param(self.pos_embed, x), x.size(1))
        for blk in self.blocks:
            x = blk(x)
        x = self.neck(x.permute(0, 3, 1, 2))
        x = self.net_2(x)
        x = self.net_3(x)
        return x


# ---------------------------------------------------------------------------
# CLIP-L-14 (DeepEncoder high-level vision transformer)
# ---------------------------------------------------------------------------


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


def get_abs_pos_clip(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    dim = abs_pos.size(-1)
    abs_pos_new = abs_pos.squeeze(0)
    cls_token, old_pos_embed = abs_pos_new[:1], abs_pos_new[1:]
    src_grid = int(math.sqrt(abs_pos_new.shape[0] - 1))
    tgt_grid = int(math.sqrt(tgt_size))
    dtype = abs_pos.dtype

    if src_grid != tgt_grid:
        old_pos_embed = old_pos_embed.view(1, src_grid, src_grid, dim).permute(0, 3, 1, 2).contiguous().to(torch.float32)
        new_pos_embed = F.interpolate(
            old_pos_embed,
            size=(tgt_grid, tgt_grid),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        ).to(dtype)
        new_pos_embed = new_pos_embed.permute(0, 2, 3, 1).reshape(tgt_grid * tgt_grid, dim)
        return torch.cat([cls_token, new_pos_embed], dim=0).view(1, tgt_grid * tgt_grid + 1, dim)
    return abs_pos


class CLIPVisionEmbeddings(nn.Module):
    def __init__(self, hidden_size: int = 1024, image_size: int = 224, patch_size: int = 14, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.embed_dim = hidden_size
        self.num_positions = (image_size // patch_size) ** 2 + 1
        self.class_embedding = nn.Parameter(torch.zeros(hidden_size, device=device, dtype=dtype))
        self.position_embedding = ops.Embedding(self.num_positions, hidden_size, device=device, dtype=dtype)

    def forward(self, patch_embeds: torch.Tensor) -> torch.Tensor:
        batch_size = patch_embeds.shape[0]
        tokens = patch_embeds.flatten(2).transpose(1, 2)
        cls = _cast_param(self.class_embedding, tokens).expand(batch_size, 1, -1)
        embeddings = torch.cat([cls, tokens], dim=1)
        pos_ids = torch.arange(self.num_positions, device=tokens.device).unsqueeze(0)
        pos = self.position_embedding(pos_ids, out_dtype=tokens.dtype)
        return embeddings + get_abs_pos_clip(pos, embeddings.size(1))


class CLIPAttention(nn.Module):
    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = ops.Linear(hidden_size, hidden_size * 3, bias=True, device=device, dtype=dtype)
        self.out_proj = ops.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
        out = out.permute(0, 2, 1, 3).reshape(bsz, seqlen, -1)
        return self.out_proj(out)


class CLIPFeedForward(nn.Module):
    def __init__(self, dim: int = 1024, hidden_dim: int = 4096, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.fc1 = ops.Linear(dim, hidden_dim, bias=True, device=device, dtype=dtype)
        self.fc2 = ops.Linear(hidden_dim, dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(quick_gelu(self.fc1(x)))


class CLIPTransformerBlock(nn.Module):
    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, ffn_hidden_size: int = 4096, eps: float = 1e-5, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.self_attn = CLIPAttention(hidden_size, num_heads, device=device, dtype=dtype, ops=ops)
        self.mlp = CLIPFeedForward(hidden_size, ffn_hidden_size, device=device, dtype=dtype, ops=ops)
        self.layer_norm1 = ops.LayerNorm(hidden_size, eps=eps, device=device, dtype=dtype)
        self.layer_norm2 = ops.LayerNorm(hidden_size, eps=eps, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class CLIPTransformer(nn.Module):
    def __init__(self, num_layers: int = 24, hidden_size: int = 1024, num_heads: int = 16, ffn_hidden_size: int = 4096, eps: float = 1e-5, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                CLIPTransformerBlock(hidden_size, num_heads, ffn_hidden_size, eps=eps, device=device, dtype=dtype, ops=ops)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class VitModel(nn.Module):
    """CLIP-L-14 transformer consuming SAM-ViT-B's 32x32x1024 feature map."""

    def __init__(self, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.embeddings = CLIPVisionEmbeddings(hidden_size=1024, image_size=224, patch_size=14, device=device, dtype=dtype, ops=ops)
        self.transformer = CLIPTransformer(num_layers=24, hidden_size=1024, num_heads=16, ffn_hidden_size=4096, eps=1e-5, device=device, dtype=dtype, ops=ops)
        # Note: exact checkpoint key spelling ("pre_layrnorm")
        self.pre_layrnorm = ops.LayerNorm(1024, eps=1e-5, device=device, dtype=dtype)

    def forward(self, patch_embeds: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(patch_embeds)
        x = self.pre_layrnorm(x)
        return self.transformer(x)


class MlpProjector(nn.Module):
    def __init__(self, input_dim: int = 2048, n_embed: int = 1280, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.layers = ops.Linear(input_dim, n_embed, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
