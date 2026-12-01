"""Unlimited-SVG full multimodal model, image preprocessing, and SVG post-processing."""

from __future__ import annotations

import math
import re
from typing import Optional
from xml.etree import ElementTree

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

import comfy.ops

from .encoder import ImageEncoderViT, MlpProjector, VitModel
from .llm import DeepseekV2DecoderLayer, KVCache, RMSNorm, RoPECache, UnlimitedSVGLLMConfig, stack_experts

IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_ID = 128815
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
DEFAULT_PROMPT = "<image> SVG:"
PAD_GRAY = (127, 127, 127)


def is_unlimited_svg_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    """Detect a Baidu Unlimited-SVG checkpoint (raw HF or stacked/quantized converted)."""
    return (
        "model.sam_model.patch_embed.proj.weight" in sd
        and "model.projector.layers.weight" in sd
        and "model.view_seperator" in sd
        and "lm_head.weight" in sd
    )


def prepare_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert raw HF state_dict into our ComfyUI-native layout (idempotent on converted files)."""
    out = dict(sd)
    # Unused during inference: CLIP consumes SAM-ViT-B's feature map directly.
    out.pop("model.vision_model.embeddings.patch_embedding.weight", None)
    # Embedded tokenizer bytes are consumed by UnlimitedSVGTokenizer, not nn.Module weights.
    out.pop("unlimited_svg_tokenizer_json", None)
    return stack_experts(out)


def preprocess_comfy_image(
    image: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    image_size: int = 2048,
    alpha_bg: tuple[int, int, int] = (255, 255, 255),
) -> torch.Tensor:
    """Match baidu/Unlimited-SVG infer_hf.py preprocessing bit-for-bit.

    Args:
        image: Single ComfyUI image tensor (H, W, C) in [0, 1], C = 3 or 4.
        mask: Optional ComfyUI MASK tensor (H, W) in [0, 1] where 1.0 = transparent / masked out.
        image_size: Square canvas size (2048 = native Unlimited-SVG resolution).
        alpha_bg: RGB background color to composite transparent pixels onto (white by default).

    Returns:
        Normalized float32 tensor (1, 3, image_size, image_size) in [-1, 1].
    """
    img = image.detach().float().cpu().clamp(0.0, 1.0)
    rgb = img[..., :3]

    # Composite alpha channel (if RGBA) and/or ComfyUI MASK (where mask=1 means transparent) onto alpha_bg.
    bg = torch.tensor(alpha_bg, dtype=torch.float32).view(1, 1, 3) / 255.0
    if img.shape[-1] == 4:
        alpha = img[..., 3:4]
        rgb = rgb * alpha + bg * (1.0 - alpha)
    if mask is not None:
        m = mask.detach().float().cpu().clamp(0.0, 1.0)
        if m.ndim == 3:
            m = m[0]
        if m.shape[:2] != rgb.shape[:2]:
            m = torch.nn.functional.interpolate(
                m[None, None], size=rgb.shape[:2], mode="bilinear", align_corners=False
            )[0, 0]
        keep = (1.0 - m).unsqueeze(-1)
        rgb = rgb * keep + bg * (1.0 - keep)

    arr = (rgb.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    padded = ImageOps.pad(pil, (image_size, image_size), method=Image.Resampling.BICUBIC, color=PAD_GRAY)

    # BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)): ToTensor() then (x - 0.5) / 0.5
    tensor = torch.from_numpy(np.asarray(padded, dtype=np.float32)).permute(2, 0, 1) / 255.0
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0)


def num_image_tokens_for_size(image_size: int) -> int:
    """Number of visual tokens inserted for a square global view of side `image_size`."""
    grid = math.ceil((image_size // 16) / 4)
    return (grid + 1) * grid + 1


class UnlimitedSVGBackbone(nn.Module):
    """Matches checkpoint `model.*` prefix: DeepEncoder + DeepSeek-V2 MHA/MoE transformer."""

    def __init__(self, config: UnlimitedSVGLLMConfig, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.config = config
        expert_ops = ops if hasattr(ops, "MoEExperts") else comfy.ops.mixed_precision_ops({}, dtype)

        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                DeepseekV2DecoderLayer(config, i, device=device, dtype=dtype, ops=ops, expert_ops=expert_ops)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)

        self.sam_model = ImageEncoderViT(device=device, dtype=dtype, ops=ops)
        self.vision_model = VitModel(device=device, dtype=dtype, ops=ops)
        self.projector = MlpProjector(input_dim=2048, n_embed=config.hidden_size, device=device, dtype=dtype, ops=ops)
        self.image_newline = nn.Parameter(torch.zeros(config.hidden_size, device=device, dtype=dtype))
        self.view_seperator = nn.Parameter(torch.zeros(config.hidden_size, device=device, dtype=dtype))

    @torch.inference_mode()
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode (1, 3, H, W) tensor in [-1, 1] -> ((g + 1) * g + 1, 1280) visual embeddings."""
        sam_feat = self.sam_model(pixel_values)  # (1, 1024, g, g)
        clip_feat = self.vision_model(sam_feat)  # (1, 1 + g*g, 1024)
        fused = torch.cat((clip_feat[:, 1:], sam_feat.flatten(2).permute(0, 2, 1)), dim=-1)  # (1, g*g, 2048)
        proj = self.projector(fused)  # (1, g*g, 1280)

        _, hw, dim = proj.shape
        g = int(round(hw**0.5))
        grid = proj.view(g, g, dim)
        newline = comfy.ops.cast_to_input(self.image_newline, grid, copy=False)[None, None, :].expand(g, 1, dim)
        sep = comfy.ops.cast_to_input(self.view_seperator, grid, copy=False)[None, :]
        grid_nl = torch.cat((grid, newline), dim=1).reshape(-1, dim)
        return torch.cat((grid_nl, sep), dim=0)

    def init_state(self, max_capacity: int, device: torch.device, dtype: torch.dtype) -> dict:
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        return {
            "pos": 0,
            "rope": RoPECache(head_dim, self.config.rope_theta, device=device, dtype=dtype, initial_len=min(max_capacity, 4096)),
            "layers": [KVCache(max_capacity) for _ in self.layers],
        }

    def forward_embeds(self, embeds: torch.Tensor, state: dict) -> torch.Tensor:
        t = embeds.shape[1]
        cos, sin = state["rope"].get(state["pos"], t)
        x = embeds
        for layer, cache in zip(self.layers, state["layers"]):
            x = layer(x, cos, sin, cache)
        state["pos"] += t
        return self.norm(x)


class UnlimitedSVGForCausalLM(nn.Module):
    """Top-level Unlimited-SVG module matching checkpoint keys (`model.*` and `lm_head.*`)."""

    def __init__(self, config: Optional[UnlimitedSVGLLMConfig] = None, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.config = config or UnlimitedSVGLLMConfig()
        self.model = UnlimitedSVGBackbone(self.config, device=device, dtype=dtype, ops=ops)
        self.lm_head = ops.Linear(self.config.hidden_size, self.config.vocab_size, bias=False, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# SVG extraction & optional auto-repair
# ---------------------------------------------------------------------------

_SVG_COMPLETE_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
_SVG_START_RE = re.compile(r"<svg\b.*", re.DOTALL | re.IGNORECASE)
_TAG_TOKEN_RE = re.compile(r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|</?([A-Za-z_][\w:.-]*)(?:\s[^<>]*?)?/?>", re.DOTALL)


def repair_truncated_svg(fragment: str) -> Optional[str]:
    """Best-effort closure of a truncated `<svg ...>` stream so it parses as valid XML."""
    m = _SVG_START_RE.search(fragment)
    if m is None:
        return None
    text = m.group(0)
    # Trim any partial/unclosed trailing tag (`<path d="M 10 ...`)
    last_lt = text.rfind("<")
    last_gt = text.rfind(">")
    if last_lt > last_gt:
        text = text[:last_lt]
    if not text.strip():
        return None

    stack: list[str] = []
    for tok in _TAG_TOKEN_RE.finditer(text):
        raw = tok.group(0)
        name = tok.group(1)
        if name is None or raw.endswith("/>"):
            continue
        if raw.startswith("</"):
            if stack and stack[-1] == name:
                stack.pop()
            elif name in stack:
                while stack and stack[-1] != name:
                    stack.pop()
                if stack:
                    stack.pop()
        else:
            stack.append(name)

    closing = "".join(f"</{tag}>" for tag in reversed(stack))
    candidate = text + closing
    try:
        ElementTree.fromstring(candidate)
        return candidate
    except ElementTree.ParseError:
        return None


def extract_svg(raw_text: str, auto_close: bool = True) -> tuple[str, bool]:
    """Extract and validate `<svg>...</svg>` from raw model output.

    Returns:
        (svg_xml, is_complete): `is_complete` is True if a complete valid `</svg>` was present.
    """
    m = _SVG_COMPLETE_RE.search(raw_text)
    if m is not None:
        svg = m.group(0)
        try:
            ElementTree.fromstring(svg)
            return svg, True
        except ElementTree.ParseError:
            pass

    if auto_close:
        repaired = repair_truncated_svg(raw_text)
        if repaired is not None:
            return repaired, False

    raise RuntimeError(
        "Unlimited-SVG did not produce a valid <svg>...</svg> document. "
        "Try increasing max_tokens or adjusting temperature (e.g. 0.5-0.8 for photos)."
    )


_VIEWBOX_RE = re.compile(r'viewBox="([^"]+)"')
_WIDTH_RE = re.compile(r'\bwidth="[^"]+"')
_HEIGHT_RE = re.compile(r'\bheight="[^"]+"')


def crop_svg_viewbox(svg_xml: str, orig_width: int, orig_height: int) -> str:
    """Crop the root `<svg>` viewBox/width/height to the original image's aspect ratio.

    Unlimited-SVG pads non-square images onto a square canvas before vectorization and outputs
    a square `viewBox="0 0 V V"`. Updating the root `viewBox`, `width`, and `height` removes
    the empty letterbox margins cleanly without modifying any vector paths.
    """
    if orig_width <= 0 or orig_height <= 0 or orig_width == orig_height:
        return svg_xml
    open_end = svg_xml.find(">")
    if open_end == -1:
        return svg_xml
    tag = svg_xml[: open_end + 1]
    vb_match = _VIEWBOX_RE.search(tag)
    if vb_match is None:
        return svg_xml
    parts = vb_match.group(1).replace(",", " ").split()
    if len(parts) != 4:
        return svg_xml
    try:
        vx, vy, vw, vh = (float(p) for p in parts)
    except ValueError:
        return svg_xml
    if vw <= 0 or vh <= 0 or abs(vw - vh) > 1e-3:
        return svg_xml

    if orig_width > orig_height:
        new_w = vw
        new_h = vh * (orig_height / float(orig_width))
        new_x = vx
        new_y = vy + (vh - new_h) * 0.5
    else:
        new_h = vh
        new_w = vw * (orig_width / float(orig_height))
        new_y = vy
        new_x = vx + (vw - new_w) * 0.5

    fmt = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
    new_tag = _VIEWBOX_RE.sub(f'viewBox="{fmt(new_x)} {fmt(new_y)} {fmt(new_w)} {fmt(new_h)}"', tag, count=1)
    new_tag = _WIDTH_RE.sub(f'width="{fmt(new_w)}"', new_tag, count=1)
    new_tag = _HEIGHT_RE.sub(f'height="{fmt(new_h)}"', new_tag, count=1)
    return new_tag + svg_xml[open_end + 1 :]
