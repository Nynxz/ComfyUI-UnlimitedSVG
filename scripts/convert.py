"""Convert a raw Baidu Unlimited-SVG safetensors checkpoint into a compact ComfyUI-native file.

Standalone script (requires only `torch` and `safetensors`, no ComfyUI import needed).

What this does:
  1. Drops the unused `model.vision_model.embeddings.patch_embedding.weight` tensor
     (CLIP consumes SAM-ViT-B's feature map directly during inference).
  2. Stacks the 64 per-expert weights per MoE layer (`mlp.experts.{0..63}.{gate,up,down}_proj.weight`)
     into ComfyUI `MoEExperts` 3D banks (`gate_up_proj.weight` [64, 1792, 1280] and `down_proj.weight`
     [64, 1280, 896]), cutting the tensor count from 2,710 to 621 for faster loading.
  3. Optionally casts floating weights to `bf16` (native) or `fp32` and embeds clean safetensors metadata.

Note: Raw HuggingFace `model-00001-of-000001.safetensors` also loads directly in ComfyUI-UnlimitedSVG
without conversion; this script is purely optional for faster load times.

Usage:
    python scripts/convert.py \
        --input model-00001-of-000001.safetensors \
        --output ComfyUI/models/unlimited_svg/unlimited_svg_bf16.safetensors
"""

from __future__ import annotations

import argparse
import os
import re

import torch
from safetensors.torch import load_file, save_file

EXPERT_KEY_RE = re.compile(r"^((?:.*\.)?mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def stack_experts(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    banks: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for key in list(sd.keys()):
        m = EXPERT_KEY_RE.match(key)
        if m:
            banks.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[m.group(3)] = sd.pop(key)
    for prefix, experts in banks.items():
        order = sorted(experts)
        sd[f"{prefix}.gate_up_proj.weight"] = torch.stack(
            [torch.cat([experts[i]["gate_proj"], experts[i]["up_proj"]], dim=0) for i in order], dim=0
        )
        sd[f"{prefix}.down_proj.weight"] = torch.stack([experts[i]["down_proj"] for i in order], dim=0)
    return sd


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert raw Baidu Unlimited-SVG safetensors to stacked ComfyUI format.")
    ap.add_argument("--input", required=True, help="Path to raw HF model-00001-of-000001.safetensors")
    ap.add_argument("--output", required=True, help="Destination .safetensors path")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "keep"], help="Target weight dtype (default: bf16)")
    args = ap.parse_args()

    print(f"Loading {args.input}...")
    sd = load_file(args.input, device="cpu")
    if "model.sam_model.patch_embed.proj.weight" not in sd or "model.view_seperator" not in sd:
        raise ValueError("Input file does not appear to be a Baidu Unlimited-SVG checkpoint.")

    raw_count = len(sd)
    sd.pop("model.vision_model.embeddings.patch_embedding.weight", None)
    sd = stack_experts(sd)

    if args.dtype != "keep":
        target = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        sd = {k: (v.to(target).contiguous() if v.is_floating_point() else v.contiguous()) for k, v in sd.items()}
    else:
        sd = {k: v.contiguous() for k, v in sd.items()}

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_file(
        sd,
        args.output,
        metadata={
            "format": "pt",
            "model": "baidu/Unlimited-SVG",
            "layout": "comfyui_moe_banks",
        },
    )
    size_gb = os.path.getsize(args.output) / (1024**3)
    print(f"Saved {args.output} ({size_gb:.2f} GB, {raw_count} -> {len(sd)} tensors, dtype={args.dtype})")


if __name__ == "__main__":
    main()
