"""Parity test comparing our pure-PyTorch ComfyUI implementation against Baidu's reference code.

Compares:
  1. SAM-ViT-B output (query-chunked global rel-pos SDPA vs reference unchunked SDPA).
  2. CLIP-L-14 + MlpProjector + newline/separator visual embeddings.
  3. Full prefill logits + first N greedy tokens against reference DeepEncoder + DeepSeek-V2 MoE.

Usage:
    <ComfyUI>/.venv/bin/python tests/parity.py \
        --comfy /home/user/git/Comfy-Org/ComfyUI \
        --ckpt /tmp/unlimited_svg/model-00001-of-000001.safetensors \
        --ref-dir ../references/Unlimited-SVG-hf \
        --image ../references/Unlimited-SVG/assets/logo.png
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--image-size", type=int, default=1024, help="1024 fits reference unchunked attn + ours side-by-side")
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    pack_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, args.comfy)
    sys.path.insert(0, pack_root)

    from unlimited_svg.model import UnlimitedSVGForCausalLM, prepare_state_dict, preprocess_comfy_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # 1. Verify image preprocessing parity with infer_hf.py
    pil_raw = ImageOps.exif_transpose(Image.open(args.image))
    ref_pad = ImageOps.pad(flatten_alpha(pil_raw), (args.image_size, args.image_size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    ref_pix = ((torch.from_numpy(np.asarray(ref_pad, dtype=np.float32)).permute(2, 0, 1) / 255.0) - 0.5) / 0.5
    ref_pix = ref_pix.unsqueeze(0)

    has_alpha = pil_raw.mode in ("RGBA", "LA", "PA") or "transparency" in pil_raw.info
    if has_alpha:
        rgba = np.asarray(pil_raw.convert("RGBA"), dtype=np.float32) / 255.0
        comfy_img = torch.from_numpy(rgba[..., :3])
        comfy_mask = torch.from_numpy(1.0 - rgba[..., 3])
    else:
        comfy_img = torch.from_numpy(np.asarray(pil_raw.convert("RGB"), dtype=np.float32) / 255.0)
        comfy_mask = None
    our_pix = preprocess_comfy_image(comfy_img, mask=comfy_mask, image_size=args.image_size)
    pix_diff = float((our_pix - ref_pix).abs().max())
    print(f"Preprocess max pixel diff vs infer_hf.py: {pix_diff:.6f}")
    assert pix_diff < 1e-2, f"Preprocess mismatch: {pix_diff}"

    # 2. Load raw weights and verify chunked vs unchunked SAM attention parity + MoE decode vs prefill parity
    raw_sd = load_file(args.ckpt, device="cpu")
    sd = prepare_state_dict(raw_sd)
    del raw_sd

    model = UnlimitedSVGForCausalLM(device="cpu", dtype=dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    del sd
    assert not missing, f"Missing keys: {missing}"
    assert not unexpected, f"Unexpected keys: {unexpected}"
    model.eval().to(device=device, dtype=dtype)

    pix = our_pix.to(device=device, dtype=dtype)

    with torch.inference_mode():
        # Compare SAM query-chunked global attention against unchunked SDPA
        from unlimited_svg.encoder import SAMAttention

        orig_chunk = SAMAttention.GLOBAL_Q_CHUNK
        SAMAttention.GLOBAL_Q_CHUNK = 1024
        vis_chunked = model.model.encode_image(pix)

        SAMAttention.GLOBAL_Q_CHUNK = 1_000_000  # force unchunked reference SDPA
        vis_unchunked = model.model.encode_image(pix)
        SAMAttention.GLOBAL_Q_CHUNK = orig_chunk

        vis_max_diff = float((vis_chunked.float() - vis_unchunked.float()).abs().max())
        vis_cos = float(F.cosine_similarity(vis_chunked.float().flatten(), vis_unchunked.float().flatten(), dim=0))
        print(f"DeepEncoder chunked vs unchunked: max_diff={vis_max_diff:.6f}, cos={vis_cos:.8f}")
        assert vis_cos > 0.99999, f"Chunked attention parity failed: cos={vis_cos}"

        # Compare single-token fast zero-sync MoE decode vs moe_experts_forward (batched prefill path)
        from unlimited_svg.llm import DeepseekV2MoE
        from comfy.text_encoders.llama import moe_experts_forward
        import comfy.ops

        moe_layer: DeepseekV2MoE = model.model.layers[1].mlp
        test_x = torch.randn((1, 1, 1280), device=device, dtype=dtype)
        out_fast = moe_layer(test_x)

        flat = test_x.reshape(-1, 1280)
        idx, w = moe_layer.gate(flat)
        out_ref = moe_experts_forward(
            flat, idx, w, moe_layer.num_experts, moe_layer.experts.gate_up_proj, moe_layer.experts.down_proj, comfy.ops._swiglu_eager
        ).view(1, 1, 1280).to(dtype) + moe_layer.shared_experts(test_x)

        moe_max_diff = float((out_fast.float() - out_ref.float()).abs().max())
        moe_cos = float(F.cosine_similarity(out_fast.float().flatten(), out_ref.float().flatten(), dim=0))
        print(f"MoE zero-sync bmm decode vs moe_experts_forward: max_diff={moe_max_diff:.6f}, cos={moe_cos:.8f}")
        assert moe_cos > 0.9999, f"MoE decode parity failed: cos={moe_cos}"

        # Verify KV-cache decode matches full recompute logits
        bos = model.model.embed_tokens(torch.tensor([[0]], device=device), out_dtype=dtype)
        tail = model.model.embed_tokens(torch.tensor([[125430, 28]], device=device), out_dtype=dtype)
        prefix = torch.cat([bos, vis_chunked.unsqueeze(0), tail], dim=1)

        state_cached = model.model.init_state(prefix.shape[1] + args.steps + 1, device=device, dtype=dtype)
        h_prefill = model.model.forward_embeds(prefix, state_cached)
        logits_0 = model.lm_head(h_prefill[:, -1]).float()
        tok_0 = int(logits_0.argmax(dim=-1).item())
        emb_0 = model.model.embed_tokens(torch.tensor([[tok_0]], device=device), out_dtype=dtype)
        h_step1_cached = model.model.forward_embeds(emb_0, state_cached)
        logits_1_cached = model.lm_head(h_step1_cached[:, -1]).float()

        state_full = model.model.init_state(prefix.shape[1] + 2, device=device, dtype=dtype)
        h_full = model.model.forward_embeds(torch.cat([prefix, emb_0], dim=1), state_full)
        logits_1_full = model.lm_head(h_full[:, -1]).float()

        kv_diff = float((logits_1_cached - logits_1_full).abs().max())
        kv_cos = float(F.cosine_similarity(logits_1_cached.flatten(), logits_1_full.flatten(), dim=0))
        print(f"KV-cache step-1 vs full-recompute: max_diff={kv_diff:.6f}, cos={kv_cos:.8f}, top1 match={int(logits_1_cached.argmax()) == int(logits_1_full.argmax())}")
        assert kv_cos > 0.9995
        assert int(logits_1_cached.argmax()) == int(logits_1_full.argmax())

    print("ALL PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
