# Architecture

ComfyUI-UnlimitedSVG runs Baidu Unlimited-SVG (image → SVG code) inside ComfyUI with no extra
dependencies. The model is treated as a ComfyUI **text encoder**: it is loaded by the stock
**Load CLIP** node, wrapped in a stock `comfy.sd.CLIP`, and managed by a stock `ModelPatcher`.

## Layout

```
__init__.py                 V3 extension entrypoint; calls integration.register() at import
unlimited_svg/
  integration.py            Load CLIP hook, tokenizer, CLIP cond_stage_model, generate loop
  model.py                  Top-level nn.Module, image preprocessing, SVG extract/repair/crop
  encoder.py                DeepEncoder: SAM-ViT-B + CLIP-L-14 + linear projector
  llm.py                    DeepSeek-V2 decoder (MHA + MoE), KV cache, RoPE, expert stacking
  nodes.py                  V3 nodes (category image/svg)
  animate.py                NumPy/Pillow SVG rasterizer + timelapse renderer (no model use)
scripts/convert.py          HF checkpoint → single stacked .safetensors with embedded tokenizer
tests/e2e.py, parity.py     Manual end-to-end and reference-parity scripts (need weights)
example_workflows/          Image→SVG and showcase-GIF workflows
```

## Loading path

1. `register()` wraps `comfy.sd.load_text_encoder_state_dicts`. It is idempotent: the wrapper is
   marked with `_unlimited_svg`, so it is only installed once.
2. If exactly one state dict is passed and `is_unlimited_svg_state_dict()` matches (SAM patch
   embed, projector, `view_seperator`, `lm_head` keys), it builds `comfy.sd.CLIP(clip_target())`.
   Anything else goes to the original loader.
3. Model options default to `load_device = get_torch_device()` and
   `initial_device = text_encoder_offload_device()`. The `load_device` override matters: stock
   `text_encoder_device()` returns CPU on shared-memory (MPS) and low-VRAM setups, which suits
   one-shot CLIP encodes but makes autoregressive decoding ~20× slower. Options the caller sets
   (e.g. Load CLIP `device=cpu`) still take precedence.
4. `UnlimitedSVGTE.__init__` forces bf16 when the loader asks for fp16 or nothing. It selects
   `manual_cast` ops, or `mixed_precision_ops` for quantized checkpoints.
5. `load_sd` → `prepare_state_dict` drops the unused CLIP `patch_embedding` and the tokenizer
   tensor, then `stack_experts` turns per-expert weights into `MoEExperts` banks. This is a no-op
   on checkpoints that are already converted.
6. The tokenizer is read from the `unlimited_svg_tokenizer_json` uint8 tensor (gzipped JSON)
   inside the checkpoint and built with `tokenizers.Tokenizer.from_str`.

## Inference path (`UnlimitedSVG_ImageToSVG`)

For each image in the batch:

1. **Tokenize**: `UnlimitedSVGTokenizer.tokenize_with_weights` builds
   `[BOS, text ids..., {"type": "image", "data": pixel_values}, text ids...]`.
   `preprocess_comfy_image` composites alpha/MASK onto white, pads to a square gray canvas
   (default 2048) with PIL bicubic, and normalizes to [-1, 1]. This matches upstream `infer_hf.py`.
2. **Load**: `CLIP.load_model` lets ModelPatcher place the weights. `memory_estimation_function`
   budgets ~1.5 GB per image plus ~1.5 GB for the KV cache.
3. **Prefill**: `_build_embeds` embeds text runs and calls `encode_image` for each image:
   - SAM-ViT-B (12 blocks, window 14, global attention at 2/5/8/11 with decomposed rel-pos).
     At 2048 px the global layers attend over 16,384 tokens. Their SDPA is chunked over 1,024
     queries so the bias is never fully materialized.
   - Neck + two stride-2 convs → 32×32×1024 for 2048 px.
   - CLIP-L-14 (24 layers) uses the SAM feature map directly as its patch tokens.
   - `[CLIP tokens ‖ SAM tokens]` (2048-d) → linear projector → 1280-d, plus a newline token per
     row and one view separator. That gives 1,057 visual tokens at 2048 px.
4. **Decode**: `UnlimitedSVGTE.generate` is a token-by-token loop over
   `UnlimitedSVGBackbone.forward_embeds` with a per-layer `KVCache` (grown in 4,096-token
   chunks) and a `RoPECache`:
   - Layer 0 is a dense SwiGLU MLP. Layers 1–11 are MoE: 64 routed experts, top-6 softmax gate
     in fp32, plus 2 shared experts fused into one SwiGLU.
   - Single-token steps on unquantized banks use a `bmm` over the 6 selected experts.
     Prefill and quantized banks use ComfyUI's `moe_experts_forward`.
   - Sampling, repetition/presence penalties and n-gram bans run on the host. Every step syncs
     once to read the chosen token, and the context is capped at 32,768 positions.
5. **Post-process**: `extract_svg` returns the first `<svg>…</svg>` that parses as XML.
   Otherwise `repair_truncated_svg` trims a partial trailing tag and closes open elements.
   `crop_svg_viewbox` can shrink the square viewBox back to the input aspect ratio.

## Other nodes

| Node | Role |
|---|---|
| `UnlimitedSVG_AnimateSVG` | `animate.render_svg_timelapse`: parses the SVG into ordered `DrawCommand`s, paints them onto one float32 canvas, and lays out original / SVG / code panels per frame. CPU only, no model. |
| `UnlimitedSVG_SaveGIF` | Pillow median-cut quantize + GIF save to `output/`. |
| `UnlimitedSVG_PreviewSVG` | Writes SVGs to the temp dir for UI preview. |
| `UnlimitedSVG_SVGToString` / `StringToSVG` | Convert between the native `SVG` type and XML strings. |

Because the model is a stock `CLIP`, ComfyUI's **Generate Text** node can also drive
`UnlimitedSVGTE.generate`. Its output can be wrapped with String to SVG.

## Performance notes

- Decode speed is the dominant cost: complex images need 10k–30k tokens.
  Measured on Apple Silicon (MPS, bf16, 2048 px): ~3.5 s prefill and ~35–39 tok/s decode on GPU,
  versus ~2 tok/s on CPU.
- On CPU, `generate` computes in fp32, so `manual_cast` upcasts every bf16 weight on every op.
- Peak memory is dominated by the weights (6.2 GB bf16), SAM global attention chunks, and the KV
  cache (12 layers × 2 × 10 heads × 128 × seq_len).
