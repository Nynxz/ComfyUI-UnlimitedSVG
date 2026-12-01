# ComfyUI-UnlimitedSVG

Native ComfyUI implementation of **[Baidu Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)** (*Unlimited SVG Works: Trace On — Projection of Visual Worlds into SVG-Anything*): redraw any raster image — illustrations, diagrams, charts, CAD drawings, icons, UI layouts, or photos — into structured, editable, semantic **SVG** directly inside ComfyUI.

- **Zero extra dependencies.** Pure PyTorch and ComfyUI core (`tokenizers`, `Pillow`, `safetensors`) — no `transformers`, `torchvision`, `einops`, `addict`, `easydict`, `accelerate`, `huggingface_hub`, `flash-attn`, or `vllm` required.
- **Native ComfyUI model & memory management.** Every layer uses `comfy.ops` (`manual_cast` + `MoEExperts` banks, compatible with ComfyUI FP8/INT8 quantization) and `ModelPatcher`, so Unlimited-SVG automatically offloads cleanly alongside Flux / SDXL / Qwen-Image generation models and respects Cancel interrupts.
- **Works with stock ComfyUI loaders & nodes.** Hooks ComfyUI's stock **Load CLIP** (`CLIPLoader`) non-destructively (so Unlimited-SVG also works with stock **Generate Text**), outputs ComfyUI's built-in `SVG` type directly to stock **Save SVG**, and includes dedicated **Load Unlimited-SVG Model**, **Unlimited-SVG Image to SVG**, **Preview SVG**, **SVG to String**, and **String to SVG** nodes.
- **Low VRAM & fast.** Query-chunked SAM-ViT-B global relative-position attention cuts 2048×2048 vision encoder peak VRAM by ~6 GB (bit-exact `cos = 1.000000` vs unchunked), and a zero-sync batched `bmm` MoE decode path runs at **~153 tok/s** (including 2048×2048 DeepEncoder prefill) in **7.24 GB peak VRAM** on an RTX 5090.

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Nynxz/ComfyUI-UnlimitedSVG
```

## Model Weights

Download the single self-contained ComfyUI checkpoint (`unlimited_svg_bf16.safetensors`, 6.21 GB BF16, **~0.39 s load**, includes embedded tokenizer, MIT license) from **[nynxz/Unlimited-SVG](https://huggingface.co/nynxz/Unlimited-SVG)**:

```
https://huggingface.co/nynxz/Unlimited-SVG/resolve/main/unlimited_svg_bf16.safetensors
```

Place it in either:
- `ComfyUI/models/unlimited_svg/` (selectable in **Load Unlimited-SVG Model**), or
- `ComfyUI/models/text_encoders/` (selectable in both **Load Unlimited-SVG Model** and ComfyUI's stock **Load CLIP**).

Everything (vision encoder, MoE LLM, and tokenizer) is packaged inside that single `.safetensors` file — no extra config or tokenizer downloads needed.

### Converting from Upstream Weights

To build `unlimited_svg_bf16.safetensors` yourself from **[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)** (`model-00001-of-000001.safetensors` + `tokenizer.json`):

```bash
python scripts/convert.py \
  --input model-00001-of-000001.safetensors \
  --tokenizer tokenizer.json \
  --output ComfyUI/models/unlimited_svg/unlimited_svg_bf16.safetensors
```

This stacks the 64 experts per MoE layer into ComfyUI `MoEExperts` 3D banks (2,710 → 620 tensors, ~14× faster load), strips the unused CLIP `patch_embedding` tensor, and embeds the compressed tokenizer (~1.9 MB) inside the `.safetensors` file.

## Workflow

Drag **[example_workflows/unlimited_svg_image_to_svg.json](example_workflows/unlimited_svg_image_to_svg.json)** into ComfyUI (or replace `Load Image` with any image generation pipeline):

```
[Load / Generate Image]
   │ IMAGE    │ MASK (optional alpha)
   ▼          ▼
[Load Unlimited-SVG Model] (or stock [Load CLIP])
   │ model (CLIP)
   ▼
[Unlimited-SVG Image to SVG]
   │ svg (SVG)               │ svg_text (STRING)
   ▼
[Preview SVG] ──► [Save SVG] (ComfyUI stock SaveSVGNode)
```

## Nodes (`image/svg`)

### Load Unlimited-SVG Model (`UnlimitedSVG_LoadModel`)
Loads an Unlimited-SVG `.safetensors` file (raw HF or converted) from `models/unlimited_svg` or `models/text_encoders` into a native ComfyUI `CLIP` (`ModelPatcher`-managed).
- `dtype`: `auto` (`bf16` on BF16-capable GPUs, `fp32` on CPU), `bf16`, `fp32`.

> You can also load Unlimited-SVG with ComfyUI's stock **Load CLIP** (`CLIPLoader`) from `models/text_encoders` and feed it into either **Unlimited-SVG Image to SVG** or stock **Generate Text**.

### Unlimited-SVG Image to SVG (`UnlimitedSVG_ImageToSVG`)
`CLIP` + `IMAGE` (+ optional `MASK`) → `SVG`, `STRING` (`svg_text`), `STRING` (`raw_text`)
- Composites RGBA alpha and/or ComfyUI `MASK` onto white, pads to a centered gray `2048×2048` canvas with bicubic resampling (bit-exact parity with Baidu's `infer_hf.py`), encodes with DeepEncoder (1,057 visual tokens), and decodes structured SVG with the DeepSeek-V2 MoE LLM.
- **Temperature guidance** (from upstream Baidu recommendations):
  - `0.0` (default, deterministic greedy): diagrams, charts, CAD, logos, icons, UI, and text.
  - `0.5–0.8` (sampled): natural scenes and photos, to avoid repetitive loops and encourage varied strokes.
- `max_tokens`: up to `32,768` (default `30,000`, `step = 1`, auto-clamped to remaining 32,768 context after visual/prompt prefix; complex illustrations frequently exceed 10,000 tokens).
- `auto_close_svg` (advanced, default `True`): if generation hits `max_tokens` before `</svg>`, cleanly trims any partial trailing tag and closes open XML elements so the output remains valid, renderable SVG.
- `crop_to_aspect` (advanced, default `False`): adjusts the root `<svg>` `viewBox`, `width`, and `height` to the input image's original aspect ratio, removing square letterbox margins without altering paths.

### Preview SVG (`UnlimitedSVG_PreviewSVG`)
`SVG` → `SVG` (UI preview)
- Renders crisp vector SVGs directly inside the ComfyUI node UI via temporary files without writing to `output/`.

### SVG to String (`UnlimitedSVG_SVGToString`) / String to SVG (`UnlimitedSVG_StringToSVG`)
Convert between ComfyUI's native `SVG` type and UTF-8 `STRING` markup (for text editing, prompt chaining, or wiring stock **Generate Text** into **Save SVG**).

## Performance (RTX 5090, 2048×2048 BF16)

| Metric | Raw HF safetensors (2,710 tensors) | ComfyUI stacked + embedded tokenizer (620 tensors) |
|---|---|---|
| Model load | 5.67 s | **0.39 s** |
| Peak VRAM (2048×2048) | **7.24 GB** | **7.24 GB** |
| Overall speed (prefill + decode) | **153.4 tok/s** | **153.4 tok/s** |

## License

Code in this repository is licensed under the Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Baidu's Unlimited-SVG model weights and reference implementation are released under the MIT License.
