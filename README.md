# ComfyUI-UnlimitedSVG

Native ComfyUI implementation of **[Baidu Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)** (*Unlimited SVG Works: Trace On — Projection of Visual Worlds into SVG-Anything*): redraw any raster image — illustrations, diagrams, charts, CAD drawings, icons, UI layouts, or photos — into structured, editable, semantic **SVG** directly inside ComfyUI.

- **Zero extra dependencies.** Pure PyTorch and ComfyUI core (`tokenizers`, `Pillow`, `safetensors`) — no `transformers`, `torchvision`, `einops`, `addict`, `easydict`, `accelerate`, `huggingface_hub`, `flash-attn`, or `vllm` required.
- **Stock ComfyUI loader & types.** Hooks ComfyUI's stock **Load CLIP** (`CLIPLoader`) non-destructively (auto-detecting Unlimited-SVG checkpoints in `models/text_encoders`), runs with full `ModelPatcher` VRAM offloading alongside Flux / SDXL / Qwen-Image models, works with stock **Generate Text**, and outputs ComfyUI's built-in `SVG` type directly to stock **Save SVG**.
- **Single self-contained checkpoint.** DeepEncoder + DeepSeek-V2 MoE weights + embedded tokenizer all live in one `unlimited_svg_bf16.safetensors` file (6.21 GB, **~0.36 s load**).
- **Low VRAM & fast.** Query-chunked SAM-ViT-B global relative-position attention cuts 2048×2048 vision encoder peak VRAM by ~6 GB (bit-exact `cos = 1.000000` vs unchunked), and a zero-sync batched `bmm` MoE decode path runs at **~150 tok/s** (including 2048×2048 DeepEncoder prefill) in **7.24 GB peak VRAM** on an RTX 5090.

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Nynxz/ComfyUI-UnlimitedSVG
```

## Model Weights

Download the single self-contained ComfyUI checkpoint (`unlimited_svg_bf16.safetensors`, 6.21 GB BF16, **~0.36 s load**, includes embedded tokenizer, MIT license) from **[nynxz/Unlimited-SVG](https://huggingface.co/nynxz/Unlimited-SVG)**:

```
https://huggingface.co/nynxz/Unlimited-SVG/resolve/main/text_encoders/unlimited_svg_bf16.safetensors
```

Place it in `ComfyUI/models/text_encoders/` and load it with ComfyUI's stock **Load CLIP** (`CLIPLoader`) node (any `type` setting works — Unlimited-SVG is auto-detected from its weights).

### Converting from Upstream Weights

To build `unlimited_svg_bf16.safetensors` yourself from **[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)** (`model-00001-of-000001.safetensors` + `tokenizer.json`):

```bash
python scripts/convert.py \
  --input model-00001-of-000001.safetensors \
  --tokenizer tokenizer.json \
  --output ComfyUI/models/text_encoders/unlimited_svg_bf16.safetensors
```

This stacks the 64 experts per MoE layer into ComfyUI `MoEExperts` 3D banks (2,710 → 620 tensors, ~14× faster load), strips the unused CLIP `patch_embedding` tensor, and embeds the compressed tokenizer (~1.9 MB) inside the `.safetensors` file.

## Workflows

- **[example_workflows/unlimited_svg_image_to_svg.json](example_workflows/unlimited_svg_image_to_svg.json)** — Image → SVG with live preview and stock `Save SVG`.
- **[example_workflows/unlimited_svg_showcase_gif.json](example_workflows/unlimited_svg_showcase_gif.json)** — Image → SVG → 3-panel progressive drawing showcase exported as an animated GIF (or connect `images` to stock **Create Video → Save Video** for MP4/WebM).

```
[Load / Generate Image] ─────────────────────────────┐
   │ IMAGE    │ MASK (optional alpha)                │ IMAGE
   ▼          ▼                                      ▼
[Load CLIP]  (unlimited_svg_bf16.safetensors)   [Unlimited-SVG Animate Showcase]
   │ CLIP                                            ▲          │ IMAGE (frames)
   ▼                                                 │          ├──► [Save GIF]
[Unlimited-SVG Image to SVG] ────────────────────────┤          └──► [Create Video] ──► [Save Video]
   │ svg (SVG)               │ svg_text (STRING)     │
   ▼                                                 │
[Preview SVG] ──► [Save SVG] (stock SaveSVGNode)
```

## Nodes (`image/svg`)

### Unlimited-SVG Image to SVG (`UnlimitedSVG_ImageToSVG`)
`CLIP` + `IMAGE` (+ optional `MASK`) → `SVG`, `STRING` (`svg_text`), `STRING` (`raw_text`)
- Composites RGBA alpha and/or ComfyUI `MASK` onto white, pads to a centered gray `2048×2048` canvas with bicubic resampling (bit-exact parity with Baidu's `infer_hf.py`), encodes with DeepEncoder (1,057 visual tokens), and decodes structured SVG with the DeepSeek-V2 MoE LLM.
- **Temperature guidance** (from upstream Baidu recommendations):
  - `0.0` (default, deterministic greedy): diagrams, charts, CAD, logos, icons, UI, and text.
  - `0.5–0.8` (sampled): natural scenes and photos, to avoid repetitive loops and encourage varied strokes.
- `max_tokens`: up to `32,768` (default `30,000`, `step = 1`, auto-clamped to remaining 32,768 context after visual/prompt prefix; complex illustrations frequently exceed 10,000 tokens).
- `auto_close_svg` (advanced, default `True`): if generation hits `max_tokens` before `</svg>`, cleanly trims any partial trailing tag and closes open XML elements so the output remains valid, renderable SVG.
- `crop_to_aspect` (advanced, default `False`): adjusts the root `<svg>` `viewBox`, `width`, and `height` to the input image's original aspect ratio, removing square letterbox margins without altering paths.

### Unlimited-SVG Animate Showcase (`UnlimitedSVG_AnimateSVG`)
`SVG` (+ optional `IMAGE`) → `IMAGE` (frame sequence)
- Zero-dependency incremental SVG rasterizer (pure Python + NumPy + Pillow, 2×2 anti-aliased `nonzero`/`evenodd` fills, linear & radial gradients, strokes, `<use>` transforms, and opacity) that renders a progressive shape-by-shape drawing timelapse matching Baidu Unlimited-SVG's demo GIF.
- **Layouts:**
  - `triptych` (default) — `[ Original Image | Progressive SVG + Pointer Cursor | Live Syntax-Highlighted SVG Code ]`
  - `side_by_side` — `[ Original Image | Progressive SVG ]`
  - `svg_and_code` — `[ Progressive SVG | Live SVG Code ]`
  - `svg_only` — progressive SVG reveal (set `num_frames = 1`, `hold_frames = 0` to use as a single-frame SVG-to-IMAGE rasterizer)
- Outputs even-dimension `IMAGE` batches ready for **Save GIF**, stock **Create Video → Save Video** (MP4/WebM), or **Save Animated WEBP**.

### Save GIF (`UnlimitedSVG_SaveGIF`)
`IMAGE` → `IMAGE` (animated GIF saved to `output/` + inline animated preview)
- Exports any `IMAGE` batch as an optimized animated GIF via Pillow (zero extra dependencies) with configurable `fps`, `loop`, `max_colors`, and `dither`.

### Preview SVG (`UnlimitedSVG_PreviewSVG`)
`SVG` → `SVG` (UI preview)
- Renders crisp vector SVGs directly inside the ComfyUI node UI via temporary files without writing to `output/`.

### SVG to String (`UnlimitedSVG_SVGToString`) / String to SVG (`UnlimitedSVG_StringToSVG`)
Convert between ComfyUI's native `SVG` type and UTF-8 `STRING` markup (for text editing, prompt chaining, or wiring stock **Generate Text** into **Save SVG**).

## Performance (RTX 5090, 2048×2048 BF16)

| Metric | Raw HF safetensors (2,710 tensors) | ComfyUI stacked + embedded tokenizer (620 tensors) |
|---|---|---|
| Model load | 5.67 s | **0.36 s** |
| Peak VRAM (2048×2048) | **7.24 GB** | **7.24 GB** |
| Overall speed (prefill + decode) | **~150 tok/s** | **~150 tok/s** |

## License

Code in this repository is licensed under the Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Baidu's Unlimited-SVG model weights and reference implementation are released under the MIT License.
