"""ComfyUI V3 nodes for Baidu Unlimited-SVG (image-to-SVG vectorization).

All nodes operate on ComfyUI's native CLIP, IMAGE, MASK, SVG, and STRING types,
integrating cleanly with ComfyUI's ModelPatcher VRAM management and stock Save SVG node.
"""

from __future__ import annotations

import io
import logging
import os
import random

import folder_paths
import numpy as np
import torch
from comfy_api.latest import IO, UI
from PIL import Image

from .animate import render_svg_timelapse
from .integration import UnlimitedSVGTE
from .model import DEFAULT_PROMPT, crop_svg_viewbox, extract_svg

logger = logging.getLogger("UnlimitedSVG")

CAT = "image/svg"


def _make_svg_object(svg_strings: list[str]) -> IO.SVG.Type:
    return IO.SVG.Type([io.BytesIO(s.encode("utf-8")) for s in svg_strings])


class UnlimitedSVGImageToSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_ImageToSVG",
            display_name="Unlimited-SVG Image to SVG",
            category=CAT,
            search_aliases=["image to svg", "vectorize", "unlimited svg", "raster to vector", "trace svg"],
            description=(
                "Redraw any raster image (illustrations, diagrams, charts, icons, UI, CAD, or photos) "
                "into structured, editable SVG code using Baidu Unlimited-SVG. Outputs ComfyUI's native "
                "SVG type (compatible with Save SVG and Preview SVG) alongside the XML string."
            ),
            inputs=[
                IO.Clip.Input(
                    "model",
                    tooltip="Unlimited-SVG model loaded via ComfyUI's stock Load CLIP node.",
                ),
                IO.Image.Input(
                    "image",
                    tooltip="Input image (or batch of images) to convert to SVG.",
                ),
                IO.Float.Input(
                    "temperature",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip=(
                        "0.0 = deterministic greedy decoding (recommended for diagrams, charts, CAD, UI, "
                        "icons, and text). Use 0.5-0.8 for natural photos to avoid repetitive strokes."
                    ),
                ),
                IO.Int.Input(
                    "max_tokens",
                    default=30000,
                    min=64,
                    max=32768,
                    step=1,
                    tooltip="Maximum SVG tokens to generate per image (auto-clamped to remaining 32,768 context; complex scenes can take 10,000-30,000 tokens).",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    tooltip="Sampling seed (used when temperature > 0).",
                ),
                IO.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional transparency mask (1.0 = transparent); composited onto white before padding.",
                ),
                IO.Float.Input(
                    "top_p",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip="Nucleus sampling probability threshold (used when temperature > 0).",
                ),
                IO.Int.Input(
                    "top_k",
                    default=0,
                    min=0,
                    max=1000,
                    step=1,
                    advanced=True,
                    tooltip="Top-k sampling cutoff (0 = disabled, used when temperature > 0).",
                ),
                IO.Float.Input(
                    "repetition_penalty",
                    default=1.0,
                    min=0.5,
                    max=2.0,
                    step=0.01,
                    advanced=True,
                    tooltip="Token repetition penalty (1.0 = disabled, matching official Unlimited-SVG defaults).",
                ),
                IO.Int.Input(
                    "no_repeat_ngram_size",
                    default=0,
                    min=0,
                    max=64,
                    step=1,
                    advanced=True,
                    tooltip="Ban repeating n-grams of this length (0 = disabled).",
                ),
                IO.Combo.Input(
                    "image_size",
                    options=[2048, 1280, 1024],
                    default=2048,
                    advanced=True,
                    tooltip="Global canvas resolution (2048 is the native trained resolution of Unlimited-SVG).",
                ),
                IO.String.Input(
                    "prompt",
                    default=DEFAULT_PROMPT,
                    advanced=True,
                    tooltip="Prompt template sent to the model (default '<image> SVG:').",
                ),
                IO.Boolean.Input(
                    "auto_close_svg",
                    default=True,
                    advanced=True,
                    tooltip="If generation hits max_tokens before </svg>, close open XML tags so the SVG still renders.",
                ),
                IO.Boolean.Input(
                    "crop_to_aspect",
                    default=False,
                    advanced=True,
                    tooltip="Crop the root <svg> viewBox to the input image's original aspect ratio (removes square letterbox margins).",
                ),
            ],
            outputs=[
                IO.SVG.Output(
                    display_name="svg",
                    tooltip="Native ComfyUI SVG object; plug directly into Save SVG or Preview SVG.",
                ),
                IO.String.Output(
                    display_name="svg_text",
                    tooltip="Clean extracted <svg>...</svg> XML markup (last image if batched).",
                ),
                IO.String.Output(
                    display_name="raw_text",
                    tooltip="Full raw decoded text output from the model.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        image,
        temperature: float = 0.0,
        max_tokens: int = 30000,
        seed: int = 0,
        mask=None,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        image_size: int = 2048,
        prompt: str = DEFAULT_PROMPT,
        auto_close_svg: bool = True,
        crop_to_aspect: bool = False,
    ) -> IO.NodeOutput:
        if not isinstance(getattr(model, "cond_stage_model", None), UnlimitedSVGTE):
            raise TypeError(
                "Unlimited-SVG Image to SVG requires an Unlimited-SVG model loaded via ComfyUI's stock Load CLIP node."
            )

        batch_size = int(image.shape[0])
        do_sample = float(temperature) > 0.0
        svgs: list[str] = []
        raw_texts: list[str] = []

        for i in range(batch_size):
            img_i = image[i]
            mask_i = None
            if mask is not None:
                mask_i = mask[min(i, mask.shape[0] - 1)] if mask.ndim == 3 else mask

            tokens = model.tokenize(
                prompt,
                image=img_i,
                mask=mask_i,
                image_size=int(image_size),
            )
            # Load model onto GPU via ComfyUI's native CLIP.load_model (respects VRAM management/offload).
            model.cond_stage_model.reset_clip_options()
            model.load_model(tokens)
            device = model.patcher.load_device
            model.cond_stage_model.set_clip_options({"layer": None, "execution_device": device})

            import comfy.model_management
            import comfy.ops

            with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(
                model.cond_stage_model, device
            ):
                generated_ids = model.cond_stage_model.generate(
                    tokens,
                    do_sample=do_sample,
                    max_length=int(max_tokens),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    min_p=0.0,
                    repetition_penalty=float(repetition_penalty),
                    seed=int(seed) + i,
                    no_repeat_ngram_size=int(no_repeat_ngram_size),
                )

            raw = model.decode(generated_ids, skip_special_tokens=True).strip()
            svg_xml, complete = extract_svg(raw, auto_close=bool(auto_close_svg))
            if crop_to_aspect:
                h_in, w_in = int(img_i.shape[0]), int(img_i.shape[1])
                svg_xml = crop_svg_viewbox(svg_xml, w_in, h_in)
            if not complete:
                logger.warning(
                    "Unlimited-SVG image %d/%d reached max_tokens (%d) before </svg>; auto-closed open XML tags.",
                    i + 1,
                    batch_size,
                    max_tokens,
                )
            svgs.append(svg_xml)
            raw_texts.append(raw)

        return IO.NodeOutput(
            _make_svg_object(svgs),
            svgs[-1],
            "\n\n".join(raw_texts),
        )


class PreviewSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_PreviewSVG",
            display_name="Preview SVG",
            category=CAT,
            search_aliases=["preview svg", "view svg", "vector preview"],
            description="Preview a native ComfyUI SVG directly in the node UI without saving to the output folder.",
            inputs=[IO.SVG.Input("svg")],
            outputs=[IO.SVG.Output(display_name="svg")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, svg: IO.SVG.Type) -> IO.NodeOutput:
        temp_dir = folder_paths.get_temp_directory()
        prefix = f"unlimited_svg_preview_{random.randint(100000, 999999)}"
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(prefix, temp_dir)
        results: list[UI.SavedResult] = []
        for svg_bytes in svg.data:
            file = f"{filename}_{counter:05}_.svg"
            svg_bytes.seek(0)
            content = svg_bytes.read()
            with open(os.path.join(full_output_folder, file), "wb") as f:
                f.write(content)
            results.append(UI.SavedResult(filename=file, subfolder=subfolder, type=IO.FolderType.temp))
            counter += 1
        return IO.NodeOutput(svg, ui={"images": results})


class SVGToString(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_SVGToString",
            display_name="SVG to String",
            category=CAT,
            search_aliases=["svg to text", "svg string", "extract svg xml"],
            description="Decode a native ComfyUI SVG object into a UTF-8 SVG XML string.",
            inputs=[
                IO.SVG.Input("svg"),
                IO.Int.Input("index", default=0, min=0, max=4096, tooltip="Batch index to extract."),
            ],
            outputs=[IO.String.Output(display_name="svg_text")],
        )

    @classmethod
    def execute(cls, svg: IO.SVG.Type, index: int = 0) -> IO.NodeOutput:
        if not svg.data:
            return IO.NodeOutput("")
        buf = svg.data[min(max(0, int(index)), len(svg.data) - 1)]
        buf.seek(0)
        return IO.NodeOutput(buf.read().decode("utf-8"))


class StringToSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_StringToSVG",
            display_name="String to SVG",
            category=CAT,
            search_aliases=["text to svg", "parse svg", "string to svg"],
            description=(
                "Extract and validate an <svg>...</svg> document from a text string (e.g. from Generate Text) "
                "and wrap it as a native ComfyUI SVG for Save SVG / Preview SVG."
            ),
            inputs=[
                IO.String.Input("svg_text", multiline=True, default=""),
                IO.Boolean.Input("auto_close_svg", default=True, advanced=True),
            ],
            outputs=[IO.SVG.Output(display_name="svg")],
        )

    @classmethod
    def execute(cls, svg_text: str, auto_close_svg: bool = True) -> IO.NodeOutput:
        svg_xml, _ = extract_svg(svg_text, auto_close=bool(auto_close_svg))
        return IO.NodeOutput(_make_svg_object([svg_xml]))


class AnimateSVGShowcase(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_AnimateSVG",
            display_name="Unlimited-SVG Animate Showcase",
            category=CAT,
            search_aliases=[
                "animate svg",
                "svg timelapse",
                "svg gif",
                "svg showcase",
                "svg to video",
                "rasterize svg",
            ],
            description=(
                "Render a progressive shape-by-shape drawing animation of an SVG (matching Baidu Unlimited-SVG's "
                "3-panel showcase GIF: Original Image | Progressive SVG + Pointer Cursor | Live Syntax-Highlighted Code). "
                "Outputs an IMAGE batch ready for Save GIF, stock Create Video -> Save Video, or Save Animated WEBP."
            ),
            inputs=[
                IO.SVG.Input("svg", tooltip="Native ComfyUI SVG from Unlimited-SVG Image to SVG or String to SVG."),
                IO.Image.Input(
                    "image",
                    optional=True,
                    tooltip="Optional original input image shown in the left panel for triptych / side_by_side layouts.",
                ),
                IO.Combo.Input(
                    "layout",
                    options=["triptych", "side_by_side", "svg_and_code", "svg_only"],
                    default="triptych",
                    tooltip="triptych = [Original | Progressive SVG | Live SVG Code]; falls back gracefully if image is unconnected.",
                ),
                IO.Int.Input(
                    "num_frames",
                    default=60,
                    min=1,
                    max=600,
                    step=1,
                    tooltip="Number of progressive drawing frames (use num_frames=1, hold_frames=0, layout=svg_only for a single rasterized SVG image).",
                ),
                IO.Int.Input(
                    "hold_frames",
                    default=12,
                    min=0,
                    max=240,
                    step=1,
                    tooltip="Extra pause frames at the end showing the finished SVG cleanly without the pointer cursor.",
                ),
                IO.Int.Input(
                    "panel_height",
                    default=384,
                    min=128,
                    max=2048,
                    step=2,
                    tooltip="Height in pixels of each panel; widths are derived from the image/SVG aspect ratio and rounded even for video encoders.",
                ),
                IO.Boolean.Input(
                    "show_cursor",
                    default=True,
                    tooltip="Overlay an animated pointer cursor tracking each newly drawn shape.",
                ),
                IO.Combo.Input(
                    "code_theme",
                    options=["light", "dark"],
                    default="light",
                    advanced=True,
                    tooltip="Color theme for the live scrolling SVG XML code panel (light matches Baidu's demo GIF).",
                ),
                IO.Boolean.Input(
                    "auto_crop_to_image",
                    default=True,
                    advanced=True,
                    tooltip="Align a square 1024x1024 Unlimited-SVG viewBox to the input image's aspect ratio so the original and SVG panels match 1:1.",
                ),
                IO.Int.Input(
                    "index",
                    default=0,
                    min=0,
                    max=4096,
                    step=1,
                    advanced=True,
                    tooltip="Batch index to animate when multiple SVGs/images are passed.",
                ),
            ],
            outputs=[
                IO.Image.Output(
                    display_name="images",
                    tooltip="Rendered animation frames (N, H, W, 3); connect to Save GIF, Create Video -> Save Video, or Save Animated WEBP.",
                )
            ],
        )

    @classmethod
    def execute(
        cls,
        svg: IO.SVG.Type,
        image=None,
        layout: str = "triptych",
        num_frames: int = 60,
        hold_frames: int = 12,
        panel_height: int = 384,
        show_cursor: bool = True,
        code_theme: str = "light",
        auto_crop_to_image: bool = True,
        index: int = 0,
    ) -> IO.NodeOutput:
        if not svg.data:
            raise ValueError("Unlimited-SVG Animate Showcase received an empty SVG batch.")

        import comfy.model_management
        import comfy.utils

        idx = min(max(0, int(index)), len(svg.data) - 1)
        buf = svg.data[idx]
        buf.seek(0)
        svg_text = buf.read().decode("utf-8")

        orig_np = None
        if image is not None:
            img_idx = min(idx, int(image.shape[0]) - 1)
            orig_np = image[img_idx].detach().float().cpu().numpy()

        total = max(1, int(num_frames)) + max(0, int(hold_frames))
        pbar = comfy.utils.ProgressBar(total)

        def _on_progress(step: int, total_steps: int) -> None:
            pbar.update_absolute(step, total_steps)
            comfy.model_management.throw_exception_if_processing_interrupted()

        frames_np = render_svg_timelapse(
            svg_text=svg_text,
            original_image=orig_np,
            layout=layout,
            num_frames=int(num_frames),
            hold_frames=int(hold_frames),
            panel_height=int(panel_height),
            show_cursor=bool(show_cursor),
            code_theme=code_theme,
            auto_crop_to_image=bool(auto_crop_to_image),
            progress_callback=_on_progress,
        )
        return IO.NodeOutput(torch.from_numpy(frames_np))


class SaveGIF(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_SaveGIF",
            display_name="Save GIF",
            category=CAT,
            search_aliases=["save gif", "export gif", "animated gif", "unlimited svg gif"],
            description=(
                "Save an IMAGE frame sequence as an optimized animated GIF (zero extra dependencies) "
                "and display the animated preview directly in ComfyUI."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Animation frame batch (e.g. from Unlimited-SVG Animate Showcase)."),
                IO.String.Input(
                    "filename_prefix",
                    default="svg/UnlimitedSVG",
                    tooltip="Output filename prefix inside ComfyUI's output directory.",
                ),
                IO.Float.Input(
                    "fps",
                    default=12.0,
                    min=0.5,
                    max=60.0,
                    step=0.5,
                    tooltip="Playback frame rate (8-12 fps matches Baidu's Unlimited-SVG showcase GIF).",
                ),
                IO.Int.Input(
                    "loop",
                    default=0,
                    min=0,
                    max=100,
                    step=1,
                    advanced=True,
                    tooltip="Number of animation loops (0 = loop forever).",
                ),
                IO.Int.Input(
                    "max_colors",
                    default=256,
                    min=16,
                    max=256,
                    step=16,
                    advanced=True,
                    tooltip="Adaptive palette colors per frame (lower values shrink GIF file size).",
                ),
                IO.Boolean.Input(
                    "dither",
                    default=True,
                    advanced=True,
                    tooltip="Enable Floyd-Steinberg dithering when quantizing frames to the GIF palette.",
                ),
            ],
            outputs=[IO.Image.Output(display_name="images")],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        images,
        filename_prefix: str = "svg/UnlimitedSVG",
        fps: float = 12.0,
        loop: int = 0,
        max_colors: int = 256,
        dither: bool = True,
    ) -> IO.NodeOutput:
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
            int(images.shape[2]),
            int(images.shape[1]),
        )
        file = f"{filename}_{counter:05}_.gif"
        out_path = os.path.join(full_output_folder, file)

        arr = (images.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        dither_mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
        colors = max(16, min(256, int(max_colors)))
        pil_frames = [
            Image.fromarray(frame[..., :3], mode="RGB").quantize(
                colors=colors,
                method=Image.Quantize.MEDIANCUT,
                dither=dither_mode,
            )
            for frame in arr
        ]
        duration_ms = max(20, int(round(1000.0 / max(0.5, float(fps)))))
        pil_frames[0].save(
            out_path,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=max(0, int(loop)),
            optimize=True,
            disposal=2,
        )
        results = [UI.SavedResult(filename=file, subfolder=subfolder, type=IO.FolderType.output)]
        return IO.NodeOutput(images, ui={"images": results, "animated": (True,)})


NODES = [
    UnlimitedSVGImageToSVG,
    AnimateSVGShowcase,
    SaveGIF,
    PreviewSVG,
    SVGToString,
    StringToSVG,
]
