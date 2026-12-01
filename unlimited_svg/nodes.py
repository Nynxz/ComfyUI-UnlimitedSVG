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
from comfy_api.latest import IO, UI

from .integration import (
    UnlimitedSVGTE,
    list_unlimited_svg_models,
    load_unlimited_svg_clip,
    resolve_model_path,
)
from .model import DEFAULT_PROMPT, crop_svg_viewbox, extract_svg

logger = logging.getLogger("UnlimitedSVG")

CAT = "image/svg"


def _make_svg_object(svg_strings: list[str]) -> IO.SVG.Type:
    return IO.SVG.Type([io.BytesIO(s.encode("utf-8")) for s in svg_strings])


class LoadUnlimitedSVGModel(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_LoadModel",
            display_name="Load Unlimited-SVG Model",
            category=CAT,
            search_aliases=["unlimited svg", "load unlimited svg", "svg model", "baidu svg"],
            description=(
                "Load Baidu Unlimited-SVG weights (.safetensors) from models/unlimited_svg or "
                "models/text_encoders as a native ComfyUI CLIP with automatic ModelPatcher VRAM offloading. "
                "You can also load Unlimited-SVG directly with ComfyUI's stock Load CLIP node."
            ),
            inputs=[
                IO.Combo.Input(
                    "model_name",
                    options=list_unlimited_svg_models(),
                    tooltip="Unlimited-SVG .safetensors checkpoint in models/unlimited_svg or models/text_encoders.",
                ),
                IO.Combo.Input(
                    "dtype",
                    options=["auto", "bf16", "fp32"],
                    default="auto",
                    tooltip="auto selects bf16 on BF16-capable GPUs (~6.7 GB VRAM) and fp32 on CPU.",
                ),
            ],
            outputs=[
                IO.Clip.Output(
                    display_name="model",
                    tooltip="Native ComfyUI CLIP wrapping Unlimited-SVG; connect to Unlimited-SVG Image to SVG or Generate Text.",
                )
            ],
        )

    @classmethod
    def execute(cls, model_name: str, dtype: str = "auto") -> IO.NodeOutput:
        ckpt_path = resolve_model_path(model_name)
        clip = load_unlimited_svg_clip(ckpt_path, dtype_choice=dtype)
        return IO.NodeOutput(clip)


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
                    tooltip="Unlimited-SVG model from Load Unlimited-SVG Model or stock Load CLIP.",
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
                "Unlimited-SVG Image to SVG requires an Unlimited-SVG model loaded via "
                "Load Unlimited-SVG Model or ComfyUI's stock Load CLIP node."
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


NODES = [
    LoadUnlimitedSVGModel,
    UnlimitedSVGImageToSVG,
    PreviewSVG,
    SVGToString,
    StringToSVG,
]
