"""
LocateAnything Worker — loads the model once and exposes locate() for
agent-driven visual grounding.

Usage:
    from worker import LocateAnythingWorker
    worker = LocateAnythingWorker("nvidia/LocateAnything-3B")
    boxes = worker.locate("screenshot.png", "submit button")
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

# Suppress verbose transformers warnings
warnings.filterwarnings("ignore", category=FutureWarning)


def _parse_boxes(
    answer: str,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """Parse <ref>label</ref><box><x1><y1><x2><y2></box> output."""
    boxes: list[dict[str, Any]] = []

    # Pattern: optional label in <ref>...</ref>, then box coords
    for match in re.finditer(
        r"(?:<ref>(.*?)</ref>)?\s*<box><(\d+)><(\d+)><(\d+)><(\d+)></box>",
        answer,
    ):
        label = (match.group(1) or "").strip()
        x1, y1, x2, y2 = (int(g) for g in match.groups()[1:])

        # Convert normalized [0, 1000] to pixel coordinates
        boxes.append(
            {
                "label": label,
                "x1": round(x1 / 1000.0 * image_width),
                "y1": round(y1 / 1000.0 * image_height),
                "x2": round(x2 / 1000.0 * image_width),
                "y2": round(y2 / 1000.0 * image_height),
            }
        )

    return boxes


def _build_prompt(query: str, multi: bool = False, task: str = "gui") -> str:
    """Build the appropriate prompt based on task type.

    Args:
        query: The object or region description.
        multi: If True, ask for all instances (multi-object).
        task: Prompt style — "gui", "object", "text", or "point".
    """
    tasks: dict[str, str] = {
        "gui": f"Locate the region that matches the following description: {query}.",
        "object": (
            f"Locate all the instances that match the following description: {query}."
            if multi
            else f"Locate a single instance that matches the following description: {query}."
        ),
        "text": f"Please locate the text referred as {query}.",
        "point": f"Point to: {query}.",
    }
    return tasks.get(task, tasks["gui"])


class LocateAnythingWorker:
    """Stateful worker that loads LocateAnything-3B once and reuses it.

    Args:
        model_path: HF model ID or local path (default: "nvidia/LocateAnything-3B").
        device: Torch device (default: "cuda").
        dtype: Model dtype (default: torch.bfloat16).
        generation_mode: "hybrid" (default), "fast", or "slow".
    """

    def __init__(
        self,
        model_path: str = "nvidia/LocateAnything-3B",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        generation_mode: str = "hybrid",
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.generation_mode = generation_mode
        self.model_path = model_path

        print(f"Loading tokenizer & processor from {model_path} ...")
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.tokenizer = self.processor.tokenizer

        print(f"Loading model ({dtype}) onto {device} ...")
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        print("Worker ready.")

    @torch.no_grad()
    def _predict(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> str:
        """Run inference and return the raw answer string."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]

        # Apply chat template
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        vision_info = self.processor.preprocess(image, return_tensors="pt")

        inputs = self.processor(
            text=prompt,
            images=image,
            padding=True,
            return_tensors="pt",
            **vision_info,
        )

        # Move to device and cast
        pixel_values = inputs.pop("pixel_values", None)
        if pixel_values is not None:
            pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)

        image_grid_hws = inputs.pop("image_grid_hws", None)
        if image_grid_hws is not None:
            image_grid_hws = image_grid_hws.to(device=self.device)

        input_ids = inputs.pop("input_ids", None)
        attention_mask = inputs.pop("attention_mask", None)
        if input_ids is not None:
            input_ids = input_ids.to(device=self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=self.device)

        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_hws=image_grid_hws,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            generation_mode=self.generation_mode,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=False,
        )

        # Extract answer from response (may be a tuple)
        if isinstance(response, tuple):
            return response[0]
        return str(response)

    def locate(
        self,
        image_path: str,
        query: str,
        *,
        task: str = "gui",
        multi: bool = False,
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> list[dict[str, Any]]:
        """Locate objects matching a description in an image.

        Args:
            image_path: Path to the image file (PNG, JPG, etc.).
            query: Natural language description (e.g., "email field",
                   "submit button", "red car", "all input fields").
            task: Prompt style — "gui" (default), "object", "text", "point".
            multi: If True, return all matching instances.
            max_new_tokens: Max tokens to generate.
            temperature: Sampling temperature (0.0 = greedy).

        Returns:
            List of bounding boxes: [{"label": ..., "x1": ..., "y1": ...,
            "x2": ..., "y2": ...}]. Coordinates are in pixels.
        """
        image = Image.open(image_path).convert("RGB")
        w, h = image.size

        prompt = _build_prompt(query, multi=multi, task=task)
        answer = self._predict(
            image,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        return _parse_boxes(answer, w, h)

    def detect(
        self,
        image_path: str,
        categories: list[str],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Detect objects by category names.

        Args:
            image_path: Path to the image file.
            categories: List of category names (e.g., ["person", "car"]).

        Returns:
            List of bounding boxes in pixel coordinates.
        """
        image = Image.open(image_path).convert("RGB")
        w, h = image.size

        prompt = (
            "Locate all the instances that matches the following description: "
            + ", ".join(categories)
            + "."
        )
        answer = self._predict(image, prompt, **kwargs)
        return _parse_boxes(answer, w, h)

    def ground_text(
        self,
        image_path: str,
        phrase: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Locate specific text in an image (OCR grounding)."""
        return self.locate(image_path, phrase, task="text", **kwargs)

    def point(
        self,
        image_path: str,
        phrase: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Point to a region (returns center-point boxes)."""
        return self.locate(image_path, phrase, task="point", **kwargs)
