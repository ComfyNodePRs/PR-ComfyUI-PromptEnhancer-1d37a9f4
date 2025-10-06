"""
Image-to-Image Prompt Enhancer Node for ComfyUI
Based on Hunyuan PromptEnhancer Img2Img model
"""

import logging
from typing import Tuple
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from .model_utils import get_model_path

logger = logging.getLogger(__name__)


class PromptEnhancerI2INode:
    """
    ComfyUI node for Image-to-Image prompt enhancement using Hunyuan PromptEnhancer.
    Enhances editing instructions based on input image context.
    """

    # Class-level cache for models
    _model_cache = {}

    def __init__(self):
        self.model = None
        self.processor = None
        self.current_model_name = None

    @classmethod
    def INPUT_TYPES(cls):
        """Define input parameters for the node"""
        return {
            "required": {
                "image": ("IMAGE",),  # ComfyUI image tensor
                "edit_instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Remove the watermark from the bottom",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "display": "slider",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 0.9,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "display": "slider",
                    },
                ),
                "max_new_tokens": (
                    "INT",
                    {"default": 2048, "min": 256, "max": 4096, "step": 256},
                ),
            },
            "optional": {
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "enhance_prompt"
    CATEGORY = "promptenhancer"

    def load_model(self, model_name: str = "promptenhancer-img2img"):
        """Load or retrieve cached model"""
        # Check if model is already loaded
        if model_name == self.current_model_name and self.model is not None:
            return

        # Check class-level cache
        if model_name in self._model_cache:
            logger.info(f"Using cached model: {model_name}")
            self.model, self.processor = self._model_cache[model_name]
            self.current_model_name = model_name
            return

        # Load model
        logger.info(f"Loading model: {model_name}")
        model_path = get_model_path(model_name, auto_download=True)

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(str(model_path))

        # Cache the model
        self._model_cache[model_name] = (self.model, self.processor)
        self.current_model_name = model_name
        logger.info(f"Model loaded successfully: {model_name}")

    def tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        """
        Convert ComfyUI image tensor to PIL Image.
        ComfyUI format: [B, H, W, C] with values in [0, 1]
        """
        # Take first image if batch
        if len(tensor.shape) == 4:
            tensor = tensor[0]

        # Convert to numpy and scale to [0, 255]
        np_image = tensor.cpu().numpy()
        np_image = (np_image * 255).clip(0, 255).astype(np.uint8)

        # Convert to PIL
        return Image.fromarray(np_image)

    @torch.inference_mode()
    def enhance_prompt(
        self,
        image: torch.Tensor,
        edit_instruction: str,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        system_prompt: str = "",
    ) -> Tuple[str]:
        """
        Enhance the editing instruction based on input image.

        Args:
            image: Input image tensor from ComfyUI
            edit_instruction: Original editing instruction
            temperature: Sampling temperature (0 = deterministic)
            top_p: Nucleus sampling parameter
            max_new_tokens: Maximum tokens to generate
            system_prompt: Optional custom system prompt

        Returns:
            Tuple containing the enhanced editing prompt
        """
        # Load model if needed
        self.load_model()

        # Use default system prompt if not provided
        if not system_prompt or system_prompt.strip() == "":
            system_prompt = (
                "请根据用户的输入图片和编辑指令，参考图片对编辑指令进行改写，"
                "要求非编辑区域保持不变。"
            )

        try:
            # Convert ComfyUI tensor to PIL Image
            pil_image = self.tensor_to_pil(image)

            # Save to temporary location (required by qwen_vl_utils)
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                pil_image.save(tmp.name)
                image_path = tmp.name

            # Format user prompt
            user_prompt = f"输入图片为:<image>,编辑指令为:{edit_instruction}"

            # Prepare messages
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image", "image": image_path},
                    ],
                },
            ]

            # Process with model
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.model.device)

            # Generate
            do_sample = temperature is not None and float(temperature) > 0
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature) if do_sample else None,
                do_sample=do_sample,
                top_p=float(top_p) if do_sample else None,
            )

            # Decode generated tokens
            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            enhanced_prompt = output_text[0]

            # Clean up temporary file
            try:
                import os

                os.unlink(image_path)
            except:
                pass

            logger.info("Prompt enhancement succeeded")
            return (enhanced_prompt,)

        except Exception as e:
            logger.exception(f"Prompt enhancement failed: {e}")
            logger.warning("Using original instruction")
            return (edit_instruction,)
