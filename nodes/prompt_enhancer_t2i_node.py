"""
Text-to-Image Prompt Enhancer Node for ComfyUI
Based on Hunyuan PromptEnhancer
"""

import re
import logging
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .model_utils import get_model_path

logger = logging.getLogger(__name__)


def replace_single_quotes(text):
    """
    Replace single quotes within words with double quotes, and convert
    curly single quotes to curly double quotes for consistency.
    """
    pattern = r"\B'([^']*)'\B"
    replaced_text = re.sub(pattern, r'"\1"', text)
    replaced_text = replaced_text.replace(
        "'",
        """)
    replaced_text = replaced_text.replace("'", """,
    )
    return replaced_text


class PromptEnhancerT2INode:
    """
    ComfyUI node for Text-to-Image prompt enhancement using Hunyuan PromptEnhancer.
    """

    # Class-level cache for models
    _model_cache = {}

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.current_model_name = None

    @classmethod
    def INPUT_TYPES(cls):
        """Define input parameters for the node"""
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {"multiline": True, "default": "A cat sitting on a table"},
                ),
                "model_name": (
                    ["promptenhancer-7b", "promptenhancer-32b"],
                    {"default": "promptenhancer-7b"},
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.7,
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
                    {"default": 512, "min": 64, "max": 2048, "step": 64},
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

    def load_model(self, model_name: str):
        """Load or retrieve cached model"""
        # Check if model is already loaded
        if model_name == self.current_model_name and self.model is not None:
            return

        # Check class-level cache
        if model_name in self._model_cache:
            logger.info(f"Using cached model: {model_name}")
            self.model, self.tokenizer = self._model_cache[model_name]
            self.current_model_name = model_name
            return

        # Load model
        logger.info(f"Loading model: {model_name}")
        model_path = get_model_path(model_name, auto_download=True)

        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), trust_remote_code=True
        )

        # Cache the model
        self._model_cache[model_name] = (self.model, self.tokenizer)
        self.current_model_name = model_name
        logger.info(f"Model loaded successfully: {model_name}")

    @torch.inference_mode()
    def enhance_prompt(
        self,
        prompt: str,
        model_name: str,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        system_prompt: str = "",
    ) -> Tuple[str]:
        """
        Enhance the input prompt using the model.

        Args:
            prompt: Original prompt to enhance
            model_name: Name of the model to use
            temperature: Sampling temperature (0 = deterministic)
            top_p: Nucleus sampling parameter
            max_new_tokens: Maximum tokens to generate
            system_prompt: Optional custom system prompt

        Returns:
            Tuple containing the enhanced prompt
        """
        # Load model if needed
        self.load_model(model_name)

        # Use default system prompt if not provided
        if not system_prompt or system_prompt.strip() == "":
            system_prompt = "你是一位图像生成提示词撰写专家，请根据用户输入的提示词，改写生成新的提示词，改写后的提示词要求：1 改写后提示词包含的主体/动作/数量/风格/布局/关系/属性/文字等 必须和改写前的意图一致； 2 在宏观上遵循“总-分-总”的结构，确保信息的层次清晰；3 客观中立，避免主观臆断和情感评价；4 由主到次，始终先描述最重要的元素，再描述次要和背景元素；5 逻辑清晰，严格遵循空间逻辑或主次逻辑，使读者能在大脑中重建画面；6 结尾点题，必须用一句话总结图像的整体风格或类型。"

        original_prompt = prompt

        try:
            # Prepare messages
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": original_prompt},
            ]

            # Tokenize
            tokenized_chat = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            inputs = tokenized_chat.to(self.model.device)

            # Generate
            do_sample = temperature is not None and float(temperature) > 0
            outputs = self.model.generate(
                inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=do_sample,
                temperature=float(temperature) if do_sample else None,
                top_p=float(top_p) if do_sample else None,
            )

            # Decode only new tokens
            generated_sequence = outputs[0]
            prompt_length = inputs.shape[-1]
            new_tokens = generated_sequence[prompt_length:]
            output_res = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

            # Parse output
            answer_pattern = r"<answer>(.*?)</answer>"
            answer_matches = re.findall(answer_pattern, output_res, re.DOTALL)

            if answer_matches:
                enhanced_prompt = answer_matches[0].strip()
            else:
                # Fallback: remove thinking tags and clean output
                output_clean = re.sub(r"<think>[\s\S]*?</think>", "", output_res)
                output_clean = output_clean.strip()
                enhanced_prompt = output_clean if output_clean else original_prompt

            # Clean up quotes
            enhanced_prompt = replace_single_quotes(enhanced_prompt)

            logger.info("Prompt enhancement succeeded")
            return (enhanced_prompt,)

        except Exception as e:
            logger.exception(f"Prompt enhancement failed: {e}")
            logger.warning("Using original prompt")
            return (original_prompt,)
