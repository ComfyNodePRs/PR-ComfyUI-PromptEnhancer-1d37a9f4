"""
ComfyUI-PromptEnhancer: Custom nodes for Hunyuan PromptEnhancer
Supports both Text-to-Image and Image-to-Image prompt enhancement
"""

from .nodes.prompt_enhancer_t2i_node import PromptEnhancerT2INode
from .nodes.prompt_enhancer_i2i_node import PromptEnhancerI2INode

NODE_CLASS_MAPPINGS = {
    "PromptEnhancerT2I": PromptEnhancerT2INode,
    "PromptEnhancerI2I": PromptEnhancerI2INode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptEnhancerT2I": "Prompt Enhancer (Text-to-Image)",
    "PromptEnhancerI2I": "Prompt Enhancer (Image-to-Image)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
