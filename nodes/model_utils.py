"""
Utility functions for model downloading and management
"""

import os
import logging
from pathlib import Path
from typing import Optional
from huggingface_hub import snapshot_download, hf_hub_download

logger = logging.getLogger(__name__)


def get_comfyui_models_path() -> Path:
    """
    Get the ComfyUI models directory path.
    Tries to find ComfyUI installation directory and returns models/prompt_enhancer path.

    Returns:
        Path: Path to models/prompt_enhancer directory
    """
    # Try to find ComfyUI directory
    current_dir = Path(__file__).resolve().parent.parent

    # Search upwards for ComfyUI directory
    for _ in range(5):  # Search up to 5 levels
        if (current_dir / "models").exists():
            models_dir = current_dir / "models" / "prompt_enhancer"
            models_dir.mkdir(parents=True, exist_ok=True)
            return models_dir
        current_dir = current_dir.parent

    # Fallback to a default location
    fallback_dir = Path.home() / ".cache" / "comfyui" / "models" / "prompt_enhancer"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    logger.warning(
        f"ComfyUI models directory not found, using fallback: {fallback_dir}"
    )
    return fallback_dir


def download_model_from_hf(
    repo_id: str,
    model_name: str,
    local_dir: Optional[Path] = None,
    force_download: bool = False,
) -> Path:
    """
    Download model from HuggingFace Hub if not already cached.

    Args:
        repo_id: HuggingFace repository ID (e.g., "tencent/HunyuanImage-2.1")
        model_name: Name of the model for local directory (e.g., "promptenhancer-7b")
        local_dir: Optional custom local directory. If None, uses ComfyUI models path
        force_download: Whether to force re-download even if cached

    Returns:
        Path: Local path to the downloaded model
    """
    if local_dir is None:
        base_dir = get_comfyui_models_path()
    else:
        base_dir = Path(local_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

    model_path = base_dir / model_name

    # Check if model already exists and has content
    if model_path.exists() and not force_download:
        # Check if directory has model files
        has_model_files = (
            any(model_path.glob("*.safetensors"))
            or any(model_path.glob("*.bin"))
            or (model_path / "config.json").exists()
        )

        if has_model_files:
            logger.info(f"Model already exists at: {model_path}")
            return model_path

    logger.info(f"Downloading model {repo_id} to {model_path}...")
    logger.info("This may take a while depending on your internet connection...")

    try:
        # Handle special case for HunyuanImage-2.1/reprompt
        if "HunyuanImage-2.1" in repo_id and "/reprompt" in repo_id:
            # Download specific folder from repo
            base_repo = repo_id.split("/reprompt")[0]
            downloaded_path = snapshot_download(
                repo_id=base_repo,
                allow_patterns=["reprompt/*"],
                local_dir=model_path.parent,
                local_dir_use_symlinks=False,
            )
            # Move reprompt contents to model_path
            reprompt_dir = Path(downloaded_path) / "reprompt"
            if reprompt_dir.exists():
                import shutil

                if model_path.exists():
                    shutil.rmtree(model_path)
                shutil.move(str(reprompt_dir), str(model_path))
        else:
            # Standard download
            snapshot_download(
                repo_id=repo_id,
                local_dir=model_path,
                local_dir_use_symlinks=False,
            )

        logger.info(f"Model downloaded successfully to: {model_path}")
        return model_path

    except Exception as e:
        logger.error(f"Failed to download model: {e}")
        raise RuntimeError(f"Failed to download model from {repo_id}: {e}")


# Model configurations
MODEL_CONFIGS = {
    "promptenhancer-7b": {
        "repo_id": "tencent/HunyuanImage-2.1/reprompt",
        "display_name": "PromptEnhancer 7B",
        "type": "t2i",
    },
    "promptenhancer-32b": {
        "repo_id": "PromptEnhancer/PromptEnhancer-32B",
        "display_name": "PromptEnhancer 32B",
        "type": "t2i",
    },
    "promptenhancer-img2img": {
        "repo_id": "PromptEnhancer/PromptEnhancer-Img2img-Edit",
        "display_name": "PromptEnhancer Img2Img",
        "type": "i2i",
    },
}


def get_model_path(model_name: str, auto_download: bool = True) -> Path:
    """
    Get or download model path.

    Args:
        model_name: Name of the model (e.g., "promptenhancer-7b")
        auto_download: Whether to automatically download if not found

    Returns:
        Path: Local path to the model

    Raises:
        ValueError: If model_name is not recognized
        RuntimeError: If model not found and auto_download is False
    """
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(MODEL_CONFIGS.keys())}"
        )

    config = MODEL_CONFIGS[model_name]
    models_dir = get_comfyui_models_path()
    model_path = models_dir / model_name

    # Check if model exists
    if model_path.exists() and any(model_path.iterdir()):
        return model_path

    if not auto_download:
        raise RuntimeError(
            f"Model not found at {model_path} and auto_download is disabled"
        )

    # Download model
    return download_model_from_hf(
        repo_id=config["repo_id"],
        model_name=model_name,
        local_dir=models_dir,
    )
