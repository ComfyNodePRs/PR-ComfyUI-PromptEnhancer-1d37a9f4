# Changelog

All notable changes to ComfyUI-PromptEnhancer will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2025-10-07

### Added
- Initial release of ComfyUI-PromptEnhancer
- Text-to-Image prompt enhancement node (PromptEnhancer T2I)
  - Support for promptenhancer-7b and promptenhancer-32b models
  - Configurable temperature, top_p, and max_new_tokens parameters
  - Custom system prompt support
  - Multi-language support (Chinese and English)
- Image-to-Image prompt enhancement node (PromptEnhancer I2I)
  - Visual context-aware prompt enhancement
  - Image editing instruction refinement
  - Support for promptenhancer-img2img model
- Automatic model downloading from HuggingFace Hub
  - Smart caching in ComfyUI standard model directory
  - Fallback to user cache directory if ComfyUI path not found
- Model caching system for faster subsequent loads
- Comprehensive documentation
  - Installation guide (INSTALL.md)
  - Usage examples (EXAMPLES.md)
  - Detailed README with troubleshooting
- pyproject.toml for modern Python packaging
- Requirements.txt for easy dependency installation

### Features
- Transform simple prompts into detailed, well-structured descriptions
- Enhance image editing instructions with visual context
- Automatic model management and downloading
- Multi-language support

### Technical Details
- Based on Hunyuan PromptEnhancer models
- Uses transformers library for model inference
- Supports bfloat16 precision for efficient memory usage
- Flash Attention 2 support for I2I model
- Device auto-mapping for optimal GPU utilization

## [Unreleased]

### Planned
- [ ] Model quantization options (GGUF support)

---

## Version History

### Version 1.0.0 (2025-10-07)
First public release with full T2I and I2I support.
