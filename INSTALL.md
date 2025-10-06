# Installation Guide

This guide provides detailed installation instructions for ComfyUI-PromptEnhancer.

## Prerequisites

Before installing, ensure you have:
- Python 3.9 or higher
- ComfyUI installed and working
- CUDA-capable GPU (recommended: 8GB+ VRAM)
- ~20GB free disk space (for the 7B model)

## ⚠️ Important: Install flash-attn First

The **Image-to-Image Prompt Enhancer** node requires `flash-attn`. Install it before installing the custom nodes:

```bash
pip install flash-attn --no-build-isolation
```

> **Note**: This requires CUDA and may take 5-10 minutes to compile. Make sure you have a compatible PyTorch and CUDA setup.

## Installation Methods

### Method 1: ComfyUI Manager (Easiest)

1. **Install ComfyUI Manager** (if not already installed):
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ltdrdata/ComfyUI-Manager.git
   ```

2. **Restart ComfyUI**

3. **Install PromptEnhancer**:
   - In ComfyUI, click on "Manager" button
   - Click "Install Custom Nodes"
   - Search for "PromptEnhancer"
   - Click "Install"
   - Restart ComfyUI

### Method 2: Git Clone (Recommended for Developers)

1. **Navigate to custom_nodes directory**:
   ```bash
   cd ComfyUI/custom_nodes/
   ```

2. **Clone the repository**:
   ```bash
   git clone https://github.com/ryan-seungyong-lee/ComfyUI-PromptEnhancer.git
   cd ComfyUI-PromptEnhancer
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   
   Or if you're using a virtual environment:
   ```bash
   # Activate your ComfyUI virtual environment first
   source /path/to/comfyui/venv/bin/activate  # Linux/Mac
   # or
   \path\to\comfyui\venv\Scripts\activate  # Windows
   
   # Then install
   pip install -r requirements.txt
   ```

4. **Restart ComfyUI**

### Method 3: Manual Installation

1. **Download the repository**:
   - Go to https://github.com/ryan-seungyong-lee/ComfyUI-PromptEnhancer
   - Click "Code" → "Download ZIP"
   - Extract the ZIP file

2. **Move to custom_nodes**:
   - Move the extracted folder to `ComfyUI/custom_nodes/ComfyUI-PromptEnhancer/`

3. **Install dependencies**:
   ```bash
   cd ComfyUI/custom_nodes/ComfyUI-PromptEnhancer
   pip install -r requirements.txt
   ```

4. **Restart ComfyUI**

## Verifying Installation

1. Start ComfyUI
2. Right-click on the canvas → "Add Node"
3. Look for the "promptenhancer" category
4. You should see two nodes:
   - "Prompt Enhancer (Text-to-Image)"
   - "Prompt Enhancer (Image-to-Image)"

If you see these nodes, the installation was successful!

## Model Download

Models are downloaded automatically on first use. However, you can pre-download them:

### Automatic Download (Recommended)

Simply use the nodes in ComfyUI. The models will be downloaded automatically to:
```
ComfyUI/models/prompt_enhancer/
├── promptenhancer-7b/
├── promptenhancer-32b/  (if used)
└── promptenhancer-img2img/  (if used)
```

### Manual Pre-download

If you prefer to download models manually:

**Install huggingface-cli** (if not already installed):
```bash
pip install huggingface-hub
```

**Download models**:

```bash
# Navigate to ComfyUI models directory
cd ComfyUI/models
mkdir -p prompt_enhancer
cd prompt_enhancer

# Download 7B model (recommended, ~13GB)
huggingface-cli download tencent/HunyuanImage-2.1 \
  --include "reprompt/*" \
  --local-dir promptenhancer-7b

# Optional: Download 32B model (high quality, ~64GB)
huggingface-cli download PromptEnhancer/PromptEnhancer-32B \
  --local-dir promptenhancer-32b

# Optional: Download Img2Img model (~30GB)
huggingface-cli download PromptEnhancer/PromptEnhancer-Img2img-Edit \
  --local-dir promptenhancer-img2img
```

## Troubleshooting

### Issue: Nodes don't appear in ComfyUI

**Solution:**
1. Check console output for errors
2. Ensure all dependencies are installed
3. Try restarting ComfyUI completely (not just refresh)
4. Check that the folder structure is correct:
   ```
   ComfyUI/custom_nodes/ComfyUI-PromptEnhancer/
   ├── __init__.py
   ├── nodes/
   │   ├── __init__.py
   │   ├── prompt_enhancer_t2i_node.py
   │   ├── prompt_enhancer_i2i_node.py
   │   └── model_utils.py
   └── requirements.txt
   ```

## Updating

### Using ComfyUI Manager

1. Open ComfyUI Manager
2. Click "Update All" or find ComfyUI-PromptEnhancer and click "Update"
3. Restart ComfyUI

### Using Git

```bash
cd ComfyUI/custom_nodes/ComfyUI-PromptEnhancer
git pull
pip install -r requirements.txt --upgrade
```

## Uninstallation

### Using ComfyUI Manager

1. Open ComfyUI Manager
2. Find ComfyUI-PromptEnhancer
3. Click "Uninstall"
4. Restart ComfyUI

### Manual Uninstallation

```bash
rm -rf ComfyUI/custom_nodes/ComfyUI-PromptEnhancer
# Optionally remove models (they're large)
rm -rf ComfyUI/models/prompt_enhancer
```

## Next Steps

After installation:
1. Read the [README.md](README.md) for usage examples
2. Try the example workflows

## Getting Help

If you encounter issues:
1. Check this installation guide
2. Read the troubleshooting section
3. Check [GitHub Issues](https://github.com/ryan-seungyong-lee/ComfyUI-PromptEnhancer/issues)
4. Create a new issue with:
   - Your OS and Python version
   - ComfyUI version
   - Full error message
   - Steps to reproduce
