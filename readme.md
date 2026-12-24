


# ComfyUI Hunyuan3D Wrapper (Zero-C++ & Low-VRAM Edition)

December 23 2026

A **zero-C++**, low-VRAM fork of [kijai/ComfyUI-Hunyuan3DWrapper](https://github.com) featuring a pure-PyTorch barycentric rasterizer and memory-efficient chunked attention—enabling high-resolution Hunyuan3D-2 multi-view texturing on **4GB–6GB GPUs** (including Pascal/GTX 10-series cards) with **no Visual Studio, CUDA toolkit, or wheel compilation required**.

## Why This Fork Exists

While shape generation for Hunyuan3D-2 can already run on modest hardware via GGUF models, the official texturing pipeline (`hunyuan3d-paint-v2-0`) blocks most entry-level and Windows users for two reasons:
1. **Hard C++/CUDA Compilation Dependencies:** Compiling `custom_rasterizer` and `mesh_processor` requires matching Visual Studio Build Tools, `nvcc`, and PyTorch CUDA versions—a frequent point of failure on portable ComfyUI setups.
2. **High Peak VRAM Spikes (8GB–12GB+):** Unchunked 6-view cross-attention (`24,576 × 24,576` token matrices) and batched CFG forward passes trigger immediate `CUDA Out of Memory` errors on 4GB and 6GB GPUs.

This fork solves both problems while preserving 100% visual parity with the original texturing pipeline.

## Key Improvements Over the Original

* **Zero C++ / Zero Compilation (`hy3dgen/texgen/differentiable_renderer/render.py`):**
  * Replaced the compiled `custom_rasterizer` C++/CUDA extension with a vectorized, chunked **pure-PyTorch barycentric rasterizer** and Z-buffer resolver.
  * Works out of the box on standard portable ComfyUI installations—no `setup.py build`, no `custom_rasterizer` wheel, and no C++ compiler needed.
* **Ultra-Low VRAM Support (`0.5 GB` to `4.6 GB` Peak VRAM):**
  * **Memory-Efficient Chunked Attention (`MemoryEfficientChunkedAttnProcessor`):** Processes multi-view and reference-view attention in 512-token query chunks, eliminating the `2.25 GB` attention allocation spike on Pascal (GTX 10-series) and low-VRAM cards.
  * **Sequential CFG Passes & View-by-View VAE Encoding/Slicing:** Splits unconditional and conditional UNet passes and encodes/decodes multi-view maps one view at a time.
  * **Selectable `vram_mode` (`auto`, `4gb_sequential`, `6gb_model_offload`):** Automatically selects `4gb_sequential` on GPUs with `≤ 5.5 GB` VRAM and `6gb_model_offload` on `6GB+` GPUs.
* **Faster Inference & Lighter Model Footprint:**
  * **Reference UNet Caching (`_ref_cache`):** Caches `unet_dual` reference conditioning across all denoising steps instead of recomputing it on every step.
  * **Skipped Unused Text Encoder & Tokenizer:** `HunyuanPaintPipeline` uses learned visual embeddings (`learned_text_clip_gen`), saving **1.36 GB** of disk download and system RAM.
* **Native ComfyUI 3D Node Integration:**
  * Added a direct `model_3d` (`FILE_3D_GLB`) output to **`Hy3D Apply Texture`**, allowing direct connection to ComfyUI's built-in **`Save 3D Model`** and **`Preview 3D`** nodes.

## Tested Hardware & Benchmarks (GTX 1060 6GB / 16GB RAM)

Tested with `hunyuan3d-paint-v2-0-turbo` (8 steps, `512×512` views, `1024×1024` UV texture, 20k-face mesh):

| VRAM Mode | Peak VRAM | Total Workflow Time | Notes |
| :--- | :--- | :--- | :--- |
| **`4gb_sequential`** | **~0.5 GB** | ~147s | Safe for **4GB GPUs** or running alongside GGUF shape models |
| **`6gb_model_offload`** | **~4.6 GB** | ~112s | Default (`auto`) on **6GB+ GPUs** for faster denoising |

## Installation

1. Clone this repository into your `ComfyUI/custom_nodes/` folder:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com
   ```
2. Install the standard Python dependencies (no C++ compiler required):
   ```bash
   pip install -r requirements.txt
   ```
   *(On portable Windows ComfyUI, run `python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-Hunyuan3DWrapper\requirements.txt`.)*

## Manual Model Download (Optional — Saves 1.36 GB)

`(Down)Load Hy3D PaintModel` will download the model automatically on first run, or you can place the files manually into `ComfyUI/models/diffusers/hunyuan3d-paint-v2-0-turbo/` (or `hunyuan3d-paint-v2-0/`) from [tencent/Hunyuan3D-2](https://huggingface.co).

Because this fork bypasses the unused CLIP text encoder and tokenizer, you **only** need:
* `model_index.json`
* `feature_extractor/preprocessor_config.json`
* `scheduler/scheduler_config.json`
* `unet/config.json` and `unet/diffusion_pytorch_model.safetensors` *(skip `.bin`)*
* `vae/config.json` and `vae/diffusion_pytorch_model.safetensors` *(can be taken from `hunyuan3d-paint-v2-0/vae/`)*

## Example Workflow

An example workflow (`workflow_penguin_native3d.json`) is included in the repository demonstrating:
1. Loading an untextured mesh via **`Hy3D Upload Mesh`** and generating clean UVs with **`Hy3D Mesh UV Wrap`**.
2. Removing background halos cleanly with **BiRefNet + `GrowMask` (`-3`)** onto a pure white background for crisp side-view texturing.
3. Rendering control maps, generating multi-view textures with **`(Down)Load Hy3D PaintModel`**, baking UVs, and exporting directly via ComfyUI's native **`Save 3D Model`** node.

<img width="1375" height="593" alt="image" src="https://github.com/user-attachments/assets/38ce81ae-98e5-4af1-a78a-36782dc7c769" />

## Credits & Acknowledgments

* **[Tencent Hunyuan3D-2](https://github.com):** Original Hunyuan3D-2 architecture, weights, and multi-view paint pipeline.
* **[Kijai (`ComfyUI-Hunyuan3DWrapper`)](https://github.com):** Modular ComfyUI node wrapper and FP16 loading pipeline that made this port possible.
* **Google Gemini:** Co-engineered the pure-PyTorch barycentric rasterizer replacement, 512-token chunked attention processor, sequential CFG offloading fixes, and reference UNet caching.











---

### Original Documentation (legacy workflow)

# ComfyUI wrapper for [Hunyuan3D-2](https://github.com/Tencent/Hunyuan3D-2)

![image](https://github.com/user-attachments/assets/a5fcd4e1-f9d1-4c21-b299-c9af85dee163)

## Models
Main model, original: https://huggingface.co/tencent/Hunyuan3D-2/blob/main/hunyuan3d-dit-v2-0/model.ckpt

Converted to .safetensors: https://huggingface.co/Kijai/Hunyuan3D-2_safetensors

to `ComfyUI/models/diffusion_models/`

Rest of the models are diffusers models, so they are wrapped and autodownloaded for now. Very new version of ComyUI is also required for the Preview3D -node.

---

# Installation
Dependencies, in your python env:

`pip install -r requirements.txt`

or with portable:

`python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-Hunyuan3DWrapper\requirements.txt`


For the texturegen part compilation is needed, I have included my compilations as a wheel for the rasterizer, and compiled .pyd for the mesh_processor (already in place), these are compiled for:

**Windows 11 python 3.12 cu126 (works with torch build on 124)**

You would do `pip install wheels\custom_rasterizer-0.1-cp312-cp312-win_amd64.whl`

or with portable (in `ComfyUI_windows_portable` -folder):
`python_embeded\python.exe -m pip install ComfyUI\custom_nodes\ComfyUI-Hunyuan3DWrapper\wheels\custom_rasterizer-0.1-cp312-cp312-win_amd64.whl`

**Windows 11 python 3.12 torch 2.6.0 + cu126**
Current latest portable was updated to use pytorch 2.6.0, for this you should use new wheel:
`python_embeded\python.exe -m pip install ComfyUI\custom_nodes\ComfyUI-Hunyuan3DWrapper\wheels\custom_rasterizer-0.1.0+torch260.cuda126-cp312-cp312-win_amd64.whl`

This was tested to work on latest ComfyUI portable install

---

## If this doesn't work or there isn't a suitable wheel available for your system. you need to compile yourself:

Rasterizer, to build and install:

```
cd hy3dgen/texgen/custom_rasterizer
python setup.py install
```

**If you are using the portable ComfyUI installation:**
For example (check the paths on your system):
```
cd C:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI-Hunyuan3DWrapper\hy3dgen\texgen\custom_rasterizer
C:\ComfyUI_windows_portable\python_embeded\python.exe -m pip install .
```

If you get an error about Python.h missing, refer to the instructions here as it's the same compilation issue (you don't need Triton itself):

https://github.com/woct0rdho/triton-windows?tab=readme-ov-file#8-special-notes-for-comfyui-with-embeded-python


Or build with `python setup.py bdist_wheel` which creates the .whl file to the dist -subfolder, which you then would pip install to your python environment. 
End result needs to be `custom_rasterizer_kernel*.pyd` file and `custom_rasterizer` folder in your python environments `site-packages` folder.

---

For the mesh_processor extension the build command would be this:
```
cd hy3dgen/texgen/differentiable_renderer
python_embeded\python.exe setup.py build_ext --inplace
```
This file is supposed to be in that very folder. It is only used for the vertex inpainting, if this file doesn't exist the fallback is run on cpu and is much slower. The vertex inpainting is on it's own node and in the worst case can just be bypassed, downside would be worse filling of the textures.

Again, with portable you should use the embedded python to run the commands.

---

# Update:

## Added [BPT](https://github.com/whaohan/bpt)

**This has some hefty requirements, fully optional, install at your own discretion**
```
cd ComfyUI-Hunyuan3DWrapper\hy3dgen\shapegen\bpt
pip install -r requirements.txt
```

## Installation with portable ComfyUI:
from the portable's root directory:
`python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-Hunyuan3DWrapper\hy3dgen\shapegen\bpt\requirements.txt`

Download weights <https://huggingface.co/whaohan/bpt/blob/refs%2Fpr%2F1/bpt-8-16-500m.pt>

Copy `bpt-8-16-500m.pt` to `ComfyUI-Hunyuan3DWrapper-main\hy3dgen\shapegen\bpt`

# Xatlas upgrade procedure to fix UV wrapping high poly meshes

`python_embeded\python.exe -m pip uninstall xatlas`

in the portable root folder (`ComfyUI_windows_portable`):

`git clone --recursive https://github.com/mworchel/xatlas-python.git`

`cd .\xatlas-python\extern`

delete `xatlas` folder 

`git clone --recursive https://github.com/jpcy/xatlas`

in `xatlas-python\extern\xatlas\source\xatlas` modify `xatlas.cpp`

change line 6774: `#if 0` to `//#if 0`

change line 6778: `#endif` to `//#endif`

Finally go back to portable root (`ComfyUI_windows_portable`) folder:

`.\python_embeded\python.exe -m pip install .\xatlas-python\`

---
