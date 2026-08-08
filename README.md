# GenVision

GenVision is a modular pose-to-video pipeline that turns recorded human motion into generated animation frames and a final composed video. The project combines computer vision, pose estimation, background removal, image composition, and diffusion-based generation.

## Example Outputs

Here are some examples of the pose estimation and generation pipeline in action:

| Pose Map & Original | Generated Character 1 | Generated Character 2 | Generated Character 3 |
|:---:|:---:|:---:|:---:|
| ![Original](assets/image_1.jpeg) | ![Character 1](assets/image_2.jpeg) | ![Character 2](assets/image_3.jpeg) | ![Character 3](assets/image_4.jpeg) |

### Demo Video

Here is a demo video showing the generated results:

[![Demo Video](assets/image_2.jpeg)](https://github.com/shr8769/gen-vision/blob/main/assets/demo_video.mp4)
*Click the image above to watch the demo video.*

## What This Project Does

The main pipeline in this repository does the following:

1. Records a short video from a camera and extracts individual frames.
2. Converts the raw frames into pose maps using OpenPose.
3. Generates stylized human frames from the pose maps with Stable Diffusion v1.5 + ControlNet.
4. Optionally uses IP-Adapter to keep the character appearance more consistent.
5. Removes backgrounds from generated frames with `rembg`.
6. Composes transparent characters onto a static background.
7. Assembles the final image sequence into a video.

This repository also includes SDXL comparison scripts, but those are for testing only and are not part of the main production flow.

## Main Pipeline Files

These are the scripts that make up the core project workflow:

- `scripts/new_video.py`: Records video from the camera and extracts raw frames.
- `scripts/pre_process.py`: Runs OpenPose on raw frames and creates pose maps plus overlay previews.
- `scripts/generate_frames.py`: Main Stable Diffusion v1.5 frame generation script with ControlNet and optional IP-Adapter.
- `scripts/remove_backgrounds.py`: Batch background removal for generated frames using `rembg`.
- `scripts/composition_video.py`: Composes transparent characters over a background and exports the final video.
- `scripts/ipadapter_test.py`: Main-project IP-Adapter batch test script for checking reference consistency.

## Test-Only Scripts

These files are for SDXL experimentation and quality comparison only:

- `scripts/test_sdxl.py`: Single-frame SDXL quality test and comparison against the SD v1.5 pipeline.
- `scripts/generate_frames_sdxl.py`: SDXL-based frame generator for testing higher-fidelity output.

## Requirements

The repository targets a Windows + NVIDIA CUDA setup with Python 3.8+.

### Core dependencies from `requirements.txt`

- `torch`, `torchvision`
- `diffusers`, `transformers`, `accelerate`
- `controlnet_aux`
- `opencv-python`, `Pillow`
- `ultralytics`
- `rembg`, `onnxruntime`
- `numpy`, `scipy`
- `huggingface-hub`, `safetensors`, `requests`
- `polars`, `psutil`, `matplotlib`, `pyyaml`, `packaging`, `jinja2`, `regex`

### Model and hardware notes

- CUDA GPU is required for practical generation speed.
- The project was tested on Windows 11 with an RTX 4060 8GB GPU.
- Stable Diffusion v1.5, ControlNet OpenPose, IP-Adapter, and rembg models are downloaded automatically on first run.
- Total disk usage for models and workspace can reach roughly 15-20 GB.

## Setup

1. Create and activate a virtual environment.
2. Install PyTorch with the CUDA build listed in `requirements.txt`.
3. Install the remaining dependencies.
4. Install IP-Adapter from source if you want appearance consistency.

Example setup commands:

```bash
python -m venv vision
.\vision\Scripts\activate
pip install torch==2.9.0+cu130 torchvision==0.21.0+cu130 --extra-index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install git+https://github.com/tencent-ailab/IP-Adapter.git
```

## Recommended Workflow

1. Record a source video and extract frames with `scripts/new_video.py`.
2. Generate pose maps with `scripts/pre_process.py`.
3. Generate animated frames with `scripts/generate_frames.py`.
4. Remove the background from the generated frames with `scripts/remove_backgrounds.py`.
5. Place the cutout subject on a chosen background and build the final video with `scripts/composition_video.py`.

## Notes On SDXL

`scripts/test_sdxl.py` and `scripts/generate_frames_sdxl.py` are kept as experimental/test scripts. They are useful for comparing output quality, but the main project is the SD v1.5-based pipeline above.

## Output Folders Used By The Scripts

- Raw video: `data/raw_video/`
- Extracted frames: `data/raw_frames/`
- Pose maps: `data/processed_frames/`
- Generated frames: `data/generated_frames/`
- Background-removed frames: `data/extracted/`
- Composition outputs: `data/composed_frames/`
- Final video: `data/final_animation.mp4`

## Current Project Summary

In short, this repository implements a full pose-to-video workflow: capture motion, estimate pose, generate stylized human frames, remove backgrounds, composite the subject into a scene, and export the final animation.