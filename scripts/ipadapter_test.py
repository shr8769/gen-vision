# method1_ipadapter_test.py
"""
Method 1: IP-Adapter for FULL body transfer (clothing + appearance)
Best for: Preserving EVERYTHING (face, body, clothes, style)
Speed: Slow (8-10 sec per image)
VRAM: 10GB+
"""

import torch
from PIL import Image
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler
)
from ip_adapter import IPAdapter
from huggingface_hub import hf_hub_download
import os

def test_ipadapter_animation(
    reference_image_path,
    pose_map_path,
    output_dir=None,
    num_images=50
):
    """
    Test IP-Adapter for full-body character animation.
    Generates multiple images with same reference and pose to see variations.
    Preserves: Face, body, clothing, style - EVERYTHING!
    """
    
    print("="*70)
    print("METHOD 1: IP-ADAPTER (Full Body Transfer)")
    print("="*70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        print("❌ CUDA required!")
        return
    
    print(f"\n✅ Using: {torch.cuda.get_device_name(0)}")
    print("   This will take 8-10 seconds per image...")
    
    # Load reference image
    print("\n📸 Loading reference image...")
    if not os.path.exists(reference_image_path):
        print(f"❌ Reference image not found: {reference_image_path}")
        return
    reference_image = Image.open(reference_image_path).convert("RGB")
    print(f"   Size: {reference_image.size}")
    
    # Load pose map
    print("\n🎭 Loading pose map...")
    if not os.path.exists(pose_map_path):
        print(f"❌ Pose map not found: {pose_map_path}")
        return
    pose_map = Image.open(pose_map_path).convert("RGB")
    print(f"   Size: {pose_map.size}")
    
    # Load ControlNet
    print("\n🔄 Loading ControlNet...")
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_openpose",
        torch_dtype=torch.float16
    )
    
    # Load SD pipeline
    print("🔄 Loading Stable Diffusion...")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None
    ).to(device)
    
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    
    # Load IP-Adapter
    print("🔄 Loading IP-Adapter...")
    
    # Auto-download IP-Adapter model from Hugging Face (same as generate_frames.py)
    image_encoder_path = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    ip_ckpt = hf_hub_download(
        repo_id="h94/IP-Adapter", 
        filename="models/ip-adapter_sd15.bin",
        repo_type="model"
    )
    
    # Initialize IP-Adapter (same class as generate_frames.py)
    ip_model = IPAdapter(
        pipe,
        image_encoder_path=image_encoder_path,
        ip_ckpt=ip_ckpt,
        device=device
    )
    
    print("✅ All models loaded!")
    
    # Create output directory
    if output_dir is None:
        output_dir = r"C:\Users\Vijaya Kumar\Downloads\afml\data\ipadapter_batch_test"
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📁 Output directory: {output_dir}")
    
    # Generate multiple images
    print(f"\n🎨 Generating {num_images} images with same reference and pose...")
    print("   This will show variations in the generation process")
    print(f"   Estimated time: {num_images * 8}-{num_images * 10} seconds")
    
    for i in range(num_images):
        print(f"\n[{i+1}/{num_images}] Generating image...")
        
        # Generate with same seed to see if results are identical
        images = ip_model.generate(
            pil_image=reference_image,
            prompt="character in new pose, full body, same clothing, same style, high quality",
            negative_prompt="different person, different clothes, blurry, distorted",
            image=pose_map,
            num_samples=1,
            num_inference_steps=30,
            guidance_scale=7.5,
            controlnet_conditioning_scale=1.0,
            scale=0.7,  # IP-Adapter strength (0.5-0.8 for full body)
            seed=42  # Same seed for all images
        )
        
        result = images[0]
        output_path = os.path.join(output_dir, f"generated_{i+1:03d}.png")
        result.save(output_path)
        print(f"   ✅ Saved: {output_path}")
    
    print(f"\n✅ All {num_images} images generated!")
    print(f"📊 Output directory: {output_dir}")
    print("\n📊 Analysis:")
    print(f"   ✅ Generated {num_images} images")
    print("   ✅ Same reference image used for all")
    print("   ✅ Same pose map used for all")
    print("   ✅ Same seed (42) used for all - images should be IDENTICAL")
    print("   ✅ Compare images to verify reproducibility")


if __name__ == "__main__":
    # Get user input
    print("\n" + "="*70)
    print("IP-ADAPTER BATCH TEST (50 Variations)")
    print("="*70)
    
    ref_path = input("\nReference image path: ").strip().strip('"').strip("'")
    pose_path = input("Pose map path: ").strip().strip('"').strip("'")
    
    # Optional: custom number of images
    custom_num = input("\nNumber of images to generate (default: 50): ").strip()
    num_images = int(custom_num) if custom_num else 50
    
    # Optional: custom output directory
    custom_output = input(f"\nOutput directory (default: data/ipadapter_batch_test): ").strip().strip('"').strip("'")
    output_dir = custom_output if custom_output else None
    
    test_ipadapter_animation(ref_path, pose_path, output_dir, num_images)