# scripts/test_sdxl.py
"""
SDXL 1.0 Quality Tester with IP-Adapter
Test single frame generation to compare quality vs SD v1.5
Measures render time and visual quality
"""

import os
import time
import torch
from PIL import Image
from diffusers import (
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler
)

print("="*70)
print("🎨 SDXL 1.0 QUALITY TESTER")
print("="*70)

class SDXLTester:
    
    def __init__(self, reference_image_path):
        """Initialize SDXL 1.0 with ControlNet and IP-Adapter."""
        
        # Check CUDA
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if self.device == "cpu":
            print("\n❌ CUDA required for SDXL!")
            print("   SDXL is too slow on CPU")
            return
        
        print(f"\n✅ CUDA Available")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # VRAM Warning
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if vram_gb < 10:
            print(f"\n⚠️  WARNING: SDXL typically needs 10-12GB VRAM")
            print(f"   Your GPU has {vram_gb:.1f}GB - may run out of memory!")
            print(f"   Will enable aggressive optimizations...")
        
        # Load ControlNet for SDXL
        print("\n🔄 Loading SDXL ControlNet (OpenPose)...")
        try:
            controlnet = ControlNetModel.from_pretrained(
                "thibaud/controlnet-openpose-sdxl-1.0",
                torch_dtype=torch.float16
            )
            print("✅ SDXL ControlNet loaded!")
        except Exception as e:
            print(f"❌ Failed to load SDXL ControlNet: {e}")
            print("\nTrying alternative model...")
            try:
                controlnet = ControlNetModel.from_pretrained(
                    "xinsir/controlnet-openpose-sdxl-1.0",
                    torch_dtype=torch.float16
                )
                print("✅ Alternative SDXL ControlNet loaded!")
            except Exception as e2:
                print(f"❌ Alternative also failed: {e2}")
                print("\n💡 Solution: Download ControlNet manually")
                print("   Model: thibaud/controlnet-openpose-sdxl-1.0")
                return
        
        # Load SDXL pipeline
        print("\n🔄 Loading SDXL 1.0 Base Model...")
        print("   (This is ~12GB download if first time)")
        
        try:
            self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                "stabilityai/stable-diffusion-xl-base-1.0",
                controlnet=controlnet,
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True
            ).to(self.device)
            
            print("✅ SDXL pipeline loaded!")
        except Exception as e:
            print(f"❌ Failed to load SDXL: {e}")
            return
        
        # Use better scheduler
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        
        # AGGRESSIVE memory optimizations for 8GB GPU
        print("\n🔧 Applying memory optimizations...")
        self.pipe.enable_attention_slicing(1)  # Maximum slicing
        self.pipe.enable_vae_slicing()
        self.pipe.enable_vae_tiling()          # SDXL-specific
        
        # Model CPU offload (moves parts to CPU when not in use)
        if vram_gb < 10:
            print("   ⚡ Enabling model CPU offload (slower but fits in VRAM)")
            self.pipe.enable_model_cpu_offload()
        
        print("✅ Optimizations applied!")
        
        # Try to load IP-Adapter for SDXL
        self.ip_adapter = None
        self.reference_image = None
        
        print("\n🔄 Loading IP-Adapter for SDXL...")
        print("   Note: SDXL IP-Adapter support is experimental")
        
        try:
            from ip_adapter import IPAdapterXL
            from huggingface_hub import hf_hub_download
            
            # Download SDXL IP-Adapter models
            image_encoder_path = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"
            ip_ckpt = hf_hub_download(
                repo_id="h94/IP-Adapter",
                filename="sdxl_models/ip-adapter_sdxl.bin",
                repo_type="model"
            )
            
            # Initialize IP-Adapter for SDXL
            self.ip_adapter = IPAdapterXL(
                self.pipe,
                image_encoder_path=image_encoder_path,
                ip_ckpt=ip_ckpt,
                device=self.device
            )
            
            # Load reference image
            if os.path.exists(reference_image_path):
                self.reference_image = Image.open(reference_image_path).convert("RGB")
                print(f"✅ IP-Adapter for SDXL loaded!")
                print(f"   Reference: {reference_image_path}")
            else:
                print(f"⚠️  Reference image not found: {reference_image_path}")
                print("   Will run without IP-Adapter")
        except ImportError:
            print("⚠️  IP-Adapter not installed or doesn't support SDXL")
            print("   Will run without IP-Adapter (prompt-based only)")
        except Exception as e:
            print(f"⚠️  IP-Adapter loading failed: {e}")
            print("   Will run without IP-Adapter")
    
    def generate_single_frame(
        self,
        pose_map_path,
        output_path,
        prompt="high quality, detailed, professional, clean, five fingers on each hand, accurate hand anatomy, normal hands",
        negative_prompt="blurry, distorted, deformed, low quality, pixelated, artifacts, watermark, text, extra limbs, malformed, extra fingers, missing fingers, fused fingers, mutated hands, poorly drawn hands, bad anatomy, wrong anatomy, six fingers, four fingers, three fingers, deformed hands",
        num_inference_steps=30,
        guidance_scale=7.5,
        seed=42,
        ip_adapter_scale=1.0
    ):
        """
        Generate a single test frame with SDXL.
        
        Returns:
            dict with timing information and success status
        """
        
        if self.device == "cpu":
            return {"success": False, "error": "CUDA required"}
        
        if not hasattr(self, 'pipe'):
            return {"success": False, "error": "Pipeline not loaded"}
        
        # Check pose map exists
        if not os.path.exists(pose_map_path):
            return {"success": False, "error": f"Pose map not found: {pose_map_path}"}
        
        # Load pose map
        print("\n" + "="*70)
        print("SDXL GENERATION TEST")
        print("="*70)
        print(f"\n📍 Pose map: {pose_map_path}")
        print(f"📍 Output: {output_path}")
        print(f"📍 Resolution: 1024x1024 (SDXL native)")
        print(f"📍 Steps: {num_inference_steps}")
        print(f"📍 Guidance: {guidance_scale}")
        print(f"📍 Seed: {seed}")
        
        pose_image = Image.open(pose_map_path).convert("RGB")
        
        # Resize to SDXL native resolution (1024x1024)
        # SDXL works best at 1024x1024
        if pose_image.size != (1024, 1024):
            print(f"\n🔄 Resizing pose map: {pose_image.size} → (1024, 1024)")
            pose_image = pose_image.resize((1024, 1024), Image.Resampling.LANCZOS)
        
        # Start timing
        start_time = time.time()
        
        try:
            print("\n⏳ Generating with SDXL 1.0...")
            print("   (This will take 45-60 seconds on RTX 4060)")
            
            # Generate with or without IP-Adapter
            if self.ip_adapter and self.reference_image:
                print(f"   Using IP-Adapter (scale={ip_adapter_scale})")
                
                # Resize reference image to 1024x1024 for SDXL
                ref_image = self.reference_image
                if ref_image.size != (1024, 1024):
                    ref_image = ref_image.resize((1024, 1024), Image.Resampling.LANCZOS)
                
                images = self.ip_adapter.generate(
                    pil_image=ref_image,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=pose_image,
                    num_samples=1,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    controlnet_conditioning_scale=1.0,
                    scale=ip_adapter_scale,
                    seed=seed
                )
                generated_image = images[0]
            else:
                print("   Using standard generation (no IP-Adapter)")
                
                # Standard SDXL generation
                generator = torch.Generator(device=self.device).manual_seed(seed)
                result = self.pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=pose_image,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    controlnet_conditioning_scale=1.0,
                    generator=generator,
                    height=1024,
                    width=1024
                )
                generated_image = result.images[0]
            
            # Stop timing
            end_time = time.time()
            render_time = end_time - start_time
            
            # Save image
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            generated_image.save(output_path, quality=95)
            
            # Print results
            print("\n" + "="*70)
            print("✅ GENERATION COMPLETE!")
            print("="*70)
            print(f"⏱️  Render time: {render_time:.2f} seconds")
            print(f"📊 Speed: {render_time/60:.2f} minutes per frame")
            print(f"📈 Estimated 100 frames: {(render_time * 100)/60:.1f} minutes ({(render_time * 100)/3600:.1f} hours)")
            print(f"💾 Saved: {output_path}")
            print(f"📐 Resolution: 1024x1024 pixels")
            
            # VRAM usage
            if torch.cuda.is_available():
                vram_used = torch.cuda.max_memory_allocated() / 1024**3
                print(f"💾 Peak VRAM: {vram_used:.2f} GB")
            
            return {
                "success": True,
                "render_time": render_time,
                "output_path": output_path,
                "vram_gb": vram_used if torch.cuda.is_available() else 0
            }
        
        except torch.cuda.OutOfMemoryError:
            print("\n❌ OUT OF MEMORY ERROR!")
            print("\n💡 Solutions:")
            print("   1. Close other GPU applications")
            print("   2. Reduce num_inference_steps to 20")
            print("   3. Use SD v1.5 instead (fits in 8GB)")
            print("   4. Upgrade to 12GB+ GPU")
            
            return {
                "success": False,
                "error": "Out of VRAM (need 10-12GB for SDXL)"
            }
        
        except Exception as e:
            end_time = time.time()
            print(f"\n❌ Generation failed: {e}")
            
            return {
                "success": False,
                "error": str(e),
                "partial_time": end_time - start_time
            }


def main():
    """Main execution."""
    
    print("\n" + "="*70)
    print("SDXL 1.0 vs SD v1.5 QUALITY COMPARISON")
    print("="*70)
    print("\nThis script will:")
    print("  1. Load SDXL 1.0 (~12GB download if first time)")
    print("  2. Load ControlNet OpenPose for SDXL")
    print("  3. Try to load IP-Adapter for SDXL (experimental)")
    print("  4. Generate single test frame")
    print("  5. Measure render time and VRAM usage")
    print("  6. Compare quality with SD v1.5 output")
    
    print("\n⚠️  REQUIREMENTS:")
    print("   - CUDA GPU (required)")
    print("   - 10-12GB VRAM (recommended)")
    print("   - 8GB VRAM (may work with optimizations)")
    print("   - ~15GB disk space (model downloads)")
    
    # Get reference image
    print("\n" + "="*70)
    print("REFERENCE IMAGE")
    print("="*70)
    reference_path = input("\nReference image path: ").strip().strip('"').strip("'")
    
    if not reference_path or not os.path.exists(reference_path):
        print(f"❌ Reference image not found: {reference_path}")
        print("   Will proceed without IP-Adapter")
        reference_path = None
    else:
        print(f"✅ Reference: {reference_path}")
    
    # Get pose map
    print("\n" + "="*70)
    print("POSE MAP")
    print("="*70)
    pose_path = input("\nPose map path: ").strip().strip('"').strip("'")
    
    if not pose_path or not os.path.exists(pose_path):
        print(f"❌ Pose map not found: {pose_path}")
        return
    
    print(f"✅ Pose map: {pose_path}")
    
    # Output path
    output_dir = r"C:\Users\Vijaya Kumar\Downloads\afml\data\sdxl_test"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "sdxl_test_output.png")
    
    # Optional: Custom settings
    print("\n" + "="*70)
    print("GENERATION SETTINGS")
    print("="*70)
    
    use_custom = input("\nUse custom settings? (y/n, default=n): ").strip().lower()
    
    if use_custom == 'y':
        try:
            steps = int(input("Inference steps (20-30 recommended for SDXL): ") or "30")
            guidance = float(input("Guidance scale (5-8 recommended for SDXL): ") or "7.5")
            ip_scale = float(input("IP-Adapter scale 0.0-1.0 (1.0=exact match): ") or "1.0")
        except:
            print("❌ Invalid input, using defaults")
            steps = 30
            guidance = 7.5
            ip_scale = 1.0
    else:
        steps = 30
        guidance = 7.5
        ip_scale = 1.0
    
    # Confirm before proceeding
    print("\n" + "="*70)
    print("READY TO START")
    print("="*70)
    print("\n📋 Summary:")
    print(f"   Model: SDXL 1.0 (1024x1024 native)")
    print(f"   Reference: {reference_path if reference_path else 'None (no IP-Adapter)'}")
    print(f"   Pose map: {pose_path}")
    print(f"   Output: {output_path}")
    print(f"   Steps: {steps}")
    print(f"   Guidance: {guidance}")
    if reference_path:
        print(f"   IP-Adapter scale: {ip_scale}")
    
    confirm = input("\nProceed with generation? (y/n): ").strip().lower()
    
    if confirm != 'y':
        print("\n❌ Cancelled")
        return
    
    # Initialize SDXL
    print("\n" + "="*70)
    print("INITIALIZING SDXL 1.0")
    print("="*70)
    
    tester = SDXLTester(reference_path if reference_path else "")
    
    if not hasattr(tester, 'pipe'):
        print("\n❌ SDXL initialization failed")
        return
    
    # Generate frame
    result = tester.generate_single_frame(
        pose_map_path=pose_path,
        output_path=output_path,
        num_inference_steps=steps,
        guidance_scale=guidance,
        seed=42,
        ip_adapter_scale=ip_scale if reference_path else 1.0
    )
    
    if result["success"]:
        print("\n" + "="*70)
        print("🎉 SUCCESS!")
        print("="*70)
        print(f"\n✅ SDXL test complete!")
        print(f"\n📊 COMPARISON DATA:")
        print(f"   SDXL render time: {result['render_time']:.2f} seconds")
        print(f"   SDXL VRAM usage: {result.get('vram_gb', 0):.2f} GB")
        print(f"   SDXL resolution: 1024x1024")
        print(f"\n   SD v1.5 typical: 15-20 seconds")
        print(f"   SD v1.5 VRAM: 6-7 GB")
        print(f"   SD v1.5 resolution: 512x512")
        print(f"\n   Speed ratio: {result['render_time']/17.5:.1f}x slower")
        print(f"   VRAM ratio: {result.get('vram_gb', 0)/6.5:.1f}x more")
        print(f"   Resolution: 4x more pixels")
        
        print(f"\n📁 Compare output files:")
        print(f"   SDXL: {output_path}")
        print(f"   SD v1.5: data/generated_frames/ (if you've run generate_frames.py)")
        
        print(f"\n💡 Quality comparison:")
        print(f"   Check: Hand anatomy, face details, textures, colors, sharpness")
        print(f"   SDXL should have: Better hands, richer details, vibrant colors")
        
    else:
        print("\n❌ Generation failed")
        print(f"   Error: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()
