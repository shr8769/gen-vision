# scripts/generate_frames_fixed.py
"""
FIXED: Generate SINGLE person only (no background people)
Key fixes: Strong negative prompts, higher guidance, ControlNet strength
"""

import os
import re
import torch
from PIL import Image
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler
)

try:
    from ip_adapter import IPAdapter
    IP_ADAPTER_AVAILABLE = True
except ImportError:
    IP_ADAPTER_AVAILABLE = False
    print("⚠️  ip_adapter not found. Install: pip install ip_adapter")


class FrameGeneratorFixed:
    
    def __init__(self, use_ip_adapter=False, reference_image_path=None):
        """Initialize with CUDA support and optional IP-Adapter."""
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_ip_adapter = use_ip_adapter
        self.reference_image_path = reference_image_path
        
        print("="*70)
        print("🎨 FIXED FRAME GENERATOR (Single Person Only)")
        print("="*70)
        
        if self.device == "cuda":
            print(f"\n✅ CUDA Available")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("\n⚠️  CUDA not available - using CPU (VERY slow)")
            return
        
        # Load ControlNet
        print("\n🔄 Loading ControlNet (OpenPose)...")
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_openpose",
            torch_dtype=torch.float16
        )
        print("✅ ControlNet loaded!")
        
        # Load Stable Diffusion pipeline
        print("\n🔄 Loading Stable Diffusion v1.5...")
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None
        ).to(self.device)
        
        # Use better scheduler
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        
        # Memory optimizations
        self.pipe.enable_attention_slicing()
        self.pipe.enable_vae_slicing()
        
        print("✅ Pipeline loaded and optimized!")
        
        # Initialize IP-Adapter if requested
        self.ip_adapter = None
        self.reference_image = None
        
        if use_ip_adapter and reference_image_path:
            if not IP_ADAPTER_AVAILABLE:
                print("\n⚠️  IP-Adapter not available")
                self.use_ip_adapter = False
                return
            
            try:
                print("\n🔄 Loading IP-Adapter...")
                
                from huggingface_hub import hf_hub_download
                
                image_encoder_path = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
                ip_ckpt = hf_hub_download(
                    repo_id="h94/IP-Adapter", 
                    filename="models/ip-adapter_sd15.bin",
                    repo_type="model"
                )
                
                self.ip_adapter = IPAdapter(
                    self.pipe, 
                    image_encoder_path=image_encoder_path,
                    ip_ckpt=ip_ckpt,
                    device=self.device
                )
                
                if os.path.exists(reference_image_path):
                    self.reference_image = Image.open(reference_image_path).convert("RGB")
                    print(f"✅ IP-Adapter loaded!")
                    print(f"   Reference: {reference_image_path}")
                else:
                    print(f"⚠️  Reference not found: {reference_image_path}")
                    self.use_ip_adapter = False
            except Exception as e:
                print(f"⚠️  IP-Adapter failed: {e}")
                self.use_ip_adapter = False
    
    @staticmethod
    def numerical_sort(file_list):
        """Sort files numerically."""
        def extract_number(filename):
            numbers = re.findall(r'\d+', filename)
            return int(numbers[0]) if numbers else 0
        return sorted(file_list, key=extract_number)
    
    def generate_frames(
        self,
        pose_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\processed_frames",
        output_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\generated_frames",
        num_frames=None,
        single_pose_path=None,
        
        # ✅ OPTIMIZED PROMPT (Short, focused, under 77 tokens)
        prompt=(
            "single person, solo, full body, centered, "
            "empty hands, five fingers each hand, "
            "pure white background, no shadows, shadowless, "
            "floating, no ground, flat lighting, "
            "high quality, 8k"
        ),

        # ✅ OPTIMIZED NEGATIVE PROMPT (Short, focused, under 77 tokens)
        negative_prompt=(
            "multiple people, crowd, group, two people, "
            "holding object, phone, bag, "
            "shadow, leg shadow, ground shadow, floor shadow, "
            "background, colored background, scenery, floor, ground, "
            "extra fingers, six fingers, bad hands, deformed, "
            "blurry, low quality"
        ),
        
        # 🔥 CRITICAL SETTINGS FOR WHITE BACKGROUND
        num_inference_steps=40,  
        guidance_scale=11.0,    
        controlnet_conditioning_scale=1.2, 
        seed=42,
        ip_adapter_scale=0.6 
    ):
        """
        Generate SINGLE person images with WHITE BACKGROUND from pose maps.
        
        KEY FIXES:
        1. Much stronger negative prompts blocking multiple people
        2. MAXIMUM guidance_scale (11.0) for white background control
        3. Higher controlnet_conditioning_scale (1.2) for pose control
        4. More inference steps (40) for quality
        5. REDUCED IP-Adapter scale (0.6) - character appearance but allows white bg
        
        CRITICAL FOR WHITE BACKGROUND:
        - IP-Adapter scale at 0.6 (not 1.0) allows prompt to control background
        - Strong white background prompts
        - Strong negative prompts blocking colored backgrounds
        - High guidance scale (11.0) for strict prompt following
        """
        
        if self.device == "cpu":
            print("\n❌ CUDA required!")
            return
        
        print("\n" + "="*70)
        print("🔥 FIXED GENERATION CONFIGURATION")
        print("="*70)
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Get pose files
        if single_pose_path:
            if not os.path.exists(single_pose_path):
                print(f"\n❌ Pose map not found: {single_pose_path}")
                return
            
            pose_files = [os.path.basename(single_pose_path)]
            pose_dir = os.path.dirname(single_pose_path)
            print(f"\n🎯 SINGLE POSE TEST MODE")
            print(f"   Pose: {single_pose_path}")
        else:
            all_files = [
                f for f in os.listdir(pose_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            
            all_files = self.numerical_sort(all_files)
            
            if not all_files:
                print(f"\n❌ No pose maps in {pose_dir}")
                return
            
            if num_frames is not None:
                pose_files = all_files[:num_frames]
                print(f"\n📊 Generating: {len(pose_files)} / {len(all_files)} frames")
            else:
                pose_files = all_files
                print(f"\n📊 Generating: ALL {len(pose_files)} frames")
        
        print(f"   Device: {self.device.upper()}")
        print(f"   Steps: {num_inference_steps} (higher = better control)")
        print(f"   Guidance: {guidance_scale} (INCREASED for single person)")
        print(f"   ControlNet Scale: {controlnet_conditioning_scale} (INCREASED for pose accuracy)")
        print(f"   Seed: {seed}")
        print(f"   IP-Adapter: {'✅ Enabled' if self.use_ip_adapter else '❌ Disabled'}")
        if self.use_ip_adapter:
            print(f"   IP Scale: {ip_adapter_scale}")
        
        print(f"\n🔥 KEY FIXES:")
        print(f"   ✅ Strong negative prompts blocking multiple people")
        print(f"   ✅ Higher guidance scale (9.5) for prompt adherence")
        print(f"   ✅ Higher ControlNet scale (1.2) for pose control")
        print(f"   ✅ Explicit 'one person, solo, alone' in prompt")
        
        # Generate frames
        for i, filename in enumerate(pose_files):
            try:
                pose_path = os.path.join(pose_dir, filename)
                pose_image = Image.open(pose_path).convert("RGB")
                
                print(f"\n🎨 [{i+1}/{len(pose_files)}] Generating: {filename}")
                
                if self.use_ip_adapter and self.reference_image and self.ip_adapter:
                    # With IP-Adapter
                    images = self.ip_adapter.generate(
                        pil_image=self.reference_image,
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=pose_image,
                        num_samples=1,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        controlnet_conditioning_scale=controlnet_conditioning_scale,
                        scale=ip_adapter_scale,
                        seed=seed
                    )
                    generated_image = images[0]
                else:
                    # Without IP-Adapter (standard generation)
                    generator = torch.Generator(device=self.device).manual_seed(seed)
                    result = self.pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=pose_image,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        controlnet_conditioning_scale=controlnet_conditioning_scale,
                        generator=generator
                    )
                    generated_image = result.images[0]
                
                # Save
                output_path = os.path.join(output_dir, filename)
                generated_image.save(output_path, quality=95)
                
                print(f"   ✅ Saved: {output_path}")
                
                # Clear cache
                if (i + 1) % 10 == 0:
                    torch.cuda.empty_cache()
            
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        self._print_summary(len(pose_files), output_dir)
    
    def _print_summary(self, total, output_dir):
        """Print summary."""
        
        print("\n" + "="*70)
        print("GENERATION SUMMARY")
        print("="*70)
        print(f"  Total: {total}")
        print(f"  Output: {output_dir}")
        print("\n🔥 FIXES APPLIED:")
        print("  ✅ Strong anti-multiple-people prompts")
        print("  ✅ Higher guidance scale (9.5)")
        print("  ✅ Higher ControlNet scale (1.2)")
        print("  ✅ More inference steps (35)")
        print("="*70)


def main():
    """Main with fixed settings."""
    
    print("\n" + "="*70)
    print("🔥 FIXED GENERATOR - SINGLE PERSON ONLY")
    print("="*70)
    
    # IP-Adapter setup
    use_ip = input("\nUse IP-Adapter? (RECOMMENDED - y/n): ").strip().lower()
    
    reference_path = None
    single_pose = None
    
    if use_ip == 'y':
        print("\n📸 Reference Image (animated character):")
        reference_path = input("Path: ").strip().strip('"').strip("'")
        
        if not reference_path or not os.path.exists(reference_path):
            print("⚠️  Invalid path, continuing WITHOUT IP-Adapter")
            use_ip = False
            reference_path = None
        else:
            print(f"✅ Using: {reference_path}")
            
            # Single pose test
            test_mode = input("\nTest with single pose? (y/n): ").strip().lower()
            if test_mode == 'y':
                single_pose = input("Pose map path: ").strip().strip('"').strip("'")
                if not single_pose or not os.path.exists(single_pose):
                    print("⚠️  Invalid, using batch mode")
                    single_pose = None
    
    # Initialize
    generator = FrameGeneratorFixed(
        use_ip_adapter=(use_ip == 'y'),
        reference_image_path=reference_path
    )
    
    if generator.device == "cpu":
        return
    
    # Frame selection
    num_frames = None
    if not single_pose:
        choice = input("\nGenerate ALL or CUSTOM number? (all/custom): ").strip().lower()
        if choice == "custom":
            try:
                num_frames = int(input("Number of frames: "))
            except:
                print("Invalid, generating ALL")
    
    print("\n🔥 Using FIXED settings:")
    print("   - Guidance scale: 9.5 (was 7.5)")
    print("   - ControlNet scale: 1.2 (was 1.0)")
    print("   - Steps: 35 (was 30)")
    print("   - Strong negative prompts")
    
    # Generate
    generator.generate_frames(
        pose_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\processed_frames",
        output_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\generated_frames",
        num_frames=num_frames,
        single_pose_path=single_pose,
        seed=42
    )
    
    print("\n✅ Generation complete!")
    print("\n💡 If still seeing multiple people:")
    print("   1. Increase guidance_scale to 11.0")
    print("   2. Increase controlnet_conditioning_scale to 1.5")
    print("   3. Use IP-Adapter with clear reference character")


if __name__ == "__main__":
    main()