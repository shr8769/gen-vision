# scripts/compose_and_video.py
"""
Composition Pipeline:
1. Load static background
2. Place transparent human images on background
3. Stitch into video with FFmpeg
"""

import os
import re
from PIL import Image
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


class CompositionPipeline:
    
    def __init__(self):
        print("="*70)
        print("🎬 COMPOSITION & VIDEO PIPELINE")
        print("="*70)
    
    @staticmethod
    def numerical_sort(file_list):
        """Sort files in correct numerical order."""
        def extract_number(filename):
            numbers = re.findall(r'\d+', filename)
            return int(numbers[0]) if numbers else 0
        return sorted(file_list, key=extract_number)
    
    def compose_images(
        self,
        transparent_dir,
        background_path,
        output_dir,
        position="center",  # "center", "custom", "auto"
        scale_factor=1.0,   # Scale transparent image (1.0 = original size)
        x_offset=0,         # Manual position (if position="custom")
        y_offset=0
    ):
        """
        Place transparent images onto static background.
        
        Args:
            transparent_dir: Directory with transparent PNG images (from rembg)
            background_path: Path to static background image
            output_dir: Where to save composed images
            position: "center" (default), "custom", "auto" (detect character position)
            scale_factor: Scale character (1.0 = original, 0.5 = half size, 2.0 = double)
            x_offset, y_offset: Manual positioning (if position="custom")
        """
        
        print("\n" + "="*70)
        print("COMPOSITION CONFIGURATION")
        print("="*70)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load background
        print(f"\n📸 Loading background: {background_path}")
        
        if not os.path.exists(background_path):
            print(f"❌ Background not found: {background_path}")
            return []
        
        background = Image.open(background_path).convert("RGBA")
        bg_width, bg_height = background.size
        print(f"   Background size: {bg_width}x{bg_height}")
        
        # Get all transparent images
        transparent_files = [
            f for f in os.listdir(transparent_dir)
            if f.lower().endswith('.png')
        ]
        
        if not transparent_files:
            print(f"❌ No PNG files found in {transparent_dir}")
            return []
        
        # Sort numerically
        transparent_files = self.numerical_sort(transparent_files)
        
        print(f"\n📊 Found {len(transparent_files)} transparent images")
        print(f"   Position mode: {position}")
        print(f"   Scale factor: {scale_factor}x")
        if position == "custom":
            print(f"   Custom offset: ({x_offset}, {y_offset})")
        
        composed_paths = []
        
        print(f"\n🎨 Composing images...")
        
        for i, filename in enumerate(tqdm(transparent_files)):
            try:
                # Load transparent image
                transparent_path = os.path.join(transparent_dir, filename)
                foreground = Image.open(transparent_path).convert("RGBA")
                
                # Scale if needed
                if scale_factor != 1.0:
                    new_width = int(foreground.width * scale_factor)
                    new_height = int(foreground.height * scale_factor)
                    foreground = foreground.resize(
                        (new_width, new_height),
                        Image.Resampling.LANCZOS
                    )
                
                fg_width, fg_height = foreground.size
                
                # Calculate position
                if position == "center":
                    # Center the character
                    x = (bg_width - fg_width) // 2
                    y = (bg_height - fg_height) // 2
                    
                elif position == "custom":
                    # Use manual offset
                    x = x_offset
                    y = y_offset
                    
                elif position == "auto":
                    # Auto-detect character position from transparency
                    # (maintains relative position from original image)
                    alpha = np.array(foreground)[:,:,3]
                    
                    # Find bounding box of non-transparent pixels
                    rows = np.any(alpha > 0, axis=1)
                    cols = np.any(alpha > 0, axis=0)
                    
                    if rows.any() and cols.any():
                        y_min, y_max = np.where(rows)[0][[0, -1]]
                        x_min, x_max = np.where(cols)[0][[0, -1]]
                        
                        # Calculate center of character
                        char_center_x = (x_min + x_max) // 2
                        char_center_y = (y_min + y_max) // 2
                        
                        # Place character center at background center
                        x = (bg_width // 2) - char_center_x
                        y = (bg_height // 2) - char_center_y
                    else:
                        # Fallback to center if no character detected
                        x = (bg_width - fg_width) // 2
                        y = (bg_height - fg_height) // 2
                else:
                    x = (bg_width - fg_width) // 2
                    y = (bg_height - fg_height) // 2
                
                # Ensure character stays within bounds
                x = max(0, min(x, bg_width - fg_width))
                y = max(0, min(y, bg_height - fg_height))
                
                # Composite (paste transparent on background)
                composed = background.copy()
                composed.paste(foreground, (x, y), foreground)
                
                # Convert to RGB (remove alpha for video)
                composed_rgb = composed.convert("RGB")
                
                # Save
                output_path = os.path.join(output_dir, filename)
                composed_rgb.save(output_path, quality=95)
                
                composed_paths.append(output_path)
            
            except Exception as e:
                print(f"\n⚠️  Error composing {filename}: {e}")
        
        print(f"\n✅ Composed {len(composed_paths)} images")
        print(f"   Output: {output_dir}")
        
        return composed_paths
    
    def create_video(
        self,
        images_dir,
        output_video_path,
        fps=24,
        codec="mp4v",  # "mp4v" or "avc1" (H.264)
        quality=95
    ):
        """
        Stitch composed images into video using OpenCV.
        
        Args:
            images_dir: Directory with composed images
            output_video_path: Output video path (.mp4)
            fps: Frames per second
            codec: Video codec
            quality: JPEG quality for encoding
        """
        
        print("\n" + "="*70)
        print("VIDEO ASSEMBLY")
        print("="*70)
        
        # Get all images
        image_files = [
            f for f in os.listdir(images_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        
        if not image_files:
            print(f"❌ No images found in {images_dir}")
            return
        
        # Sort numerically
        image_files = self.numerical_sort(image_files)
        
        print(f"\n📊 Video Info:")
        print(f"   Total frames: {len(image_files)}")
        print(f"   FPS: {fps}")
        print(f"   Duration: {len(image_files)/fps:.2f} seconds")
        print(f"   Codec: {codec}")
        
        # Get frame size from first image
        first_image_path = os.path.join(images_dir, image_files[0])
        first_frame = cv2.imread(first_image_path)
        
        if first_frame is None:
            print(f"❌ Cannot read first image: {first_image_path}")
            return
        
        height, width = first_frame.shape[:2]
        print(f"   Resolution: {width}x{height}")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*codec)
        video_writer = cv2.VideoWriter(
            output_video_path,
            fourcc,
            fps,
            (width, height)
        )
        
        if not video_writer.isOpened():
            print(f"❌ Failed to create video writer")
            return
        
        print(f"\n🎬 Writing video...")
        
        for filename in tqdm(image_files):
            image_path = os.path.join(images_dir, filename)
            frame = cv2.imread(image_path)
            
            if frame is not None:
                video_writer.write(frame)
            else:
                print(f"\n⚠️  Skipping unreadable frame: {filename}")
        
        video_writer.release()
        
        print(f"\n✅ Video created: {output_video_path}")
        
        # Get file size
        file_size = os.path.getsize(output_video_path) / (1024 * 1024)
        print(f"   File size: {file_size:.2f} MB")
    
    def create_video_ffmpeg(
        self,
        images_dir,
        output_video_path,
        fps=24,
        crf=18,  # Quality (18 = high, 23 = default, 28 = lower)
        preset="medium"  # "ultrafast", "fast", "medium", "slow", "veryslow"
    ):
        """
        Create video using FFmpeg (better quality/compression).
        Requires FFmpeg installed on system.
        
        Args:
            images_dir: Directory with composed images
            output_video_path: Output video path (.mp4)
            fps: Frames per second
            crf: Constant Rate Factor (18-28, lower = better quality)
            preset: Encoding speed/quality trade-off
        """
        
        print("\n" + "="*70)
        print("VIDEO ASSEMBLY (FFmpeg)")
        print("="*70)
        
        # Check if FFmpeg is available
        import subprocess
        try:
            subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                check=True
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("❌ FFmpeg not found! Please install FFmpeg:")
            print("   Windows: choco install ffmpeg")
            print("   Mac: brew install ffmpeg")
            print("   Linux: sudo apt install ffmpeg")
            print("\n   Falling back to OpenCV method...")
            return self.create_video(images_dir, output_video_path, fps)
        
        print("✅ FFmpeg available")
        
        # Get image files
        image_files = [
            f for f in os.listdir(images_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        
        image_files = self.numerical_sort(image_files)
        
        if not image_files:
            print(f"❌ No images found in {images_dir}")
            return
        
        print(f"\n📊 Video Info:")
        print(f"   Frames: {len(image_files)}")
        print(f"   FPS: {fps}")
        print(f"   Duration: {len(image_files)/fps:.2f}s")
        print(f"   CRF: {crf} (quality)")
        print(f"   Preset: {preset}")
        
        # Create temporary file list for FFmpeg
        file_list_path = os.path.join(images_dir, "ffmpeg_file_list.txt")
        
        with open(file_list_path, 'w') as f:
            for img in image_files:
                # FFmpeg requires paths with forward slashes
                img_path = os.path.join(images_dir, img).replace('\\', '/')
                f.write(f"file '{img_path}'\n")
                f.write(f"duration {1/fps}\n")
        
        print(f"\n🎬 Encoding with FFmpeg...")
        
        # FFmpeg command
        cmd = [
            "ffmpeg",
            "-f", "concat",
            "-safe", "0",
            "-i", file_list_path,
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-y",  # Overwrite output
            output_video_path
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            print(f"✅ Video created: {output_video_path}")
            
            # Clean up temp file
            os.remove(file_list_path)
            
            # Get file size
            file_size = os.path.getsize(output_video_path) / (1024 * 1024)
            print(f"   File size: {file_size:.2f} MB")
            
        except subprocess.CalledProcessError as e:
            print(f"❌ FFmpeg error: {e}")
            print(f"   stderr: {e.stderr}")
            
            # Fallback to OpenCV
            print("\n   Falling back to OpenCV method...")
            os.remove(file_list_path)
            self.create_video(images_dir, output_video_path, fps)
    
    def run_full_pipeline(
        self,
        transparent_dir,
        background_path,
        composed_output_dir,
        video_output_path,
        fps=24,
        position="center",
        scale_factor=1.0,
        use_ffmpeg=True
    ):
        """
        Run complete pipeline: Compose + Create Video
        """
        
        print("\n" + "="*80)
        print("  COMPLETE COMPOSITION PIPELINE")
        print("="*80)
        print(f"\n📂 Transparent images: {transparent_dir}")
        print(f"🖼️  Background: {background_path}")
        print(f"📁 Composed output: {composed_output_dir}")
        print(f"🎬 Video output: {video_output_path}")
        
        # Step 1: Compose images
        composed_paths = self.compose_images(
            transparent_dir=transparent_dir,
            background_path=background_path,
            output_dir=composed_output_dir,
            position=position,
            scale_factor=scale_factor
        )
        
        if not composed_paths:
            print("\n❌ No images composed, cannot create video")
            return
        
        # Step 2: Create video
        if use_ffmpeg:
            self.create_video_ffmpeg(
                images_dir=composed_output_dir,
                output_video_path=video_output_path,
                fps=fps,
                crf=18,  # High quality
                preset="medium"
            )
        else:
            self.create_video(
                images_dir=composed_output_dir,
                output_video_path=video_output_path,
                fps=fps
            )
        
        print("\n" + "="*80)
        print("  PIPELINE COMPLETE!")
        print("="*80)
        print(f"\n✅ Composed images: {composed_output_dir}")
        print(f"✅ Final video: {video_output_path}")


def main():
    """Main execution with user input."""
    
    pipeline = CompositionPipeline()
    
    print("\n" + "="*70)
    print("INPUT CONFIGURATION")
    print("="*70)
    
    # Get transparent images directory
    transparent_dir = input("\n📂 Transparent images directory: ").strip().strip('"').strip("'")
    if not transparent_dir:
        transparent_dir = r"C:\Users\Vijaya Kumar\Downloads\afml\data\extracted"
    
    # Get background image
    background_path = input("🖼️  Static background image path: ").strip().strip('"').strip("'")
    if not background_path:
        background_path = r"C:\Users\Vijaya Kumar\Downloads\WIN_20251116_22_19_38_Pro.jpg"
    
    # Get output directories
    composed_dir = input("📁 Composed output directory [default: composed_frames]: ").strip()
    if not composed_dir:
        composed_dir = r"C:\Users\Vijaya Kumar\Downloads\afml\data\composed_frames"
    
    video_path = input("🎬 Output video path [default: final_animation.mp4]: ").strip()
    if not video_path:
        video_path = r"C:\Users\Vijaya Kumar\Downloads\afml\data\final_animation.mp4"
    
    # Get FPS
    fps_input = input("\n⚡ Video FPS [default: 24]: ").strip()
    fps = int(fps_input) if fps_input else 24
    
    # Get positioning
    print("\n📐 Position Options:")
    print("   1. center - Center character on background")
    print("   2. auto - Auto-detect and maintain relative position")
    print("   3. custom - Manual X,Y offset")
    
    pos_choice = input("\nChoice (1/2/3) [default: 1]: ").strip()
    
    if pos_choice == "2":
        position = "auto"
        x_offset, y_offset = 0, 0
    elif pos_choice == "3":
        position = "custom"
        x_offset = int(input("X offset (pixels): ").strip() or "0")
        y_offset = int(input("Y offset (pixels): ").strip() or "0")
    else:
        position = "center"
        x_offset, y_offset = 0, 0
    
    # Get scale
    scale_input = input("\n📏 Character scale [default: 1.0]: ").strip()
    scale_factor = float(scale_input) if scale_input else 1.0
    
    # Use FFmpeg?
    use_ffmpeg_input = input("\n🎞️  Use FFmpeg for better quality? (y/n) [default: y]: ").strip().lower()
    use_ffmpeg = use_ffmpeg_input != 'n'
    
    # Run pipeline
    pipeline.run_full_pipeline(
        transparent_dir=transparent_dir,
        background_path=background_path,
        composed_output_dir=composed_dir,
        video_output_path=video_path,
        fps=fps,
        position=position,
        scale_factor=scale_factor,
        use_ffmpeg=use_ffmpeg
    )
    
    print("\n✅ All done!")


if __name__ == "__main__":
    main()