# scripts/preprocess_frames.py
"""
Frame preprocessing with OpenPose detection.
Features: CUDA acceleration (body pose), numerical sorting, custom frame count.
"""

import os
import re
import torch
import cv2
import numpy as np
from PIL import Image
from controlnet_aux import OpenposeDetector

class FramePreprocessor:
    
    def __init__(self):
        """Initialize with CUDA support."""
        
        # Check CUDA
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("="*70)
        print("🎨 FRAME PRE-PROCESSOR")
        print("="*70)
        
        if self.device == "cuda":
            print(f"\n✅ CUDA Available")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("\n⚠️  CUDA not available - using CPU (slower)")
        
        # Load OpenPose
        print("\n🔄 Loading OpenPose detector...")
        self.openpose = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
        
        # Move body pose model to CUDA if available
        if self.device == "cuda" and hasattr(self.openpose, 'body_estimation'):
            if hasattr(self.openpose.body_estimation, 'model'):
                self.openpose.body_estimation.model = self.openpose.body_estimation.model.to(self.device)
                print("✅ OpenPose loaded on GPU!")
                print("   GPU: body pose | CPU: hands, face")
            else:
                print("✅ OpenPose loaded (CPU mode)")
        else:
            print("✅ OpenPose loaded (CPU mode)")
    
    @staticmethod
    def numerical_sort(file_list):
        """Sort files in correct numerical order."""
        def extract_number(filename):
            numbers = re.findall(r'\d+', filename)
            return int(numbers[0]) if numbers else 0
        return sorted(file_list, key=extract_number)
    
    def process_frames(
        self,
        input_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\raw_frames",
        output_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\processed_frames",
        overlay_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\overlays",
        num_frames=None,  # None = all frames, or specify number
        hand_and_face=False  # CHANGED: False for IP-Adapter workflow (body joints only)
    ):
        """
        Process frames with OpenPose detection.
        
        Args:
            input_dir: Directory with raw frames
            output_dir: Where to save pose maps
            overlay_dir: Where to save validation overlays
            num_frames: Number of frames to process (None = all)
            hand_and_face: Include hand/face keypoints (False recommended for IP-Adapter)
                          False = Body joints only (17 keypoints)
                          True = Body + hands + face (for non-IP-Adapter workflow)
        """
        
        print("\n" + "="*70)
        print("PROCESSING CONFIGURATION")
        print("="*70)
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(overlay_dir, exist_ok=True)
        
        # Get all frame files
        all_files = [
            f for f in os.listdir(input_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
        # Sort numerically
        all_files = self.numerical_sort(all_files)
        
        if not all_files:
            print(f"\n❌ No frames found in {input_dir}")
            return
        
        # Limit to specified number
        if num_frames is not None:
            frame_files = all_files[:num_frames]
            print(f"\n📊 Processing: {len(frame_files)} / {len(all_files)} frames")
        else:
            frame_files = all_files
            print(f"\n📊 Processing: ALL {len(frame_files)} frames")
        
        print(f"   Device: {self.device.upper()}")
        print(f"   Hand & Face: {'Enabled' if hand_and_face else 'Disabled'}")
        print(f"   Frame range: {frame_files[0]} → {frame_files[-1]}")
        
        # Process each frame
        stats = {"success": 0, "no_pose": 0, "errors": 0}
        
        for i, filename in enumerate(frame_files):
            try:
                frame_path = os.path.join(input_dir, filename)
                
                # Load frame
                frame = Image.open(frame_path).convert("RGB")
                

                # Generate pose map (body pose uses GPU if available)
                pose_map = self.openpose(
                    frame,
                    hand_and_face=hand_and_face,
                    output_type="pil"
                )

                # Resize pose map to 768x768
                pose_map = pose_map.resize((768, 768), Image.LANCZOS)

                # Check if pose detected
                pose_array = np.array(pose_map)
                if pose_array.max() < 10:
                    print(f"⚠️  [{i+1}/{len(frame_files)}] No pose: {filename}")
                    stats["no_pose"] += 1
                    # Save empty pose map for continuity
                    pose_map.save(os.path.join(output_dir, filename))
                    continue

                # Save pose map
                pose_map.save(os.path.join(output_dir, filename), quality=95)

                # Create overlay for validation
                self._create_overlay(frame_path, pose_map, overlay_dir, filename)

                stats["success"] += 1
                
                # Progress updates
                if (i + 1) % 10 == 0 or (i + 1) == len(frame_files):
                    print(f"✅ [{i+1}/{len(frame_files)}] {filename}")
                
                # Clear CUDA cache periodically
                if self.device == "cuda" and (i + 1) % 50 == 0:
                    torch.cuda.empty_cache()
            
            except Exception as e:
                print(f"❌ [{i+1}/{len(frame_files)}] Error: {filename} - {e}")
                stats["errors"] += 1
        
        # Print summary
        self._print_summary(stats, len(frame_files), output_dir, overlay_dir)
    
    def _create_overlay(self, frame_path, pose_map, overlay_dir, filename):
        """Create overlay of pose on original frame."""
        
        # Load original frame
        frame_cv = cv2.imread(frame_path)
        pose_cv = cv2.cvtColor(np.array(pose_map), cv2.COLOR_RGB2BGR)
        
        # Resize if needed
        if pose_cv.shape[:2] != frame_cv.shape[:2]:
            pose_cv = cv2.resize(
                pose_cv,
                (frame_cv.shape[1], frame_cv.shape[0]),
                interpolation=cv2.INTER_LANCZOS4
            )
        
        # Alpha blending
        gray = cv2.cvtColor(pose_cv, cv2.COLOR_BGR2GRAY)
        alpha = (gray > 10).astype(float) * 0.7
        
        overlay = frame_cv.copy()
        for c in range(3):
            overlay[:, :, c] = (
                overlay[:, :, c] * (1 - alpha) +
                pose_cv[:, :, c] * alpha
            ).astype(np.uint8)
        
        # Save
        cv2.imwrite(os.path.join(overlay_dir, filename), overlay)
    
    def _print_summary(self, stats, total, output_dir, overlay_dir):
        """Print processing summary."""
        
        print("\n" + "="*70)
        print("PROCESSING SUMMARY")
        print("="*70)
        print(f"  Total processed: {total}")
        print(f"  ✅ Success:      {stats['success']}")
        print(f"  ⚠️  No pose:      {stats['no_pose']}")
        print(f"  ❌ Errors:       {stats['errors']}")
        print("="*70)
        print(f"\nOutputs:")
        print(f"  Pose maps: {output_dir}")
        print(f"  Overlays:  {overlay_dir}")
        
        if stats["no_pose"] > total * 0.3:
            print("\n⚠️  WARNING: >30% frames missing poses!")
            print("   Check if person is fully visible in frames")


def main():
    """Main execution with user input."""
    
    # Initialize preprocessor
    preprocessor = FramePreprocessor()
    
    # Get user input
    print("\n" + "="*70)
    print("FRAME SELECTION")
    print("="*70)
    
    choice = input("\nProcess ALL frames or CUSTOM number? (all/custom): ").strip().lower()
    
    num_frames = None
    if choice == "custom":
        try:
            num_frames = int(input("Enter number of frames to process: "))
            print(f"\n✅ Will process first {num_frames} frames")
        except ValueError:
            print("❌ Invalid number, processing ALL frames")
            num_frames = None
    else:
        print("\n✅ Will process ALL frames")
    
    # Process frames (hand_and_face=False for IP-Adapter workflow)
    print("\n" + "="*70)
    print("KEYPOINT CONFIGURATION")
    print("="*70)
    print("\nRecommended: Body joints ONLY (hand_and_face=False)")
    print("  - For use with IP-Adapter + animated character reference")
    print("  - Reference image controls appearance (face, hands, clothing)")
    print("  - Pose map controls body position only")
    print("  - More stable (no flickering hands during movement)")
    
    preprocessor.process_frames(
        input_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\raw_frames",
        output_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\processed_frames",
        overlay_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\overlays",
        num_frames=num_frames,
        hand_and_face=False  # Body joints only for IP-Adapter workflow
    )
    
    print("\n✅ Preprocessing complete!")
    print("\nNext step: Run generate_frames.py")


if __name__ == "__main__":
    main()