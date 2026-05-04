# scripts/remove_backgrounds.py
"""
Background Removal Script
Batch process all images from data/generated_frames folder.
Uses rembg library for automatic background removal.
Output: data/extracted/ folder (PNG with transparency)
"""

import os
import re
from PIL import Image
try:
    from rembg import remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    print("❌ rembg not installed!")
    print("   Install with: pip install rembg")


def numerical_sort(file_list):
    """Sort files in correct numerical order (frame_0, frame_1, ..., frame_10)."""
    def extract_number(filename):
        numbers = re.findall(r'\d+', filename)
        return int(numbers[0]) if numbers else 0
    return sorted(file_list, key=extract_number)


def batch_remove_backgrounds(
    input_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\generated_frames",
    output_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\extracted"
):
    """
    Remove backgrounds from all images in input folder.
    
    Args:
        input_dir: Folder with generated frames (default: data/generated_frames)
        output_dir: Output folder (default: data/extracted)
    """
    
    if not REMBG_AVAILABLE:
        print("❌ rembg not available")
        print("   Install with: pip install rembg")
        return
    
    print("\n" + "="*70)
    print("🎨 BATCH BACKGROUND REMOVAL")
    print("="*70)
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        print(f"\n❌ Input directory not found: {input_dir}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    all_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    
    if not all_files:
        print(f"\n❌ No images found in {input_dir}")
        return
    
    # Sort numerically
    all_files = numerical_sort(all_files)
    
    print(f"\n📊 Found: {len(all_files)} images")
    print(f"   Input:  {input_dir}")
    print(f"   Output: {output_dir}")
    
    success_count = 0
    error_count = 0
    
    # Process each image
    for i, filename in enumerate(all_files):
        try:
            input_path = os.path.join(input_dir, filename)
            
            # Change extension to .png (for transparency support)
            output_filename = os.path.splitext(filename)[0] + '.png'
            output_path = os.path.join(output_dir, output_filename)
            
            print(f"\n🔄 [{i+1}/{len(all_files)}] Processing: {filename}")
            
            # Load image
            input_image = Image.open(input_path)
            
            # Remove background
            output_image = remove(input_image)
            
            # Save with transparency
            output_image.save(output_path, format='PNG')
            
            print(f"   ✅ Saved: {output_filename}")
            success_count += 1
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            error_count += 1
    
    # Print summary
    print("\n" + "="*70)
    print("✅ BATCH PROCESSING COMPLETE")
    print("="*70)
    print(f"   Success: {success_count}")
    print(f"   Errors:  {error_count}")
    print(f"   Output:  {output_dir}")


def main():
    """Main execution."""
    
    print("\n" + "="*70)
    print("Background Removal - Batch Processing")
    print("="*70)
    
    if not REMBG_AVAILABLE:
        return
    
    print("\nProcessing all images from:")
    print("  Input:  data/generated_frames/")
    print("  Output: data/extracted/")
    
    confirm = input("\nProceed? (y/n): ").strip().lower()
    
    if confirm != 'y':
        print("\n❌ Cancelled")
        return
    
    # Process all images
    batch_remove_backgrounds()


if __name__ == "__main__":
    main()
