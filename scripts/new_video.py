# scripts/record_video.py
"""
Video recording with headless mode (works without OpenCV GUI).
"""

import cv2
import os
import time
import sys

def record_video(
    output_path=r"C:\Users\Vijaya Kumar\Downloads\afml\data\raw_video\session1.avi",
    duration=5,
    fps=30,
    countdown=10,
    camera_index=0,
    resolution=(768, 768),
    headless=True  # NEW: Run without preview window
):
    """
    Record video with optional headless mode.
    
    Args:
        output_path: Where to save the video
        duration: Recording duration in seconds
        fps: Frames per second
        countdown: Countdown before recording starts
        camera_index: Camera device index (0 for default)
        resolution: Desired resolution (width, height)
        headless: If True, no preview windows (fixes cv2.imshow error)
    """
    
    print("="*70)
    print("📹 VIDEO RECORDING")
    print("="*70)
    
    # Open camera
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print("\n❌ Camera not accessible")
        print("   Try different camera_index (0, 1, 2...)")
        return False
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    cap.set(cv2.CAP_PROP_FPS, fps)
    
    # Get actual resolution
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"\n✅ Camera initialized")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {actual_fps}")
    print(f"   Mode: {'Headless (no preview)' if headless else 'Preview enabled'}")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print("\n❌ Could not open video writer")
        cap.release()
        return False
    
    # Countdown phase
    print(f"\n⏳ Countdown: {countdown} seconds...")
    print("   Get ready to record!")
    print("   (Press Ctrl+C to cancel)\n")
    
    try:
        for i in range(countdown, 0, -1):
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read from camera")
                cap.release()
                out.release()
                return False
            
            # Display countdown in terminal
            print(f"   {i}...", end='\r')
            
            if not headless:
                # Draw countdown text directly on frame (working approach)
                cv2.putText(frame, str(i), (width//2 - 30, height//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 6, cv2.LINE_AA)
                cv2.imshow("Countdown", frame)
                if cv2.waitKey(1000) & 0xFF == 27:  # ESC to cancel
                    cap.release()
                    out.release()
                    cv2.destroyAllWindows()
                    print("\n❌ Recording cancelled")
                    return False
            else:
                time.sleep(1)
        
        if not headless:
            cv2.destroyWindow("Countdown")
        
        print("\n🎬 RECORDING STARTED!")
        print(f"   Duration: {duration} seconds")
        print(f"   Output: {output_path}\n")
        
        # Recording phase
        start_time = time.time()
        frame_count = 0
        last_update = 0
        
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Write frame
            out.write(frame)
            frame_count += 1
            
            # Update progress every second
            elapsed = int(time.time() - start_time)
            if elapsed > last_update:
                progress = (elapsed / duration) * 100
                print(f"   Recording: {elapsed}/{duration}s ({progress:.0f}%) - {frame_count} frames", end='\r')
                last_update = elapsed
            
            if not headless:
                # Show preview (simple approach like record_video.py)
                cv2.imshow("Recording", frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop early
                    print("\n⚠️  Recording stopped early (ESC pressed)")
                    break
    
    except KeyboardInterrupt:
        print("\n\n❌ Recording cancelled by user")
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        return False
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"\n\n✅ Recording complete!")
    print(f"   Saved: {output_path}")
    print(f"   Frames: {frame_count}")
    print(f"   Actual duration: {frame_count / fps:.2f}s")
    print(f"   Resolution: {width}x{height}")
    
    return True


def extract_frames_from_video(
    video_path=r"C:\Users\Vijaya Kumar\Downloads\afml\data\raw_video\session1.avi",
    output_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\raw_frames"
):
    """
    Extract frames from recorded video.
    
    Args:
        video_path: Path to video file
        output_dir: Where to save extracted frames
    """
    
    print("\n" + "="*70)
    print("📸 EXTRACTING FRAMES")
    print("="*70)
    
    if not os.path.exists(video_path):
        print(f"\n❌ Video not found: {video_path}")
        return False
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"\n❌ Could not open video: {video_path}")
        return False
    
    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\n📹 Video info:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps:.2f}")
    print(f"   Total frames: {total_frames}")
    print(f"   Duration: {total_frames/fps:.2f}s")
    
    print(f"\n📸 Extracting frames...")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save frame
        frame_path = os.path.join(output_dir, f"frame_{frame_idx}.jpg")
        cv2.imwrite(frame_path, frame)
        
        frame_idx += 1
        
        if frame_idx % 30 == 0:
            print(f"   Extracted {frame_idx}/{total_frames} frames...", end='\r')
    
    cap.release()
    
    print(f"\n\n✅ Extraction complete!")
    print(f"   Saved {frame_idx} frames to: {output_dir}")
    
    return True


def main():
    """Main execution with user input."""
    
    print("\n" + "="*70)
    print("VIDEO RECORDING & FRAME EXTRACTION")
    print("="*70)
    
    # Step 1: Record video
    print("\nStep 1: Record Video")
    print("-" * 70)
    
    try:
        duration = int(input("Recording duration (seconds, default=5): ") or "5")
        countdown = int(input("Countdown before recording (seconds, default=10): ") or "10")
    except ValueError:
        print("Invalid input, using defaults")
        duration = 5
        countdown = 10
    
    output_path = r"C:\Users\Vijaya Kumar\Downloads\afml\data\raw_video\session1.avi"
    
    success = record_video(
        output_path=output_path,
        duration=duration,
        fps=30,
        countdown=countdown,
        resolution=(768, 768),
        headless=False  # Show preview window
    )
    
    if not success:
        print("\n❌ Recording failed!")
        return
    
    # Step 2: Extract frames
    print("\n" + "="*70)
    print("\nStep 2: Extract Frames")
    print("-" * 70)
    
    extract = input("Extract frames now? (y/n): ").strip().lower()
    
    if extract == 'y':
        extract_frames_from_video(
            video_path=output_path,
            output_dir=r"C:\Users\Vijaya Kumar\Downloads\afml\data\raw_frames"
        )
    
    print("\n" + "="*70)
    print("✅ COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Check raw_frames/ folder for extracted frames")
    print("  2. Run: python preprocess_frames.py")


if __name__ == "__main__":
    main()