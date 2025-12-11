# ===================================== IMPORTS =====================================
import os
import cv2
import shutil


# ===================================== CLASSES =====================================
class Video:
    def __init__(self, video_path: str) -> None:
        """
        Initialize Video with the path to the video file and extracts out it's properties
        
        Args:
            video_path (str): Path to the video file
        """
        self.video_name: str = os.path.basename(video_path)
        self.video_path: str = video_path
        if not os.path.exists(self.video_path):
            raise ValueError(f"Video file does not exist: {self.video_path}")
        
        # Extracting video properties
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {self.video_path}")
        
        self.fps: float = cap.get(cv2.CAP_PROP_FPS)
        self.total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration: float = self.total_frames / self.fps if self.fps > 0 else 0
        
        cap.release()
    
    def get_video_name(self) -> str:
        """
        Get the name of the video file
        
        Returns:
            str: Name of the video file
        """
        return self.video_name

    def get_video_path(self) -> str:
        """
        Get the path to the video file
        
        Returns:
            str: Path to the video file
        """
        return self.video_path

    def get_video_properties(self) -> dict:
        """
        Get properties of the video such as FPS, total frames, and duration
        
        Returns:
            dict: Dictionary containing FPS, total frames, and duration
        """
        
        return {
            "fps": self.fps,
            "total_frames": self.total_frames,
            "duration": self.duration
        }

    def extract_frames(self, fps_sample: int, frames_folder: str, verbose: bool=True) -> None:
        """
        Extract frames from video at specified sampling rate
        
        Args:
            video_path (str): Path to the video file
            fps_sample (float): Number of frames per second to sample
        """
        # Open video file
        cap = cv2.VideoCapture(self.get_video_path())
        
        if not cap.isOpened():
            print(f"Error: Could not open video file '{self.get_video_path()}'.")
            return
        
        # Get video's original FPS
        original_fps: float = self.get_video_properties()['fps']
        
        # Calculate frame interval
        frame_interval: int = int(original_fps / fps_sample)
        
        # If output directory exists, clear its contents
        if os.path.exists(frames_folder):
            shutil.rmtree(frames_folder)
        
        # Create the output directory
        os.makedirs(frames_folder, exist_ok=True)
        
        frame_count = 0
        saved_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Save frame at specified interval
            if frame_count % frame_interval == 0:
                frame_filename = os.path.join(frames_folder, f"frame_{saved_count:06d}.jpg")
                cv2.imwrite(frame_filename, frame)
                saved_count += 1
                if verbose:
                    print(f"Saved: {frame_filename}")
            
            frame_count += 1
        
        cap.release()
        if verbose:
            print(f"\nExtraction complete! Saved {saved_count} frames to '{frames_folder}' directory.\n")
