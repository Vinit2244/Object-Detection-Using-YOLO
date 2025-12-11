# ===================================== IMPORTS =====================================
import os
import cv2
import argparse
from video import Video
from yolov9 import YOLOInference


# ===================================== CONSTANTS ===================================
VERBOSE: bool = True
THIS_DIR_PTH: str = os.path.dirname(os.path.abspath(__file__))
YOLO_MODELS_DIR_PTH: str = os.path.abspath(os.path.join(THIS_DIR_PTH, "..", "yolo_models"))


# ================================= HELPER FUNCTIONS ================================
def select_input_video(videos_folder: str) -> list:
    if not os.path.exists(videos_folder):
        raise ValueError(f"Directory does not exist: {videos_folder}")
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    videos = [f for f in os.listdir(videos_folder) 
            if os.path.isfile(os.path.join(videos_folder, f)) and 
            any(f.lower().endswith(ext) for ext in video_extensions)]
    
    if len(videos) == 0:
        print(f"Error: No video files found in '{videos_folder}' directory.")
        exit(1)
    elif len(videos) == 1:
        print("Only 1 video file found using that...")
        return videos[0]
    else:
        print("\nAvailable video files:")
        for i, video_file in enumerate(videos, 1):
            print(f"{i}. {video_file}")

        while True:
            try:
                choice = int(input("\nEnter the number of the video file you want to use: "))
                if 1 <= choice <= len(videos):
                    return videos[choice - 1]
                else:
                    print(f"Error: Please enter a number between 1 and {len(videos)}")
            except ValueError:
                print("Error: Please enter a valid number")


def extract_frames(video_path: str, frames_folder: str, fps_sample: int=None, verbose: bool=True,) -> None:
    try:
        video = Video(video_path)
    except ValueError as e:
        print(f"Error loading video: {e}")
        exit(1)
    
    # Print video properties
    ppts = video.get_video_properties()
    print("\n" + ("=" * 40))
    print(f"Video Properties:")
    print(f"\tFPS: {ppts['fps']}\n\tTotal Frames: {ppts['total_frames']}\n\tDuration: {ppts['duration']} s")
    print(("=" * 40) + "\n")

    if fps_sample is None:
        # Input sampling frequency
        fps_sample = input("Enter the number of frames per second to sample: ")

    try:
        fps_sample = float(fps_sample)
        if fps_sample <= 0:
            print("Error: FPS must be a positive number.")
    except ValueError:
        print("Error: Please enter a valid number for FPS.")

    # Sample out frames
    video.extract_frames(fps_sample, frames_folder, verbose)


def detect_bboxes(frames_folder: str, output_folder: str, yolo_detector: YOLOInference, verbose: bool=True) -> None:
    # Get all image files from frames folder
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = [f for f in os.listdir(frames_folder) 
                   if os.path.isfile(os.path.join(frames_folder, f)) and 
                   any(f.lower().endswith(ext) for ext in image_extensions)]
        
    if not image_files:
        print(f"No image files found in {frames_folder}")
        return
        
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Process each image
    for image_file in image_files:
        image_path = os.path.join(frames_folder, image_file)
        if VERBOSE:
            print(f"Processing: {image_file}")
        image = cv2.imread(image_path)
        image_with_boxes = yolo_detector.process_image(image)
        output_img_path: str = os.path.join(output_folder, image_file)
        cv2.imwrite(output_img_path, image_with_boxes)
        if verbose:
            print(f"Output saved to: {output_img_path}")

    print(f"Bounding boxes detected and output saved at {output_folder}\n")


def frames_to_video(frames_folder: str, output_video_path: str, fps: float, verbose: bool = True) -> None:
    """Convert frames back to video with specified fps"""
    # Get all image files from frames folder
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = [f for f in os.listdir(frames_folder) 
                   if os.path.isfile(os.path.join(frames_folder, f)) and 
                   any(f.lower().endswith(ext) for ext in image_extensions)]
    
    if not image_files:
        print(f"No image files found in {frames_folder}")
        return
    
    # Sort files to ensure correct order
    image_files.sort()
    
    # Read first image to get dimensions
    first_image_path = os.path.join(frames_folder, image_files[0])
    first_frame = cv2.imread(first_image_path)
    height, width, _ = first_frame.shape
    
    # Define codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    if verbose:
        print(f"Creating video with {len(image_files)} frames at {fps} FPS")
    
    # Process each frame
    for i, image_file in enumerate(image_files):
        image_path = os.path.join(frames_folder, image_file)
        frame = cv2.imread(image_path)
        
        if frame is not None:
            out.write(frame)
            if verbose and (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(image_files)} frames")
        else:
            print(f"Warning: Could not read frame {image_file}")
    
    # Release everything
    out.release()
    cv2.destroyAllWindows()
    
    if verbose:
        print(f"Video saved to: {output_video_path}")


def process_video(dataset_path: str, fps_sample: float, yolo_model: str, yolo_detector: YOLOInference) -> None:
    # Get dataset path from args or user input
    if dataset_path:
        dataset_dir_path = os.path.abspath(os.path.join(THIS_DIR_PTH, dataset_path))
    else:
        dataset_path = input("Enter the relative path to the dataset folder: ")
        dataset_dir_path = os.path.abspath(os.path.join(THIS_DIR_PTH, dataset_path))
    
    video_dir_path  : str = os.path.join(dataset_dir_path, "videos")
    frames_dir_path : str = os.path.join(dataset_dir_path, "frames")
    output_dir_path : str = os.path.join(dataset_dir_path, "output")

    # Select input video
    video_name = select_input_video(video_dir_path)
    video_path = os.path.join(video_dir_path, video_name)
    print(f"Using video: {video_path}")

    folder_name = video_name.split(".")[0]

    # Extract out frames
    frames_folder = os.path.join(frames_dir_path, folder_name)
    extract_frames(video_path, frames_folder, fps_sample, VERBOSE)

    # Draw bounding boxes on each extracted frame
    output_folder = os.path.join(output_dir_path, folder_name)
    detect_bboxes(frames_folder, output_folder, yolo_detector)

    # Convert processed frames back to video
    output_video_name = f"{folder_name}_processed.mp4"
    output_video_path = os.path.join(output_dir_path, output_video_name)
    frames_to_video(output_folder, output_video_path, fps_sample, VERBOSE)


def process_camera_feed(yolo_model: str, yolo_detector: YOLOInference) -> None:    
    # Initialize the camera (0 is usually the default camera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
    
    window_name = "Real Time Video Player with YOLO"

    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame from camera")
            break
        
        try:
            frame_with_boxes = yolo_detector.process_image(frame)
            cv2.imshow(window_name, frame_with_boxes)

        except Exception as e: # Display original frame if inference fails
            print(f"Error during inference: {e}")
            cv2.imshow(window_name, frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


# ====================================== MAIN =======================================
if __name__ == "__main__":
    # Parsing Arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="yolov9c.pt",
        help="Choose a YOLO model from the following list: ['yolov9t.pt', 'yolov9s.pt', 'yolov9m.pt', 'yolov9c.pt', 'yolov9e.pt', 'yolo12n.pt']"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Enter the relative path to the dataset folder"
    )
    parser.add_argument(
        "--fps_sample",
        type=float,
        default=None,
        help="Enter the number of frames per second to sample from the video"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["vid", "cam"],
        default="video",
        help="Choose the mode of operation: 'video' for video file processing, 'camera' for real-time camera feed"
    )

    # Parsing arguments and assigning paths
    args = parser.parse_args()
    yolo_model: str = args.model

    # Create YOLO Detector instance
    os.makedirs(YOLO_MODELS_DIR_PTH, exist_ok=True)
    yolo_model_path: str = os.path.join(YOLO_MODELS_DIR_PTH, yolo_model)
    yolo_detector = YOLOInference(yolo_model_path)

    if args.mode == "cam":
        process_camera_feed(yolo_model, yolo_detector)
    elif args.mode == "vid":
        process_video(args.dataset_path, args.fps_sample, yolo_model, yolo_detector)
    else:
        print(f"Error: Invalid mode '{args.mode}'. Choose 'video' or 'camera'.")
        exit(1)
