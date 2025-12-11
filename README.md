# Object Detection using YOLO

## Project Structure

```bash
├── README.md
├── Makefile               # Build automation and task runner
├── requirements.txt       # Python dependencies
├── src/
│   ├── main.py           # Main script for video processing and live camera feed
│   ├── video.py          # Video processing utilities
│   └── yolov9.py         # YOLO inference implementation
├── yolo_models/          # Pre-trained YOLO model files
│   ├── ...               # If not present it will created automatically to save downloaded yolo models
└── dataset/              # Dataset directory structure
    ├── videos/           # Directory for input video files
    ├── frames/           # Directory for extracted frames
    │   └── <video_name>/ # Individual folders for each video's frames
    └── output/           # Directory for processed frames with bounding boxes
        └── <video_name>/ # Individual folders for each video's output
```

## Requirements

- Python 3.x
- OpenCV (`cv2`)
- PyTorch and torchvision
- Ultralytics YOLO
- Camera/Webcam (for live video feed mode)
- Other dependencies listed in `requirements.txt`

## Usage

1. **Set up the environment:**

    ```bash
    make venv
    ```

2. **Install requirements:**

    ```bash
    make install
    ```

### Mode 1: Live Camera Feed Processing

Process real-time camera feed with YOLO object detection:

```bash
make run MODE=cam
```

Or run directly:

```bash
python3 src/main.py --mode cam --model c
```

**Live Camera Features:**

- Real-time object detection using your camera/webcam
- Live bounding box visualization
- Press `q` to quit the camera feed
- Automatic fallback to original frame if detection fails

### Mode 2: Video File Processing

1. **⚠️ Important: Place your video files** in the `dataset/videos/` directory

    **Warning:** Make sure the final folder is named `videos` only (not `Videos` or any other variation).

2. **Run the video processing script:**

    ```bash
    make run MODE=vid
    ```

    Or run directly with custom parameters:

    ```bash
    python3 src/main.py --mode vid --model c --dataset_path ../dataset --fps_sample 2
    ```

### Command Line Arguments

- `--mode`: Choose processing mode:
  - `cam`: Real-time camera feed processing (default in Makefile)
  - `vid`: Video file processing

- `--model`: Choose YOLO model variant (t, s, m, c, e) - default: c
  - `t`: tiny (fastest, less accurate)
  - `s`: small
  - `m`: medium
  - `c`: compact (default)
  - `e`: extra-large (slowest, most accurate)

- `--dataset_path`: Relative path to the dataset folder (only for video mode) - if not provided, you'll be prompted interactively

- `--fps_sample`: Number of frames per second to sample from the video (only for video mode) - if not provided, you'll be prompted interactively

### Interactive Mode (Video Processing Only)

If you don't provide `--dataset_path` or `--fps_sample` arguments when using video mode, the script will:

1. Ask you to enter the relative path to the dataset folder
2. Ask you to enter the desired sampling rate (frames per second)
3. If there's only one video file in the `dataset/videos/` directory, it will automatically select that file for processing
4. If multiple video files are found, it will display the available options and ask you to choose which one to process

## Processing Modes

### Live Camera Feed Mode (`--mode cam`)

- **Real-time Processing**: Captures live video from your default camera (usually camera index 0)
- **Instant Detection**: Runs YOLO inference on each frame in real-time
- **Live Visualization**: Displays bounding boxes and class labels immediately
- **Interactive Control**: Press `q` to quit the camera feed
- **Error Handling**: Automatically displays original frame if detection fails

**Camera Requirements:**

- Working camera/webcam connected to your system
- Camera permissions enabled for the application
- Sufficient processing power for real-time inference

### Video File Processing Mode (`--mode vid`)

#### Directory Requirements

##### Input Directory

- **Videos must be placed in the `dataset/videos/` directory**
- The script looks for video files in this location by default
- Supported formats: MP4, AVI, MOV, MKV, WMV, FLV, WEBM

##### Output Directories

- **Frames**: Extracted frames are saved to `dataset/frames/<video_name>/`
- **Processed Output**: Frames with YOLO bounding boxes are saved to `dataset/output/<video_name>/`
- Each video gets its own subdirectory named after the video file (without extension)
- Frame files are named as `frame_XXXXXX.jpg` with zero-padded numbering

#### Processing Pipeline

The script performs the following steps:

1. **Video Selection**: Automatically detects video files in `dataset/videos/` directory
2. **Frame Extraction**: Extracts frames at the specified sampling rate
3. **Object Detection**: Runs YOLOv9 inference on each extracted frame
4. **Bounding Box Visualization**: Draws detected bounding boxes on frames
5. **Output Generation**: Saves processed frames to the output directory
6. **Video Reconstruction**: Converts processed frames back into a video file with detected bounding boxes

##### Output Files

The processing pipeline generates the following outputs:

- **Individual Frames**: Original extracted frames saved to `dataset/frames/<video_name>/`
- **Processed Frames**: Frames with YOLO bounding boxes saved to `dataset/output/<video_name>/`
- **Processed Video**: Complete video file with bounding boxes saved as `dataset/output/<video_name>_processed.mp4`

The final processed video maintains the same sampling rate (FPS) as specified in the `--fps_sample` parameter and includes all detected bounding boxes overlaid on the original video content.

## ⚠️ Important Warnings

### Camera Access

**For live camera feed mode:**

- Ensure your camera is not being used by other applications
- Grant camera permissions to the terminal/application if prompted
- Test your camera functionality before running the script

### Directory Overwrite Warning (Video Mode Only)

**If folders with the same video name already exist in the `dataset/frames/` or `dataset/output/` directories, the script will:**

- **DELETE all existing content** in those folders
- **Replace it with newly extracted/processed frames**
- **This action is irreversible**

**Always backup important frame data before re-processing the same video file.**

### Dataset Path Requirements (Video Mode Only)

- The dataset folder structure must contain `videos/`, `frames/`, and `output/` subdirectories
- If these directories don't exist, they will be created automatically (except for `videos/` directory)
- Make sure to provide the correct relative path to the dataset folder when prompted or via command line argument

## Quick Start Examples

**Real-time camera processing:**

```bash
python3 src/main.py --mode cam --model s
```

**Process a specific video file:**

```bash
python3 src/main.py --mode vid --model c --dataset_path ../dataset --fps_sample 5
```

**Use tiny model for fastest real-time performance:**

```bash
python3 src/main.py --mode cam --model t
```
