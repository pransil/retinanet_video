# RetinaNet Video Object Detection

Real-time object detection using RetinaNet ResNet50 FPN v2 with GPU acceleration for Apple Silicon.

## Features

- **GPU-Accelerated Inference**: Utilizes MPS (Metal Performance Shaders) for Apple Silicon GPUs (M1/M2/M3/M4)
- **Real-Time Processing**: ~0.08-0.16 seconds per frame at 1080p on M4
- **Multiple Resolutions**: Support for 4K, 1080p, and 360p video capture
- **Configurable Confidence Threshold**: Filter detections based on confidence score
- **Live Visualization**: Real-time bounding boxes and labels on video feed
- **80+ Object Classes**: Detects people, vehicles, animals, household items, and more (COCO dataset)

## Performance

On Apple M4 with 36GB unified memory:
- **1080p**: 6-12 FPS (~0.08-0.16s per frame)
- **CPU Fallback**: Automatically falls back to CPU if GPU is unavailable

## Requirements

- Python 3.12+
- macOS 12.3+ (for MPS support on Apple Silicon)
- Webcam or camera device

## Installation

1. Clone the repository:
```bash
git clone https://github.com/pransil/retinanet_video.git
cd retinanet_video
```

2. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install torch==2.5.1 torchvision==0.20.1
pip install opencv-python pillow
```

## Usage

### Basic Usage

Run with default settings (uses camera's native resolution):
```bash
python retinanet_video_v2.py
```

### With Resolution

```bash
# 4K resolution
python retinanet_video_v2.py --res 4k

# 1080p resolution
python retinanet_video_v2.py --res 1080

# 360p resolution
python retinanet_video_v2.py --res 360
```

### With Confidence Threshold

```bash
# Only show detections with 75% or higher confidence
python retinanet_video_v2.py --res 1080 --confidence 0.75

# Show more detections (lower threshold)
python retinanet_video_v2.py --res 1080 --confidence 0.3
```

### Controls

- Press **'q'** in the camera window to quit

## Scripts

- **`retinanet_video_v2.py`**: Recommended version with improved preprocessing and detection handling
- **`retinanet_video.py`**: Original implementation

## GPU Acceleration

The scripts automatically detect and use MPS (Metal Performance Shaders) on Apple Silicon:

```python
if torch.backends.mps.is_available():
    device = torch.device('mps')
    print("Using MPS (Apple Silicon GPU) acceleration")
else:
    device = torch.device('cpu')
    print("MPS not available, using CPU")
```

### Verifying GPU Usage

When you run the script, you should see:
```
Using MPS (Apple Silicon GPU) acceleration
```

If you see "MPS not available, using CPU", check:
- You're running on Apple Silicon (M1/M2/M3/M4)
- macOS version is 12.3 or higher
- PyTorch is correctly installed (version 2.5.1+)

## Model Information

- **Model**: RetinaNet ResNet50 FPN v2
- **Pre-trained on**: COCO dataset
- **Classes**: 80+ object categories including:
  - People
  - Vehicles (car, truck, bus, motorcycle, bicycle)
  - Animals (cat, dog, bird, horse, etc.)
  - Household items (chair, table, laptop, phone, etc.)
  - And many more!

## Output Format

The script displays:
- **Green bounding boxes** around detected objects
- **Labels** showing object class and confidence score
- **Console output** with frame processing time and detections:
  ```
  Frame shape: (1080, 1920, 3)
  Got 1 result(s), ran for 0.095 seconds.
    Found 2 detections above threshold 0.5
      person: 0.987 at [467, 466, 1234, 1080]
      laptop: 0.756 at [1026, 574, 1916, 1070]
  ```

## Troubleshooting

### Camera Not Working

If you get "Failed to capture frame":
1. Check camera permissions in **System Settings** → **Privacy & Security** → **Camera**
2. Enable access for Terminal or your Python environment
3. Make sure no other application is using the camera

### Slow Performance

If performance is slower than expected:
1. Verify GPU acceleration is enabled (see message at startup)
2. Try lower resolution: `--res 360`
3. Increase confidence threshold to reduce processing: `--confidence 0.7`

### Import Errors

If you get module import errors:
```bash
# Make sure virtual environment is activated
source venv/bin/activate

# Reinstall dependencies
pip install --upgrade torch torchvision opencv-python pillow
```

## License

This project uses pre-trained models from torchvision, which are subject to their respective licenses.

## Acknowledgments

- RetinaNet model from [torchvision](https://pytorch.org/vision/stable/models.html)
- Trained on [COCO dataset](https://cocodataset.org/)
- GPU acceleration via [MPS backend in PyTorch](https://pytorch.org/docs/stable/notes/mps.html)

