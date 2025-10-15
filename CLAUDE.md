# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a real-time object detection application using PyTorch's RetinaNet ResNet50 FPN v2 model. It captures video from a camera, runs object detection on each frame, and displays bounding boxes with classification results.

## Running the Application

The main script is `retinanet_video.py`. Run with:

```bash
python retinanet_video.py --res <resolution>
```

Resolution options:
- `4k`: 3840x2160
- `1080`: 1920x1080
- `360`: 640x360

Example:
```bash
python retinanet_video.py --res 1080
```

Press 'q' in the camera window to exit.

## Dependencies

Required packages:
- PyTorch (`torch`)
- torchvision (for RetinaNet model and weights)
- OpenCV (`cv2`)

## Architecture

**Single-file application** with a straightforward processing loop:

1. **Model initialization** (lines 18-19): Loads pre-trained RetinaNet model in eval mode with default transforms
2. **Camera setup** (lines 22-41): Opens camera (index 0) and configures resolution based on CLI argument
3. **Main loop** (lines 44-72):
   - Captures frame from camera
   - Converts NumPy array to PyTorch tensor
   - Applies preprocessing transforms and reshapes to model input format
   - Runs inference (timing is logged)
   - Extracts top prediction per result using softmax argmax
   - Draws bounding boxes and labels on frame
   - Displays annotated frame with OpenCV

**Key implementation details:**
- Frame preprocessing: Converts from OpenCV BGR NumPy array to PyTorch tensor, then reshapes to `(1, 3, height, width)` to add the batch dimension required by PyTorch models (the "1" means a batch of one image)
- Result processing: Each result dict contains `scores`, `labels`, and `boxes`. The code selects the highest-scoring detection via softmax argmax
- Bounding box format: Boxes are in `[x, y, w, h]` format, converted to `(top_left, bottom_right)` coordinates for OpenCV rectangle drawing
- Class names: Retrieved from model weights metadata at `RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]`

## Notes

- Camera index is hardcoded to 0 (default camera)
- The application runs indefinitely until 'q' is pressed
- Inference timing is printed for each frame to monitor performance
- All detections from the model are processed, but only the highest-scoring detection per result is visualized
