import argparse
import cv2
import datetime

import torch
import torchvision
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
from PIL import Image

RES_4K = "4k"
RES_1080 = "1080"
RES_360 = "360"

parser = argparse.ArgumentParser()
parser.add_argument('--res', choices=[RES_4K, RES_1080, RES_360])
parser.add_argument('--confidence', type=float, default=0.5, help='Confidence threshold for detections (default: 0.5)')
args = parser.parse_args()

# Set up device (MPS for Apple Silicon GPU, fallback to CPU)
if torch.backends.mps.is_available():
    device = torch.device('mps')
    print("Using MPS (Apple Silicon GPU) acceleration")
else:
    device = torch.device('cpu')
    print("MPS not available, using CPU")

# Load in evaluation mode and move to GPU
model = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT).eval()
model = model.to(device)
preprocess = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT.transforms()

# Open the default camera
cam = cv2.VideoCapture(0)

# Get the default frame width and height
frame_width = 0
frame_height = 0
if (args.res == RES_4K) :
    frame_width = 3840
    frame_height = 2160
elif (args.res == RES_1080) :
    frame_width = 1920
    frame_height = 1080
elif (args.res == RES_360) :
    frame_width = 640
    frame_height = 360

if (frame_width != 0) :
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

print(f"{frame_width} x {frame_height}")
print(f"Confidence threshold: {args.confidence}")

# Main processing loop
while True:
    ret, frame = cam.read()
    if not ret:
        print("Failed to capture frame")
        break

    print(f"Frame shape: {frame.shape}")

    # Convert BGR to RGB for the model
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to PIL Image for preprocessing
    pil_image = Image.fromarray(frame_rgb)

    # Preprocess expects PIL Image, returns [C, H, W] tensor
    img_tensor = preprocess(pil_image)

    # Add batch dimension and move to GPU: [C, H, W] -> [1, C, H, W]
    img_batch = img_tensor.unsqueeze(0).to(device)

    current = datetime.datetime.now()
    with torch.no_grad():
        results = model(img_batch)
    diff = datetime.datetime.now() - current

    print(f"Got {len(results)} result(s), ran for {diff.total_seconds():.3f} seconds.")

    # Process detections from the first (and only) image in batch
    if len(results) > 0:
        result = results[0]

        # Filter by confidence threshold
        keep = result['scores'] > args.confidence
        boxes = result['boxes'][keep]
        labels = result['labels'][keep]
        scores = result['scores'][keep]

        print(f"  Found {len(boxes)} detections above threshold {args.confidence}")

        # Draw each detection
        for box, label, score in zip(boxes, labels, scores):
            class_name = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"][label]

            # Boxes are in [x1, y1, x2, y2] format
            x1, y1, x2, y2 = box.int().tolist()

            print(f"    {class_name}: {score:.3f} at [{x1}, {y1}, {x2}, {y2}]")

            # Draw rectangle on original BGR frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label with background
            label_text = f"{class_name}: {score:.2f}"
            label_size, baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)

            # Draw filled rectangle for text background
            cv2.rectangle(frame, (x1, y1 - label_size[1] - baseline - 5),
                         (x1 + label_size[0], y1), (0, 255, 0), -1)

            # Draw text
            cv2.putText(frame, label_text, (x1, y1 - baseline - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)

    # Display the captured frame
    cv2.imshow('Camera', frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) == ord('q'):
        break

# Release the capture and writer objects
cam.release()
cv2.destroyAllWindows()
