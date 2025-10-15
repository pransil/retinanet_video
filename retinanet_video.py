import argparse
import cv2
import datetime

import torch
import torchvision
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights

RES_4K = "4k"
RES_1080 = "1080"
RES_360 = "360"

parser = argparse.ArgumentParser()
parser.add_argument('--res', choices=[RES_4K, RES_1080, RES_360])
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

# Define the codec and create VideoWriter object
while True:
    ret, frame = cam.read()
    print(frame.shape)

    pytorch_frame = torch.from_numpy(frame)

    img_transformed = preprocess(pytorch_frame).reshape(1, 3, frame_height, frame_width).to(device)
    current = datetime.datetime.now()
    with torch.no_grad():
        results = model(img_transformed)
    diff = datetime.datetime.now() - current
    print(f"Got {len(results)} results, ran for {diff} seconds.")

    for result in results :
        match_key = result['scores'].softmax(0).argmax()
        class_id = result['labels'][match_key]
        class_score = result['scores'][match_key]
        class_name = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"][class_id]
        box = result['boxes'][match_key]
        print(f"  Result: {class_name} ({class_score}) at {box}")
        bottom_right = (int(box[0] + box[2]), int(box[1] + box[3]))
        cv2.rectangle(frame, (int(box[0]), int(box[1])), bottom_right, (0, 255, 0), 2)
        cv2.putText(frame, f"({class_name}, {class_score})", (int(box[0]) + 5, int(box[1]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    # Display the captured frame
    cv2.imshow('Camera', frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) == ord('q'):
        break

# Release the capture and writer objects
cam.release()
cv2.destroyAllWindows()
