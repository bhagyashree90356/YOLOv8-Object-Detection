
from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# Perform object detection
results = model.predict(
    source="img/1.jpg",
    conf=0.25,
    save=True,
    show=True
)

# Print detection results
for result in results:
    print(result.boxes)




