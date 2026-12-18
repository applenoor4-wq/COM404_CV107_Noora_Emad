# Wheat Head Detection using pretrained YOLOv8s
# Project: CV-107 - Wheat-head Detection for Yield Estimation
# Run this code in Google Colab.

!pip install -q ultralytics huggingface_hub

from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from google.colab import files
from IPython.display import display
from PIL import Image
import matplotlib.pyplot as plt
import json
import os

# 1. Download the pretrained wheat-head detection model
weights_path = hf_hub_download(
    repo_id="dronefreak/gwhd-yolov8s",
    filename="best.pt"
)

# 2. Load the model
model = YOLO(weights_path)

# 3. Upload a wheat field image
uploaded = files.upload()
image_path = next(iter(uploaded.keys()))

# 4. Detect wheat heads
results = model.predict(
    source=image_path,
    conf=0.25,
    iou=0.50,
    save=True
)

# 5. Count detected wheat heads
wheat_head_count = len(results[0].boxes)

print("\n========== DETECTION RESULT ==========")
print("Detected wheat heads:", wheat_head_count)

# 6. Display the annotated image
annotated_image = results[0].plot()[:, :, ::-1]
plt.figure(figsize=(12, 8))
plt.imshow(annotated_image)
plt.title(f"Wheat Head Detection - Count: {wheat_head_count}")
plt.axis("off")
plt.show()

# 7. Display the model's published benchmark results
# IMPORTANT: These are the model-card test-set metrics,
# not measurements from the single image uploaded above.
published_metrics = {
    "mAP@0.5": "68.29%",
    "mAP@0.5:0.95": "29.48%",
    "Precision": "79.89%",
    "Recall": "62.52%",
    "F1-score": "70.14%"
}

print("\n====== PUBLISHED MODEL BENCHMARKS ======")
for metric, value in published_metrics.items():
    print(f"{metric}: {value}")

# 8. Save the uploaded-image count and benchmark values
output = {
    "image": image_path,
    "detected_wheat_heads": wheat_head_count,
    "published_test_set_metrics": published_metrics
}

with open("wheat_detection_results.json", "w") as file:
    json.dump(output, file, indent=4)

print("\nResults saved to wheat_detection_results.json")
print("Annotated prediction image is saved by YOLO in the runs/detect folder.")
