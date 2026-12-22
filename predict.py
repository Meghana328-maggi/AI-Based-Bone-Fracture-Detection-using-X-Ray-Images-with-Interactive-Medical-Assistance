from ultralytics import YOLO
import os

# Load the trained model
model = YOLO("best.pt")

# Path of the test image
image_path = "test1.jpg"

# Check if image exists
print("Image exists:", os.path.exists(image_path))

# Run prediction
results = model.predict(
    source=image_path,
    save=True,
    conf=0.25
)

print("Prediction completed successfully!")

if len(results) > 0:
    print("Results saved in:", results[0].save_dir)
else:
    print("No results were returned.")