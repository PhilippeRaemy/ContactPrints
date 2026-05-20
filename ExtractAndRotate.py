import os
import sys
import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Initialize the AI Orientation model globally so it only loads into memory once
print("Loading orientation detection model (this may take a moment on first run)...")
processor = AutoImageProcessor.from_pretrained(
    "DuarteBarbosa/deep-image-orientation-detection"
)
model = AutoModelForImageClassification.from_pretrained(
    "DuarteBarbosa/deep-image-orientation-detection"
)


def get_corrected_rotation(cv2_img):
    """Uses deep learning to look at people/buildings and determine required rotation."""
    # Convert OpenCV BGR to RGB PIL Image for the transformer model
    from PIL import Image

    color_coverted = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(color_coverted)

    # Process image and get predictions
    inputs = processor(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()

    # Model mappings:
    # Class 0: Correct (0 degrees)
    # Class 1: Rotated 90° Clockwise (needs 90 CCW / 270 CW to fix)
    # Class 2: Upside down (180 degrees)
    # Class 3: Rotated 90° Counter-Clockwise (needs 90 CW to fix)
    if predicted_class_idx == 1:
        return cv2.ROTATE_90_COUNTERCLOCKWISE
    elif predicted_class_idx == 2:
        return cv2.ROTATE_180
    elif predicted_class_idx == 3:
        return cv2.ROTATE_90_CLOCKWISE

    return None  # Already correct


def extract_photos(image_path, output_dir="."):
    if not os.path.exists(image_path):
        print(f"Error: The file '{image_path}' does not exist.")
        sys.exit(1)

    image_dir = os.path.dirname(os.path.abspath(image_path))
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    if not os.path.isabs(output_dir):
        output_dir = os.path.join(image_dir, output_dir)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    try:
        with open(image_path, "rb") as f:
            file_bytes = np.frombuffer(f.read(), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Error reading file stream: {e}")
        sys.exit(1)

    if img is None:
        print(f"Error: Could not decode image '{image_path}'.")
        sys.exit(1)

    # Image preprocessing for boundaries
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    img_height, img_width = img.shape[:2]
    total_area = img_height * img_width

    min_area = total_area * 0.005
    max_area = total_area * 0.40

    valid_boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area < area < max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h
            if 0.4 < aspect_ratio < 2.5:
                valid_boxes.append((x, y, w, h))

    if not valid_boxes:
        print("No distinct photos detected.")
        return

    # Sort boxes top-to-bottom, left-to-right
    row_tolerance = int(img_height * 0.05)
    valid_boxes = sorted(
        valid_boxes,
        key=lambda b: (round(b[1] / row_tolerance) * row_tolerance, b[0]),
    )

    print(f"Processing '{image_path}': Found {len(valid_boxes)} photos.")

    for idx, (x, y, w, h) in enumerate(valid_boxes, start=1):
        pad = 5
        y1 = max(0, y + pad)
        y2 = min(img_height, y + h - pad)
        x1 = max(0, x + pad)
        x2 = min(img_width, x + w - pad)

        crop_img = img[y1:y2, x1:x2]

        # --- AUTO ROTATION SCAN ---
        rotation_needed = get_corrected_rotation(crop_img)
        if rotation_needed is not None:
            crop_img = cv2.rotate(crop_img, rotation_needed)
            print(f"  [Photo {idx}] Detected wrong orientation. Auto-rotated.")
        # --------------------------

        suffix = f"{idx:02d}"
        output_filename = f"{base_name}_{suffix}.jpg"
        output_path = os.path.join(output_dir, output_filename)

        _, encoded_img = cv2.imencode(".jpg", crop_img)
        with open(output_path, "wb") as f:
            f.write(encoded_img)

        print(f"  -> Saved: {output_filename}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python script_name.py <filename.jpg>")
        sys.exit(1)

    target_file = sys.argv[1]
    extract_photos(target_file)