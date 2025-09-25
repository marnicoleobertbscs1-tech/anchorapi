import torch
import cv2
import os
from PIL import Image
import numpy as np
import time

# --- 1. Import Components from Training Script ---
try:
    # This imports all the refactored, global components from your main script
    from test1mongoAI import (
        get_model,  # <-- FIXED: Imports the correct ResNet model function
        CATEGORIES,  # <-- FIXED: Imports the 9-class list
        display_names,  # <-- FIXED: Imports the correct display dictionary
        prediction_transform,  # <-- FIXED: Imports the correct 3-channel transform
        MODEL_NAME  # Use the model name from the main script
    )
except ImportError as e:
    print(f"Error: {e}")
    print("Make sure 'run_scanner.py' is in the same directory as 'test1mongoAI.py'")
    exit()

# --- 2. Configuration ---
# The model was trained on the alphabetical order of the CATEGORIES folders.
# This creates the correct list that matches the model's output.
CLASS_NAMES = sorted(CATEGORIES)  # <-- FIXED: Creates the correct 9-class list
print(f"Model expects these {len(CLASS_NAMES)} classes (alphabetical order):")
for c in CLASS_NAMES:
    print(f"  - {c}")


# --- 3. Prediction Function ---
def predict_image_from_frame(frame, model, device, class_names):
    """Predicts the class of a single frame from the camera."""

    # Convert OpenCV frame (BGR) to PIL image (RGB)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Apply the IDENTICAL transform imported from the training script
    image_tensor = prediction_transform(image).unsqueeze(0).to(device)  # <-- FIXED

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        predicted_class_name = class_names[predicted_idx.item()]

    # Use the IDENTICAL display_names dictionary imported from the training script
    if predicted_class_name == 'not_wall':
        return "Please scan a wall"
    else:
        # display_names was imported, so we use it directly
        display_text = display_names.get(predicted_class_name, predicted_class_name)
        return f"{display_text}: {confidence.item():.2%}"


# --- 4. Main Execution Block ---
if __name__ == '__main__':
    if not os.path.exists(MODEL_NAME):
        print(f"❌ Error: Model file not found at '{MODEL_NAME}'")
        print("Please run 'test1mongoAI.py' first to train and save the model.")
    else:
        print(f"✅ Model file '{MODEL_NAME}' found.")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        # Instantiate the model architecture using the imported function # <-- FIXED
        model = get_model(num_classes=len(CLASS_NAMES))

        # Load the saved weights (state dictionary) into the model architecture
        model.load_state_dict(torch.load(MODEL_NAME, map_location=device))
        model.to(device)

        # Set the model to evaluation mode (disables dropout, etc.)
        model.eval()
        print("🚀 Model loaded and set to evaluation mode.")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not open camera.")
            exit()

        prediction_text = ""
        last_scan_time = 0

        print("\n--- Camera Scan Active ---")
        print("Point camera at a wall.")
        print("Press [SPACE] to scan (1 scan per second).")
        print("Press [Q] to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame.")
                break

            # Set text color: Red if "not_wall", Green for valid predictions
            text_color = (0, 0, 255) if "Please scan a wall" in prediction_text else (0, 255, 0)
            cv2.putText(frame, prediction_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)
            cv2.imshow('Wall Scanner', frame)

            key = cv2.waitKey(1) & 0xFF

            # Add a 1-second cooldown to scanning
            if key == ord(' '):
                current_time = time.time()
                if current_time - last_scan_time > 1:
                    print("Scanning...")
                    prediction_text = predict_image_from_frame(frame, model, device, CLASS_NAMES)
                    print(f"--> Result: {prediction_text}")
                    last_scan_time = current_time
            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("Camera closed.")