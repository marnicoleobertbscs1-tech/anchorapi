import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import shutil
import numpy as np
from PIL import Image
import cv2
import time
from copy import deepcopy  # Used to store the best model state

# --- Configuration ---
IMG_WIDTH, IMG_HEIGHT = 224, 224  # ResNet models work best with 224x224 images
BATCH_SIZE = 32
MODEL_NAME = 'Wall_Scanner_ResNet.pth'
DATA_DIR = 'data'

# --- NEW: Training Strategy Configuration ---
WARMUP_EPOCHS = 15
TUNE_EPOCHS = 25  # Total epochs = 15 + 25 = 40

# --- Category Definition ---
CATEGORIES = [
    'Brick Walls - Need Professional Intervention',
    'Brick Walls - Poor Condition',
    'Brick Walls - Good Condition',
    'Brick Walls - Excellent Condition',
    'Normal Walls - Need Professional Intervention',
    'Normal Walls - Poor Condition',
    'Normal Walls - Good Condition',
    'Normal Walls - Excellent Condition',
    'not_wall'
]

# --- REFACTORED: Global Definitions for API Importing ---

display_names = {
    'Brick Walls - Need Professional Intervention': 'Brick Wall: Need Professional Help',
    'Brick Walls - Poor Condition': 'Brick Wall: Poor Condition',
    'Brick Walls - Good Condition': 'Brick Wall: Good Condition',
    'Brick Walls - Excellent Condition': 'Brick Wall: Excellent Condition',
    'Normal Walls - Need Professional Intervention': 'Concrete Wall: Need Professional Help',
    'Normal Walls - Poor Condition': 'Concrete Wall: Poor Condition',
    'Normal Walls - Good Condition': 'Concrete Wall: Good Condition',
    'Normal Walls - Excellent Condition': 'Concrete Wall: Excellent Condition',
}

prediction_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_WIDTH),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# --- 1. Dataset Preparation ---
def setup_directories():
    """Creates the necessary directories for the dataset."""
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    train_dir = os.path.join(DATA_DIR, 'Training')
    validation_dir = os.path.join(DATA_DIR, 'Validation')
    for category in CATEGORIES:
        os.makedirs(os.path.join(train_dir, category), exist_ok=True)
        os.makedirs(os.path.join(validation_dir, category), exist_ok=True)
    print("Directories created successfully.")
    return train_dir, validation_dir


def copy_images(file_names, source_dir, dest_dir_train, dest_dir_validation, split_ratio=0.8):
    """Copies images to training and validation directories."""
    os.makedirs(source_dir, exist_ok=True)
    np.random.shuffle(file_names)
    split_index = int(len(file_names) * split_ratio)
    train_files, validation_files = file_names[:split_index], file_names[split_index:]
    for f in train_files: shutil.copy(os.path.join(source_dir, f), dest_dir_train)
    for f in validation_files: shutil.copy(os.path.join(source_dir, f), dest_dir_validation)
    print(
        f"Copied {len(train_files)} training and {len(validation_files)} validation images for '{os.path.basename(source_dir)}'.")


# --- 2. Model Definition (Transfer Learning with ResNet18) ---
def get_model(num_classes):
    """Loads a pre-trained ResNet18 model and adapts it for our task."""
    model = models.resnet18(weights='IMAGENET1K_V1')

    # FREEZE all layers initially (for the warm-up phase)
    for param in model.parameters():
        param.requires_grad = False

    num_ftrs = model.fc.in_features
    # This new head WILL have requires_grad=True by default
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )
    return model


# --- 3. Model Training ---
def train_model_stage(model, train_loader, validation_loader, device, class_weights, optimizer, scheduler, num_epochs,
                      overall_best_acc):
    """
    Trains one stage (either warm-up or fine-tune) of the model.
    Returns the state dict of the best model from THIS stage and the best val_acc achieved.
    """
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    model.to(device)

    # Store the best model state *from this stage*
    best_stage_model_state = deepcopy(model.state_dict())
    best_stage_val_acc = 0.0  # Tracks best acc within this stage

    print(f"\n--- Starting Training Stage ({num_epochs} Epochs) ---")

    for epoch in range(num_epochs):
        model.train()
        running_loss, running_corrects = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)

        model.eval()
        val_loss, val_corrects = 0.0, 0
        with torch.no_grad():
            for inputs, labels in validation_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data)

        val_epoch_loss = val_loss / len(validation_loader.dataset)
        val_epoch_acc = val_corrects.double() / len(validation_loader.dataset)

        scheduler.step(val_epoch_loss)

        print(
            f"Epoch {epoch + 1}/{num_epochs} -> Train Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f} | Val Loss: {val_epoch_loss:.4f}, Acc: {val_epoch_acc:.4f}")

        # Track the best accuracy within this specific stage
        if val_epoch_acc > best_stage_val_acc:
            best_stage_val_acc = val_epoch_acc
            best_stage_model_state = deepcopy(model.state_dict())

        # Track the best accuracy OVERALL (across all stages) and save it
        if val_epoch_acc > overall_best_acc:
            overall_best_acc = val_epoch_acc
            print(f"   -> New OVERALL best model saved to {MODEL_NAME} with accuracy: {overall_best_acc:.4f}")
            torch.save(model.state_dict(), MODEL_NAME)  # Save the best-performing model

    print(f"--- Stage Complete. Best accuracy this stage: {best_stage_val_acc:.4f} ---")
    return best_stage_model_state, overall_best_acc


# --- 4. Prediction ---
def predict_image_from_frame(frame, model, device, class_names):
    """
    Predicts the class of a single frame from the camera.
    This function now uses the GLOBAL prediction_transform and display_names.
    """
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image_tensor = prediction_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        confidence, predicted_idx = torch.max(torch.nn.functional.softmax(outputs, dim=1), 1)
        predicted_class_name = class_names[predicted_idx.item()]

    if predicted_class_name == 'not_wall':
        return "Please scan a wall"
    else:
        display_text = display_names.get(predicted_class_name, predicted_class_name)
        return f"{display_text}: {confidence.item():.2%}"


def scan_with_camera(class_names):
    """Opens the camera to scan and predict in real-time."""
    if not os.path.exists(MODEL_NAME):
        print("Model has not been trained yet.");
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = get_model(num_classes=len(class_names))
    # Load the single best model we saved during all training stages
    model.load_state_dict(torch.load(MODEL_NAME, map_location=device))
    model.to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("Error: Could not open camera."); return

    prediction_text = ""
    print("\n--- Camera Scan Active --- \nPress [SPACE] to scan. \nPress [Q] to quit.")
    while True:
        ret, frame = cap.read()
        if not ret: print("Error: Failed to capture frame."); break
        text_color = (0, 0, 255) if "Please scan a wall" in prediction_text else (0, 255, 0)
        cv2.putText(frame, prediction_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)
        cv2.imshow('Wall Scanner', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            print("Scanning...")
            prediction_text = predict_image_from_frame(frame, model, device, class_names)
            print(f"--> Result: {prediction_text}")
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


# --- Main Execution ---
if __name__ == '__main__':
    train_dir, validation_dir = setup_directories()
    source_images_dir = 'source_images'

    print("\n--- INSTRUCTIONS ---")
    print("1. A 'source_images' directory is expected.")
    print("2. Inside it, create subdirectories with the exact names from your project hierarchy:")
    for cat in CATEGORIES: print(f"   - '{cat}'")
    print("3. Place all your corresponding images into these folders.")
    print("4. Run this script to start the training process.\n")

    all_dirs_exist = all(os.path.exists(os.path.join(source_images_dir, cat)) for cat in CATEGORIES)
    if not all_dirs_exist:
        print("\nERROR: Please create all required source image directories.")
    else:
        print("\nAll image directories found. Starting data preparation...")
        for category in CATEGORIES:
            source_dir = os.path.join(source_images_dir, category)
            image_files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
            if not image_files:
                print(f"WARNING: No images found in '{source_dir}'.")
                continue
            dest_train, dest_val = os.path.join(train_dir, category), os.path.join(validation_dir, category)
            copy_images(image_files, source_dir, dest_train, dest_val)

        # --- EDITED: Data Loading and AUGMENTATION ---
        data_transforms = {
            'Training': transforms.Compose([
                transforms.RandomResizedCrop(IMG_WIDTH),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            'Validation': prediction_transform
        }

        image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x]) for x in
                          ['Training', 'Validation']}
        if not image_datasets['Training'].samples:
            print("\nFATAL ERROR: Training dataset is empty. Cannot train.")
        else:
            dataloaders = {x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=True, num_workers=2) for x in
                           ['Training', 'Validation']}
            class_names = image_datasets['Training'].classes

            # Calculate class weights
            class_counts = [0] * len(class_names)
            for _, label_idx in image_datasets['Training'].samples: class_counts[label_idx] += 1
            total_samples = sum(class_counts)
            class_weights = torch.FloatTensor([total_samples / c if c > 0 else 0 for c in class_counts])

            print(f"\nDataset classes: {class_names}")
            print(f"Training samples per class: {class_counts}")
            print(f"Calculated class weights: {class_weights}")

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            print(f"Using device: {device}")

            model = get_model(num_classes=len(class_names))
            model.to(device)

            overall_best_val_acc = 0.0

            # --- STAGE 1: WARM-UP (Training just the head) ---
            print(f"\n--- STARTING STAGE 1: WARM-UP ({WARMUP_EPOCHS} Epochs) ---")
            print("Training only the new classifier head...")

            optimizer_warmup = optim.Adam(model.fc.parameters(), lr=0.001)

            # FIXED: Removed 'verbose=True' as it's not supported in your PyTorch version
            scheduler_warmup = optim.lr_scheduler.ReduceLROnPlateau(optimizer_warmup, mode='min', factor=0.1,
                                                                    patience=3)

            best_warmup_state, overall_best_val_acc = train_model_stage(
                model, dataloaders['Training'], dataloaders['Validation'],
                device, class_weights, optimizer_warmup, scheduler_warmup,
                WARMUP_EPOCHS, overall_best_val_acc
            )

            model.load_state_dict(best_warmup_state)

            # --- STAGE 2: FINE-TUNING (Training all layers) ---
            print(f"\n--- STARTING STAGE 2: FINE-TUNING ({TUNE_EPOCHS} Epochs) ---")
            print("Unfreezing all layers and training with a low learning rate...")

            for param in model.parameters():
                param.requires_grad = True

            optimizer_tune = optim.Adam([
                {'params': model.layer1.parameters(), 'lr': 1e-6},
                {'params': model.layer2.parameters(), 'lr': 1e-6},
                {'params': model.layer3.parameters(), 'lr': 5e-6},
                {'params': model.layer4.parameters(), 'lr': 1e-5},
                {'params': model.fc.parameters(), 'lr': 5e-5}
            ])

            # FIXED: Removed 'verbose=True' as it's not supported in your PyTorch version
            scheduler_tune = optim.lr_scheduler.ReduceLROnPlateau(optimizer_tune, mode='min', factor=0.2, patience=3)

            _, overall_best_val_acc = train_model_stage(
                model, dataloaders['Training'], dataloaders['Validation'],
                device, class_weights, optimizer_tune, scheduler_tune,
                TUNE_EPOCHS, overall_best_val_acc
            )

            print(f"\n--- All Training Complete ---")
            print(f"The best model was saved to {MODEL_NAME} with a final accuracy of: {overall_best_val_acc:.4f}")

            scan_with_camera(class_names)