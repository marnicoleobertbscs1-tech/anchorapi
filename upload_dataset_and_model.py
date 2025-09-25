import os
import torch
from pymongo import MongoClient
import gridfs

# LOCAL CONNECTION MONGODB
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "wall_scanner_db"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
fs = gridfs.GridFS(db)

print(f"✅ Connected to MongoDB at {MONGO_URI}, using database '{DB_NAME}'")

# UPLOAD NG AI MODEL SA DATABASE
def upload_model(model_path):
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return

    with open(model_path, "rb") as f:
        model_id = fs.put(f, filename=os.path.basename(model_path), type="model")
        print(f"✅ Uploaded model '{model_path}' to GridFS with ID: {model_id}")


# UPLOAD NG DATASETS SA DATABASE
def upload_dataset(dataset_dir):
    if not os.path.exists(dataset_dir):
        print(f"❌ Dataset directory not found: {dataset_dir}")
        return

    for root, _, files in os.walk(dataset_dir):
        category = os.path.basename(root)  # folder name = category
        for file in files:
            file_path = os.path.join(root, file)
            with open(file_path, "rb") as f:
                file_id = fs.put(
                    f,
                    filename=file,
                    path=file_path,
                    category=category,   # 🟢 Add category info
                    type="dataset"
                )
                print(f"✅ Uploaded '{file_path}' as category '{category}' (ID: {file_id})")


# UPLOAD SA DATABASE FROM SOURCE NG DATASETS SA LOCAL
if __name__ == "__main__":
    # Use absolute paths instead of relative ones
    MODEL_PATH = r"D:\Python\SampleAI to Mongo DB Sept 14\Wall_Scanner_ResNet.pth"
    #DATASET_DIR = r"D:\Python\SampleAI to Mongo DB Sept 14\source_images"

    upload_model(MODEL_PATH)
    #upload_dataset(DATASET_DIR)

    print("🎉 Upload finished successfully.")

